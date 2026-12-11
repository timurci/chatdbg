from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from chatdbg.tokens import segment_ids
from chatdbg.toolcalls import parse_tool_calls
from chatdbg.types import (
    ChatTemplateMissingError,
    GenerationError,
    GenerationOptions,
    GenerationResult,
    Message,
    ModelInfo,
    ToolDefinition,
)

logger = logging.getLogger(__name__)


def _apply_seed(seed: int) -> None:
    import torch

    torch.manual_seed(seed)


def _resolve_device(requested: str, torch_module: Any) -> str:
    if requested == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested (--device cuda) but CUDA is not available "
                "on this machine"
            )
        return "cuda"
    if requested == "cpu":
        return "cpu"
    raise ValueError(f"unsupported device: {requested!r} (expected auto, cpu, or cuda)")


def _moved(tensor: Any, device: str) -> Any:
    to = getattr(tensor, "to", None)
    if callable(to):
        return to(device)
    return tensor


def _first_row_ids(output: Any) -> list[int]:
    tolist = getattr(output, "tolist", None)
    if callable(tolist):
        data = tolist()
        if isinstance(data, list) and data and isinstance(data[0], list):
            return [int(i) for i in data[0]]
    raise GenerationError(
        "model.generate returned malformed token ids: "
        "expected a nested token-id list (2-D tensor)"
    )


def _prompt_length(input_ids: Any) -> int:
    shape = getattr(input_ids, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1])
    raise GenerationError(
        "could not determine prompt length from encoded input_ids: "
        "expected a shape with at least 2 dimensions"
    )


_RECOMMENDED_FIELDS = (
    "do_sample",
    "temperature",
    "top_p",
    "top_k",
    "repetition_penalty",
    "max_new_tokens",
)


def _recommended_generation_options(config: Any) -> GenerationOptions:
    if config is None:
        return GenerationOptions()

    to_diff_dict = getattr(config, "to_diff_dict", None)
    if callable(to_diff_dict):
        raw = to_diff_dict()
        if not isinstance(raw, dict):
            raw = {}
    else:
        raw = {}
        for field_name in _RECOMMENDED_FIELDS:
            value = getattr(config, field_name, None)
            if value is not None:
                raw[field_name] = value

    hardcoded = GenerationOptions()
    values = asdict(hardcoded)
    from_model: set[str] = set()
    for field_name in _RECOMMENDED_FIELDS:
        if field_name not in raw:
            continue
        candidate = raw[field_name]
        if candidate is None:
            continue
        try:
            validated = GenerationOptions(
                **{**asdict(hardcoded), field_name: candidate}
            )
        except ValueError:
            logger.warning(
                "ignoring invalid model generation_config %s=%r; "
                "falling back to %s=%r",
                field_name,
                candidate,
                field_name,
                getattr(hardcoded, field_name),
            )
            continue
        values[field_name] = getattr(validated, field_name)
        from_model.add(field_name)

    if (
        values["do_sample"] is True
        and values["temperature"] == 0.0
        and "temperature" in from_model
    ):
        logger.warning(
            "ignoring model generation_config temperature=%r with do_sample=True; "
            "falling back to temperature=%r",
            values["temperature"],
            hardcoded.temperature,
        )
        values["temperature"] = hardcoded.temperature

    return GenerationOptions(**values)


class HuggingFaceRuntime:
    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        *,
        model_id: str,
        device: str,
        default_options: GenerationOptions | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self._model_id = model_id
        self._device = device
        self._default_options = (
            default_options if default_options is not None else GenerationOptions()
        )
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_id: str, device: str = "auto") -> HuggingFaceRuntime:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        resolved_device = _resolve_device(device, torch)

        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if getattr(tokenizer, "chat_template", None) is None:
            raise ChatTemplateMissingError(
                f"model {model_id!r} has no chat template; "
                "chatdbg requires a chat model with a chat template"
            )
        if getattr(tokenizer, "pad_token", None) is None:
            tokenizer.pad_token = getattr(tokenizer, "eos_token", None)

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype="auto", trust_remote_code=False
        )
        to = getattr(model, "to", None)
        if callable(to):
            moved_model = to(resolved_device)
            if moved_model is not None:
                model = moved_model
        eval_method = getattr(model, "eval", None)
        if callable(eval_method):
            eval_method()

        return cls(
            tokenizer,
            model,
            model_id=model_id,
            device=resolved_device,
            default_options=_recommended_generation_options(
                getattr(model, "generation_config", None)
            ),
        )

    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id=self._model_id,
            device=self._device,
            default_options=self._default_options,
        )

    def generate(
        self,
        messages: Sequence[Message],
        options: GenerationOptions,
        tools: Sequence[ToolDefinition] = (),
    ) -> GenerationResult:
        with self._lock:
            return self._generate_locked(messages, options, tools)

    def _generate_locked(
        self,
        messages: Sequence[Message],
        options: GenerationOptions,
        tools: Sequence[ToolDefinition],
    ) -> GenerationResult:
        tokenizer = self._tokenizer
        try:
            message_dicts = [
                {"role": message.role, "content": message.content}
                for message in messages
            ]
            template_kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if tools:
                template_kwargs["tools"] = [
                    tool.to_template_dict() for tool in tools
                ]
            prompt_text = tokenizer.apply_chat_template(
                message_dicts, **template_kwargs
            )

            encoded = tokenizer(prompt_text, return_tensors="pt")
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")

            prompt_length = _prompt_length(input_ids)
            moved_input_ids = _moved(input_ids, self._device)
            moved_attention_mask = (
                _moved(attention_mask, self._device)
                if attention_mask is not None
                else None
            )

            if options.seed is not None:
                _apply_seed(options.seed)

            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": options.max_new_tokens,
                "do_sample": options.do_sample,
                "repetition_penalty": options.repetition_penalty,
            }
            if options.do_sample:
                generate_kwargs["temperature"] = options.temperature
                generate_kwargs["top_p"] = options.top_p
                # Pass top_k even when 0: omitting it would let
                # model.generation_config.top_k (merged by transformers
                # inside generate()) override the effective options echoed here.
                generate_kwargs["top_k"] = options.top_k

            call_kwargs: dict[str, Any] = {"input_ids": moved_input_ids}
            if moved_attention_mask is not None:
                call_kwargs["attention_mask"] = moved_attention_mask
            call_kwargs.update(generate_kwargs)

            output = self._model.generate(**call_kwargs)
            full_ids = _first_row_ids(output)
            prompt_ids = full_ids[:prompt_length]
            completion_ids = full_ids[prompt_length:]

            special_ids = set(getattr(tokenizer, "all_special_ids", None) or [])

            def decode_one(token_id: int) -> str:
                return tokenizer.decode([token_id], skip_special_tokens=False)

            def is_special(token_id: int) -> bool:
                return token_id in special_ids

            prompt_tokens = tuple(
                segment_ids(prompt_ids, decode_one=decode_one, is_special=is_special)
            )
            completion_tokens = tuple(
                segment_ids(
                    completion_ids,
                    decode_one=decode_one,
                    is_special=is_special,
                )
            )
            completion_text = tokenizer.decode(
                completion_ids, skip_special_tokens=False
            )
            hit_max_new_tokens = (
                len(completion_ids) >= options.max_new_tokens
                and bool(completion_ids)
                and completion_ids[-1] not in special_ids
            )

            return GenerationResult(
                prompt_text=prompt_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                completion_text=completion_text,
                options=options,
                model_id=self._model_id,
                hit_max_new_tokens=hit_max_new_tokens,
                tools=tuple(tools),
                tool_calls=parse_tool_calls(completion_text),
            )
        except (ChatTemplateMissingError, GenerationError):
            raise
        except Exception as exc:
            raise GenerationError(str(exc) or exc.__class__.__name__) from exc
