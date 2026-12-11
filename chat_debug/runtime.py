from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from chat_debug.tokens import segment_ids
from chat_debug.types import (
    ChatTemplateMissingError,
    GenerationError,
    GenerationOptions,
    GenerationResult,
    Message,
    ModelInfo,
)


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


class HuggingFaceRuntime:
    def __init__(
        self,
        tokenizer: Any,
        model: Any,
        *,
        model_id: str,
        device: str,
    ) -> None:
        self._tokenizer = tokenizer
        self._model = model
        self._model_id = model_id
        self._device = device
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
                "chat-debug requires a chat model with a chat template"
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

        return cls(tokenizer, model, model_id=model_id, device=resolved_device)

    def info(self) -> ModelInfo:
        return ModelInfo(model_id=self._model_id, device=self._device)

    def generate(
        self, messages: Sequence[Message], options: GenerationOptions
    ) -> GenerationResult:
        with self._lock:
            return self._generate_locked(messages, options)

    def _generate_locked(
        self, messages: Sequence[Message], options: GenerationOptions
    ) -> GenerationResult:
        tokenizer = self._tokenizer
        try:
            message_dicts = [
                {"role": message.role, "content": message.content}
                for message in messages
            ]
            prompt_text = tokenizer.apply_chat_template(
                message_dicts, tokenize=False, add_generation_prompt=True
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
                if options.top_k != 0:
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
            )
        except (ChatTemplateMissingError, GenerationError):
            raise
        except Exception as exc:
            raise GenerationError(str(exc) or exc.__class__.__name__) from exc
