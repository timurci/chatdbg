from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from chatdbg.app import create_app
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

SPECIAL_TEXT: dict[int, str] = {0: "<s>", 1: "</s>"}


class FakeRuntime:
    """Deterministic in-memory ChatRuntime for API tests."""

    def __init__(
        self,
        *,
        fail_mode: str | None = None,
        default_options: GenerationOptions | None = None,
        completion_text: str | None = None,
    ) -> None:
        self.fail_mode = fail_mode
        self._default_options = default_options
        self._completion_text = completion_text
        self._vocab: dict[str, int] = {}
        self._reverse: dict[int, str] = {}
        self.last_messages: tuple[Message, ...] | None = None
        self.last_options: GenerationOptions | None = None
        self.last_tools: tuple[ToolDefinition, ...] = ()
        self.calls = 0

    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id="fake-model",
            device="cpu",
            default_options=self._default_options or GenerationOptions(),
        )

    def _encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in re.findall(r"\s+|\S+", text):
            token_id = self._vocab.get(piece)
            if token_id is None:
                token_id = len(self._vocab) + 2
                self._vocab[piece] = token_id
                self._reverse[token_id] = piece
            ids.append(token_id)
        return ids

    def _decode_one(self, token_id: int) -> str:
        if token_id in SPECIAL_TEXT:
            return SPECIAL_TEXT[token_id]
        return self._reverse[token_id]

    def _is_special(self, token_id: int) -> bool:
        return token_id in SPECIAL_TEXT

    def generate(
        self,
        messages: tuple[Message, ...],
        options: GenerationOptions,
        tools: tuple[ToolDefinition, ...] = (),
    ) -> GenerationResult:
        self.calls += 1
        self.last_messages = tuple(messages)
        self.last_options = options
        self.last_tools = tuple(tools)
        if self.fail_mode == "template":
            raise ChatTemplateMissingError("fake model has no chat template")
        if self.fail_mode == "generation":
            raise GenerationError("fake generation failed")
        if self.fail_mode == "value":
            raise ValueError("fake bad options")

        prompt_text = "\n".join(f"{m.role}: {m.content}" for m in messages)
        prompt_ids = self._encode(prompt_text)
        if self._completion_text is None:
            completion_ids = self._encode("Hello world") + [1]
        else:
            completion_ids = self._encode(self._completion_text)
        prompt_tokens = tuple(
            segment_ids(
                prompt_ids, decode_one=self._decode_one, is_special=self._is_special
            )
        )
        completion_tokens = tuple(
            segment_ids(
                completion_ids,
                decode_one=self._decode_one,
                is_special=self._is_special,
            )
        )
        completion_text = "".join(self._decode_one(i) for i in completion_ids)
        hit_max = (
            len(completion_ids) >= options.max_new_tokens
            and bool(completion_ids)
            and not self._is_special(completion_ids[-1])
        )
        return GenerationResult(
            prompt_text=prompt_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            completion_text=completion_text,
            options=options,
            model_id="fake-model",
            hit_max_new_tokens=hit_max,
            tools=tuple(tools),
            tool_calls=parse_tool_calls(completion_text),
        )


@pytest.fixture
def fake_runtime() -> FakeRuntime:
    return FakeRuntime()


@pytest.fixture
def client(fake_runtime: FakeRuntime) -> TestClient:
    return TestClient(create_app(fake_runtime))
