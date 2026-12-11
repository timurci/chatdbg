from __future__ import annotations

import copy

import pytest

from chat_debug.runtime import HuggingFaceRuntime, _resolve_device
from chat_debug.types import (
    ChatTemplateMissingError,
    GenerationError,
    GenerationOptions,
    Message,
)


class FakeTensor:
    def __init__(self, data: list[list[int]]) -> None:
        self._data = copy.deepcopy(data)
        self.to_calls: list[str] = []

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self._data), len(self._data[0]) if self._data else 0)

    def to(self, device: str) -> FakeTensor:
        self.to_calls.append(device)
        moved = FakeTensor(self._data)
        moved.to_calls = list(self.to_calls)
        return moved

    def tolist(self) -> list[list[int]]:
        return copy.deepcopy(self._data)


SPECIAL = {0: "<pad>", 1: "</s>"}


class FakeTokenizer:
    def __init__(self, chat_template: str | None = "<fake-template>") -> None:
        self.chat_template = chat_template
        self.all_special_ids = [0, 1]
        self.pad_token: str | None = "<pad>"
        self.pad_token_id = 0
        self.eos_token = "</s>"
        self.eos_token_id = 1
        self.apply_calls: list[tuple] = []
        self.call_calls: list[tuple] = []
        self.decode_calls: list[tuple] = []

    def apply_chat_template(self, messages, **kwargs):
        self.apply_calls.append((messages, kwargs))
        text = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        if kwargs.get("add_generation_prompt"):
            text += "\nassistant:"
        return text

    def __call__(self, text, **kwargs):
        self.call_calls.append((text, kwargs))
        ids = [ord(ch) for ch in text]
        return {
            "input_ids": FakeTensor([ids]),
            "attention_mask": FakeTensor([[1] * len(ids)]),
        }

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        self.decode_calls.append((list(ids), skip_special_tokens))
        parts = []
        for i in ids:
            if i in SPECIAL:
                if not skip_special_tokens:
                    parts.append(SPECIAL[i])
            else:
                parts.append(chr(i))
        return "".join(parts)


class FakeModel:
    def __init__(
        self,
        completion_ids: list[int] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.completion_ids = [72, 105, 1] if completion_ids is None else completion_ids
        self.error = error
        self.generate_calls: list[dict] = []
        self.to_calls: list[str] = []

    def to(self, device: str) -> FakeModel:
        self.to_calls.append(device)
        return self

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        prompt_ids = kwargs["input_ids"].tolist()[0]
        return FakeTensor([prompt_ids + list(self.completion_ids)])


def make_runtime(completion_ids=None, *, error=None, chat_template="<fake-template>"):
    tokenizer = FakeTokenizer(chat_template=chat_template)
    model = FakeModel(completion_ids, error=error)
    runtime = HuggingFaceRuntime(
        tokenizer, model, model_id="fake/model", device="cpu"
    )
    return runtime, tokenizer, model


MESSAGES = (
    Message(role="system", content="Be helpful"),
    Message(role="user", content="Hi"),
)


def test_info() -> None:
    runtime, _, _ = make_runtime()
    info = runtime.info()
    assert info.model_id == "fake/model"
    assert info.device == "cpu"


def test_generate_slicing_counts_and_template_call() -> None:
    runtime, tokenizer, _model = make_runtime()
    result = runtime.generate(
        MESSAGES, GenerationOptions(do_sample=False, max_new_tokens=16)
    )

    messages_arg, kwargs = tokenizer.apply_calls[0]
    assert messages_arg == [
        {"role": "system", "content": "Be helpful"},
        {"role": "user", "content": "Hi"},
    ]
    assert kwargs == {"tokenize": False, "add_generation_prompt": True}

    expected_prompt = "system:Be helpful\nuser:Hi\nassistant:"
    assert result.prompt_text == expected_prompt
    assert result.prompt_token_count == len(expected_prompt)
    assert result.completion_token_count == 3
    assert result.total_token_count == result.prompt_token_count + 3
    assert result.completion_text == "Hi</s>"
    assert "".join(p.text for p in result.prompt_tokens) == expected_prompt
    assert [p.text for p in result.completion_tokens] == ["H", "i", "</s>"]
    assert [p.is_special for p in result.completion_tokens] == [False, False, True]
    assert [p.index for p in result.completion_tokens] == [0, 1, 2]
    assert result.model_id == "fake/model"
    assert result.hit_max_new_tokens is False


def test_greedy_omits_sampling_kwargs() -> None:
    runtime, _tok, model = make_runtime()
    options = GenerationOptions(
        do_sample=False, temperature=1.5, top_p=0.5, top_k=40, max_new_tokens=8
    )
    runtime.generate(MESSAGES, options)
    kwargs = model.generate_calls[0]
    assert set(kwargs) == {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "repetition_penalty",
    }
    assert kwargs["do_sample"] is False
    assert "temperature" not in kwargs
    assert "top_p" not in kwargs
    assert "top_k" not in kwargs
    assert kwargs["max_new_tokens"] == 8
    assert kwargs["repetition_penalty"] == 1.0


def test_sampling_passes_temperature_and_top_p_omits_zero_top_k() -> None:
    runtime, _tok, model = make_runtime()
    options = GenerationOptions(
        do_sample=True, temperature=1.2, top_p=0.8, top_k=0, max_new_tokens=8
    )
    runtime.generate(MESSAGES, options)
    kwargs = model.generate_calls[0]
    assert set(kwargs) == {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "repetition_penalty",
        "temperature",
        "top_p",
    }
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 1.2
    assert kwargs["top_p"] == 0.8
    assert "top_k" not in kwargs


def test_sampling_includes_top_k_when_set() -> None:
    runtime, _tok, model = make_runtime()
    options = GenerationOptions(do_sample=True, top_k=25, max_new_tokens=8)
    runtime.generate(MESSAGES, options)
    kwargs = model.generate_calls[0]
    assert set(kwargs) == {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "repetition_penalty",
        "temperature",
        "top_p",
        "top_k",
    }
    assert kwargs["do_sample"] is True
    assert kwargs["top_k"] == 25


def test_temperature_zero_sampling_forwarded_unchanged_and_wrapped() -> None:
    runtime, _tok, model = make_runtime(
        error=ValueError(
            "`temperature` (=0.0) has to be a strictly positive float, "
            "otherwise your next token scores will be invalid. "
            "If you're looking for greedy decoding strategies, "
            "set `do_sample=False`."
        )
    )
    with pytest.raises(GenerationError, match="strictly positive"):
        runtime.generate(
            MESSAGES,
            GenerationOptions(
                do_sample=True, temperature=0.0, top_p=0.9, max_new_tokens=8
            ),
        )
    kwargs = model.generate_calls[0]
    assert set(kwargs) == {
        "input_ids",
        "attention_mask",
        "max_new_tokens",
        "do_sample",
        "repetition_penalty",
        "temperature",
        "top_p",
    }
    assert kwargs["do_sample"] is True
    assert kwargs["temperature"] == 0.0


def test_generate_accepts_batch_encoding_mapping() -> None:
    from transformers.tokenization_utils_base import BatchEncoding

    class BatchEncodingTokenizer(FakeTokenizer):
        def __call__(self, text, **kwargs):
            self.call_calls.append((text, kwargs))
            ids = [ord(ch) for ch in text]
            return BatchEncoding(
                {
                    "input_ids": FakeTensor([ids]),
                    "attention_mask": FakeTensor([[1] * len(ids)]),
                }
            )

    tokenizer = BatchEncodingTokenizer()
    model = FakeModel()
    runtime = HuggingFaceRuntime(
        tokenizer, model, model_id="fake/model", device="cpu"
    )
    result = runtime.generate(
        MESSAGES, GenerationOptions(do_sample=False, max_new_tokens=8)
    )
    assert result.completion_token_count == 3
    assert model.generate_calls[0]["do_sample"] is False


def test_seed_generate_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    applied: list[int] = []
    monkeypatch.setattr("chat_debug.runtime._apply_seed", applied.append)
    runtime, _, _ = make_runtime()
    result = runtime.generate(
        MESSAGES, GenerationOptions(do_sample=False, seed=42, max_new_tokens=8)
    )
    assert applied == [42]
    assert result.completion_token_count == 3
    assert result.options.seed == 42


def test_seed_not_applied_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    applied: list[int] = []
    monkeypatch.setattr("chat_debug.runtime._apply_seed", applied.append)
    runtime, _, _ = make_runtime()
    runtime.generate(MESSAGES, GenerationOptions(do_sample=False, max_new_tokens=8))
    assert applied == []


class _FlatTensor:
    def tolist(self) -> list[int]:
        return [72, 105]


class _FlatModel(FakeModel):
    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return _FlatTensor()


def test_flat_generate_output_raises_generation_error() -> None:
    runtime = HuggingFaceRuntime(
        FakeTokenizer(), _FlatModel(), model_id="fake/model", device="cpu"
    )
    with pytest.raises(GenerationError, match="malformed token ids.*nested"):
        runtime.generate(MESSAGES, GenerationOptions(do_sample=False, max_new_tokens=8))


class _ShapelessIds:
    def to(self, device: str) -> _ShapelessIds:
        return self


class _ShapelessTokenizer(FakeTokenizer):
    def __call__(self, text, **kwargs):
        return {"input_ids": _ShapelessIds(), "attention_mask": None}


def test_shapeless_input_ids_raise_generation_error() -> None:
    runtime = HuggingFaceRuntime(
        _ShapelessTokenizer(), FakeModel(), model_id="fake/model", device="cpu"
    )
    with pytest.raises(GenerationError, match="expected a shape"):
        runtime.generate(MESSAGES, GenerationOptions(do_sample=False, max_new_tokens=8))


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


class _FakeTorchUnavailableCuda:
    cuda = _FakeCuda


def test_resolve_device_cuda_unavailable_raises() -> None:
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        _resolve_device("cuda", _FakeTorchUnavailableCuda)


def test_resolve_device_auto_falls_back_to_cpu_without_cuda() -> None:
    assert _resolve_device("auto", _FakeTorchUnavailableCuda) == "cpu"


@pytest.mark.parametrize(
    ("completion_ids", "max_new_tokens", "expected"),
    [
        ([65, 66], 2, True),
        ([65, 66, 1], 3, False),
        ([65], 10, False),
        ([65, 66], 10, False),
    ],
)
def test_hit_max_new_tokens_semantics(completion_ids, max_new_tokens, expected) -> None:
    runtime, _, _ = make_runtime(completion_ids)
    result = runtime.generate(
        MESSAGES,
        GenerationOptions(do_sample=False, max_new_tokens=max_new_tokens),
    )
    assert result.hit_max_new_tokens is expected


def test_unexpected_model_error_wrapped_as_generation_error() -> None:
    runtime, _, _ = make_runtime(error=RuntimeError("boom"))
    with pytest.raises(GenerationError, match="boom"):
        runtime.generate(MESSAGES, GenerationOptions(do_sample=False))


def test_load_missing_chat_template_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    def fake_from_pretrained(*args, **kwargs):
        return FakeTokenizer(chat_template=None)

    def fail_model(*args, **kwargs):
        raise AssertionError("model must not load without a chat template")

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: fake_from_pretrained(*a, **k)),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: fail_model(*a, **k)),
    )

    with pytest.raises(ChatTemplateMissingError):
        HuggingFaceRuntime.load("fake/model", device="cpu")


def test_load_settings_and_pad_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import transformers

    tokenizer = FakeTokenizer()
    tokenizer.pad_token = None
    model = FakeModel()
    calls: dict = {}

    def fake_tokenizer_from_pretrained(model_id, **kwargs):
        calls["tokenizer"] = (model_id, kwargs)
        return tokenizer

    def fake_model_from_pretrained(model_id, **kwargs):
        calls["model"] = (model_id, kwargs)
        return model

    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: fake_tokenizer_from_pretrained(*a, **k)),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        classmethod(lambda cls, *a, **k: fake_model_from_pretrained(*a, **k)),
    )

    runtime = HuggingFaceRuntime.load("fake/model", device="cpu")

    assert calls["tokenizer"] == ("fake/model", {"trust_remote_code": False})
    assert calls["model"][0] == "fake/model"
    assert calls["model"][1]["torch_dtype"] == "auto"
    assert calls["model"][1]["trust_remote_code"] is False
    assert tokenizer.pad_token == "</s>"
    assert model.to_calls == ["cpu"]
    assert runtime.info().model_id == "fake/model"
    assert runtime.info().device == "cpu"
