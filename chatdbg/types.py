from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant"]

# Largest seed torch.manual_seed accepts (2**64 raises OverflowError there);
# seeds above this are rejected at the boundary instead of failing as a 500.
MAX_SEED = 2**64 - 1


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


def _check_int(name: str, value: object, *, minimum: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")


def _check_float(name: str, value: object, *, minimum: float, maximum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not minimum <= float(value) <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    max_new_tokens: int = 256
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def __post_init__(self) -> None:
        _check_int("max_new_tokens", self.max_new_tokens, minimum=1, maximum=4096)
        if not isinstance(self.do_sample, bool):
            raise ValueError("do_sample must be a boolean")
        _check_float("temperature", self.temperature, minimum=0.0, maximum=2.0)
        _check_float("top_p", self.top_p, minimum=0.01, maximum=1.0)
        _check_int("top_k", self.top_k, minimum=0, maximum=1000)
        _check_float(
            "repetition_penalty", self.repetition_penalty, minimum=0.1, maximum=5.0
        )
        if self.seed is not None:
            _check_int("seed", self.seed, minimum=0, maximum=MAX_SEED)


def resolve_generation_options(
    defaults: GenerationOptions, overrides: Mapping[str, object]
) -> GenerationOptions:
    """Merge non-None overrides over defaults into a GenerationOptions.

    Keys are GenerationOptions field names (OptionsIn.model_dump() shape).
    ValueError from GenerationOptions propagates to the caller."""
    return GenerationOptions(
        **{
            **asdict(defaults),
            **{k: v for k, v in overrides.items() if v is not None},
        }
    )


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    description: str = ""
    parameters: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValueError("tool name must be a string")
        name = self.name.strip()
        if not name:
            raise ValueError("tool name must not be empty")
        if len(name) > 128:
            raise ValueError("tool name must be at most 128 characters")
        if any(character.isspace() for character in name):
            raise ValueError("tool name must not contain whitespace")
        object.__setattr__(self, "name", name)
        if not isinstance(self.description, str):
            raise ValueError("tool description must be a string")
        if not isinstance(self.parameters, Mapping):
            raise ValueError("tool parameters must be an object")
        parameters = copy.deepcopy(dict(self.parameters))
        try:
            json.dumps(parameters, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "tool parameters must be JSON-encodable with finite numbers"
            ) from exc
        object.__setattr__(self, "parameters", parameters)

    def to_template_dict(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


def validate_tool_definitions(
    tools: Sequence[ToolDefinition],
) -> tuple[ToolDefinition, ...]:
    result = tuple(tools)
    seen: set[str] = set()
    for tool in result:
        if tool.name in seen:
            raise ValueError(f"duplicate tool name: {tool.name!r}")
        seen.add(tool.name)
    return result


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""


@dataclass(frozen=True, slots=True)
class TokenPiece:
    index: int
    id: int
    text: str
    display: str
    is_special: bool


@dataclass(frozen=True, slots=True)
class GenerationResult:
    prompt_text: str
    prompt_tokens: tuple[TokenPiece, ...]
    completion_tokens: tuple[TokenPiece, ...]
    completion_text: str
    options: GenerationOptions
    model_id: str
    hit_max_new_tokens: bool
    tools: tuple[ToolDefinition, ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()

    @property
    def prompt_token_count(self) -> int:
        return len(self.prompt_tokens)

    @property
    def completion_token_count(self) -> int:
        return len(self.completion_tokens)

    @property
    def total_token_count(self) -> int:
        return len(self.prompt_tokens) + len(self.completion_tokens)


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model_id: str
    device: str
    default_options: GenerationOptions = field(default_factory=GenerationOptions)


class ChatRuntime(Protocol):
    def info(self) -> ModelInfo: ...

    def generate(
        self,
        messages: Sequence[Message],
        options: GenerationOptions,
        tools: Sequence[ToolDefinition] = (),
    ) -> GenerationResult: ...


class ChatTemplateMissingError(RuntimeError):
    pass


class GenerationError(RuntimeError):
    pass
