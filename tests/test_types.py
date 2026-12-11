from __future__ import annotations

import pytest

from chatdbg.types import (
    MAX_SEED,
    GenerationOptions,
    GenerationResult,
    ToolCall,
    ToolDefinition,
    validate_tool_definitions,
)


def test_seed_at_max_accepted() -> None:
    assert GenerationOptions(seed=MAX_SEED).seed == MAX_SEED


@pytest.mark.parametrize("seed", [MAX_SEED + 1, 2**100, -1, True, "42"])
def test_seed_out_of_range_rejected(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        GenerationOptions(seed=seed)  # type: ignore[arg-type]


def test_seed_none_accepted_by_default() -> None:
    assert GenerationOptions().seed is None


def test_resolve_generation_options_merges_non_none_overrides() -> None:
    from chatdbg.types import resolve_generation_options

    defaults = GenerationOptions(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=40,
        repetition_penalty=1.1,
        seed=42,
    )
    resolved = resolve_generation_options(
        defaults,
        {"temperature": 1.2, "top_p": None, "do_sample": False, "seed": None},
    )
    assert resolved == GenerationOptions(
        max_new_tokens=512,
        do_sample=False,
        temperature=1.2,
        top_p=0.95,
        top_k=40,
        repetition_penalty=1.1,
        seed=42,
    )
    assert resolve_generation_options(defaults, {}) == defaults


def test_resolve_generation_options_invalid_override_raises_value_error() -> None:
    from chatdbg.types import resolve_generation_options

    with pytest.raises(ValueError, match="temperature"):
        resolve_generation_options(GenerationOptions(), {"temperature": 2.5})
    with pytest.raises(ValueError, match="max_new_tokens"):
        resolve_generation_options(GenerationOptions(), {"max_new_tokens": "16"})


def test_tool_definition_defaults() -> None:
    tool = ToolDefinition(name="get_weather")
    assert tool.name == "get_weather"
    assert tool.description == ""
    assert tool.parameters == {"type": "object", "properties": {}}


def test_tool_definition_strips_name_and_allows_max_length() -> None:
    assert ToolDefinition(name="  get_weather  ").name == "get_weather"
    assert ToolDefinition(name="x" * 128).name == "x" * 128


@pytest.mark.parametrize(
    "name", ["", "   ", "\t\n", "has space", "has\ttab", "has\nnewline", "x" * 129]
)
def test_tool_definition_rejects_invalid_names(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        ToolDefinition(name=name)


@pytest.mark.parametrize("name", [123, None, ["get_weather"], True])
def test_tool_definition_rejects_non_string_name(name: object) -> None:
    with pytest.raises(ValueError, match="name"):
        ToolDefinition(name=name)  # type: ignore[arg-type]


@pytest.mark.parametrize("description", [123, None, ["x"], {"x": 1}])
def test_tool_definition_rejects_non_string_description(description: object) -> None:
    with pytest.raises(ValueError, match="description"):
        ToolDefinition(name="get_weather", description=description)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "parameters",
    [[], "{}", 42, None, True, [{"type": "object"}]],
)
def test_tool_definition_rejects_non_mapping_parameters(parameters: object) -> None:
    with pytest.raises(ValueError, match="parameters"):
        ToolDefinition(name="get_weather", parameters=parameters)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "object", "value": float("inf")},
        {"type": "object", "value": float("nan")},
        {"type": "object", "value": object()},
        {"type": "object", "value": {1, 2}},
    ],
)
def test_tool_definition_rejects_non_json_parameters(parameters: object) -> None:
    with pytest.raises(ValueError, match="parameters"):
        ToolDefinition(name="get_weather", parameters=parameters)  # type: ignore[arg-type]


def test_tool_definition_deep_copies_parameters() -> None:
    parameters = {"type": "object", "properties": {"city": {"type": "string"}}}
    tool = ToolDefinition(name="get_weather", parameters=parameters)
    parameters["properties"]["city"]["type"] = "number"
    parameters["extra"] = True
    assert tool.parameters == {
        "type": "object",
        "properties": {"city": {"type": "string"}},
    }


def test_tool_definition_default_parameters_not_shared() -> None:
    first = ToolDefinition(name="a")
    second = ToolDefinition(name="b")
    first.parameters["properties"]["x"] = {"type": "string"}
    assert second.parameters == {"type": "object", "properties": {}}


def test_tool_definition_to_template_dict_exact_shape_and_deep_copy() -> None:
    tool = ToolDefinition(
        name="get_weather",
        description="Get weather",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    )
    template = tool.to_template_dict()
    assert template == {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
    template["function"]["parameters"]["properties"]["city"]["type"] = "number"
    template["function"]["name"] = "changed"
    assert tool.parameters["properties"]["city"]["type"] == "string"
    assert tool.name == "get_weather"
    assert tool.to_template_dict() is not template


def test_validate_tool_definitions_returns_tuple_and_preserves_order() -> None:
    tools = [ToolDefinition(name="b"), ToolDefinition(name="a")]
    result = validate_tool_definitions(tools)
    assert isinstance(result, tuple)
    assert result == tuple(tools)
    assert validate_tool_definitions(()) == ()
    assert validate_tool_definitions([]) == ()


def test_validate_tool_definitions_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        validate_tool_definitions(
            [ToolDefinition(name=" dup "), ToolDefinition(name="dup")]
        )


def test_tool_call_defaults() -> None:
    call = ToolCall(name="get_weather")
    assert call.arguments == {}
    assert call.raw == ""


def test_generation_result_tool_fields_default_empty() -> None:
    result = GenerationResult(
        prompt_text="p",
        prompt_tokens=(),
        completion_tokens=(),
        completion_text="hi",
        options=GenerationOptions(),
        model_id="fake/model",
        hit_max_new_tokens=False,
    )
    assert result.tools == ()
    assert result.tool_calls == ()
