from __future__ import annotations

import pytest

from chatdbg.toolcalls import parse_tool_calls
from chatdbg.types import ToolCall


def test_plain_text_returns_empty() -> None:
    assert parse_tool_calls("just some prose without any calls") == ()
    assert parse_tool_calls("") == ()


def test_tagged_single_call() -> None:
    text = (
        'before <tool_call>{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}</tool_call> after'
    )
    calls = parse_tool_calls(text)
    assert calls == (
        ToolCall(
            name="get_weather",
            arguments={"city": "Paris"},
            raw=(
                '<tool_call>{"name": "get_weather", '
                '"arguments": {"city": "Paris"}}</tool_call>'
            ),
        ),
    )


def test_tagged_multiple_calls_in_order_case_insensitive() -> None:
    text = (
        '<TOOL_CALL>{"name": "first", "arguments": {"a": 1}}</TOOL_CALL>'
        "between"
        '<Tool_Call>{"tool": "second", "parameters": {"b": 2}}</Tool_Call>'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["first", "second"]
    assert calls[0].arguments == {"a": 1}
    assert calls[1].arguments == {"b": 2}
    assert calls[0].raw.startswith("<TOOL_CALL>")
    assert calls[1].raw.startswith("<Tool_Call>")


@pytest.mark.parametrize("info", ["json", "tool_call", ""])
def test_fenced_call(info: str) -> None:
    text = f'```{info}\n{{"name": "get_weather", "arguments": {{"city": "Oslo"}}}}\n```'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Oslo"}
    assert calls[0].raw == text.strip()


def test_bare_object_call() -> None:
    text = 'I will call {"name": "get_weather", "arguments": {"city": "Berlin"}} now'
    calls = parse_tool_calls(text)
    assert calls == (
        ToolCall(
            name="get_weather",
            arguments={"city": "Berlin"},
            raw='{"name": "get_weather", "arguments": {"city": "Berlin"}}',
        ),
    )


def test_bare_multiple_calls_in_order() -> None:
    text = (
        '{"name": "first", "arguments": {}} '
        'text {"name": "second", "args": {"x": 1}}'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["first", "second"]
    assert calls[1].arguments == {"x": 1}


def test_tagged_beats_bare_without_duplicates() -> None:
    tagged = (
        '<tool_call>{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}</tool_call>'
    )
    calls = parse_tool_calls(tagged)
    assert len(calls) == 1
    assert calls[0].raw == tagged


def test_fenced_beats_bare_without_duplicates() -> None:
    fenced = '```json\n{"name": "fenced_tool", "arguments": {}}\n```'
    text = fenced + ' {"name": "bare_tool", "arguments": {}}'
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["fenced_tool"]
    assert calls[0].raw == fenced


def test_tagged_beats_fenced_and_bare() -> None:
    tagged = '<tool_call>{"name": "tagged_tool", "arguments": {}}</tool_call>'
    text = (
        tagged
        + '```json\n{"name": "fenced_tool", "arguments": {}}\n```'
        + '{"name": "bare_tool", "arguments": {}}'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["tagged_tool"]


def test_string_encoded_arguments_parsed() -> None:
    text = (
        '<tool_call>{"name": "get_weather", '
        '"arguments": "{\\"city\\": \\"Paris\\"}"}</tool_call>'
    )
    calls = parse_tool_calls(text)
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Paris"}


@pytest.mark.parametrize("key", ["arguments", "parameters", "args"])
def test_argument_key_aliases(key: str) -> None:
    calls = parse_tool_calls(f'{{"name": "t", "{key}": {{"x": 1}}}}')
    assert len(calls) == 1
    assert calls[0].arguments == {"x": 1}


def test_tool_key_for_name() -> None:
    calls = parse_tool_calls('{"tool": "get_weather", "arguments": {"city": "Rome"}}')
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Rome"}


def test_function_shape() -> None:
    calls = parse_tool_calls(
        '{"function": {"name": "get_weather", "arguments": {"city": "Madrid"}}}'
    )
    assert len(calls) == 1
    assert calls[0].name == "get_weather"
    assert calls[0].arguments == {"city": "Madrid"}


def test_function_shape_with_string_arguments() -> None:
    calls = parse_tool_calls(
        '{"type": "function", "function": {"name": "t", '
        '"arguments": "{\\"x\\": 1}"}}'
    )
    assert calls[0].name == "t"
    assert calls[0].arguments == {"x": 1}


def test_missing_arguments_defaults_to_empty_dict() -> None:
    calls = parse_tool_calls('{"name": "ping"}')
    assert calls[0].arguments == {}


def test_name_is_stripped() -> None:
    calls = parse_tool_calls('{"name": "  get_weather  ", "arguments": {}}')
    assert calls[0].name == "get_weather"


def test_unknown_name_preserved() -> None:
    calls = parse_tool_calls('{"name": "not_a_defined_tool", "arguments": {"a": 1}}')
    assert calls[0].name == "not_a_defined_tool"


@pytest.mark.parametrize(
    "text",
    [
        # malformed JSON variants
        '<tool_call>{"name": "t", "arguments": {</tool_call>',
        '{"name": "t", "arguments": ',
        "{not json}",
        # non-dict JSON
        "<tool_call>[1, 2]</tool_call>",
        '<tool_call>"just a string"</tool_call>',
        "[1, 2, 3]",
        # scalar / list arguments
        '{"name": "t", "arguments": 42}',
        '{"name": "t", "arguments": [1, 2]}',
        '{"name": "t", "arguments": null}',
        '{"name": "t", "arguments": true}',
        # string arguments that do not decode to a dict
        '{"name": "t", "arguments": "[1, 2]"}',
        '{"name": "t", "arguments": "not json"}',
        '{"name": "t", "arguments": "42"}',
        # missing / invalid names
        '{"arguments": {"city": "Paris"}}',
        '{"name": "", "arguments": {}}',
        '{"name": "   ", "arguments": {}}',
        '{"name": 42, "arguments": {}}',
        '{"name": null, "arguments": {}}',
    ],
)
def test_unacceptable_candidates_skipped_never_raises(text: str) -> None:
    assert parse_tool_calls(text) == ()


def test_malformed_tagged_block_skipped_valid_one_kept() -> None:
    text = (
        "<tool_call>{oops</tool_call>"
        '<tool_call>{"name": "good", "arguments": {}}</tool_call>'
    )
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["good"]


def test_bare_valid_nested_object_after_rejected_outer() -> None:
    text = '{"wrapper": {"name": "inner", "arguments": {"x": 1}}}'
    calls = parse_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "inner"
    assert calls[0].raw == '{"name": "inner", "arguments": {"x": 1}}'


def test_bare_scan_advances_past_rejected_objects() -> None:
    text = '{"unrelated": true} {"name": "real", "arguments": {}}'
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["real"]


@pytest.mark.parametrize(
    "text",
    [
        None,
        42,
        ["{\"name\": \"t\"}"],
        b'{"name": "t"}',
    ],
)
def test_non_string_input_never_raises(text: object) -> None:
    result = parse_tool_calls(text)  # type: ignore[arg-type]
    assert result == ()
