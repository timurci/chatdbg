from __future__ import annotations

import copy
import json
import re
from typing import Any

from chatdbg.types import ToolCall

_MISSING = object()
_ARGUMENT_KEYS = ("arguments", "parameters", "args")
_TAGGED_INNER_RE = re.compile(
    r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL
)
_FENCED_RE = re.compile(
    r"```[ \t]*(?:tool_call|json)?[ \t]*\r?\n?(.*?)```",
    re.IGNORECASE | re.DOTALL,
)


def _candidate_name(obj: dict[str, Any]) -> str | None:
    candidates: list[Any] = [obj.get("name"), obj.get("tool")]
    function = obj.get("function")
    if isinstance(function, dict):
        candidates.append(function.get("name"))
    for candidate in candidates:
        if isinstance(candidate, str):
            stripped = candidate.strip()
            if stripped:
                return stripped
    return None


def _candidate_arguments(obj: dict[str, Any]) -> dict[str, Any] | None:
    sources: list[dict[str, Any]] = [obj]
    function = obj.get("function")
    if isinstance(function, dict):
        sources.append(function)
    raw_arguments: Any = _MISSING
    for source in sources:
        for key in _ARGUMENT_KEYS:
            if key in source:
                raw_arguments = source[key]
                break
        if raw_arguments is not _MISSING:
            break
    if raw_arguments is _MISSING:
        return {}
    if isinstance(raw_arguments, dict):
        return copy.deepcopy(raw_arguments)
    if isinstance(raw_arguments, str):
        try:
            parsed = json.loads(raw_arguments)
        except (TypeError, ValueError):
            return None
        if isinstance(parsed, dict):
            return copy.deepcopy(parsed)
        return None
    return None


def _to_tool_call(obj: object, raw: str) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = _candidate_name(obj)
    if name is None:
        return None
    arguments = _candidate_arguments(obj)
    if arguments is None:
        return None
    return ToolCall(name=name, arguments=arguments, raw=raw)


def _parse_tagged(text: str) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    for match in _TAGGED_INNER_RE.finditer(text):
        raw = match.group(0)
        try:
            parsed = json.loads(match.group(1).strip())
        except (TypeError, ValueError):
            continue
        call = _to_tool_call(parsed, raw)
        if call is not None:
            calls.append(call)
    return tuple(calls)


def _parse_fenced(text: str) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    for match in _FENCED_RE.finditer(text):
        try:
            parsed = json.loads(match.group(1).strip())
        except (TypeError, ValueError):
            continue
        call = _to_tool_call(parsed, match.group(0))
        if call is not None:
            calls.append(call)
    return tuple(calls)


def _parse_bare(text: str) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    decoder = json.JSONDecoder()
    index = 0
    while index < len(text):
        if text[index] != "{":
            index += 1
            continue
        try:
            parsed, end = decoder.raw_decode(text, index)
        except (TypeError, ValueError):
            index += 1
            continue
        call = _to_tool_call(parsed, text[index:end])
        if call is None:
            index += 1
            continue
        calls.append(call)
        index = end
    return tuple(calls)


def parse_tool_calls(completion_text: str) -> tuple[ToolCall, ...]:
    try:
        if not isinstance(completion_text, str):
            return ()
        for parse in (_parse_tagged, _parse_fenced, _parse_bare):
            calls = parse(completion_text)
            if calls:
                return calls
        return ()
    except Exception:
        return ()
