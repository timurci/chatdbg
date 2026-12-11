from __future__ import annotations

import copy
import json
import logging
import os
import re
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from chatdbg.types import MAX_SEED, GenerationOptions, resolve_generation_options

logger = logging.getLogger(__name__)

_STRICT = ConfigDict(strict=True, extra="forbid")

_SESSION_ID_RE = re.compile(r"^session-[0-9]+$")

SESSION_ID_PATTERN = r"^session-[0-9]+$"


class TokenPieceIn(BaseModel):
    model_config = _STRICT

    index: int = Field(ge=0)
    id: int = Field(ge=0)
    text: str = Field(max_length=100_000)
    display: str = Field(max_length=100_000)
    is_special: bool


class ResultToolIn(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(max_length=2000)
    parameters: dict[str, Any]


class ToolCallIn(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1)
    arguments: dict[str, Any]
    raw: str


class PersistedOptionsIn(BaseModel):
    model_config = _STRICT

    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    do_sample: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.01, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=1000)
    repetition_penalty: float | None = Field(default=None, ge=0.1, le=5.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)


class ResultIn(BaseModel):
    model_config = _STRICT

    prompt_text: str = Field(max_length=5_000_000)
    prompt_tokens: list[TokenPieceIn] = Field(max_length=100_000)
    completion_tokens: list[TokenPieceIn] = Field(max_length=100_000)
    completion_text: str = Field(max_length=5_000_000)
    options: PersistedOptionsIn
    model_id: str = Field(max_length=256)
    hit_max_new_tokens: bool
    tools: list[ResultToolIn] = Field(max_length=20)
    tool_calls: list[ToolCallIn] = Field(max_length=100)
    prompt_token_count: int = Field(ge=0)
    completion_token_count: int = Field(ge=0)
    total_token_count: int = Field(ge=0)


class PersistedMessageIn(BaseModel):
    model_config = _STRICT

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=20000)


class ToolParamIn(BaseModel):
    model_config = _STRICT

    name: str = Field(max_length=128)
    type: Literal["string", "integer", "number", "boolean", "array"]
    required: bool
    description: str = Field(max_length=2000)
    pattern: str = Field(max_length=1000)
    itemType: Literal["string", "integer", "number", "boolean"]


class ToolDraftIn(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(max_length=2000)
    params: list[ToolParamIn] = Field(max_length=50)


class SessionIn(BaseModel):
    model_config = _STRICT

    version: Literal[1]
    id: str = Field(pattern=SESSION_ID_PATTERN)
    name: str = Field(min_length=1, max_length=128)
    systemPrompt: str = Field(max_length=20000)
    messages: list[PersistedMessageIn] = Field(max_length=50)
    tools: list[ToolDraftIn] = Field(max_length=20)
    options: PersistedOptionsIn
    result: ResultIn | None


class SessionStateIn(BaseModel):
    model_config = _STRICT

    version: Literal[1]
    activeSessionId: str | None = Field(pattern=SESSION_ID_PATTERN)
    sessionCounter: int = Field(ge=0, le=1_000_000)
    sessions: list[SessionIn] = Field(max_length=100)

    @model_validator(mode="after")
    def _check_cross_field(self) -> SessionStateIn:
        ids = [session.id for session in self.sessions]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate session id in sessions")
        if self.activeSessionId is not None:
            if not self.sessions:
                raise ValueError("activeSessionId requires at least one session")
            if self.activeSessionId not in ids:
                raise ValueError("activeSessionId is not present in sessions")
        return self


class SessionStore(Protocol):
    def load_state(self) -> dict[str, Any]: ...

    def save_state(self, state: Mapping[str, Any]) -> None: ...


def _default_state() -> dict[str, Any]:
    return {
        "version": 1,
        "activeSessionId": None,
        "sessionCounter": 0,
        "sessions": [],
    }


def _materialise_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    resolved = resolve_generation_options(GenerationOptions(), dict(options or {}))
    return asdict(resolved)


def _validated_state(state: Mapping[str, Any]) -> dict[str, Any]:
    try:
        validated = SessionStateIn.model_validate(dict(state))
    except ValidationError as exc:
        raise ValueError(str(exc)) from exc
    data = validated.model_dump()
    for session in data["sessions"]:
        session["options"] = _materialise_options(session["options"])
        if session["result"] is not None:
            session["result"]["options"] = _materialise_options(
                session["result"]["options"]
            )
    return data


def _numeric_id(session_id: str) -> int:
    return int(session_id.rsplit("-", 1)[-1])


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


class InMemorySessionStore:
    def __init__(self) -> None:
        self._state: dict[str, Any] = _default_state()

    def load_state(self) -> dict[str, Any]:
        return copy.deepcopy(self._state)

    def save_state(self, state: Mapping[str, Any]) -> None:
        self._state = _validated_state(state)


class FileSessionStore:
    def __init__(self, directory: Path) -> None:
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def load_state(self) -> dict[str, Any]:
        with self._lock:
            return self._load_state_locked()

    def _load_state_locked(self) -> dict[str, Any]:
        sessions: list[dict[str, Any]] = []
        sessions_dir = self._directory / "sessions"
        if sessions_dir.is_dir():
            for path in sorted(sessions_dir.glob("session-*.json")):
                session = self._load_session_file(path)
                if session is not None:
                    sessions.append(session)
        sessions.sort(key=lambda s: _numeric_id(s["id"]))

        active_id, counter = self._load_state_file(sessions)
        return {
            "version": 1,
            "activeSessionId": active_id,
            "sessionCounter": counter,
            "sessions": sessions,
        }

    def _load_session_file(self, path: Path) -> dict[str, Any] | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("skipping unreadable session file %s: %s", path, exc)
            return None
        if not isinstance(raw, dict):
            logger.warning("skipping session file %s: not an object", path)
            return None
        if raw.get("version") != 1:
            logger.warning("skipping session file %s: unsupported version", path)
            return None
        session_id = raw.get("id")
        if not isinstance(session_id, str) or session_id != path.stem:
            logger.warning("skipping session file %s: id does not match filename", path)
            return None
        try:
            validated = SessionIn.model_validate(raw)
        except ValidationError as exc:
            logger.warning("skipping invalid session file %s: %s", path, exc)
            return None
        data = validated.model_dump()
        data["options"] = _materialise_options(data["options"])
        if data["result"] is not None:
            data["result"]["options"] = _materialise_options(data["result"]["options"])
        return data

    def _load_state_file(
        self, sessions: list[dict[str, Any]]
    ) -> tuple[str | None, int]:
        fallback_counter = max((_numeric_id(s["id"]) for s in sessions), default=0)
        state_path = self._directory / "state.json"
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None, fallback_counter
        if not isinstance(raw, dict) or raw.get("version") != 1:
            logger.warning("ignoring corrupt state file %s", state_path)
            return None, fallback_counter
        active = raw.get("activeSessionId")
        counter = raw.get("sessionCounter")
        if active is not None and not (
            isinstance(active, str) and _SESSION_ID_RE.match(active)
        ):
            logger.warning(
                "ignoring corrupt state file %s: bad activeSessionId", state_path
            )
            return None, fallback_counter
        if (
            isinstance(counter, bool)
            or not isinstance(counter, int)
            or not 0 <= counter <= 1_000_000
        ):
            logger.warning(
                "ignoring corrupt state file %s: bad sessionCounter", state_path
            )
            return None, fallback_counter
        if active is not None and active not in {s["id"] for s in sessions}:
            active = None
        return active, counter

    def save_state(self, state: Mapping[str, Any]) -> None:
        data = _validated_state(state)
        sessions = data["sessions"]
        try:
            session_texts = {s["id"]: _dump(s) for s in sessions}
            state_text = _dump(
                {
                    "version": 1,
                    "activeSessionId": data["activeSessionId"],
                    "sessionCounter": data["sessionCounter"],
                }
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"session state is not JSON serializable: {exc}") from exc
        with self._lock:
            self._directory.mkdir(parents=True, exist_ok=True)
            sessions_dir = self._directory / "sessions"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            keep = set(session_texts)
            for path in sessions_dir.glob("session-*.json"):
                if path.stem not in keep:
                    path.unlink(missing_ok=True)
            for session_id, text in session_texts.items():
                _atomic_write(sessions_dir / f"{session_id}.json", text)
            _atomic_write(self._directory / "state.json", state_text)
