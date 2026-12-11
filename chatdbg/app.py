from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from chatdbg.sessions import (
    InMemorySessionStore,
    SessionStateIn,
    SessionStore,
)
from chatdbg.types import (
    MAX_SEED,
    ChatRuntime,
    ChatTemplateMissingError,
    GenerationError,
    GenerationResult,
    Message,
    ToolDefinition,
    resolve_generation_options,
    validate_tool_definitions,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

REQUIRED_STATIC_FILES = ("index.html", "app.js", "styles.css")

MAX_DETAIL_LENGTH = 500

_STRICT = ConfigDict(strict=True, extra="forbid")


def _short_detail(exc: Exception, fallback: str) -> str:
    """Bound exception text for the HTTP body; full traceback stays server-side."""
    text = str(exc) or fallback
    if len(text) > MAX_DETAIL_LENGTH:
        return text[: MAX_DETAIL_LENGTH - 3] + "..."
    return text


class MessageIn(BaseModel):
    model_config = _STRICT

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class OptionsIn(BaseModel):
    model_config = _STRICT

    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    do_sample: bool | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.01, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=1000)
    repetition_penalty: float | None = Field(default=None, ge=0.1, le=5.0)
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)


class ToolIn(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=2000)
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class ChatRequest(BaseModel):
    model_config = _STRICT

    messages: list[MessageIn] = Field(min_length=1, max_length=50)
    options: OptionsIn | None = None
    tools: list[ToolIn] | None = Field(default=None, max_length=20)


def _result_to_dict(result: GenerationResult) -> dict:
    return {
        "prompt_text": result.prompt_text,
        "prompt_tokens": [asdict(piece) for piece in result.prompt_tokens],
        "completion_tokens": [asdict(piece) for piece in result.completion_tokens],
        "completion_text": result.completion_text,
        "options": asdict(result.options),
        "model_id": result.model_id,
        "hit_max_new_tokens": result.hit_max_new_tokens,
        "tools": [asdict(t) for t in result.tools],
        "tool_calls": [asdict(c) for c in result.tool_calls],
        "prompt_token_count": result.prompt_token_count,
        "completion_token_count": result.completion_token_count,
        "total_token_count": result.total_token_count,
    }


def create_app(
    runtime: ChatRuntime, session_store: SessionStore | None = None
) -> FastAPI:
    app = FastAPI(title="chatdbg")
    store: SessionStore = (
        session_store if session_store is not None else InMemorySessionStore()
    )

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/sessions")
    def get_sessions() -> dict:
        return store.load_state()

    @app.put("/api/sessions")
    def put_sessions(body: SessionStateIn) -> dict:
        try:
            store.save_state(body.model_dump())
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=_short_detail(exc, "invalid sessions")
            ) from exc
        except OSError as exc:
            logger.exception("failed to save sessions")
            raise HTTPException(
                status_code=500,
                detail=_short_detail(exc, "failed to save sessions"),
            ) from exc
        return {"status": "ok"}

    @app.get("/api/model-info")
    def model_info() -> dict:
        info = runtime.info()
        return {
            "model_id": info.model_id,
            "device": info.device,
            "default_options": asdict(info.default_options),
        }

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict:
        system_count = sum(1 for m in request.messages if m.role == "system")
        if system_count > 1 or (
            system_count == 1 and request.messages[0].role != "system"
        ):
            raise HTTPException(
                status_code=422,
                detail="at most one system message is allowed and it must be first",
            )

        messages = tuple(
            Message(role=m.role, content=m.content) for m in request.messages
        )
        overrides = request.options.model_dump() if request.options else {}
        try:
            options = resolve_generation_options(
                runtime.info().default_options, overrides
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=_short_detail(exc, "invalid options")
            ) from exc

        try:
            tools = validate_tool_definitions(
                tuple(
                    ToolDefinition(
                        name=tool.name,
                        description=tool.description,
                        parameters=tool.parameters,
                    )
                    for tool in (request.tools or [])
                )
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=_short_detail(exc, "invalid tools")
            ) from exc

        try:
            result = runtime.generate(messages, options, tools)
        except ChatTemplateMissingError as exc:
            raise HTTPException(
                status_code=422,
                detail=_short_detail(exc, "model has no chat template"),
            ) from exc
        except GenerationError as exc:
            logger.exception("generation failed")
            raise HTTPException(
                status_code=500,
                detail=_short_detail(exc, "generation failed"),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=_short_detail(exc, "invalid request")
            ) from exc

        return _result_to_dict(result)

    index_file = STATIC_DIR / "index.html"
    missing_static = [
        name for name in REQUIRED_STATIC_FILES if not (STATIC_DIR / name).is_file()
    ]
    if missing_static:
        raise RuntimeError(
            f"static UI missing: {', '.join(missing_static)} not found in "
            f"{STATIC_DIR}; chatdbg installation is incomplete"
        )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(index_file)

    return app
