from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from chatdbg.runtime import HuggingFaceRuntime
from chatdbg.sessions import FileSessionStore
from chatdbg.types import ChatTemplateMissingError


def resolve_data_dir(value: str | None) -> Path:
    if value:
        return Path(value).expanduser()
    env_value = os.environ.get("CHATDBG_DATA_DIR")
    if env_value:
        return Path(env_value).expanduser()
    xdg_value = os.environ.get("XDG_DATA_HOME")
    if xdg_value:
        return Path(xdg_value).expanduser() / "chatdbg"
    return Path.home() / ".local" / "share" / "chatdbg"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chatdbg",
        description="Local Hugging Face chat token inspector",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model id or local path (or set CHATDBG_MODEL)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address")
    parser.add_argument("--port", type=int, default=8000, help="port")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="device to run the model on (default: auto)",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="directory for persisted sessions (or set CHATDBG_DATA_DIR)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    model_id = args.model or os.environ.get("CHATDBG_MODEL")
    if not model_id:
        parser.error("--model is required (or set CHATDBG_MODEL)")

    try:
        store = FileSessionStore(resolve_data_dir(args.data_dir))
    except OSError as exc:
        parser.error(str(exc))

    try:
        runtime = HuggingFaceRuntime.load(model_id, device=args.device)
    except ChatTemplateMissingError as exc:
        parser.error(str(exc))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))

    import uvicorn

    from chatdbg.app import create_app

    try:
        app = create_app(runtime, store)
    except RuntimeError as exc:
        parser.error(str(exc))

    uvicorn.run(app, host=args.host, port=args.port)
