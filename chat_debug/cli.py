from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

from chat_debug.runtime import HuggingFaceRuntime
from chat_debug.types import ChatTemplateMissingError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chat-debug",
        description="Local Hugging Face chat token inspector",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Hugging Face model id or local path (or set CHAT_DEBUG_MODEL)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address")
    parser.add_argument("--port", type=int, default=8000, help="port")
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="device to run the model on (default: auto)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    model_id = args.model or os.environ.get("CHAT_DEBUG_MODEL")
    if not model_id:
        parser.error("--model is required (or set CHAT_DEBUG_MODEL)")

    try:
        runtime = HuggingFaceRuntime.load(model_id, device=args.device)
    except ChatTemplateMissingError as exc:
        parser.error(str(exc))
    except (RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))

    import uvicorn

    from chat_debug.app import create_app

    try:
        app = create_app(runtime)
    except RuntimeError as exc:
        parser.error(str(exc))

    uvicorn.run(app, host=args.host, port=args.port)
