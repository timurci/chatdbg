from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent.parent / "chat_debug"


def test_chat_debug_parses_as_python_311() -> None:
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        try:
            ast.parse(
                path.read_text(encoding="utf-8"),
                filename=str(path),
                feature_version=(3, 11),
            )
        except SyntaxError as exc:
            raise AssertionError(
                f"{path}: not Python 3.11 compatible: {exc}"
            ) from exc
