from __future__ import annotations

from collections.abc import Callable, Sequence

from chat_debug.types import TokenPiece


def visualize_piece(text: str) -> str:
    return (
        text.replace("\r", "␍")
        .replace("\n", "↵")
        .replace("\t", "⇥")
        .replace(" ", "␣")
    )


def segment_ids(
    ids: Sequence[int],
    *,
    decode_one: Callable[[int], str],
    is_special: Callable[[int], bool],
) -> list[TokenPiece]:
    pieces: list[TokenPiece] = []
    for index, token_id in enumerate(ids):
        text = decode_one(token_id)
        pieces.append(
            TokenPiece(
                index=index,
                id=token_id,
                text=text,
                display=visualize_piece(text),
                is_special=is_special(token_id),
            )
        )
    return pieces
