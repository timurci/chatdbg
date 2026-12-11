from __future__ import annotations

import pytest

from chat_debug.types import MAX_SEED, GenerationOptions


def test_seed_at_max_accepted() -> None:
    assert GenerationOptions(seed=MAX_SEED).seed == MAX_SEED


@pytest.mark.parametrize("seed", [MAX_SEED + 1, 2**100, -1, True, "42"])
def test_seed_out_of_range_rejected(seed: object) -> None:
    with pytest.raises(ValueError, match="seed"):
        GenerationOptions(seed=seed)  # type: ignore[arg-type]


def test_seed_none_accepted_by_default() -> None:
    assert GenerationOptions().seed is None
