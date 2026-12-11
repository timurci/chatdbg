from __future__ import annotations

import pytest

from chatdbg.types import MAX_SEED, GenerationOptions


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
