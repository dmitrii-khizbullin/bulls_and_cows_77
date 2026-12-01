"""The official train/validation split and the order episodes are served in."""

from __future__ import annotations

import random

import pytest

from game.splits import episodes, playable_cells, seeds, split_of

CELLS = [("en", 4), ("ru", 5), ("de", 6), ("hu", 4), ("ko_jamo", 3)]


def test_even_seeds_train_and_odd_seeds_validate() -> None:
    assert [split_of(s) for s in range(4)] == ["train", "validation"] * 2
    assert seeds("train", 3) == [0, 2, 4]
    assert seeds("validation", 3) == [1, 3, 5]
    assert seeds("full", 3) == [0, 1, 2]
    assert all(split_of(s) == "train" for s in seeds("train", 50))
    assert all(split_of(s) == "validation" for s in seeds("validation", 50))


def test_the_halves_are_disjoint_and_together_are_the_full_mix() -> None:
    train = set(episodes("train", 2, cells=CELLS))
    val = set(episodes("validation", 2, cells=CELLS))
    assert not train & val
    assert train | val == set(episodes("full", 4, cells=CELLS))


def test_every_block_plays_every_cell_once() -> None:
    eps = episodes("train", 3, cells=CELLS, shuffle=True)
    for block in range(3):
        chunk = eps[block * len(CELLS):(block + 1) * len(CELLS)]
        assert {seed for _, _, seed in chunk} == {2 * block}
        assert sorted((lang, n) for lang, n, _ in chunk) == sorted(CELLS)


def test_shuffle_is_deterministic_and_matches_the_rl_dataset_order() -> None:
    """The order the RL runs were trained on: cells shuffled per block with
    `random.Random(1000 + block)`. Changing it changes what a rerun sees."""
    expected = []
    for block, seed in enumerate([0, 2, 4]):
        order = list(CELLS)
        random.Random(1000 + block).shuffle(order)
        expected += [(lang, n, seed) for lang, n in order]
    assert episodes("train", 3, cells=CELLS, shuffle=True) == expected
    assert episodes("train", 3, cells=CELLS, shuffle=True) == expected


def test_the_default_cells_are_the_benchmark_mix() -> None:
    cells = playable_cells()
    assert len(cells) == 305
    assert len({lang for lang, _ in cells}) == 78
    assert len(episodes("full", 3)) == 915


def test_unknown_split_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown split"):
        seeds("test", 1)  # type: ignore[arg-type]
