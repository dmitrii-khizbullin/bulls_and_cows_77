"""The official BaC-77 splits: which episodes are for training, which for validation.

An episode is fixed by (language, word length, seed): the seed alone picks the
secret. The split is on the seed, as the paper defines it:

    even seeds   training
    odd seeds    held-out validation
    all seeds    the full mix, used for evaluation

Splitting on seed rather than on language or word length keeps the two halves
equivalent: every cell appears in both, so validation has the distribution of
the full mix. The paper's own numbers are the full mix at seeds 0, 1 and 2.

    >>> split_of(4), split_of(7)
    ('train', 'validation')
    >>> seeds("validation", 3)
    [1, 3, 5]
    >>> episodes("train", 2, cells=[("en", 4), ("ru", 5)])
    [('en', 4, 0), ('ru', 5, 0), ('en', 4, 2), ('ru', 5, 2)]

`episodes` is what a training or evaluation loop iterates over; build each game
with `Episode(lang, n, seed=seed)`. From a shell:

    python -m game.splits train --seeds 2         # lang, n, seed; one per line
    python -m game.splits validation --seeds 1
"""

from __future__ import annotations

import argparse
import random
from typing import Literal

from .compose import SANE_MIN
from .dictionary import secret_dictionary
from .paths import DICT
from .wordlists import ABLATIONS

Split = Literal["train", "validation", "full"]
SPLITS: tuple[Split, ...] = ("train", "validation", "full")

Cell = tuple[str, int]              # (language configuration, word length)
EpisodeKey = tuple[str, int, int]   # (language configuration, word length, seed)


def playable_cells(
    langs: list[str] | None = None, *, min_size: int = SANE_MIN
) -> list[Cell]:
    """Every (lang, n) whose noun dictionary is big enough to be a real game.

    With no arguments this is the benchmark's cell mix: 305 cells.

    Default is the specification's playable threshold. Below it the dictionary
    is exotic residue instead of vocabulary: Vietnamese n=7 has five words,
    one of which is `vietsub`; Arabic n=8 has ten, including `بروفانسي`
    (Provençal). Sweeping those measures the tail of the corpus, not the model.
    """
    available = sorted({p.stem.rsplit("-", 1)[0] for p in DICT.glob("*.tsv")})
    chosen = langs or [lang for lang in available if lang not in ABLATIONS]
    cells = []
    for lang in chosen:
        for n in range(2, 9):
            try:
                if len(secret_dictionary(lang, n)) >= min_size:
                    cells.append((lang, n))
            except FileNotFoundError:
                continue
    return cells


def split_of(seed: int) -> Literal["train", "validation"]:
    """The half a seed belongs to."""
    return "train" if seed % 2 == 0 else "validation"


def seeds(split: Split, count: int) -> list[int]:
    """The first `count` seeds of a split: 0, 2, 4, ... for train, 1, 3, 5, ...
    for validation, 0, 1, 2, ... for the full mix."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    if split == "full":
        return list(range(count))
    return [2 * i + (split == "validation") for i in range(count)]


def episodes(
    split: Split,
    seeds_per_cell: int,
    *,
    cells: list[Cell] | None = None,
    shuffle: bool = False,
) -> list[EpisodeKey]:
    """Every episode of a split, as (lang, n, seed), in seed blocks.

    A block is every cell played once at one seed, so any prefix that is a whole
    number of blocks covers the benchmark uniformly. `seeds_per_cell` is the
    number of blocks. `cells` defaults to the full 305-cell mix.

    `shuffle` reorders the cells inside each block, deterministically and
    differently per block, so that consecutive episodes span languages instead
    of following the alphabetical cell list. Use it for training batches, and
    feed the result to the trainer in order.
    """
    cells = playable_cells() if cells is None else list(cells)
    out: list[EpisodeKey] = []
    for block, seed in enumerate(seeds(split, seeds_per_cell)):
        order = list(cells)
        if shuffle:
            random.Random(1000 + block).shuffle(order)
        out.extend((lang, n, seed) for lang, n in order)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="List the episodes of a BaC-77 split.")
    ap.add_argument("split", choices=SPLITS)
    ap.add_argument("--seeds", type=int, default=1, help="seeds per cell")
    ap.add_argument("--shuffle", action="store_true",
                    help="shuffle cells within each seed block")
    args = ap.parse_args()
    for lang, n, seed in episodes(args.split, args.seeds, shuffle=args.shuffle):
        print(f"{lang}\t{n}\t{seed}")


if __name__ == "__main__":
    main()
