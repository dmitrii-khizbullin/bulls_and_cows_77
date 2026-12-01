"""The playable secret dictionary: citation-form nouns with distinct letters.

`compose.py` produces the open-class pool (noun/verb/adj/adv) in
`data/dict/<lang>-<n>.tsv`. That file is the frozen artifact and is never
rewritten by this module.

This module is the deterministic pre-processing step between that artifact and
the game. It is a pure function of the TSV: no network, no clock, no RNG, no
dependence on dict ordering or locale. Two runs on the same file, on any
machine, produce byte-identical output.

Why nouns only: "citation form" is only well-defined cross-linguistically for
nouns. Verb lemmas are a lexicographic convention that disagrees between
languages: Modern Greek (el) cites 1sg present, Arabic (ar) cites 3sg
masculine past, a fully inflected finite word. Admitting verbs would let each
language's dictionary tradition determine the orthographic shape of the
secrets, which is precisely the nuisance variable this benchmark must hold
fixed. See the accompanying paper for the full argument and the open-class
ablation.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

from .paths import DICT
from .wordlists import ORTHOGRAPHIES

NOUN = frozenset({"noun"})
OPEN_CLASS = frozenset({"noun", "verb", "adj", "adv"})


@dataclass(frozen=True, order=True)
class Word:
    """One dictionary entry. Ordering is the canonical dictionary ordering."""

    sort_key: tuple[float, str] = ()  # type: ignore[assignment]
    surface: str = ""
    letters: tuple[str, ...] = ()
    zipf: float = 0.0
    pos: str = ""

    @classmethod
    def make(cls, surface: str, letters: tuple[str, ...], zipf: float, pos: str) -> Word:
        # negated zipf so ascending sort == descending frequency; surface breaks
        # ties by codepoint so the order never depends on file iteration order
        return cls((-zipf, surface), surface, letters, zipf, pos)


def _read(lang: str, n: int) -> tuple[Word, ...]:
    path = DICT / f"{lang}-{n}.tsv"
    if not path.exists():
        raise FileNotFoundError(f"no composed pool for {lang} at n={n}: {path}")
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    out = []
    for row in rows:
        parts = row.split("\t")
        if len(parts) != 5:
            continue
        _rank, zipf, surface, letters, pos = parts
        out.append(Word.make(surface, tuple(letters.split(" ")), float(zipf), pos))
    return tuple(out)


#: Per-language ceiling on |A|, applied BEFORE the POS filter so every POS view
#: of a cell draws from one frequency prefix. Empty by design: no cell is capped.
#:
#: It was briefly set to 8,000 for Chinese, when the feedback matrix cost
#: O(N^2 * |alphabet|) and the largest Chinese cell would not build. Packing the
#: presence rows into uint64 bitsets (see `baseline.feedback_matrix`) made that
#: 19x faster and the cap unnecessary, so the full answer set is used and the
#: ceiling stays exact everywhere.
#:
#: Keep the mechanism: a future cell large enough to exhaust memory (the
#: matrix is N^2 bytes) can be capped here instead of by weakening the
#: optimum. Any value set here changes |A| and therefore every metric on that
#: cell, so set it before publishing a run, never after.
MAX_CANDIDATES: dict[str, int] = {}


@cache
def secret_dictionary(
    lang: str,
    n: int,
    *,
    pos: frozenset[str] = NOUN,
    limit: int | None = None,
) -> tuple[Word, ...]:
    """The dictionary the game is actually played on.

    Deterministic pipeline, in this exact order:
      1. read the frozen pool TSV for (lang, n)
      2. keep entries whose POS is in `pos`            (default: nouns only)
      3. re-assert length == n and all letters distinct. Defensive: the pool
         already guarantees both, but this makes the function self-verifying
      4. drop duplicate letter tuples, keeping the more frequent word
      5. sort by (-zipf, surface), a total order with no ties
      6. apply `MAX_CANDIDATES[lang]`, BEFORE the POS filter
      7. keep entries whose POS is in `pos`             (default: nouns only)
      8. truncate to `limit` if given

    Steps 4 and 5 are ordered so truncation is applied to a fully determined
    sequence: `limit` always selects the same words.

    The language cap is applied before the POS filter, not after, so that every
    POS view of a cell is drawn from the same frequency prefix. Capping after
    the filter breaks `nouns <= pool`: the two sets would truncate at different
    frequency ranks and the noun view would contain words the pool view had
    already cut.
    """
    kept: dict[tuple[str, ...], Word] = {}
    for word in _read(lang, n):
        if len(word.letters) != n or len(set(word.letters)) != n:
            continue
        seen = kept.get(word.letters)
        if seen is None or word.sort_key < seen.sort_key:
            kept[word.letters] = word
    ordered = tuple(sorted(kept.values()))
    cap = MAX_CANDIDATES.get(lang)
    if cap is not None:
        ordered = ordered[:cap]
    ordered = tuple(w for w in ordered if w.pos in pos)
    return ordered[:limit] if limit is not None else ordered


def alphabet(words: tuple[Word, ...]) -> tuple[str, ...]:
    """Sorted inventory of letters actually used by a dictionary."""
    return tuple(sorted({u for w in words for u in w.letters}))


class Ambiguity(NamedTuple):
    ambiguous: int
    total: int

    @property
    def rate(self) -> float:
        return self.ambiguous / self.total if self.total else 0.0


def ambiguity(lang: str, n: int, **kw) -> Ambiguity:
    """Share of the playable dictionary whose greedy segmentation was arbitrary.

    Measured on the dictionary the game actually uses, so the number stays
    reproducible from `data/dict/` alone. Non-zero only for digraph languages.
    """
    orth = ORTHOGRAPHIES[lang]
    words = secret_dictionary(lang, n, **kw)
    return Ambiguity(
        sum(orth.count_segmentations(w.surface) > 1 for w in words), len(words)
    )


def sizes(lang: str, lengths: range, **kw) -> dict[int, int]:
    out = {}
    for n in lengths:
        try:
            out[n] = len(secret_dictionary(lang, n, **kw))
        except FileNotFoundError:
            out[n] = 0
    return out
