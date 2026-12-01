"""The frozen artifact and the deterministic pre-processing over it.

`dict_case` is parametrized per (lang, n) by conftest, so a failure names the
exact file rather than the whole corpus.
"""

from __future__ import annotations

import pytest

from game import dictionary as D
from game.paths import DICT
from game.wordlists import ORTHOGRAPHIES


def pool(lang: str, n: int) -> tuple[D.Word, ...]:
    """The open-class pool: everything stored in data/dict/<lang>-<n>.tsv."""
    return D.secret_dictionary(lang, n, pos=D.OPEN_CLASS)


def test_letter_tuples_are_unique(dict_case: tuple[str, int]) -> None:
    """A repeated letter tuple would make two secrets indistinguishable."""
    tuples = [w.letters for w in pool(*dict_case)]
    assert len(set(tuples)) == len(tuples)


def test_rows_are_wellformed(dict_case: tuple[str, int]) -> None:
    """Length in letters, distinctness, and letters re-derivable from surface."""
    lang, n = dict_case
    orth = ORTHOGRAPHIES[lang]
    for w in pool(lang, n):
        assert len(w.letters) == n, f"{w.surface} has {len(w.letters)} letters"
        assert len(set(w.letters)) == n, f"{w.surface} repeats a letter"
        assert orth.segment(w.surface) == w.letters, f"{w.surface} re-segments"


def test_nouns_are_a_subset_of_the_pool(dict_case: tuple[str, int]) -> None:
    nouns = D.secret_dictionary(*dict_case)
    assert set(nouns) <= set(pool(*dict_case))
    assert all(w.pos == "noun" for w in nouns)


def test_every_registered_language_is_complete() -> None:
    """A missing (lang, n) file means a half-finished sweep."""
    have: dict[str, set[int]] = {}
    for path in DICT.glob("*.tsv"):
        lang, n = path.stem.rsplit("-", 1)
        have.setdefault(lang, set()).add(int(n))
    assert have, "no dictionaries on disk"
    for lang, lengths in have.items():
        assert lengths == set(range(2, 9)), f"{lang} has only {sorted(lengths)}"
        assert lang in ORTHOGRAPHIES, f"{lang} is not in the registry"


def test_secret_dictionary_is_deterministic() -> None:
    D.secret_dictionary.cache_clear()
    first = [w.surface for w in D.secret_dictionary("ru", 5)]
    D.secret_dictionary.cache_clear()
    assert [w.surface for w in D.secret_dictionary("ru", 5)] == first


def test_ordering_is_total_and_canonical() -> None:
    words = D.secret_dictionary("ru", 5)
    assert list(words) == sorted(words), "not in canonical order"
    keys = [w.sort_key for w in words]
    assert len(set(keys)) == len(keys), "sort key ties -- the order is not total"


def test_limit_is_a_stable_prefix() -> None:
    full = [w.surface for w in D.secret_dictionary("ru", 5)]
    for k in (1, 10, 100):
        assert [w.surface for w in D.secret_dictionary("ru", 5, limit=k)] == full[:k]


def test_missing_dictionary_raises() -> None:
    with pytest.raises(FileNotFoundError):
        D.secret_dictionary("en", 99)


def test_no_cell_is_capped_and_the_mechanism_still_works() -> None:
    """`MAX_CANDIDATES` is empty: the full answer set is used everywhere.

    It existed only while the feedback matrix cost O(N^2 * |alphabet|) and the
    largest Chinese cell would not build; the bitset build removed the need.
    The mechanism is kept for a future cell large enough to exhaust memory, so
    this test pins both facts: nothing is capped now, and capping still works.
    """
    from game.dictionary import MAX_CANDIDATES

    assert MAX_CANDIDATES == {}
    full = D.secret_dictionary("zh_char", 2)
    assert len(full) > 8000, "Chinese n=2 must use its full answer set"
    # an explicit limit is still honoured, and truncates a total order
    assert D.secret_dictionary("zh_char", 2, limit=100) == full[:100]
