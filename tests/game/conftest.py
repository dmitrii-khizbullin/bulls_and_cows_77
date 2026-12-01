"""Shared fixtures for the verification suite.

The suite asserts every claim `game/specification.md` makes about the shipped
artifact, so the document cannot quietly drift away from the data.
"""

from __future__ import annotations

import pytest

from game.dictionary import secret_dictionary
from game.paths import DICT

# (lang, n) for every composed dictionary on disk
DICTIONARIES = sorted(
    (p.stem.rsplit("-", 1)[0], int(p.stem.rsplit("-", 1)[1])) for p in DICT.glob("*.tsv")
)

# every (lang, n) whose NOUN dictionary is non-empty, i.e. every game that can
# actually be played. vi/vi_toneless at n=8 are excluded: Vietnamese has no
# 8-letter distinct-letter syllables at all.
EPISODE_CASES = [c for c in DICTIONARIES if len(secret_dictionary(*c)) > 0]

# dictionaries the scoring tests cross-check the vectorised matrix against,
# chosen to span a large alphabet (vi), a digraph language (cs) and an abjad (ar)
SCORING_CASES = [("ru", 5), ("vi", 5), ("cs", 6), ("ar", 4)]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Give `dict_case` tests one case per (lang, n) so failures pinpoint a file."""
    if "dict_case" in metafunc.fixturenames:
        metafunc.parametrize("dict_case", DICTIONARIES, ids=lambda c: f"{c[0]}-{c[1]}")
    if "episode_case" in metafunc.fixturenames:
        metafunc.parametrize(
            "episode_case", EPISODE_CASES, ids=lambda c: f"{c[0]}-{c[1]}"
        )
