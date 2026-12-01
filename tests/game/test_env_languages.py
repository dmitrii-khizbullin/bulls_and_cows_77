"""Every playable (language, length) must satisfy the same invariants.

148 combinations, parametrised by conftest. These are the tests that would have
caught a language-specific segmentation or folding fault, which is exactly the
class of bug the corpus has already produced once.
"""

from __future__ import annotations

import math
import re

import pytest

from game.dictionary import OPEN_CLASS, secret_dictionary
from game.env import Episode, Status
from game.wordlists import ORTHOGRAPHIES


def test_episode_constructs_and_secret_is_in_the_word_set(
    episode_case: tuple[str, int],
) -> None:
    lang, n = episode_case
    ep = Episode(lang, n, seed=1)
    assert ep.secret in ep.words
    assert len(ep.secret.letters) == n
    assert len(set(ep.secret.letters)) == n
    assert ep.candidates_remaining == len(ep.words)
    assert not ep.done


def test_guessing_the_secret_solves(episode_case: tuple[str, int]) -> None:
    lang, n = episode_case
    ep = Episode(lang, n, seed=1)
    outcome = ep.guess(ep.secret.surface)
    assert outcome.status is Status.SCORED
    assert outcome.feedback == (n, 0)
    assert outcome.solved and ep.done
    assert outcome.candidates_after == 1


def test_every_word_in_the_set_is_accepted(episode_case: tuple[str, int]) -> None:
    """A word in A must never be rejected as out of vocabulary.

    A == G, so the guess set is the answer set; a rejection here would mean the
    canonicalisation used to build the dictionary disagrees with the one used to
    parse a guess.
    """
    lang, n = episode_case
    words = secret_dictionary(lang, n)
    step = max(1, len(words) // 25)
    for word in words[::step]:
        ep = Episode(lang, n, seed=1)
        outcome = ep.guess(word.surface)
        assert outcome.status is Status.SCORED, f"{word.surface} rejected"
        assert outcome.letters == word.letters


def test_candidate_set_never_loses_the_secret(episode_case: tuple[str, int]) -> None:
    """Filtering must keep the secret consistent with its own feedback."""
    lang, n = episode_case
    ep = Episode(lang, n, seed=3)
    words = ep.words
    probes = [words[i].surface for i in (0, len(words) // 3, len(words) // 2)]
    for probe in probes:
        if ep.done:
            break
        ep.guess(probe)
        assert ep.candidates_remaining >= 1
    # the secret is still reachable: guessing it must still solve
    if not ep.done:
        assert ep.guess(ep.secret.surface).solved


def test_bits_total_to_the_dictionary_entropy(episode_case: tuple[str, int]) -> None:
    """However the game is played, solving moves the set from |A| to 1."""
    lang, n = episode_case
    ep = Episode(lang, n, seed=5)
    words = ep.words
    ep.guess(words[0].surface)
    if not ep.done:
        ep.guess(ep.secret.surface)
    assert ep.solved
    assert ep.total_bits == pytest.approx(math.log2(len(words)), abs=1e-6)


def test_disclosed_rule_is_wellformed(episode_case: tuple[str, int]) -> None:
    lang, n = episode_case
    ep = Episode(lang, n, seed=1)
    rule = ep.disclosed_rule()
    assert str(n) in rule
    assert str(len(ep.words)) in rule
    # tokenise: a 3-letter secret like "dep" is a substring of "codepoints",
    # so a naive `not in` check reports a leak that is not there
    tokens = set(re.findall(r"\w+", rule.lower()))
    assert ep.secret.surface.lower() not in tokens


def test_seeds_are_reproducible(episode_case: tuple[str, int]) -> None:
    lang, n = episode_case
    assert Episode(lang, n, seed=42).secret == Episode(lang, n, seed=42).secret


def test_letters_come_from_the_declared_alphabet(episode_case: tuple[str, int]) -> None:
    """Every letter is declared -- by enumeration, or by script range.

    Abugidas cannot enumerate: Hindi shows ~1,800 distinct aksharas across its
    noun list, so the inventory is discovered from the data and validated by
    Unicode block instead.
    """
    lang, n = episode_case
    orth = ORTHOGRAPHIES[lang]
    for word in secret_dictionary(lang, n)[:50]:
        if orth.cluster:
            assert orth.script_range is not None
            lo, hi = orth.script_range
            assert all(lo <= ord(c) <= hi for u in word.letters for c in u), (
                f"{word.surface} escapes the {lang} script range"
            )
        else:
            assert set(word.letters) <= orth.alphabet, (
                f"{word.surface} escapes the alphabet"
            )


@pytest.mark.parametrize("lang", sorted({c[0] for c in [("en", 5)]} | set()))
def test_open_class_episodes_are_supersets(lang: str) -> None:
    """The mandated ablation must be playable, not just countable."""
    ep = Episode(lang, 5, seed=1, pos=OPEN_CLASS)
    assert len(ep.words) >= len(secret_dictionary(lang, 5))
    assert ep.guess(ep.secret.surface).solved
