"""Feedback function and the exact-optimal baseline it must agree with."""

from __future__ import annotations

import random
from collections import Counter

import pytest

from game import baseline, dictionary, scoring
from tests.game.conftest import SCORING_CASES


def test_feedback_matrix_matches_bruteforce() -> None:
    """specification.md section 11: 0 mismatches on an 89-symbol alphabet.

    89 symbols is the tone-exact Vietnamese (vi) inventory, above the 64 a
    uint64 presence mask would allow -- the case the boolean matrix exists for.
    """
    alpha = [f"x{i}" for i in range(89)]
    rng = random.Random(0)
    words = sorted({tuple(rng.sample(alpha, 5)) for _ in range(600)})
    positions, presence, ab = baseline.encode_words(words)
    assert len(ab) == 89
    codes = baseline.feedback_matrix(positions, presence, block=97)

    def naive(secret: tuple[str, ...], guess: tuple[str, ...]) -> int:
        bulls = sum(a == b for a, b in zip(secret, guess, strict=True))
        common = sum((Counter(secret) & Counter(guess)).values())
        return bulls * 6 + (common - bulls)

    for _ in range(20_000):
        i, j = rng.randrange(len(words)), rng.randrange(len(words))
        assert codes[i, j] == naive(words[j], words[i]), f"mismatch at {i},{j}"


@pytest.mark.parametrize(("lang", "n"), SCORING_CASES)
def test_scalar_scorer_matches_matrix(lang: str, n: int) -> None:
    """The scalar reference and the vectorised matrix must never disagree."""
    words = [w.letters for w in dictionary.secret_dictionary(lang, n)]
    positions, presence, _ = baseline.encode_words(words)
    codes = baseline.feedback_matrix(positions, presence)
    for i in range(0, len(words), 7):
        for j in range(0, len(words), 11):
            expected = scoring.encode(scoring.feedback(words[j], words[i]), n)
            assert codes[i, j] == expected, f"{lang}-{n} at {i},{j}"


@pytest.mark.parametrize("n", [3, 5, 8])
def test_feedback_encoding_roundtrips(n: int) -> None:
    for bulls in range(n + 1):
        for cows in range(n + 1 - bulls):
            fb = scoring.Feedback(bulls, cows)
            assert scoring.decode(scoring.encode(fb, n), n) == fb
    assert baseline.code_space(n) > scoring.encode(scoring.Feedback(n, 0), n)


def test_feedback_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="length mismatch"):
        scoring.feedback(("a", "b"), ("a", "b", "c"))


def test_feedback_counts_bulls_and_cows() -> None:
    word = ("t", "r", "a", "n", "g")
    assert scoring.feedback(word, word) == (5, 0)
    assert scoring.feedback(("a", "b", "c"), ("c", "b", "a")) == (1, 2)
    assert scoring.feedback(("a", "b", "c"), ("x", "y", "z")) == (0, 0)


def test_feedback_matrix_matches_a_direct_score() -> None:
    """The packed-bitset build must agree with scoring every pair by hand.

    The matrix is the ceiling every metric is normalised by, so a subtle error
    here would silently move eta and OPR rather than raise.
    """
    import numpy as np

    from game.baseline import encode_words, feedback_matrix
    from game.dictionary import secret_dictionary

    words = secret_dictionary("en", 4)[:120]
    letters = [w.letters for w in words]
    pos, pres, _ = encode_words(letters)
    codes = feedback_matrix(pos, pres)
    k = len(letters[0])
    for gi, guess in enumerate(letters):
        for si, secret in enumerate(letters):
            bulls = sum(a == b for a, b in zip(guess, secret))
            cows = len(set(guess) & set(secret)) - bulls
            assert codes[gi, si] == bulls * (k + 1) + cows, (guess, secret)
