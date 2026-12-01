"""The Bulls & Cows feedback function.

Scalar reference implementation of the same scoring `baseline.feedback_matrix`
computes in vectorised form; `test_scoring_matches_matrix` in the spec's
verification section asserts they agree.

Scoring is defined over *letter tuples*, never over raw strings: `len()` on a
Vietnamese (vi) or Czech (cs) surface form counts codepoints, not letters, and
would score `trắng` as 5 or 6 depending on Unicode normalisation form. Segment
through `Orthography.segment` first, always.
"""

from __future__ import annotations

from typing import NamedTuple


class Feedback(NamedTuple):
    bulls: int  # right letter, right position
    cows: int   # right letter, wrong position


def feedback(secret: tuple[str, ...], guess: tuple[str, ...]) -> Feedback:
    """Score a guess. Both arguments must be equal-length letter tuples.

    Correct for repeated letters, though the game's distinct-letter rule means
    the multiset intersection degenerates to a set intersection in practice.
    """
    if len(secret) != len(guess):
        raise ValueError(f"length mismatch: {len(secret)} vs {len(guess)}")
    bulls = sum(s == g for s, g in zip(secret, guess, strict=True))
    common = len(set(secret) & set(guess))
    return Feedback(bulls, common - bulls)


def encode(fb: Feedback, n: int) -> int:
    """Pack feedback into the integer code used by `baseline.feedback_matrix`."""
    return fb.bulls * (n + 1) + fb.cows


def decode(code: int, n: int) -> Feedback:
    return Feedback(*divmod(code, n + 1))
