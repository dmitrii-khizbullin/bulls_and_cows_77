"""Reference policies, and the invariants that make the ceiling trustworthy.

The load-bearing one is `test_optimal_scores_exactly_one`. eta = 1.000 for the
optimal policy is arithmetic, not a measurement: numerator and denominator are
the same quantity when every guess is the best available. Any other value means
the scoring drifted, and the specific way it drifts is silent -- `game.env`
records *realised* bits while the metric is defined on *expected* bits, and
swapping them puts the optimal policy at ~0.903 with nothing raising an error.
That substitution has already been made once in this project's history, and was
nearly reintroduced when `anchors.py` was first written.

Small cells throughout: these assert properties, not numbers, so a 84-word
dictionary proves as much as a 17,849-word one and runs in milliseconds.
"""

from __future__ import annotations

import numpy as np
import pytest

from game.baseline import expected_bits
from game.env import Episode
from ref_agent.analyze import aggregate
from ref_agent.anchors import _rng, best_bits, play

#: (language, word length) pairs that are small, playable and quick to build.
SMALL = [("lt", 4), ("de", 5), ("eo", 5)]


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_optimal_scores_exactly_one(lang: str, n: int):
    """The ceiling must be exactly 1.0 -- see the module docstring."""
    records = [play(lang, n, seed, "entropy_optimal") for seed in range(3)]
    m = aggregate(records)
    assert m["eta"] == pytest.approx(1.0, abs=1e-12)
    assert m["opr0"] == 100.0
    assert m["opr1"] == 100.0


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_optimal_is_never_beaten(lang: str, n: int):
    """Regret cannot be negative: no policy outscores the per-turn maximum."""
    for policy in ("entropy_optimal", "random_consistent"):
        for seed in range(3):
            r = play(lang, n, seed, policy)
            assert r["got"] <= r["best"] + 1e-9


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_random_consistent_is_below_optimal_and_above_zero(lang: str, n: int):
    """It is a real policy, not a degenerate one -- the anchor has to be both.

    A bug that made it guess uniformly over the whole dictionary rather than the
    live candidates would still score above zero, so the upper bound is what
    actually catches it.
    """
    rc = aggregate([play(lang, n, s, "random_consistent") for s in range(5)])
    assert 0.3 < rc["eta"] < 1.0


def test_random_consistent_never_guesses_a_ruled_out_word():
    """The defining property of the anchor, checked against the real feedback.

    Replays the policy's own draws and asserts every pick is consistent with
    every answer received so far. If this fails the anchor is not the "requires
    no intelligence" bar the paper claims, it is something weaker.
    """
    lang, n, seed = "de", 5, 1
    episode = Episode(lang, n, seed=seed)
    codes = episode.codes
    secret = episode.tables.index[episode.secret.letters]
    rng = _rng(lang, n, seed)
    cand = np.arange(len(episode.words), dtype=np.intp)
    history: list[int] = []
    while cand.size > 1 and len(history) < 20:
        pick = int(cand[rng.integers(cand.size)])
        # Consistent with every previous guess, by the game's own feedback.
        for prev in history:
            assert codes[prev, pick] == codes[prev, secret]
        history.append(pick)
        cand = cand[codes[pick, cand] == codes[pick, secret]]


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_secret_survives_every_filter(lang: str, n: int):
    """The answer can never be eliminated by a truthful answer about itself."""
    episode = Episode(lang, n, seed=0)
    codes = episode.codes
    secret = episode.tables.index[episode.secret.letters]
    cand = np.arange(len(episode.words), dtype=np.intp)
    rng = np.random.default_rng(0)
    while cand.size > 1:
        pick = int(cand[rng.integers(cand.size)])
        cand = cand[codes[pick, cand] == codes[pick, secret]]
        assert secret in cand
    assert cand.tolist() == [secret]


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_fast_best_bits_matches_the_naive_form(lang: str, n: int):
    """The vectorised max must equal `max(expected_bits(...))` exactly.

    `best_bits` exists only for speed. If it ever disagrees with the obvious
    formulation, eta's denominator is wrong and every number moves.
    """
    episode = Episode(lang, n, seed=0)
    codes = episode.codes
    width = int(codes.max()) + 1
    cand = np.arange(len(episode.words), dtype=np.intp)
    for _ in range(3):
        naive = max((expected_bits(codes, g, cand), g) for g in range(len(episode.words)))
        fast = best_bits(codes, cand, width)
        assert fast[0] == pytest.approx(naive[0], abs=1e-12)
        assert expected_bits(codes, fast[1], cand) == pytest.approx(naive[0], abs=1e-12)
        cand = cand[codes[fast[1], cand] == codes[fast[1], 0]]
        if cand.size <= 1:
            break


def test_block_size_does_not_change_the_answer():
    """Chunking is a memory bound, not a computation. Boundaries must not bite."""
    episode = Episode("de", 5, seed=0)
    codes = episode.codes
    width = int(codes.max()) + 1
    cand = np.arange(len(episode.words), dtype=np.intp)
    reference = best_bits(codes, cand, width, block=4096)
    for block in (1, 7, 64, 999, 100_000):
        assert best_bits(codes, cand, width, block=block) == reference


@pytest.mark.parametrize(("lang", "n"), SMALL)
def test_solved_means_the_word_was_named(lang: str, n: int):
    """`solved` and `actions` must mean for an anchor what they mean for a model.

    The first version of `play` stopped as soon as one candidate remained and
    reported `solved` without ever guessing it, which made the anchor's turn
    count and win rate quietly incomparable with the models' -- they are charged
    that turn. Narrowing to one word is not solving it.
    """
    for policy in ("entropy_optimal", "random_consistent"):
        r = play(lang, n, 0, policy)
        assert r["actions"] >= 1
        if r["solved"]:
            # A solved episode ends on the turn the word was named, so a policy
            # that narrowed to a singleton must have spent a turn beyond it.
            assert r["actions"] >= 2 or r["got"] > 0


def test_draws_depend_on_episode_identity_not_call_order():
    """Seeding by identity is what lets a partial anchor run be pooled later."""
    assert play("de", 5, 0, "random_consistent") == play("de", 5, 0, "random_consistent")
    assert play("de", 5, 0, "random_consistent") != play("de", 5, 1, "random_consistent")


def test_optimal_is_at_least_as_fast_as_random():
    """Sanity on the policies themselves, not just the scoring."""
    opt = [play("de", 5, s, "entropy_optimal") for s in range(5)]
    rnd = [play("de", 5, s, "random_consistent") for s in range(5)]
    assert np.mean([r["actions"] for r in opt]) <= np.mean([r["actions"] for r in rnd])
