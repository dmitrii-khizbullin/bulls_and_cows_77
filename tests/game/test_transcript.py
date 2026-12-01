"""A scripted Russian game, asserted round by round and rendered as a table.

Two jobs. It is a golden transcript -- every number in the table is pinned, so
any change to segmentation, scoring, candidate filtering or the bits accounting
fails here with a readable diff. And it is the worked example: run

    pytest tests/game/test_transcript.py -s

to watch the rounds go by.
"""

from __future__ import annotations

import pytest

from game.env import Episode, Outcome, Status

SEED = 7
SECRET = "кисет"

#: (guess, status, bulls, cows, candidates_after) -- pinned
SCRIPT: list[tuple[str, Status, int | None, int | None, int]] = [
    ("привет", Status.MALFORMED, None, None, 1698),
    ("дерево", Status.MALFORMED, None, None, 1698),
    ("хзщюъ", Status.OUT_OF_VOCABULARY, None, None, 1698),
    ("время", Status.SCORED, 0, 1, 558),
    ("книга", Status.SCORED, 1, 1, 82),
    ("столб", Status.SCORED, 0, 2, 12),
    ("кисет", Status.SCORED, 5, 0, 1),
]

HEADER = (
    f"{'#':>2}  {'guess':<8} {'result':<20} {'bits':>6} {'optimal':>8} "
    f"{'regret':>7} {'candidates':>12}"
)


def render(outcome: Outcome) -> str:
    result = (
        f"{outcome.feedback.bulls} bulls, {outcome.feedback.cows} cows"
        if outcome.feedback
        else outcome.status.value.replace("_", " ")
    )
    return (
        f"{outcome.action:>2}  {outcome.guess:<8} {result:<20} "
        f"{outcome.bits:>6.2f} {outcome.optimal_bits:>8.2f} {outcome.regret:>7.2f} "
        f"{outcome.candidates_before:>5d} -> {outcome.candidates_after:<4d}"
    )


def play_script(verbose: bool = False) -> Episode:
    ep = Episode("ru", 5, seed=SEED)
    if verbose:
        print(f"\nlanguage=ru  n=5  seed={SEED}  |A|={len(ep.words)}")
        print(f"rule: {ep.disclosed_rule()}")
        print(f"\n{HEADER}\n{'-' * len(HEADER)}")
    for text, *_ in SCRIPT:
        outcome = ep.guess(text)
        if verbose:
            print(render(outcome))
    if verbose:
        print(
            f"\nsolved={ep.solved}  actions={ep.actions}  "
            f"bits={ep.total_bits:.2f}  total regret={ep.total_regret:.2f}"
        )
        print(f"secret was: {ep.secret.surface}\n")
    return ep


def test_transcript_matches_the_pinned_rounds(capsys: pytest.CaptureFixture[str]) -> None:
    with capsys.disabled():
        ep = play_script(verbose=True)

    assert ep.secret.surface == SECRET
    assert len(ep.history) == len(SCRIPT)

    for outcome, (text, status, bulls, cows, remaining) in zip(
        ep.history, SCRIPT, strict=True
    ):
        assert outcome.guess == text
        assert outcome.status is status, f"{text}: {outcome.status}"
        if bulls is None:
            assert outcome.feedback is None
        else:
            assert outcome.feedback == (bulls, cows), f"{text}: {outcome.feedback}"
        assert outcome.candidates_after == remaining, text

    assert ep.solved
    assert ep.total_bits == pytest.approx(10.730, abs=1e-3)
    assert ep.total_regret == pytest.approx(12.549, abs=1e-3)


def test_rejected_rounds_cost_bits_but_not_candidates() -> None:
    """The three rejections open the game: no information, full regret."""
    ep = play_script()
    rejected = [o for o in ep.history if o.status is not Status.SCORED]
    assert len(rejected) == 3
    for outcome in rejected:
        assert outcome.bits == 0.0
        assert outcome.candidates_before == outcome.candidates_after
        assert outcome.regret == pytest.approx(outcome.optimal_bits)


def test_a_near_miss_answer_is_still_informative() -> None:
    """`время` scores 0 bulls 1 cow and still removes 67% of the candidates.

    Worth pinning: a reader who reads a near-zero reply as a "wasted turn" is
    exactly the reader the bits metric exists to correct.
    """
    ep = play_script()
    vremya = next(o for o in ep.history if o.guess == "время")
    assert vremya.feedback == (0, 1)
    assert vremya.candidates_before == 1698
    assert vremya.candidates_after == 558
    assert vremya.bits > 1.5


def test_scored_rounds_shrink_the_candidate_set_monotonically() -> None:
    ep = play_script()
    sizes = [o.candidates_after for o in ep.history]
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[-1] == 1


if __name__ == "__main__":  # `python -m tests.game.test_transcript`
    play_script(verbose=True)
