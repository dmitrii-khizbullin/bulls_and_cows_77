"""The game API: episode state, determinism, and the bits/regret accounting."""

from __future__ import annotations

import math

import pytest

from game.env import Episode, Status, select_index


def test_seed_fixes_the_secret() -> None:
    assert Episode("ru", 5, seed=7).secret == Episode("ru", 5, seed=7).secret


def test_seed_is_stable_across_runs() -> None:
    """Pinned so a change to the selection function fails loudly.

    A keyed digest is used precisely so this holds across Python versions and
    platforms; if this breaks, published episode seeds stop reproducing.
    """
    assert Episode("ru", 5, seed=7).secret.surface == "кисет"
    assert Episode("en", 5, seed=1).secret.surface == "chork"
    assert Episode("vi", 4, seed=3).secret.surface == "phuy"
    assert Episode("cs", 6, seed=2).secret.surface == "plaček"


def test_different_seeds_give_different_secrets() -> None:
    secrets = {Episode("en", 5, seed=s).secret.surface for s in range(50)}
    assert len(secrets) > 40, "selection looks badly clustered"


def test_rules_change_the_secret_for_a_fixed_seed() -> None:
    """The salt carries the rules, so one seed is not one word everywhere."""
    assert Episode("en", 5, seed=1).secret != Episode("en", 6, seed=1).secret
    assert Episode("en", 5, seed=1).secret != Episode("en", 5, seed=1, limit=100).secret


def test_select_index_is_in_range() -> None:
    for count in (1, 2, 7, 1359):
        for seed in range(20):
            assert 0 <= select_index(count, seed, "salt") < count


# -- actions ---------------------------------------------------------------


def test_correct_guess_solves() -> None:
    ep = Episode("ru", 5, seed=7)
    outcome = ep.guess(ep.secret.surface)
    assert outcome.status is Status.SCORED
    assert outcome.solved and ep.solved and ep.done
    assert outcome.feedback == (5, 0)
    assert outcome.candidates_after == 1


def test_malformed_guess_is_rejected_without_cost_to_candidates() -> None:
    ep = Episode("ru", 5, seed=7)
    before = ep.candidates_remaining
    outcome = ep.guess("привет")  # 6 letters
    assert outcome.status is Status.MALFORMED
    assert outcome.bits == 0.0
    assert outcome.candidates_after == before


def test_out_of_vocabulary_guess_is_rejected() -> None:
    ep = Episode("ru", 5, seed=7)
    outcome = ep.guess("хзщюъ")  # well formed, not a word in A
    assert outcome.status is Status.OUT_OF_VOCABULARY
    assert outcome.bits == 0.0


def test_rejection_message_does_not_claim_the_guess_is_not_a_word() -> None:
    """A frequency-truncated list excludes real words; saying otherwise lies."""
    ep = Episode("ru", 5, seed=7)
    message = ep.guess("хзщюъ").message.lower()
    assert "vocabulary" in message
    assert "not a word" not in message


def test_rejected_actions_incur_full_regret() -> None:
    """No retry hyperparameter: querying is never free."""
    ep = Episode("ru", 5, seed=7)
    outcome = ep.guess("привет")
    assert outcome.regret == pytest.approx(outcome.optimal_bits)
    assert outcome.optimal_bits > 0


def test_regret_is_never_negative() -> None:
    ep = Episode("ru", 5, seed=7)
    for text in ("время", "хзщюъ", ep.secret.surface):
        if ep.done:
            break
        assert ep.guess(text).regret >= 0.0


# -- invariants ------------------------------------------------------------


def test_candidate_set_shrinks_and_always_contains_the_secret() -> None:
    ep = Episode("en", 5, seed=11)
    previous = ep.candidates_remaining
    for text in ("about", "gnarl", "midst", "quoth"):
        if ep.done:
            break
        outcome = ep.guess(text)
        assert outcome.candidates_after <= previous
        previous = outcome.candidates_after
    assert previous >= 1, "the secret must never be eliminated"


def test_total_bits_matches_the_dictionary_entropy_when_solved() -> None:
    """Solving means the candidate set went from |A| to 1."""
    ep = Episode("ru", 5, seed=7)
    while not ep.done:
        ep.guess(ep.secret.surface if ep.actions else "время")
    assert ep.solved
    assert ep.total_bits == pytest.approx(math.log2(len(ep.words)), abs=1e-6)


def test_optimal_bits_is_zero_once_one_candidate_remains() -> None:
    ep = Episode("ru", 5, seed=7)
    ep.guess(ep.secret.surface)
    assert ep.candidates_remaining == 1
    assert ep.optimal_bits() == 0.0


def test_guessing_after_the_episode_ends_raises() -> None:
    ep = Episode("ru", 5, seed=7)
    ep.guess(ep.secret.surface)
    with pytest.raises(RuntimeError):
        ep.guess("время")


def test_max_actions_terminates_the_episode() -> None:
    ep = Episode("ru", 5, seed=7, max_actions=3)
    for _ in range(3):
        ep.guess("привет")
    assert ep.done and not ep.solved
    assert ep.actions == 3


def test_history_records_every_action() -> None:
    ep = Episode("ru", 5, seed=7)
    ep.guess("привет")
    ep.guess("время")
    assert [o.action for o in ep.history] == [1, 2]
    assert ep.total_regret == sum(o.regret for o in ep.history)


# -- disclosure ------------------------------------------------------------


def test_disclosed_rule_leaks_no_words() -> None:
    ep = Episode("ru", 5, seed=7)
    rule = ep.disclosed_rule()
    assert ep.secret.surface not in rule
    assert str(len(ep.words)) in rule, "the rule must state the set size"


@pytest.mark.parametrize("lang", ["ru", "en", "vi", "cs"])
def test_episode_runs_for_every_script(lang: str) -> None:
    ep = Episode(lang, 4 if lang == "vi" else 5, seed=2)
    outcome = ep.guess(ep.secret.surface)
    assert outcome.solved


def test_vietnamese_is_scored_on_letters_not_codepoints() -> None:
    """Tone-exact: a tone-stripped near-miss must not score as all bulls.

    `ruốc` and `ruôc` have the same codepoint count and differ only in the tone
    on one vowel. Under tone-exact scoring `ố` and `ô` are different letters, so
    a model that conflates them cannot claim the win -- the hazard the whole
    Vietnamese condition exists to measure.
    """
    ep = Episode("vi", 4, seed=0)
    assert ep.secret.surface == "ruốc"
    outcome = ep.guess("ruôc")
    assert outcome.feedback != (4, 0), "tone-stripped guess must not read as solved"
    assert not outcome.solved


def test_unknown_language_raises() -> None:
    with pytest.raises(KeyError):
        Episode("xx", 5, seed=1)
