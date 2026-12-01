"""The agent's pure parts: prompt construction and reply parsing.

No network. Everything here is deterministic, because a parser bug silently
turns model answers into malformed actions and shows up in the results as
model error -- which is exactly the mistake the token-budget bug made once.
"""

from __future__ import annotations

import pytest

from game.env import Episode
from game.wordlists import ORTHOGRAPHIES
from ref_agent.agent import (
    ALPHABET_NOTES,
    SCAFFOLD_FORMAT,
    AgentConfig,
    backoff_delay,
    extract_guess,
    retry_after,
    system_prompt,
    transcript,
)

# -- reply parsing ----------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("время", "время"),
        ("  время  ", "время"),
        ("время\n", "время"),
        ("GUESS: время", "время"),
        ("My guess is время", "время"),
        ("Let me think.\nI'll try время", "время"),
        ("время.", "время"),
        ('"время"', "время"),
        ("1. время", "время"),
        ("**время**", "время"),
    ],
)
def test_extract_guess_finds_the_word(reply: str, expected: str) -> None:
    assert extract_guess(reply, ORTHOGRAPHIES["ru"], 5) == expected


def test_extract_guess_prefers_the_last_line() -> None:
    """Reasoning-then-answer replies put the answer at the end."""
    reply = "гроза is ruled out\nвремя fits the constraints\nвремя"
    assert extract_guess(reply, ORTHOGRAPHIES["ru"], 5) == "время"


def test_extract_guess_prefers_a_token_of_the_right_length() -> None:
    assert extract_guess("Try это: столб", ORTHOGRAPHIES["ru"], 5) == "столб"


def test_extract_guess_handles_empty_and_junk() -> None:
    assert extract_guess("") == ""
    assert extract_guess("   \n  ") == ""
    assert extract_guess("!!!") == "!!!"


@pytest.mark.parametrize(
    ("reply", "lang", "n"),
    [("đô thị", "vi", 5), ("gia đình", "vi", 7)],
)
def test_multiword_answers_are_submitted_verbatim(reply: str, lang: str, n: int) -> None:
    """Regression: the extractor used to truncate to the last token.

    `gia đình` is a real Vietnamese noun. Submitting `đình` would record a guess
    the model never made, so the trace would document our fabrication rather
    than the model's answer. The environment must judge what was actually said.
    """
    assert extract_guess(reply, ORTHOGRAPHIES[lang], n) == reply


def test_prose_around_a_valid_word_is_still_stripped() -> None:
    """Rule 4 must not swallow ordinary prose replies."""
    assert extract_guess("My guess is stone", ORTHOGRAPHIES["en"], 5) == "stone"
    assert extract_guess("I'll try gluon next", ORTHOGRAPHIES["en"], 5) == "gluon"


def test_extract_guess_ignores_digits() -> None:
    """Digits are not letters in any registered orthography."""
    assert extract_guess("Guess 3: время", ORTHOGRAPHIES["ru"], 5) == "время"


# -- prompts ----------------------------------------------------------------


def test_system_prompt_states_the_rules_without_leaking() -> None:
    ep = Episode("ru", 5, seed=7)
    prompt = system_prompt(ep)
    assert "Russian" in prompt, "address the language by name, not by code"
    assert "5 letters" in prompt
    assert str(len(ep.words)) in prompt
    assert ep.secret.surface not in prompt


def test_system_prompt_carries_the_orthography_hazard_note() -> None:
    assert "DIFFERENT" in system_prompt(Episode("vi", 4, seed=0))
    assert "dzs" in system_prompt(Episode("hu", 5, seed=1))
    assert "ch counts as ONE letter" in system_prompt(Episode("cs", 5, seed=1))


@pytest.mark.parametrize("lang,n", [("hu", 5), ("cs", 5), ("vi", 4), ("hr", 5)])
def test_hazard_note_can_be_ablated(lang: str, n: int) -> None:
    """The ablation arm must remove the hazard explanation and nothing else."""
    ep = Episode(lang, n, seed=1)
    with_note = system_prompt(ep, hazard_note=True)
    without = system_prompt(ep, hazard_note=False)
    assert with_note != without
    assert ALPHABET_NOTES[lang] in with_note
    assert ALPHABET_NOTES[lang] not in without
    # the rules themselves must survive: only the hazard hint is removed
    assert ep.disclosed_rule() in without
    assert f"exactly {n} letters long" in without
    assert "no letter repeats" in without


def test_hazard_note_is_on_by_default() -> None:
    assert AgentConfig().hazard_note is True


@pytest.mark.parametrize("lang", sorted(ALPHABET_NOTES))
def test_every_hazard_note_belongs_to_a_real_language(lang: str) -> None:
    assert lang in ORTHOGRAPHIES


def test_transcript_starts_empty_then_accumulates() -> None:
    ep = Episode("ru", 5, seed=7)
    assert "No guesses yet" in transcript(ep.history)
    ep.guess("время")
    text = transcript(ep.history)
    assert "время" in text
    assert "bulls" in text


def test_transcript_shows_rejections_as_rejections() -> None:
    ep = Episode("ru", 5, seed=7)
    ep.guess("хзщюъ")
    text = transcript(ep.history)
    assert "REJECTED" in text
    assert "vocabulary" in text


def test_transcript_never_contains_the_secret() -> None:
    ep = Episode("ru", 5, seed=7)
    for guess in ("время", "книга", "столб"):
        if ep.done:
            break
        ep.guess(guess)
    assert ep.secret.surface not in transcript(ep.history)


# -- configuration ----------------------------------------------------------


def test_default_token_budget_leaves_room_after_reasoning() -> None:
    """Regression: at 4000 the model spent the whole budget reasoning and
    returned an empty string, which the env then scored as a malformed guess."""
    assert AgentConfig().max_tokens >= 16000


# -- retry policy -----------------------------------------------------------


def test_backoff_grows_and_is_capped() -> None:
    for attempt in range(8):
        window = min(60.0, 2.0 * 2**attempt)
        for _ in range(200):
            delay = backoff_delay(attempt)
            assert 0.0 <= delay <= window
    assert max(backoff_delay(20) for _ in range(200)) <= 60.0


def test_backoff_uses_full_jitter() -> None:
    """Synchronised retries turn a brief 429 into a sustained one."""
    samples = [backoff_delay(4) for _ in range(2000)]
    assert len(set(samples)) > 1900, "delays must not cluster"
    assert min(samples) < 3.0, "full jitter must reach near zero"
    assert max(samples) > 29.0, "full jitter must reach the top of the window"


def _exc_with_headers(headers: dict[str, str]) -> Exception:
    exc = Exception("throttled")
    exc.response_headers = headers  # type: ignore[attr-defined]
    return exc


def test_retry_after_header_is_honoured() -> None:
    assert retry_after(_exc_with_headers({"retry-after": "12"})) == 12.0
    assert retry_after(_exc_with_headers({"Retry-After": "3s"})) == 3.0
    assert retry_after(Exception()) is None


def test_retry_after_survives_junk() -> None:
    assert retry_after(_exc_with_headers({"retry-after": "soon"})) is None


def test_retry_budget_is_generous_enough_for_throttling() -> None:
    assert AgentConfig().retries >= 5


# -- scaffold arm -----------------------------------------------------------


def test_scaffold_is_off_by_default() -> None:
    """The bare prompt is the measured condition; the scaffold is the control."""
    assert AgentConfig().scaffold is False
    assert "GUESS:" not in system_prompt(Episode("ru", 5, seed=7))


def test_scaffold_adds_the_procedure_and_nothing_else() -> None:
    ep = Episode("ru", 5, seed=7)
    bare = system_prompt(ep)
    scaffolded = system_prompt(ep, scaffold=True)
    assert SCAFFOLD_FORMAT in scaffolded
    assert "GUESS:" in scaffolded
    # the rules must be identical across arms; only the reply format differs
    assert ep.disclosed_rule() in scaffolded
    assert "no letter repeats" in scaffolded
    assert bare.split("Rules of this game:")[1].split("Reply with ONLY")[0] == (
        scaffolded.split("Rules of this game:")[1].split("Work through this")[0]
    )
    assert ep.secret.surface not in scaffolded


def test_scaffold_composes_with_the_hazard_note() -> None:
    """The two conditions are independent variables and must not interact."""
    ep = Episode("hu", 5, seed=1)
    both = system_prompt(ep, hazard_note=True, scaffold=True)
    neither = system_prompt(ep, hazard_note=False, scaffold=False)
    assert ALPHABET_NOTES["hu"] in both and SCAFFOLD_FORMAT in both
    assert ALPHABET_NOTES["hu"] not in neither and SCAFFOLD_FORMAT not in neither


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("GUESS: время", "время"),
        ("thinking...\nmore\nGUESS: книга", "книга"),
        ("GUESS:время", "время"),
        ("guess: столб", "столб"),
        ("Step 1...\nGUESS: время\n", "время"),
    ],
)
def test_guess_marker_is_parsed(reply: str, expected: str) -> None:
    assert extract_guess(reply, ORTHOGRAPHIES["ru"], 5) == expected


def test_marker_wins_over_later_prose() -> None:
    """The marker is authoritative even when text follows it."""
    reply = "GUESS: книга\n(I think that fits)"
    assert extract_guess(reply, ORTHOGRAPHIES["ru"], 5) == "книга"


def test_reasoning_effort_defaults_to_unset() -> None:
    """Runs before 2026-08-18 sent nothing; that default must not change,
    or previously collected sweeps stop being comparable."""
    assert AgentConfig().reasoning_effort is None
    assert AgentConfig(reasoning_effort="none").reasoning_effort == "none"
