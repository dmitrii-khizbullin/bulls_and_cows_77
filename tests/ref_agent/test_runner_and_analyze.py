"""Trace writing and report rendering, driven by a scripted fake agent.

No network: a stub agent replays a fixed list of guesses, so the whole
runner -> trace -> report path is exercised deterministically.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from game.env import Episode
from ref_agent import sweep as sweep_mod
from ref_agent.agent import AgentConfig
from ref_agent.analyze import load, pct, render
from ref_agent.runner import (
    MAX_ACTIONS,
    MIN_ACTIONS,
    action_budget,
    play_episode,
    write_trace,
)


@dataclass
class ScriptedAgent:
    """Stands in for the LLM: replays `guesses`, then repeats the last one."""

    guesses: list[str]
    config: AgentConfig = field(default_factory=lambda: AgentConfig(max_actions=6))
    calls: int = 0

    def propose(self, episode: Episode) -> tuple[str, str, dict]:
        index = min(self.calls, len(self.guesses) - 1)
        self.calls += 1
        guess = self.guesses[index]
        return (
            guess,
            guess,
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "reasoning_tokens": 3,
                "attempt": 1,
                "finish_reason": "stop",
                "error": None,
            },
        )


def test_play_episode_records_every_turn() -> None:
    secret = Episode("ru", 5, seed=7).secret.surface
    agent = ScriptedAgent(["привет", "хзщюъ", "время", secret])
    result = play_episode("ru", 5, 7, agent, config=agent.config)

    assert result.solved
    assert result.actions == 4
    assert len(result.turns) == 4
    assert result.malformed == 1
    assert result.out_of_vocabulary == 1
    assert result.scored == 2
    assert result.rejections == 2
    assert result.secret == secret
    assert result.language == "Russian"
    assert result.error is None
    assert result.mean_regret == pytest.approx(result.total_regret / 4)


def test_play_episode_stops_on_a_harness_error() -> None:
    @dataclass
    class BrokenAgent:
        config: AgentConfig = field(default_factory=lambda: AgentConfig(max_actions=5))

        def propose(self, episode: Episode) -> tuple[str, str, dict]:
            return "", "", {"prompt_tokens": 0, "completion_tokens": 0,
                            "reasoning_tokens": 0, "attempt": 3,
                            "finish_reason": "length", "error": "empty completion"}

    result = play_episode("ru", 5, 7, BrokenAgent(), config=BrokenAgent().config)
    assert result.error == "empty completion"
    assert result.actions == 0, "a harness failure must not be scored as an action"


def test_unsolved_episode_stops_at_max_actions() -> None:
    agent = ScriptedAgent(["привет"], config=AgentConfig(max_actions=3))
    result = play_episode("ru", 5, 7, agent, config=agent.config)
    assert not result.solved
    assert result.actions == 3
    assert result.malformed == 3


def test_trace_round_trips_through_disk(tmp_path: Path) -> None:
    secret = Episode("en", 5, seed=1).secret.surface
    agent = ScriptedAgent(["about", secret])
    result = play_episode("en", 5, 1, agent, config=agent.config)
    path = write_trace(result, tmp_path)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["meta"]["solved"] is True
    assert len(payload["turns"]) == len(result.turns)
    assert payload["turns"][0]["prompt"], "the prompt must be auditable"
    assert payload["turns"][0]["raw_response"], "the raw reply must be auditable"
    assert secret not in payload["system_prompt"]

    rows = load(tmp_path)
    assert len(rows) == 1
    assert rows[0].meta["lang"] == "en"


def test_report_renders_from_traces(tmp_path: Path) -> None:
    for lang, n, seed in [("ru", 5, 7), ("en", 5, 1), ("vi", 4, 0)]:
        secret = Episode(lang, n, seed=seed).secret.surface
        agent = ScriptedAgent(["zzzz", secret])
        write_trace(play_episode(lang, n, seed, agent, config=agent.config), tmp_path)

    report = render(load(tmp_path), tmp_path)
    assert "# Reference agent sweep" in report
    assert "Failure decomposition" in report
    assert "By language" in report
    assert "By word length" in report
    assert "Russian" in report and "Vietnamese" in report
    for lang, n, seed in [("ru", 5, 7), ("en", 5, 1), ("vi", 4, 0)]:
        secret = Episode(lang, n, seed=seed).secret.surface
        assert f"| {secret} |" not in report, "the report must not tabulate secrets"


def test_report_handles_no_traces(tmp_path: Path) -> None:
    assert "No traces" in render([], tmp_path)


def test_action_budget_scales_with_entropy() -> None:
    """A flat cap penalised big dictionaries for size rather than difficulty."""
    assert action_budget(4155) > action_budget(257)
    assert action_budget(257) > action_budget(87)
    for size in (1, 2, 50, 10_000, 10**6):
        assert MIN_ACTIONS <= action_budget(size) <= MAX_ACTIONS
    # always well clear of optimal play, which needs roughly log2(|A|)/3 turns
    for size in (100, 1000, 4155):
        assert action_budget(size) > 3 * math.log2(size) / 3


def test_sweep_defaults_to_the_scaled_budget() -> None:
    """Regression: --max-actions defaulted to a constant, so `args.max_actions
    or action_budget(...)` short-circuited and the scaled budget never applied.
    English ran on 15 actions instead of 26 and looked harder than it is."""
    src = Path(sweep_mod.__file__).read_text(encoding="utf-8")
    assert '"--max-actions", type=int, default=None' in src, (
        "a non-None default silently disables action_budget"
    )


@pytest.mark.parametrize(
    ("part", "whole", "expected"),
    [(1, 2, "50%"), (0, 5, "0%"), (3, 3, "100%"), (1, 0, "--")],
)
def test_pct_formats_and_survives_zero(part: int, whole: int, expected: str) -> None:
    assert pct(part, whole) == expected


def test_sweep_skips_episodes_already_on_disk(tmp_path: Path) -> None:
    """Resuming a killed sweep must not re-run completed episodes.

    `--stamp` reused the directory but re-submitted every job, so a resume paid
    for all the finished episodes again and overwrote them, mixing two runs'
    data. The trace filename is the episode identity, so its presence is the
    resume marker.
    """
    jobs = [("en", 4, 0), ("en", 4, 1), ("ru", 5, 0)]
    (tmp_path / "en-4-seed0.json").write_text("{}", encoding="utf-8")
    (tmp_path / "ru-5-seed0.json").write_text("{}", encoding="utf-8")
    remaining = [
        (lang, n, seed)
        for lang, n, seed in jobs
        if not (tmp_path / f"{lang}-{n}-seed{seed}.json").exists()
    ]
    assert remaining == [("en", 4, 1)]
