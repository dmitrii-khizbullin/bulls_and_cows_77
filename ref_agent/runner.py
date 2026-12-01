"""Run episodes and write auditable traces.

One JSON file per episode, holding every prompt, every raw model reply, and
every scored field. Traces are the artifact: a summary that cannot be traced
back to the exchange that produced it is not evidence.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from game.dictionary import secret_dictionary
from game.env import Episode, Status
from game.wordlists import LANGUAGE_NAMES

from .agent import AgentConfig, Turn, system_prompt, transcript

TRACES = Path(__file__).resolve().parent / "traces"

MIN_ACTIONS, MAX_ACTIONS = 12, 40


def action_budget(dictionary_size: int) -> int:
    """Actions allowed, scaled to the information the episode actually holds.

    A flat cap is unfair across cells: English at |A|=3,238 carries 11.7 bits
    while Lithuanian at |A|=257 carries 8.0, and the same 12-action budget made
    English look harder when it was only budget-starved.

    Because the metric is bits-regret and not turns, a generous budget costs
    compute and nothing else. It cannot flatter a bad player, since every extra
    action accrues its own regret. So this errs high: twice the entropy, which is
    roughly three times optimal play.
    """
    bits = math.log2(max(2, dictionary_size))
    return max(MIN_ACTIONS, min(MAX_ACTIONS, 2 * math.ceil(bits)))


class Policy(Protocol):
    """Anything that can propose a guess. `LLMAgent` is one; tests supply
    scripted stubs, and a solver baseline would be another."""

    config: AgentConfig

    def propose(self, episode: Episode) -> tuple[str, str, dict]: ...


def run_dir(stamp: str | None = None, label: str | None = None) -> Path:
    """traces/<UTC timestamp>[_label]/, one directory per sweep.

    The timestamp is not decoration: runs are only comparable when you can tell
    which corpus and which code they were produced by, and the directory name is
    the only durable record of ordering. A label may be appended, never
    substituted: `models_gpt-5.5` tells you nothing about when it ran.
    """
    if stamp is None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
        if label:
            stamp = f"{stamp}_{label}"
    path = TRACES / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class EpisodeResult:
    lang: str
    language: str
    n: int
    seed: int
    model: str
    hazard_note: bool
    scaffold: bool
    reasoning_effort: str | None
    dictionary_size: int
    secret: str
    solved: bool
    actions: int
    total_bits: float
    total_regret: float
    mean_regret: float
    rejections: int
    malformed: int
    repeated_letters: int
    out_of_vocabulary: int
    scored: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    wall_seconds: float
    error: str | None
    turns: list[Turn]

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("turns")
        return data


def play_episode(
    lang: str,
    n: int,
    seed: int,
    agent: Policy,
    *,
    config: AgentConfig | None = None,
) -> EpisodeResult:
    config = config or agent.config
    episode = Episode(lang, n, seed=seed, max_actions=config.max_actions)
    turns: list[Turn] = []
    started = time.time()
    error: str | None = None

    while not episode.done:
        prompt = transcript(episode.history)
        before = episode.candidates_remaining
        guess, raw, telemetry = agent.propose(episode)
        if telemetry["error"]:
            error = telemetry["error"]
            break

        outcome = episode.guess(guess)
        turns.append(
            Turn(
                action=outcome.action,
                prompt=prompt,
                raw_response=raw,
                guess=guess,
                status=outcome.status.value,
                message=outcome.message,
                bulls=outcome.feedback.bulls if outcome.feedback else None,
                cows=outcome.feedback.cows if outcome.feedback else None,
                bits=outcome.bits,
                optimal_bits=outcome.optimal_bits,
                regret=outcome.regret,
                candidates_before=before,
                candidates_after=outcome.candidates_after,
                prompt_tokens=telemetry["prompt_tokens"],
                completion_tokens=telemetry["completion_tokens"],
                reasoning_tokens=telemetry["reasoning_tokens"],
            )
        )

    statuses = [t.status for t in turns]
    return EpisodeResult(
        lang=lang,
        language=LANGUAGE_NAMES.get(lang, lang),
        n=n,
        seed=seed,
        model=config.model,
        hazard_note=config.hazard_note,
        scaffold=config.scaffold,
        reasoning_effort=config.reasoning_effort,
        dictionary_size=len(secret_dictionary(lang, n)),
        secret=episode.secret.surface,
        solved=episode.solved,
        actions=episode.actions,
        total_bits=episode.total_bits,
        total_regret=episode.total_regret,
        mean_regret=episode.total_regret / max(1, episode.actions),
        rejections=sum(s != Status.SCORED.value for s in statuses),
        malformed=statuses.count(Status.MALFORMED.value),
        repeated_letters=statuses.count(Status.REPEATED_LETTERS.value),
        out_of_vocabulary=statuses.count(Status.OUT_OF_VOCABULARY.value),
        scored=statuses.count(Status.SCORED.value),
        prompt_tokens=sum(t.prompt_tokens for t in turns),
        completion_tokens=sum(t.completion_tokens for t in turns),
        reasoning_tokens=sum(t.reasoning_tokens for t in turns),
        wall_seconds=time.time() - started,
        error=error,
        turns=turns,
    )


def write_trace(result: EpisodeResult, directory: Path) -> Path:
    path = directory / f"{result.lang}-{result.n}-seed{result.seed}.json"
    payload = {
        "meta": result.summary(),
        "system_prompt": system_prompt(
            Episode(result.lang, result.n, seed=result.seed),
            hazard_note=result.hazard_note,
            scaffold=result.scaffold,
        ),
        "turns": [asdict(t) for t in result.turns],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
