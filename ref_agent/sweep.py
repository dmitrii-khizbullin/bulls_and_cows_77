"""Sweep the reference agent across every playable (language, word length).

    python -m ref_agent.sweep                 # every language and length
    python -m ref_agent.sweep --langs ru en   # a subset
    python -m ref_agent.sweep --seeds 3       # three episodes per cell

Writes traces/<UTC stamp>/ containing one JSON per episode plus summary.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from game.compose import SANE_MIN
from game.dictionary import secret_dictionary
from game.paths import DICT
from game.wordlists import ABLATIONS

from .agent import AgentConfig, LLMAgent
from .runner import EpisodeResult, action_budget, play_episode, run_dir, write_trace

PRINT_LOCK = threading.Lock()


def playable_cells(
    langs: list[str] | None = None, *, min_size: int = SANE_MIN
) -> list[tuple[str, int]]:
    """Every (lang, n) whose noun dictionary is big enough to be a real game.

    Default is the specification's playable threshold. Below it the dictionary
    is exotic residue instead of vocabulary: Vietnamese n=7 has five words,
    one of which is `vietsub`; Arabic n=8 has ten, including `بروفانسي`
    (Provençal). Sweeping those measures the tail of the corpus, not the model.
    """
    available = sorted({p.stem.rsplit("-", 1)[0] for p in DICT.glob("*.tsv")})
    chosen = langs or [lang for lang in available if lang not in ABLATIONS]
    cells = []
    for lang in chosen:
        for n in range(2, 9):
            try:
                if len(secret_dictionary(lang, n)) >= min_size:
                    cells.append((lang, n))
            except FileNotFoundError:
                continue
    return cells


def build_jobs(
    cells: list[tuple[str, int]],
    seeds: int,
    directory: Path,
    *,
    shuffle_seed: int | None,
) -> list[tuple[str, int, int]]:
    """Expand cells into episodes, shuffle them, and drop what is already done.

    The order is randomised unless `shuffle_seed` is None. A sweep is routinely
    cut short. The scheduler kills the vLLM job at its wall clock, the backend
    dies, the run is interrupted, and in corpus order the survivors are the
    alphabetically-first languages. The 2026-08-24 trials lost every Arabic,
    CJK and Devanagari cell exactly that way and measured only Latin and
    Cyrillic. Shuffling makes whatever fraction completes an unbiased sample of
    the grid, so a partial run is still worth reading.

    The shuffle is seeded, so a resume reproduces the same order and the
    already-finished episodes really are a prefix of it.

    Resume: skip episodes whose trace already exists. The trace filename is the
    episode identity (see runner.write_trace), so its presence is the resume
    marker, and a resumed sweep neither re-runs nor overwrites finished work.
    """
    jobs = [(lang, n, seed) for lang, n in cells for seed in range(seeds)]
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(jobs)

    before = len(jobs)
    jobs = [
        (lang, n, seed)
        for lang, n, seed in jobs
        if not (directory / f"{lang}-{n}-seed{seed}.json").exists()
    ]
    if before != len(jobs):
        print(f"resuming: {before - len(jobs)} episodes already on disk, "
              f"{len(jobs)} to run", flush=True)
    return jobs


def describe_run(config, args, cells, jobs, directory) -> None:
    """One-line banner naming every setting that changes what a run measures."""
    order = "corpus" if args.no_shuffle else f"shuffled(seed={args.shuffle_seed})"
    print(
        f"model={config.model}  cells={len(cells)}  episodes={len(jobs)}  "
        f"order={order}  "
        f"hazard_note={config.hazard_note} scaffold={config.scaffold} "
        f"reasoning={config.reasoning_effort or 'default'} "
        f"max_tokens={config.max_tokens}",
        flush=True,
    )
    if args.persistence:
        print(
            f"persistence ON: retries={config.retries} "
            f"backoff_cap={config.backoff_cap:.0f}s, action-less episodes are "
            "not recorded (a resume retries them). NEVER use on a paid API.",
            flush=True,
        )
    print(f"traces -> {directory}", flush=True)


def write_manifest(config, args, cells, directory) -> None:
    """Record what this run IS, next to the traces it produces.

    A directory name is free text typed at launch, so on its own it cannot answer
    "are these two directories the same arm?" without parsing episode metas. The
    manifest states the arm explicitly: model, reasoning effort, token cap, seeds,
    cells and shuffle seed.

    Written on every start, including a resume, and appended instead of
    overwritten, so a resume under changed settings leaves both records visible.
    """
    entry = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_tokens": config.max_tokens,
        "max_actions": args.max_actions,
        "hazard_note": config.hazard_note,
        "scaffold": config.scaffold,
        "seeds": args.seeds,
        "cells": len(cells),
        "shuffle_seed": None if args.no_shuffle else args.shuffle_seed,
        "min_size": args.min_size,
        "langs": args.langs,
        "persistence": args.persistence,
        "concurrency": args.concurrency,
        "label": args.label,
        "resumed_from_on_disk": len(list(directory.glob("*-*-seed*.json"))),
    }
    path = directory / "run.json"
    records = []
    if path.is_file():
        try:
            records = json.loads(path.read_text())
        except json.JSONDecodeError:
            records = []
    records.append(entry)
    path.write_text(json.dumps(records, indent=2) + "\n")
    print(f"manifest -> {path} ({len(records)} start(s) recorded)", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """CLI surface. Split out of main() to keep that function readable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langs", nargs="*", default=None)
    parser.add_argument("--seeds", type=int, default=1, help="episodes per cell")
    parser.add_argument(
        "--min-size", type=int, default=SANE_MIN,
        help="skip cells whose dictionary is smaller than this",
    )
    parser.add_argument("--model", default=AgentConfig.model)
    parser.add_argument(
        "--max-actions", type=int, default=None,
        help="fixed budget for every cell; default scales with log2(|A|)",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=AgentConfig.max_tokens,
        help=(
            "per-call output ceiling. The default 32000 suits every model "
            "measured so far except the most verbose: a model that spends the "
            "whole allowance reasoning returns empty content with "
            "finish_reason=length, which the harness scores as a harness error, "
            "not a guess. Raise it PER RUN, never globally: the cap is "
            "part of a run's identity, and changing it changes what an arm "
            "measures. You are billed for tokens generated, not for the ceiling."
        ),
    )
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument(
        "--reasoning-effort", default=None,
        choices=["none", "low", "medium", "high"],
        help="reasoning budget; omit to use the deployment default",
    )
    parser.add_argument(
        "--scaffold", action="store_true",
        help="falsification arm: spell out the deduction procedure in the prompt",
    )
    parser.add_argument(
        "--no-hazard-note", action="store_true",
        help="ablation arm: omit the digraph/tone explanation from the prompt",
    )
    parser.add_argument(
        "--persistence", action="store_true",
        help=(
            "survive a backend that comes and goes. Raises the per-turn retry "
            "budget to ~15 min (retries=20, backoff_cap=120s, against the "
            "default ~1 min) and does NOT write a trace for an episode that "
            "died before taking a single action, so a resume retries it "
            "instead of skipping it forever. "
            "USE ON A SELF-HOSTED BACKEND, NEVER ON A PAID API: on a metered endpoint "
            "the same "
            "settings turn a real outage into 20 billed retries per turn."
        ),
    )
    parser.add_argument(
        "--shuffle-seed", type=int, default=20260825,
        help=(
            "seed for the deterministic (lang, n, seed) shuffle. The order is "
            "randomised BY DEFAULT so that a sweep killed part-way through (by "
            "a Slurm wall clock, a dead backend, a Ctrl-C) leaves an unbiased "
            "sample, not 'every English cell and nothing else'. Fixing "
            "the seed keeps the order reproducible across resumes."
        ),
    )
    parser.add_argument(
        "--no-shuffle", action="store_true",
        help="run cells in corpus order (lang, then n). Biases partial runs.",
    )
    parser.add_argument("--stamp", default=None, help="reuse an existing run dir")
    parser.add_argument(
        "--label", default=None,
        help="suffix appended to the timestamped run directory, e.g. gpt55",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    config = AgentConfig(
        model=args.model,
        max_actions=args.max_actions or 0,
        max_tokens=args.max_tokens,
        hazard_note=not args.no_hazard_note,
        scaffold=args.scaffold,
        reasoning_effort=args.reasoning_effort,
        # ~15 min expected tolerance per turn, against the 1 min default. Sized
        # from measured vLLM reload times: a replica takes 7-11 min from job
        # start to registering with the router, so a shorter budget guarantees
        # the sweep dies in the handover between array tasks.
        **({"retries": 20, "backoff_cap": 120.0} if args.persistence else {}),
    )
    agent = LLMAgent(config=config)
    cells = playable_cells(args.langs, min_size=args.min_size)
    directory = run_dir(args.stamp, args.label)
    jobs = build_jobs(
        cells, args.seeds, directory,
        shuffle_seed=None if args.no_shuffle else args.shuffle_seed,
    )

    describe_run(config, args, cells, jobs, directory)
    write_manifest(config, args, cells, directory)

    done = 0
    results: list[EpisodeResult] = []
    summary_path = directory / "summary.jsonl"

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {
            pool.submit(
                play_episode, lang, n, seed, agent,
                config=replace(
                    config,
                    max_actions=args.max_actions
                    or action_budget(len(secret_dictionary(lang, n))),
                ),
            ): (lang, n, seed)
            for lang, n, seed in jobs
        }
        for future in as_completed(futures):
            lang, n, seed = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                with PRINT_LOCK:
                    print(f"  !! {lang}-{n} seed{seed}: {type(exc).__name__}: {exc}")
                continue
            results.append(result)

            # Under --persistence, an episode that never took an action is a
            # backend outage, not a measurement. Writing its trace would create
            # a resume marker (build_jobs skips any episode whose file exists),
            # so the cell would be skipped forever and the run would look
            # complete while holding a silent hole.
            crashed = args.persistence and result.actions == 0 and result.error
            if crashed:
                with PRINT_LOCK:
                    print(f"  .. {result.lang}-{result.n} seed{result.seed} "
                          f"no actions ({str(result.error)[:60]}), not recorded, "
                          f"will retry on resume")
                continue

            write_trace(result, directory)
            with summary_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.summary(), ensure_ascii=False) + "\n")
            done += 1
            with PRINT_LOCK:
                mark = "solved" if result.solved else "unsolved"
                print(
                    f"  [{done:>3}/{len(jobs)}] {result.lang}-{result.n} "
                    f"{mark:8} actions={result.actions:2d} "
                    f"regret={result.total_regret:6.2f} "
                    f"rejected={result.rejections}",
                    flush=True,
                )

    solved = sum(r.solved for r in results)
    print(f"\n{solved}/{len(results)} solved")
    print(f"summary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
