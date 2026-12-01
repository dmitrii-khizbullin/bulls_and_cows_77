"""Reference policies scored on the frozen mix, exactly like a model arm.

    python -m ref_agent.anchors --policy random_consistent --seeds 3

The paper's spine is "frontier models lose to a policy that requires no
intelligence". That sentence only holds if the anchor and the models are
measured on the **same cells**: an anchor scored on a different language set
is not comparable with a frozen-mix eta and must never be quoted beside one.

Two policies:

**random_consistent**: guess a uniformly random word from the live candidate
set. Never contradicts what it has been told; does nothing else. No information
planning, no lexical knowledge beyond the answer set. This is the bar, and being
below it is the finding.

**entropy_optimal**: the greedy one-step maximiser the metric normalises by.
Its eta is 1.0 by construction, so it is really a harness self-test: a value
that is not exactly 1.000 means the scoring drifted.

**Scoring mirrors `analyze.episode_records`, deliberately and not obviously.**
`game.env.Episode` records *realised* bits, `log2(before/after)`. The metric is
defined on *expected* bits, and scoring the outcome instead puts the optimal
policy at 0.903 rather than 1.0, because even perfect play loses information to
luck. So this module drives the game itself and scores with `expected_bits`,
instead of reusing `Episode.guess`'s accounting, which would produce numbers on
the realised definition instead.

Secrets still come from `Episode`, so they are bit-identical to the ones the
models faced.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from game.baseline import expected_bits
from game.env import Episode

from .analyze import aggregate
from .runner import action_budget
from .stats import cluster_bootstrap
from .sweep import playable_cells


def _rng(lang: str, n: int, seed: int) -> np.random.Generator:
    """Seeded by episode identity, not by call order.

    So (de, 5, 0) draws the same words whether it runs first, last or alone --
    which is what lets a partial anchor run be pooled with a later one.
    """
    key = hashlib.blake2b(f"{lang}|{n}|{seed}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(key, "big"))


def best_bits(codes: np.ndarray, cand: np.ndarray, width: int,
              block: int = 4096) -> tuple[float, int]:
    """Max expected bits over the *full* action set, and the guess achieving it.

    The direct form, `max(expected_bits(codes, g, cand) for g in range(N))`,
    is what `analyze.py` uses and is O(N) Python-level calls per turn. That is
    tolerable when replaying a model's ~9 turns and is not when generating
    millions of turns here, so this computes every row's feedback histogram at
    once via an offset bincount, chunked to bound peak memory (the full
    N x |cand| slice is 318 MB at zh_char n=2).

    Returns the same value the naive form would, to floating-point noise.
    """
    n = codes.shape[0]
    size = cand.size
    top, arg = -1.0, 0
    for lo in range(0, n, block):
        sub = codes[lo:lo + block][:, cand]
        rows = sub.shape[0]
        offsets = (np.arange(rows, dtype=np.int64)[:, None] * width + sub).ravel()
        counts = np.bincount(offsets, minlength=rows * width).reshape(rows, width)
        # H = log2(size) - (1/size) * sum(c * log2 c), which keeps log2 off the
        # empty buckets without a masked `where=` (that leaves the masked lanes
        # uninitialised) and without dividing first.
        c = counts.astype(np.float64)
        logs = np.zeros_like(c)
        np.log2(c, out=logs, where=c > 0)
        ent = np.log2(size) - np.sum(c * logs, axis=1) / size
        i = int(ent.argmax())
        if ent[i] > top:
            top, arg = float(ent[i]), lo + i
    return top, arg


def play(lang: str, n: int, seed: int, policy: str) -> dict:
    """Score one episode of a reference policy on the metric's own definition."""
    episode = Episode(lang, n, seed=seed)
    codes = episode.codes
    words = episode.words
    secret = episode.tables.index[episode.secret.letters]
    budget = action_budget(len(words))
    width = int(codes.max()) + 1
    rng = _rng(lang, n, seed)

    cand = np.arange(len(words), dtype=np.intp)
    got = best = 0.0
    turns = 0
    solved = False
    while turns < budget:
        if cand.size <= 1:
            # Down to one candidate, but a real player still has to *name* it,
            # and the models were charged that turn. Scoring stops here, over
            # a singleton every guess has expected bits 0, so the turn moves
            # neither term of eta, which is why analyze.episode_records breaks
            # at the same point. Counting it is what makes `actions` and
            # `solved` mean the same thing for an anchor and for a model.
            turns += 1
            solved = bool(cand.size == 1)
            break
        top, arg = best_bits(codes, cand, width)
        pick = arg if policy == "entropy_optimal" else int(cand[rng.integers(cand.size)])
        got += expected_bits(codes, pick, cand)
        best += top
        cand = cand[codes[pick, cand] == codes[pick, secret]]
        turns += 1
        if pick == secret:
            solved = True  # named it outright; no confirming turn needed
            break

    return {"lang": lang, "n": n, "seed": seed, "got": got, "best": best,
            "actions": turns, "solved": solved}


def _job(args: tuple) -> dict | None:
    lang, n, seed, policy = args
    try:
        return play(lang, n, seed, policy)
    except Exception as exc:  # one bad cell must not lose the whole run
        print(f"  !! {lang}-{n}-seed{seed}: {type(exc).__name__}: {exc}",
              file=sys.stderr, flush=True)
        return None


def run(policy: str, seeds: int, workers: int, limit: int | None) -> list[dict]:
    cells = playable_cells()
    jobs = [(lang, n, seed, policy) for lang, n in cells for seed in range(seeds)]
    if limit:
        jobs = jobs[:limit]
    print(f"{policy}: {len(jobs)} episodes over {len(cells)} cells, "
          f"{workers} workers", flush=True)
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            if (rec := fut.result()) is not None:
                out.append(rec)
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--policy", default="random_consistent",
                    choices=["random_consistent", "entropy_optimal"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="first N episodes only, for smoke tests")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    records = run(args.policy, args.seeds, args.workers, args.limit)
    if not records:
        print("no episodes scored", file=sys.stderr)
        return 1

    m = aggregate(records)
    ci = cluster_bootstrap(records)
    print(f"\n{args.policy}: {m['episodes']} episodes, "
          f"{len({r['lang'] for r in records})} languages")
    print(f"  eta       {m['eta']:.4f}" +
          (f"   95% CI [{ci['eta'][0]:.4f}, {ci['eta'][1]:.4f}]" if ci else ""))
    print(f"  OPR@1bit  {m['opr1']:.1f}%" +
          (f"   95% CI [{ci['opr1'][0]:.1f}%, {ci['opr1'][1]:.1f}%]" if ci else ""))
    print(f"  OPR@0     {m['opr0']:.1f}%")
    print(f"  turns     mean {np.mean([r['actions'] for r in records]):.2f}")
    print(f"  solved    {sum(r['solved'] for r in records)}/{len(records)}")

    if args.out:
        args.out.write_text(json.dumps(
            {"policy": args.policy, "seeds": args.seeds,
             "metrics": m, "ci": ci, "records": records}, indent=1),
            encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
