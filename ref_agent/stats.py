"""Confidence intervals and paired tests for sweep metrics.

    python -m ref_agent.stats <run>              # CIs for one arm
    python -m ref_agent.stats <run_a> <run_b>    # paired comparison

Two facts about this benchmark drive every choice below.

**Episodes are not independent.** A run is 78 languages x cells x seeds, and
episodes sharing a language share a dictionary, an orthography and a hazard
note. Resampling episodes independently would treat 915 episodes as 915
independent draws and produce intervals roughly sqrt(cells-per-language) too
narrow. So the bootstrap resamples *languages*, carrying each language's whole
block of episodes along: the cluster bootstrap. The language is the unit the
benchmark actually samples.

**Arms share cells by construction.** Every arm runs the same frozen 305-cell
mix with the same seeds, so a comparison between two arms is paired at the
episode level. Pairing removes the cell-difficulty variance, which is the
dominant term: Welsh n=7 is hard for everyone. An unpaired test on these runs
throws that away and is badly underpowered.

The p-value is a permutation test, not a t-test: eta is a ratio of sums and
per-episode regret is a bounded, heavily zero-inflated quantity, so neither is
close to normal. Permutation assumes only exchangeability under the null.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .analyze import aggregate, episode_paths, episode_records, load
from .runner import TRACES

#: Bootstrap and permutation replicates. 10,000 puts the Monte-Carlo error on a
#: 95% interval bound at well under the last digit reported, and the whole thing
#: is vectorised over precomputed per-episode arrays, so it costs milliseconds.
REPLICATES = 10_000

#: Frozen so a reported interval is reproducible from the run directory alone.
SEED = 20260824


def _resolve(name: str) -> Path:
    """Accept a run directory, a bare stamp, or an archived stamp."""
    path = Path(name)
    if path.is_dir():
        return path
    if (TRACES / name).is_dir():
        return TRACES / name
    raise SystemExit(f"no such run: {name}")


def _by_language(records: list[dict]) -> tuple[list[str], dict[str, np.ndarray]]:
    """Group episodes into per-language blocks of (got, best)."""
    blocks: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for e in records:
        blocks[e["lang"]].append((e["got"], e["best"]))
    langs = sorted(blocks)
    return langs, {k: np.array(v, dtype=float) for k, v in blocks.items()}


def _metrics(got: np.ndarray, best: np.ndarray) -> tuple[float, float, float]:
    """(eta, OPR@1bit, OPR@0) from flat per-episode arrays."""
    den = best.sum()
    regret = best - got
    return (
        got.sum() / den if den else 0.0,
        100.0 * np.mean(regret <= 1.0),
        100.0 * np.mean(regret < 1e-9),
    )


def cluster_bootstrap(records: list[dict], reps: int = REPLICATES,
                      seed: int = SEED) -> dict[str, tuple[float, float]]:
    """Percentile CIs for eta, OPR@1bit and OPR@0, resampling languages.

    Languages are drawn with replacement; a drawn language contributes all of
    its episodes. Because languages hold different numbers of episodes, each
    replicate has a different total. That variation is real and is exactly
    what the interval should reflect.
    """
    langs, blocks = _by_language(records)
    if len(langs) < 2:
        return {}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(langs), size=(reps, len(langs)))
    arrays = [blocks[k] for k in langs]
    out = np.empty((reps, 3))
    for i in range(reps):
        stacked = np.concatenate([arrays[j] for j in draws[i]])
        out[i] = _metrics(stacked[:, 0], stacked[:, 1])
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return {"eta": (lo[0], hi[0]), "opr1": (lo[1], hi[1]), "opr0": (lo[2], hi[2])}


def paired(a: list[dict], b: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Align two runs on the episodes both actually scored.

    The key is (language, length, seed), the episode identity, the same thing
    the trace filename encodes. Episodes present in only one arm are dropped,
    which matters whenever an arm has coverage holes: the comparison is then made
    on the intersection, and the intersection size must be reported alongside the
    result.
    """
    def keyed(rs):
        return {(e["lang"], e["n"], e["seed"]): e for e in rs}

    ka, kb = keyed(a), keyed(b)
    shared = sorted(set(ka) & set(kb))
    arr_a = np.array([[ka[k]["got"], ka[k]["best"]] for k in shared], dtype=float)
    arr_b = np.array([[kb[k]["got"], kb[k]["best"]] for k in shared], dtype=float)
    return arr_a, arr_b, [k[0] for k in shared]


def paired_test(a: list[dict], b: list[dict], reps: int = REPLICATES,
                seed: int = SEED) -> dict | None:
    """Paired difference in eta and OPR@1bit, with a CI and a permutation p.

    Under the null the two arms are exchangeable *within an episode*, so a
    replicate flips a coin per episode and swaps that episode's pair. The flip
    is applied per language block, not per episode, for the clustering
    reason in the module docstring: two arms that differ mainly on Welsh should
    not look significant because Welsh has many cells.
    """
    arr_a, arr_b, langs = paired(a, b)
    if len(arr_a) < 2:
        return None
    order = sorted(set(langs))
    idx = {k: i for i, k in enumerate(order)}
    lang_of = np.array([idx[k] for k in langs])

    obs_a, obs_b = _metrics(arr_a[:, 0], arr_a[:, 1]), _metrics(arr_b[:, 0], arr_b[:, 1])
    observed = tuple(x - y for x, y in zip(obs_a, obs_b))

    rng = np.random.default_rng(seed)

    # Permutation: swap whole language blocks between arms.
    flips = rng.integers(0, 2, size=(reps, len(order))).astype(bool)
    null = np.empty((reps, 3))
    for i in range(reps):
        swap = flips[i][lang_of]
        pa = np.where(swap[:, None], arr_b, arr_a)
        pb = np.where(swap[:, None], arr_a, arr_b)
        null[i] = [x - y for x, y in
                   zip(_metrics(pa[:, 0], pa[:, 1]), _metrics(pb[:, 0], pb[:, 1]))]

    # CI on the difference: cluster bootstrap over languages, both arms
    # resampled together so the pairing survives.
    blocks = [np.where(lang_of == i)[0] for i in range(len(order))]
    draws = rng.integers(0, len(order), size=(reps, len(order)))
    diffs = np.empty((reps, 3))
    for i in range(reps):
        sel = np.concatenate([blocks[j] for j in draws[i]])
        diffs[i] = [x - y for x, y in
                    zip(_metrics(arr_a[sel, 0], arr_a[sel, 1]),
                        _metrics(arr_b[sel, 0], arr_b[sel, 1]))]

    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    names = ("eta", "opr1", "opr0")
    return {
        "episodes": len(arr_a),
        "languages": len(order),
        **{names[j]: {
            "a": obs_a[j], "b": obs_b[j], "diff": observed[j],
            "ci": (lo[j], hi[j]),
            # Two-sided: how often does chance alone reach this magnitude?
            # +1 in both terms is the standard finite-sample correction; it
            # keeps p from ever being exactly 0, which no permutation test
            # can license.
            "p": (1 + np.sum(np.abs(null[:, j]) >= abs(observed[j]))) / (reps + 1),
        } for j in range(3)},
    }


#: Per-episode bits are pure replay of a frozen corpus against a frozen trace,
#: so they can be cached. Recomputing them dominates runtime, about 90 s for a
#: 305-episode run, and every pairwise comparison re-reads the same arms.
#:
#: The cache lives OUTSIDE `traces/`. It cannot live beside the traces:
#: pathlib's `glob("*.json")` matches dotfiles, unlike the `glob` module, so a
#: `.episode_bits.json` in a run directory would be picked up by `analyze.load`
#: as an episode and crash on the missing "meta" key.
CACHE_DIR = TRACES.parent / "stats_cache"


def _records(directory: Path) -> tuple[list[dict], int]:
    """Per-episode bits, cached under `ref_agent/stats_cache/`.

    The cache is keyed on the set of trace filenames, so a resumed run that
    gained episodes recomputes instead of silently reporting the old subset.
    """
    names = sorted(p.name for p in episode_paths(directory))
    cache = CACHE_DIR / f"{directory.name}.json"
    if cache.is_file():
        try:
            blob = json.loads(cache.read_text(encoding="utf-8"))
            if blob.get("traces") == names:
                return blob["records"], blob["excluded"]
        except Exception:
            pass  # a corrupt cache is a recompute, never an error
    records, excluded = episode_records(load(directory))
    CACHE_DIR.mkdir(exist_ok=True)
    cache.write_text(json.dumps(
        {"traces": names, "excluded": excluded, "records": records}), encoding="utf-8")
    return records, excluded


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="one run for CIs, two for a paired test")
    ap.add_argument("--replicates", type=int, default=REPLICATES)
    args = ap.parse_args(argv)

    if len(args.runs) > 2:
        raise SystemExit("pass one run (CIs) or two (paired comparison)")

    dirs = [_resolve(r) for r in args.runs]
    recs = [_records(d) for d in dirs]

    for d, (r, excluded) in zip(dirs, recs):
        m = aggregate(r, excluded)
        ci = cluster_bootstrap(r, args.replicates)
        print(f"\n{d.name}")
        print(f"  {m['episodes']} episodes, {len(set(e['lang'] for e in r))} languages, "
              f"coverage {m['coverage']:.1f}%")
        if not ci:
            print("  too few languages to bootstrap")
            continue
        print(f"  eta       {m['eta']:.3f}  95% CI [{ci['eta'][0]:.3f}, {ci['eta'][1]:.3f}]")
        print(f"  OPR@1bit  {m['opr1']:.1f}%  95% CI [{ci['opr1'][0]:.1f}%, {ci['opr1'][1]:.1f}%]")
        print(f"  OPR@0     {m['opr0']:.1f}%  95% CI [{ci['opr0'][0]:.1f}%, {ci['opr0'][1]:.1f}%]")

    if len(dirs) == 2:
        res = paired_test(recs[0][0], recs[1][0], args.replicates)
        if res is None:
            print("\nno shared episodes, nothing to compare")
            return 1
        print(f"\npaired: {dirs[0].name}  vs  {dirs[1].name}")
        print(f"  {res['episodes']} shared episodes across {res['languages']} languages")
        for key, label in (("eta", "eta     "), ("opr1", "OPR@1bit"), ("opr0", "OPR@0   ")):
            r = res[key]
            unit = "" if key == "eta" else "%"
            star = "" if r["ci"][0] <= 0 <= r["ci"][1] else "  *"
            print(f"  {label}  {r['a']:.3f}{unit} - {r['b']:.3f}{unit} = "
                  f"{r['diff']:+.3f}{unit}  95% CI [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]  "
                  f"p={r['p']:.4f}{star}")
        print("\n  * = 95% CI excludes zero. Intervals and p-values cluster on")
        print("    language, so they answer 'would this hold on a new sample of")
        print("    languages', not 'on more seeds of these languages'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
