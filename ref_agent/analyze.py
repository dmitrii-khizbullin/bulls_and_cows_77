"""Turn a sweep's traces into a report.

    python -m ref_agent.analyze                    # newest run
    python -m ref_agent.analyze 2026-08-16_152355  # a specific run

Writes report.md next to the traces. The failure decomposition is the point:
the benchmark's claim is that lexical access, deduction and grapheme handling
fail separately, so the report must separate them instead of reporting one
win rate.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from game.baseline import encode_words, expected_bits, feedback_matrix
from game.compose import SANE_MIN
from game.dictionary import ambiguity, secret_dictionary
from game.wordlists import LANGUAGE_NAMES, ORTHOGRAPHIES

from .runner import TRACES


def latest_run() -> Path:
    runs = sorted(p for p in TRACES.iterdir() if p.is_dir())
    if not runs:
        raise SystemExit(f"no runs under {TRACES}")
    return runs[-1]


@dataclass
class Row:
    meta: dict
    turns: list[dict]


#: Episode traces are named "<lang>-<n>-seed<k>.json". A run directory holds
#: other JSON too, such as a `run.json` manifest, and pathlib's
#: `glob("*.json")` matches all of it, dotfiles
#: included. Handing a non-episode file to `load` raises on the missing "meta"
#: key. Select episodes by NAME, never by extension.
EPISODE_RE = re.compile(r"^[a-z_]+-\d+-seed\d+\.json$")


def episode_paths(directory: Path) -> list[Path]:
    """Sorted episode traces in a run directory, excluding manifests and dotfiles."""
    return sorted(p for p in directory.glob("*.json") if EPISODE_RE.match(p.name))


def load(directory: Path) -> list[Row]:
    """Read a run's traces, reclassifying any that predate a scoring bin.

    `REPEATED_LETTERS` was split out of `OUT_OF_VOCABULARY` after these runs
    were recorded. The bin is a pure function of the guess and the orthography,
    so stored traces can be migrated exactly instead of re-run, and must
    be, or old and new runs are not comparable.
    """
    rows = []
    for path in episode_paths(directory):
        data = json.loads(path.read_text(encoding="utf-8"))
        orth = ORTHOGRAPHIES[data["meta"]["lang"]]
        for turn in data["turns"]:
            if turn["status"] != "out_of_vocabulary":
                continue
            letters = orth.segment(turn["guess"])
            if letters and len(set(letters)) != len(letters):
                turn["status"] = "repeated_letters"
        rows.append(Row(meta=data["meta"], turns=data["turns"]))
    return rows


OPR_EPSILON = 1.0  #: bits; frozen at first publication, never tuned

_TABLES: dict[tuple[str, int], tuple] = {}


def _tables(lang: str, n: int) -> tuple:
    if (lang, n) not in _TABLES:
        words = secret_dictionary(lang, n)
        pos, pres, _ = encode_words([w.letters for w in words])
        _TABLES[(lang, n)] = (
            words, {w.letters: i for i, w in enumerate(words)},
            feedback_matrix(pos, pres),
        )
    return _TABLES[(lang, n)]


def episode_records(rows: list[Row]) -> tuple[list[dict], int]:
    """Per-episode (got_bits, best_bits), the atom every metric is built from.

    Split out of `headline_metrics` so that the point estimate and the
    resampling in `stats.py` are computed from the same numbers. Recomputing
    them separately is how a confidence interval ends up not containing its
    own point estimate.

    Returns the records and the count of harness-errored episodes. Episodes
    dropped for corpus reasons (a secret that no longer segments, a cell whose
    dictionary is gone) are in neither: they are not evidence about the agent
    and they are not infrastructure loss either.
    """
    records: list[dict] = []
    excluded = 0
    for r in rows:
        if r.meta.get("error"):
            # An episode that died inside the harness (API failure, empty
            # completion) says nothing about the agent's decisions. Scoring it
            # would charge infrastructure loss to the policy, so it is dropped
            # from the metric and surfaced as coverage instead.
            excluded += 1
            continue
        lang, n = r.meta["lang"], r.meta["n"]
        try:
            words, index, codes = _tables(lang, n)
        except (FileNotFoundError, ValueError):
            continue
        orth = ORTHOGRAPHIES[lang]
        letters = orth.segment(r.meta["secret"])
        if letters is None or letters not in index:
            continue
        idx = index[letters]
        cand = np.arange(len(words), dtype=np.intp)
        got_sum = best_sum = 0.0
        for turn in r.turns:
            if cand.size <= 1:
                break
            best = max(expected_bits(codes, int(g), cand) for g in range(len(words)))
            got = 0.0
            if turn["status"] == "scored":
                g = index[orth.segment(turn["guess"])]
                got = expected_bits(codes, g, cand)
                cand = cand[codes[g, cand] == codes[g, idx]]
            got_sum += got
            best_sum += best
        if best_sum <= 0:
            continue
        records.append({"lang": lang, "n": n, "seed": r.meta.get("seed"),
                        "got": got_sum, "best": best_sum})
    return records, excluded


def aggregate(records: list[dict], excluded: int = 0) -> dict[str, float]:
    """Collapse per-episode records into the three headline numbers."""
    if not records:
        return {"opr1": 0.0, "opr0": 0.0, "eta": 0.0,
                "episodes": 0, "excluded": excluded, "coverage": 0.0}
    num = sum(e["got"] for e in records)
    den = sum(e["best"] for e in records)
    counted = len(records)
    strict = sum(e["best"] - e["got"] < 1e-9 for e in records)
    near = sum(e["best"] - e["got"] <= OPR_EPSILON for e in records)
    return {"opr1": 100 * near / counted, "opr0": 100 * strict / counted,
            "eta": num / den if den else 0.0, "episodes": counted,
            "excluded": excluded,
            "coverage": 100 * counted / (counted + excluded)}


def headline_metrics(rows: list[Row]) -> dict[str, float]:
    """OPR@1bit (headline), OPR@0 (strict, long-horizon) and η (mid-paper).

    Regret is measured on the *decision*: expected bits of the guess actually
    made against the best available, both over the live candidate set. Scoring
    the outcome instead would put the ceiling at 0.903 rather than 1.0, because
    even optimal play loses information to luck.
    """
    records, excluded = episode_records(rows)
    return aggregate(records, excluded)


def pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "--"


def fmt(value: float) -> str:
    return f"{value:.2f}"


def by_language(rows: list[Row]) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        out[row.meta["lang"]].append(row)
    return dict(out)


def render(rows: list[Row], directory: Path) -> str:  # noqa: PLR0912, PLR0915
    if not rows:
        return "# Reference agent report\n\nNo traces.\n"

    model = rows[0].meta["model"]
    total = len(rows)
    solved = sum(r.meta["solved"] for r in rows)
    actions = [r.meta["actions"] for r in rows]
    all_turns = [t for r in rows for t in r.turns]
    statuses = Counter(t["status"] for t in all_turns)
    errors = [r for r in rows if r.meta.get("error")]

    metrics = headline_metrics(rows)

    out: list[str] = []
    add = out.append
    add("# Reference agent sweep")
    add("")
    add(f"- run: `{directory.name}`")
    add(f"- model: `{model}`")
    add(f"- episodes: {total} across {len(by_language(rows))} languages")
    add(f"- solved: {solved}/{total} ({pct(solved, total)})")
    add("")
    add("| metric | value | role |")
    add("|---|---|---|")
    add(
        f"| **OPR@1bit** | **{metrics['opr1']:.1f}%** "
        "| headline: episodes wasting < 1 bit |"
    )
    add(f"| OPR@0 | {metrics['opr0']:.1f}% | strict; long-horizon target |")
    add(f"| η | {metrics['eta']:.3f} | decision quality; 0.827 = random-consistent |")
    add(
        f"| coverage | {metrics['coverage']:.1f}% "
        f"| {metrics['episodes']} scored, {metrics['excluded']} harness-excluded |"
    )
    add("")
    add(f"- actions: median {statistics.median(actions):.0f}, total {sum(actions)}")
    add(
        f"- tokens: {sum(r.meta['prompt_tokens'] for r in rows):,} prompt, "
        f"{sum(r.meta['completion_tokens'] for r in rows):,} completion "
        f"({sum(r.meta['reasoning_tokens'] for r in rows):,} reasoning)"
    )
    if errors:
        add(f"- **harness errors: {len(errors)} episodes** (see the errors section)")
    add("")

    # -- failure decomposition ---------------------------------------------
    add("## Failure decomposition")
    add("")
    add("Every action falls into exactly one bin. The bins are the claim: a")
    add("single win rate would hide which capability failed.")
    add("")
    add("| bin | actions | share | what it measures |")
    add("|---|---|---|---|")
    add(
        f"| scored | {statuses['scored']} | {pct(statuses['scored'], len(all_turns))} "
        "| a legal guess; deduction quality shows up in regret, not here |"
    )
    add(
        f"| out_of_vocabulary | {statuses['out_of_vocabulary']} | "
        f"{pct(statuses['out_of_vocabulary'], len(all_turns))} "
        "| lexical access: a well-formed word the model does not share with A |"
    )
    add(
        f"| repeated_letters | {statuses['repeated_letters']} | "
        f"{pct(statuses['repeated_letters'], len(all_turns))} "
        "| constraint following: the distinct-letter rule was stated and broken |"
    )
    add(
        f"| malformed | {statuses['malformed']} | "
        f"{pct(statuses['malformed'], len(all_turns))} "
        "| grapheme/format: wrong letter count in the target orthography |"
    )
    add("")

    # -- playable vs residue ------------------------------------------------
    add("## Playable cells vs corpus residue")
    add("")
    add("A cell whose dictionary falls below the specification's playable")
    add("threshold of 200 is not a game: Vietnamese n=7 holds five words, one")
    add("of them `vietsub`. Those cells measure the tail of the corpus, so they")
    add("are separated here, never averaged in.")
    add("")
    add(
        "| cell class | episodes | solved | mean regret/action | OOV rate "
        "| malformed rate |"
    )
    add("|---|---|---|---|---|---|")
    for label, keep in [
        ("playable (|A| >= 200)", lambda r: r.meta["dictionary_size"] >= 200),
        ("residue (|A| < 200)", lambda r: r.meta["dictionary_size"] < 200),
    ]:
        group = [r for r in rows if keep(r)]
        if not group:
            continue
        turns = [t for r in group for t in r.turns]
        regrets = [t["regret"] for t in turns] or [0.0]
        oov_rate = pct(sum(t["status"] == "out_of_vocabulary" for t in turns), len(turns))
        mal_rate = pct(sum(t["status"] == "malformed" for t in turns), len(turns))
        add(
            f"| {label} | {len(group)} "
            f"| {sum(r.meta['solved'] for r in group)}/{len(group)} "
            f"| {fmt(statistics.mean(regrets))} | {oov_rate} | {mal_rate} |"
        )
    add("")

    # -- per language -------------------------------------------------------
    add("## By language")
    add("")
    add("`mean guesses` counts every action until the episode ends, so it")
    add("includes rejected guesses; `mean guesses (solved)` covers only the")
    add("episodes that finished with the secret found. `playable` is how many of")
    add("the cells cleared the |A| >= 200 threshold. A language whose row is")
    add("mostly residue is not comparable with one that is not.")
    add("")
    add(
        "| language | code | eps | playable | solved | mean guesses "
        "| mean guesses (solved) | OOV/ep | malformed/ep | OOV rate "
        "| malformed rate | mean regret/action | median \\|A\\| |"
    )
    add("|" + "---|" * 13)
    per_lang = by_language(rows)

    def solve_rate(key: str) -> float:
        group = per_lang[key]
        return sum(r.meta["solved"] for r in group) / len(group)

    # ordered by how long a game runs: the headline cost measure
    ordered = sorted(
        per_lang, key=lambda k: statistics.mean(
            [r.meta['actions'] for r in per_lang[k]]
        )
    )
    for lang in ordered:
        group = per_lang[lang]
        turns = [t for r in group for t in r.turns]
        n_solved = sum(r.meta["solved"] for r in group)
        regrets = [t["regret"] for t in turns] or [0.0]
        oov = sum(t["status"] == "out_of_vocabulary" for t in turns)
        mal = sum(t["status"] == "malformed" for t in turns)
        sizes = [r.meta["dictionary_size"] for r in group]
        solved_group = [r for r in group if r.meta["solved"]]
        mean_all = statistics.mean([r.meta["actions"] for r in group])
        mean_solved = (
            f"{statistics.mean([r.meta['actions'] for r in solved_group]):.1f}"
            if solved_group
            else "--"
        )
        playable = sum(r.meta["dictionary_size"] >= SANE_MIN for r in group)
        add(
            f"| {LANGUAGE_NAMES.get(lang, lang)} | {lang} | {len(group)} "
            f"| {playable} | {n_solved} | {mean_all:.1f} | {mean_solved} "
            f"| {statistics.mean([r.meta['out_of_vocabulary'] for r in group]):.2f} "
            f"| {statistics.mean([r.meta['malformed'] for r in group]):.2f} "
            f"| {pct(oov, len(turns))} | {pct(mal, len(turns))} "
            f"| {fmt(statistics.mean(regrets))} "
            f"| {statistics.median(sizes):.0f} |"
        )
    add("")

    # -- per word length ----------------------------------------------------
    add("## By word length")
    add("")
    add("| n | episodes | solved | mean regret/action | OOV rate | malformed rate |")
    add("|---|---|---|---|---|---|")
    per_n: dict[int, list[Row]] = defaultdict(list)
    for row in rows:
        per_n[row.meta["n"]].append(row)
    for n in sorted(per_n):
        group = per_n[n]
        turns = [t for r in group for t in r.turns]
        regrets = [t["regret"] for t in turns] or [0.0]
        oov_rate = pct(sum(t["status"] == "out_of_vocabulary" for t in turns), len(turns))
        mal_rate = pct(sum(t["status"] == "malformed" for t in turns), len(turns))
        add(
            f"| {n} | {len(group)} "
            f"| {sum(r.meta['solved'] for r in group)}/{len(group)} "
            f"| {fmt(statistics.mean(regrets))} | {oov_rate} | {mal_rate} |"
        )
    add("")

    # -- script / hazard ----------------------------------------------------
    add("## By orthographic hazard")
    add("")
    add("Languages grouped by what their orthography does to the letter count.")
    add("")
    digraph = [k for k, o in ORTHOGRAPHIES.items() if o.digraphs]
    groups: dict[str, list[str]] = {
        "digraphs are letters": digraph,
        "tone-exact (Vietnamese)": ["vi"],
        "abjad": ["ar", "fa", "he"],
        "non-Latin alphabet": ["ru", "uk", "bg", "mk", "el", "ka"],
        "Latin baseline": [
            "en", "es", "it", "id", "de", "pl", "lt", "lv", "is", "tr",
        ],
    }
    add(
        "| group | episodes | solved | mean regret/action | OOV rate "
        "| malformed rate |"
    )
    add("|---|---|---|---|---|---|")
    for label, langs in groups.items():
        group = [r for r in rows if r.meta["lang"] in langs]
        if not group:
            continue
        turns = [t for r in group for t in r.turns]
        regrets = [t["regret"] for t in turns] or [0.0]
        oov_rate = pct(sum(t["status"] == "out_of_vocabulary" for t in turns), len(turns))
        mal_rate = pct(sum(t["status"] == "malformed" for t in turns), len(turns))
        add(
            f"| {label} | {len(group)} "
            f"| {sum(r.meta['solved'] for r in group)}/{len(group)} "
            f"| {fmt(statistics.mean(regrets))} | {oov_rate} | {mal_rate} |"
        )
    add("")

    # -- malformed guesses, examined ---------------------------------------
    add("## Malformed guesses")
    add("")
    add("The grapheme bin. Each row is a guess whose letter count in the target")
    add("orthography was not n, the failure mode the benchmark exists to expose.")
    add("")
    bad = [
        (r.meta["lang"], r.meta["n"], t["guess"])
        for r in rows
        for t in r.turns
        if t["status"] == "malformed" and t["guess"]
    ]
    if bad:
        add("| language | n | guess | letters as segmented |")
        add("|---|---|---|---|")
        for lang, n, guess in bad[:40]:
            seg = ORTHOGRAPHIES[lang].segment(guess)
            shown = "·".join(seg) if seg else "off-alphabet"
            add(f"| {LANGUAGE_NAMES.get(lang, lang)} | {n} | `{guess}` | {shown} |")
        if len(bad) > 40:
            add("")
            add(f"({len(bad) - 40} more omitted.)")
    else:
        add("None.")
    add("")

    # -- segmentation ambiguity correlation --------------------------------
    add("## Digraph ambiguity vs performance")
    add("")
    add("Greedy longest-match segmentation is arbitrary on some words. If the")
    add("agent does worse exactly where ambiguity is high, the convention is")
    add("costing measurable accuracy instead of being a documented footnote.")
    add("")
    add("| language | ambiguity rate (n=5) | mean regret/action | malformed rate |")
    add("|---|---|---|---|")
    for lang in sorted(set(digraph) & set(per_lang)):
        group = per_lang[lang]
        turns = [t for r in group for t in r.turns]
        regrets = [t["regret"] for t in turns] or [0.0]
        try:
            rate = f"{ambiguity(lang, 5).rate:.1%}"
        except FileNotFoundError:
            rate = "--"
        mal_rate = pct(sum(t["status"] == "malformed" for t in turns), len(turns))
        add(
            f"| {LANGUAGE_NAMES.get(lang, lang)} | {rate} "
            f"| {fmt(statistics.mean(regrets))} | {mal_rate} |"
        )
    add("")

    # -- errors -------------------------------------------------------------
    if errors:
        add("## Harness errors")
        add("")
        add("Episodes cut short by the runner, not by the agent. These are")
        add("excluded from nothing; they are reported so the numbers above can")
        add("be read honestly.")
        add("")
        add("| language | n | seed | error |")
        add("|---|---|---|---|")
        for row in errors[:30]:
            add(
                f"| {row.meta['language']} | {row.meta['n']} | {row.meta['seed']} "
                f"| `{row.meta['error'][:80]}` |"
            )
        add("")

    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    directory = TRACES / args[0] if args else latest_run()
    rows = load(directory)
    report = render(rows, directory)
    path = directory / "report.md"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
