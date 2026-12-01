"""Per-language yield table for the secret dictionary.

Runs the full extraction pipeline for every registered orthography that
`wordfreq` covers, and reports the numbers that decide the global N:
candidate pool size, Zipf frequency at each candidate cutoff, letter-tuple
collisions, and segmentation ambiguity for the digraph languages.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from wordfreq import available_languages, top_n_list, zipf_frequency

from .wordlists import ABLATIONS, ORTHOGRAPHIES, extract

# registry key -> wordfreq code (they differ where wordfreq merges languages)
WORDFREQ_CODE = {"hr": "sh", "vi_toneless": "vi"}
# no wordfreq coverage; these need kaikki / Leipzig instead
NEEDS_OTHER_SOURCE = {"cy", "ka"}

SCAN = 400_000  # tokens pulled per language before filtering
CUTOFFS = (1_000, 2_000, 5_000, 10_000)


@dataclass
class Row:
    lang: str
    code: str
    tier: str
    alphabet: int
    scanned: int
    pool: int
    collisions: int
    ambiguous: int
    zipf: dict[int, float | None]


def measure(lang: str, n: int = 5) -> Row:
    orth = ORTHOGRAPHIES[lang]
    code = WORDFREQ_CODE.get(lang, lang)
    tier = "large" if code in available_languages("large") else "small"
    raw = top_n_list(code, SCAN, wordlist="best")
    ws = extract(orth, raw, n=n)

    surfaces = list(ws.by_surface)  # insertion order == descending frequency
    zipf = {
        c: (round(zipf_frequency(surfaces[c - 1], code), 2)
           if len(surfaces) >= c else None)
        for c in CUTOFFS
    }
    ambiguous = (
        sum(orth.count_segmentations(w) > 1 for w in surfaces)
        if orth.digraphs
        else 0
    )
    return Row(
        lang=lang,
        code=code,
        tier=tier,
        alphabet=len(orth.alphabet),
        scanned=len(raw),
        pool=len(ws),
        collisions=sum(len(v) - 1 for v in ws.collisions.values()),
        ambiguous=ambiguous,
        zipf=zipf,
    )


def main(n: int = 5) -> None:
    langs = [
        k for k in ORTHOGRAPHIES if k not in NEEDS_OTHER_SOURCE | ABLATIONS
    ]
    rows = [measure(k, n) for k in langs]
    rows.sort(key=lambda r: -r.pool)

    head = (
        f"{'lang':5} {'wf':5} {'tier':6} {'|A|':>4} "
        f"{'scanned':>8} {'pool':>7} {'coll':>5} {'ambig':>6}"
    )
    head += "".join(f"{'z@' + str(c // 1000) + 'k':>7}" for c in CUTOFFS)
    print(f"\n=== n={n}, distinct letters, source=wordfreq ===")
    print(head)
    print("-" * len(head))
    for r in rows:
        line = (
            f"{r.lang:5} {r.code:5} {r.tier:6} {r.alphabet:4d} {r.scanned:8d} "
            f"{r.pool:7d} {r.collisions:5d} {r.ambiguous:6d}"
        )
        line += "".join(
            f"{('  --  ' if r.zipf[c] is None else f'{r.zipf[c]:6.2f}'):>7}"
            for c in CUTOFFS
        )
        print(line)

    floor = min(rows, key=lambda r: r.pool)
    print(f"\nbinding constraint: {floor.lang} at {floor.pool} words")
    for c in CUTOFFS:
        ok = sum(r.pool >= c for r in rows)
        print(f"  N={c:>6}: {ok}/{len(rows)} languages reach it")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
