"""Materialize the per-language candidate pool.

A *pool* is every surface form that survives segmentation + length + distinct-
letter filtering, in descending frequency order, with its Zipf value attached.
The pool is decision-free: choosing the global N and cutting the pool down to
the secret dictionary A is a separate, deliberate step (see `cut.py`).

Output: pools/<lang>-<n>.tsv, columns `rank  zipf  surface  letters`.
"""

from __future__ import annotations

import sys

from wordfreq import available_languages, top_n_list, zipf_frequency

from .paths import POOLS
from .report import ABLATIONS, NEEDS_OTHER_SOURCE, SCAN, WORDFREQ_CODE
from .wordlists import ORTHOGRAPHIES, extract


def build(lang: str, n: int) -> int:
    orth = ORTHOGRAPHIES[lang]
    code = WORDFREQ_CODE.get(lang, lang)
    ws = extract(orth, top_n_list(code, SCAN, wordlist="best"), n=n)

    POOLS.mkdir(exist_ok=True)
    out = POOLS / f"{lang}-{n}.tsv"
    with out.open("w", encoding="utf-8") as fh:
        fh.write("rank\tzipf\tsurface\tletters\n")
        for rank, (surface, letters) in enumerate(ws.by_surface.items(), 1):
            z = zipf_frequency(surface, code)
            fh.write(f"{rank}\t{z:.2f}\t{surface}\t{' '.join(letters)}\n")
    return len(ws)


def main(n: int = 5) -> None:
    langs = [lang for lang in ORTHOGRAPHIES
             if lang not in NEEDS_OTHER_SOURCE | ABLATIONS]
    total = 0
    for lang in langs:
        size = build(lang, n)
        total += size
        code = WORDFREQ_CODE.get(lang, lang)
        tier = "large" if code in available_languages("large") else "small"
        print(f"  {lang:4} {tier:6} {size:7d} -> pools/{lang}-{n}.tsv")
    print(f"\n{len(langs)} languages, {total} pooled candidates at n={n}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
