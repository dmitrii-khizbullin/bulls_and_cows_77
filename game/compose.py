"""Compose the secret dictionary A, for every (language, word length).

Two sources, two jobs:
  * kaikki: lexical validity. Open-class lemma, not a proper noun, not an
               inflected form. This is the gate: A is a subset of it.
  * hermitdave: ranking. One corpus and one methodology for all languages,
               so Zipf values are comparable and nothing is truncated at a
               per-language source floor.

Both sides join on `Orthography.canonical`, never on raw surface strings.
A lemma with no frequency estimate is dropped: unrankable is unguessable.

Output: dict/<lang>-<n>.tsv and docs/sizes.md
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from . import freqs, kaikki
from .dictionary import NOUN, secret_dictionary
from .paths import DICT, DOCS
from .wordlists import ABLATIONS, ORTHOGRAPHIES

LENGTHS = list(kaikki.LENGTHS)


@dataclass
class Cell:
    lang: str
    n: int
    lemmas: int
    kept: int
    unranked: int
    collisions: int
    zipf_min: float
    zipf_med: float


def compose(lang: str, n: int, zipf: dict[str, float]) -> Cell:
    orth = ORTHOGRAPHIES[lang]
    lemmas = kaikki.load(lang, n)

    # An initial capital marks a proper noun everywhere except German, where
    # every noun is capitalised. Without this, `Tony`, `Karen`, `Sunday` and
    # `Christ` become secrets; names are not vocabulary the rule discloses.
    drop_capitalised = not orth.capitalises_nouns

    rows, seen = [], set()
    unranked = collisions = 0
    scored = []
    for surface, pos in lemmas.items():
        if drop_capitalised and surface[:1].isupper():
            continue
        z = zipf.get(orth.canonical(surface))
        if z is None:
            unranked += 1
            continue
        scored.append((z, surface, pos))

    for z, surface, pos in sorted(scored, key=lambda t: -t[0]):
        letters = orth.segment(surface)
        if letters is None:
            continue
        if letters in seen:
            collisions += 1
            continue
        seen.add(letters)
        rows.append((z, surface, letters, pos))

    DICT.mkdir(exist_ok=True)
    with (DICT / f"{lang}-{n}.tsv").open("w", encoding="utf-8") as fh:
        fh.write("rank\tzipf\tsurface\tletters\tpos\n")
        for rank, (z, surface, letters, pos) in enumerate(rows, 1):
            fh.write(f"{rank}\t{z:.2f}\t{surface}\t{' '.join(letters)}\t{pos}\n")

    zs = [r[0] for r in rows]
    return Cell(
        lang=lang, n=n, lemmas=len(lemmas), kept=len(rows), unranked=unranked,
        collisions=collisions,
        zipf_min=min(zs) if zs else 0.0,
        zipf_med=sorted(zs)[len(zs) // 2] if zs else 0.0,
    )


SANE_MIN = 200  # below this the candidate set is too small for a real game


def sweep(langs: list[str]) -> list[Cell]:
    cells = []
    for lang in langs:
        zipf_raw = freqs.zipf_table(lang)
        if not zipf_raw:
            print(f"  {lang:5} SKIPPED: no frequency source", flush=True)
            continue
        orth = ORTHOGRAPHIES[lang]
        zipf: dict[str, float] = {}
        for word, z in zipf_raw.items():
            c = orth.canonical(word)
            if z > zipf.get(c, -99):
                zipf[c] = z
        row = [compose(lang, n, zipf) for n in LENGTHS]
        cells += row
        print(f"  {lang:5} " + " ".join(f"n{c.n}={c.kept:5d}" for c in row), flush=True)
    return cells


def write_markdown(cells: list[Cell]) -> Path:
    DOCS.mkdir(exist_ok=True)
    by_lang: dict[str, dict[int, Cell]] = {}
    for c in cells:
        by_lang.setdefault(c.lang, {})[c.n] = c

    # Counts come from the same function the game loads, so this document and
    # this document cannot drift apart from the game on what "playable" means.
    secret_dictionary.cache_clear()
    nouns = {
        lang: {n: len(secret_dictionary(lang, n, pos=NOUN)) for n in LENGTHS}
        for lang in by_lang
    }

    out = ["# Secret dictionary size |A| by (language, word length)", ""]
    out += [
        "Source: kaikki lemmas (non-proper, non-inflected) ranked by",
        "hermitdave/FrequencyWords OpenSubtitles-2018 frequency. Distinct letters",
        "required; letter-tuple collisions removed, keeping the more frequent word.",
        "",
        "## Nouns: the playable secret set",
        "",
        "The secret is a noun in citation form; see the accompanying paper for",
        f"why. **Playable range** = lengths where |A| >= {SANE_MIN}, shown in bold.",
        "",
    ]
    head = "| lang | " + " | ".join(f"n={n}" for n in LENGTHS) + " | playable |"
    out += [head, "|" + "---|" * (len(LENGTHS) + 2)]

    for lang in sorted(by_lang, key=lambda k: -max(nouns[k].values())):
        playable = [n for n in LENGTHS if nouns[lang][n] >= SANE_MIN]
        cellstr = [
            f"**{nouns[lang][n]}**" if nouns[lang][n] >= SANE_MIN else str(nouns[lang][n])
            for n in LENGTHS
        ]
        rng = f"[{min(playable)}, {max(playable)}]" if playable else "none"
        out.append(f"| {lang} | " + " | ".join(cellstr) + f" | {rng} |")

    out += ["", "## Open class: the mandated ablation", "",
            "Same pipeline admitting verb, adj and adv alongside noun. Reported so",
            "the noun restriction can be shown not to drive the cross-lingual",
            "pattern. These are the pools stored in `data/dict/`.", ""]
    out += ["| lang | " + " | ".join(f"n={n}" for n in LENGTHS) + " |",
            "|" + "---|" * (len(LENGTHS) + 1)]
    for lang in sorted(by_lang, key=lambda k: -max(c.kept for c in by_lang[k].values())):
        row = by_lang[lang]
        out.append(f"| {lang} | " + " | ".join(str(row[n].kept) for n in LENGTHS) + " |")

    out += ["", "## Median Zipf of the secret set", "",
            "How common a typical secret is. All values come from one corpus, so",
            "they are comparable across languages. Lower = more obscure secrets =",
            "harder lexical recall, independent of the deduction difficulty.",
            "",
            "`floor` is the corpus minimum: a high floor means OpenSubtitles is",
            "shallow for that language, not that the language is small.", ""]
    out += ["| lang | " + " | ".join(f"n={n}" for n in LENGTHS) + " | floor |",
            "|" + "---|" * (len(LENGTHS) + 2)]
    for lang in sorted(by_lang):
        row = by_lang[lang]
        floor = min(c.zipf_min for c in row.values() if c.kept) if any(
            c.kept for c in row.values()) else 0.0
        out.append(f"| {lang} | " + " | ".join(
            f"{row[n].zipf_med:.2f}" if row[n].kept else "--" for n in LENGTHS)
            + f" | {floor:.2f} |")

    thin = sorted(k for k in by_lang
                  if min((c.zipf_min for c in by_lang[k].values() if c.kept),
                         default=9) > 2.0)
    fil_playable = [n for n in LENGTHS if nouns["fil"][n] >= SANE_MIN]
    out += ["", "## Languages needing a better source", "",
            "- **cy** (Welsh): excluded entirely. kaikki has 1,324 five-letter",
            "  lemmas but OpenSubtitles has no Welsh corpus, so nothing can be",
            "  ranked. Needs Leipzig or the National Corpus of Welsh.",
            "- **ka** (Georgian): no playable length. 846 lemmas at n=5 collapse",
            "  to 143 ranked; the Georgian subtitle corpus is both small and",
            "  heavily inflected, so lemmas rarely appear in citation form.",
            f"- **fil** (Tagalog): playable only at {fil_playable}, and the corpus",
            "  floor of 4.02 means even those secrets are all high-frequency.",
            "",
            f"Thin corpora (floor > 2.0 Zipf): {', '.join(thin)}.", ""]

    path = DOCS / "sizes.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    """No arguments: the default pilot sweep, which regenerates docs/sizes.md.

    With explicit language keys: compose exactly those, ablations included, and
    leave sizes.md alone: a partial sweep must not overwrite a full one.
    """
    explicit = list(argv or [])
    langs = explicit or [
        k for k in ORTHOGRAPHIES if k not in ABLATIONS and kaikki.load(k)
    ]
    missing = [k for k in langs if not kaikki.load(k)]
    if missing:
        raise SystemExit(
            f"not harvested yet, run `python -m game.kaikki {' '.join(missing)}`"
        )
    print(f"composing {len(langs)} languages x {len(LENGTHS)} lengths")
    cells = sweep(langs)
    if explicit:
        print("\npartial sweep: docs/sizes.md left unchanged")
    else:
        print(f"\nwrote {write_markdown(cells)}")


if __name__ == "__main__":
    main(sys.argv[1:])
