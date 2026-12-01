"""Uniform frequency source: hermitdave/FrequencyWords (OpenSubtitles 2018).

wordfreq's `small` wordlists stop at Zipf 3.0, which truncated 12 of the 23
pilot dictionaries at exactly that floor, a sourcing artifact that would have
been read as a linguistic result. hermitdave gives one corpus and one
methodology for every language, so cross-language Zipf values are comparable
and the truncation disappears.

Trade-off to declare in the paper: OpenSubtitles is dialogue register, so it
over-represents colloquial vocabulary relative to wordfreq's mixed corpora.

Bonus: hr / sr / bs are separate lists here, where wordfreq merges them into a
Latin-transliterated `sh`, so the Serbian-vs-Croatian control is recoverable.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from .paths import FREQ as CACHE

URL = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/{c}/{c}_full.txt"

# registry key -> hermitdave code
FREQ_CODE = {"fil": "tl", "vi_toneless": "vi",
             "ko_jamo": "ko", "ko_syllable": "ko"}

# Languages OpenSubtitles cannot rank, served instead from the Leipzig Corpora
# Collection. Welsh has no subtitle corpus at all; the others have one so thin
# that almost no lemma can be ranked: Afrikaans 0.20 MB, Armenian 0.11 MB,
# Kazakh 0.08 MB, against ~20 MB for a well-served language.
#
# DECLARE THIS IN THE PAPER. Leipzig is Wikipedia register and a different
# corpus size, so Zipf values for these languages are NOT comparable with the
# OpenSubtitles ones. Any cross-language claim touching them must say so. The
# uniform fix is to compute frequencies for all 48 languages from one corpus.
LEIPZIG = {
    "af": "afr_wikipedia_2021_100K",
    "hy": "hye_wikipedia_2021_100K",
    "kk": "kaz_wikipedia_2021_100K",
    "cy": "cym_wikipedia_2021_100K",
    "sw": "swa_wikipedia_2021_100K",
    # Japanese: the OpenSubtitles list is 0.40 MB and ranked almost no kana
    # word, leaving a dictionary of katakana loanwords (アクセス, アパート).
    "ja": "jpn_wikipedia_2021_100K",
    # Breton: hermitdave's tokenizer splits on the apostrophe, so `plac'h`
    # appears as `plac` + `h`, and every c'h word (the language's defining
    # letter) is unrankable and dropped. Leipzig keeps the
    # apostrophe (7,901 such tokens) and has 134,855 types against
    # hermitdave's 7,052.
    "br": "bre_wikipedia_2021_100K",
    # batch 3: no OpenSubtitles list exists for any of these.
    "be": "bel_wikipedia_2021_100K",
    "lb": "ltz_wikipedia_2021_100K",
    "ceb": "ceb_wikipedia_2021_100K",
    "az": "aze_wikipedia_2021_100K",
    "uz": "uzb_wikipedia_2021_100K",
    "mn": "mon_wikipedia_2021_100K",
    # batch 3 abugidas: same cluster machinery as hi/bn/ta/te/ml
    "mr": "mar_wikipedia_2021_100K",
    "gu": "guj_wikipedia_2021_100K",
    "pa": "pan_wikipedia_2021_100K",
    "ne": "nep_wikipedia_2021_100K",
    "kn": "kan_wikipedia_2021_100K",
    "la": "lat_wikipedia_2021_100K",
    "jv": "jav_wikipedia_2021_100K",
    # batch 4: only a 30K corpus exists for these five, a third the size of
    # the 100K tier, so the frequency gate bites harder.
    "ga": "gle_wikipedia_2021_30K",
    "mt": "mlt_wikipedia_2021_30K",
    "ha": "hau_wikipedia_2021_30K",
    "am": "amh_wikipedia_2021_30K",
    "fo": "fao_wikipedia_2021_30K",
    # batch 5
    "ky": "kir_wikipedia_2021_100K", "ba": "bak_wikipedia_2021_100K",
    "tg": "tgk_wikipedia_2021_100K", "oc": "oci_wikipedia_2021_100K",
    "as": "asm_wikipedia_2021_100K",
    "yo": "yor_wikipedia_2021_10K", "qu": "que_wikipedia_2021_10K",
    "yi": "yid_wikipedia_2021_30K",
    # batch 6: thin dumps, mostly expected to sit below the floor
    "tt": "tat_wikipedia_2021_100K", "cv": "chv_wikipedia_2021_30K",
    "tk": "tuk_wikipedia_2021_30K", "ce": "che_wikipedia_2021_30K",
    "os": "oss_wikipedia_2021_10K", "so": "som_wikipedia_2021_10K",
    "sc": "srd_wikipedia_2021_10K", "ilo": "ilo_wikipedia_2021_10K",
    "su": "sun_wikipedia_2021_30K", "ps": "pus_wikipedia_2021_30K",
    "sd": "snd_wikipedia_2021_100K", "or": "ori_wikipedia_2021_100K",
    "dv": "div_wikipedia_2021_30K",
    "th": "tha_wikipedia_2021_10K",
    # batch 7
    "ckb": "ckb_wikipedia_2021_100K", "fy": "fry_wikipedia_2021_100K",
    "si": "sin_wikipedia_2021_100K", "li": "lim_wikipedia_2021_100K",
    # Chinese: the news corpus is properly word-segmented (99,040 two-character
    # word types), unlike the Javanese case where corpus and dump disagreed on
    # script.
    "zh_char": "zho_news_2020_100K",
}
LEIPZIG_URL = "https://downloads.wortschatz-leipzig.de/corpora/{corpus}.tar.gz"

UNAVAILABLE: frozenset[str] = frozenset()


def source_of(lang: str) -> str:
    """Which corpus ranks this language. Report it alongside any Zipf value."""
    return "leipzig" if lang in LEIPZIG else "hermitdave"


def fetch(lang: str) -> Path:
    code = FREQ_CODE.get(lang, lang)
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{code}.txt"
    if not path.exists() or path.stat().st_size == 0:
        subprocess.run(
            ["curl", "-sfL", "--max-time", "300", "-o", str(path), URL.format(c=code)],
            check=True,
        )
    return path


def fetch_leipzig(lang: str) -> Path:
    """Download and flatten a Leipzig corpus to `word count`, hermitdave's format.

    Normalising on ingest keeps one parser downstream; the archive ships
    `rank<TAB>word<TAB>count`.
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{lang}-leipzig.txt"
    if path.exists() and path.stat().st_size:
        return path
    corpus = LEIPZIG[lang]
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "c.tar.gz"
        subprocess.run(
            ["curl", "-sfL", "--max-time", "600", "-o", str(archive),
             LEIPZIG_URL.format(corpus=corpus)],
            check=True,
        )
        with tarfile.open(archive) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("-words.txt"))
            handle = tar.extractfile(member)
            assert handle is not None
            rows = handle.read().decode("utf-8", errors="replace").splitlines()
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            parts = row.split("\t")
            if len(parts) == 3 and parts[2].strip().isdigit():
                fh.write(f"{parts[1]} {parts[2].strip()}\n")
    return path


def zipf_table(lang: str) -> dict[str, float]:
    """surface -> Zipf, descending. Zipf = log10(occurrences per billion words)."""
    if lang in UNAVAILABLE:
        return {}
    path = fetch_leipzig(lang) if lang in LEIPZIG else fetch(lang)
    counts: dict[str, int] = {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                counts[parts[0]] = int(parts[1])
    total = sum(counts.values()) or 1
    return {w: math.log10(c / total * 1e9) for w, c in counts.items()}


if __name__ == "__main__":
    # No arguments means every language the registry knows, matching
    # `game.kaikki`. Without the fallback a bare run silently did nothing.
    from .wordlists import ORTHOGRAPHIES
    for lang in sys.argv[1:] or list(ORTHOGRAPHIES):
        t = zipf_table(lang)
        lo = min(t.values()) if t else 0.0
        print(f"{lang:5} {len(t):9d} types   zipf {lo:.2f} .. {max(t.values()):.2f}"
              if t else f"{lang:5}  unavailable")
