"""Stream kaikki.org (wiktextract) dumps and keep only game-eligible words.

The dumps are large (English is 3.2 GB) but we need a vanishing fraction of
them, so nothing is stored: each dump is streamed, filtered, and discarded,
leaving a small TSV per language.

Stage 10 of the pipeline lives here: the lexical filter that raw frequency
cannot provide:
  * drop proper nouns, affixes, abbreviations, characters, phrases
  * drop inflected forms (senses tagged `form_of`), keeping lemmas
  * drop senses tagged obsolete / archaic / misspelling / rare
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import quote

from .paths import KAIKKI as CACHE
from .wordlists import ORTHOGRAPHIES, Orthography


def dump_url(name: str) -> str:
    """kaikki keeps punctuation in the directory but strips it from the file
    (`Serbo-Croatian/` holds `...-SerboCroatian.jsonl`).

    The directory segment is percent-encoded: several language names contain a
    space (`Central Kurdish`, `West Frisian`, `Scottish Gaelic`) and a raw
    space makes the URL invalid.
    """
    return (
        f"https://kaikki.org/dictionary/{quote(name)}/"
        f"kaikki.org-dictionary-{re.sub(r'[^A-Za-z0-9]', '', name)}.jsonl"
    )

# registry key -> kaikki.org language name
KAIKKI_LANGUAGE = {
    "en": "English", "es": "Spanish", "it": "Italian", "id": "Indonesian",
    "pl": "Polish", "lt": "Lithuanian", "lv": "Latvian", "is": "Icelandic",
    "de": "German", "hu": "Hungarian", "cs": "Czech", "hr": "Serbo-Croatian",
    "fil": "Tagalog", "tr": "Turkish", "vi": "Vietnamese", "ru": "Russian",
    "uk": "Ukrainian", "bg": "Bulgarian", "mk": "Macedonian", "el": "Greek",
    "ar": "Arabic", "fa": "Persian", "he": "Hebrew", "cy": "Welsh",
    "ka": "Georgian",
    # ablation: same dump as vi, re-segmented under the tone-stripped
    # orthography, which changes which words survive the distinct-letter rule
    "vi_toneless": "Vietnamese",
    # batch 1
    "sr": "Serbo-Croatian", "sq": "Albanian", "eo": "Esperanto",
    "sk": "Slovak", "ms": "Malay", "fi": "Finnish", "et": "Estonian",
    # batch 2
    "fr": "French", "pt": "Portuguese", "ro": "Romanian", "nl": "Dutch",
    "ca": "Catalan", "gl": "Galician", "eu": "Basque", "sv": "Swedish",
    "da": "Danish", "af": "Afrikaans", "sl": "Slovene",
    "bs": "Serbo-Croatian", "hy": "Armenian", "kk": "Kazakh", "ur": "Urdu",
    "sw": "Swahili",
    "ko_jamo": "Korean", "ko_syllable": "Korean", "ja": "Japanese",
    "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
    "ml": "Malayalam",
    # batch 3
    "br": "Breton", "be": "Belarusian", "lb": "Luxembourgish", "ceb": "Cebuano", "az": "Azerbaijani", "uz": "Uzbek", "mn": "Mongolian",
    "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "ne": "Nepali",
    "kn": "Kannada", "la": "Latin", "jv": "Javanese",
    # batch 4
    "ga": "Irish", "mt": "Maltese", "ha": "Hausa", "am": "Amharic",
    "fo": "Faroese",
    # batch 5
    "ky": "Kyrgyz", "ba": "Bashkir", "tg": "Tajik", "oc": "Occitan",
    "as": "Assamese", "yo": "Yoruba", "qu": "Quechua", "yi": "Yiddish",
    # batch 6
    "tt": "Tatar", "cv": "Chuvash", "tk": "Turkmen", "ce": "Chechen",
    "os": "Ossetian", "so": "Somali", "sc": "Sardinian", "ilo": "Ilocano",
    "su": "Sundanese", "ps": "Pashto", "sd": "Sindhi", "or": "Odia",
    "th": "Thai",
    # batch 7. Note the spaces; dump_url percent-encodes them
    "ckb": "Central Kurdish", "fy": "West Frisian", "si": "Sinhalese",
    "li": "Limburgish", "zh_char": "Chinese",
    "dv": "Dhivehi",
}

# open-class parts of speech: things a player could plausibly be asked to guess
KEEP_POS = frozenset({"noun", "verb", "adj", "adv"})
# When one surface form has several entries (Arabic عمل is two verbs and a
# noun) the noun entry must win. The rule is "has a noun sense", not "is
# exclusively a noun": taking whichever entry the dump happens to list first
# discards the noun sense of many common words.
POS_RANK = {"noun": 0, "adj": 1, "verb": 2, "adv": 3}

# sense tags that mark a word as not fair game
DROP_TAGS = frozenset({"obsolete", "archaic", "misspelling", "rare", "nonstandard"})

# Cheap pre-filter. A line can only matter if its top-level "pos" is one we
# keep, and "pos" appears only as a top-level key in these dumps, unlike
# "word", which also appears inside nested descendants/related/synonyms objects.
#
# Do NOT try to pull the headword out by regex: wiktextract orders keys with
# "word" near the end, so the first "word" match is typically a nested linkage
# entry. Extracting `кӗнеке` (a Chuvash descendant) instead of the headword
# `книга` silently dropped real words and admitted foreign ones under the
# parent entry's part of speech.
_POS_HINT = re.compile(r'"pos"\s*:\s*"(\w+)"')


def _maybe_relevant(line: str, keep_pos: frozenset[str]) -> bool:
    m = _POS_HINT.search(line)
    return m is not None and m.group(1) in keep_pos


def _eligible(entry: dict, keep_pos: frozenset[str], lemmas_only: bool) -> bool:
    if entry.get("pos") not in keep_pos:
        return False
    senses = entry.get("senses") or []
    good = []
    for sense in senses:
        tags = set(sense.get("tags") or ())
        if tags & DROP_TAGS:
            continue
        if lemmas_only and ("form_of" in sense or "alt_of" in sense):
            continue
        good.append(sense)
    return bool(good)


# Every word length the game could plausibly use. n=2 matters: Korean syllable
# words and Japanese kana words are most commonly two units long (학교
# school, 사람 person, ねこ cat), and excluding it made the two most
# frequent Korean nouns unharvestable.
LENGTHS = range(2, 9)


def stream(
    lang: str,
    lengths: range = LENGTHS,
    *,
    orth: Orthography | None = None,
    keep_pos: frozenset[str] = KEEP_POS,
    lemmas_only: bool = True,
) -> Iterator[tuple[str, str, int]]:
    """Yield (surface, pos, n_letters) for every eligible distinct-letter word.

    All lengths come out of a single pass: the dumps total ~10 GB, so
    re-streaming per length is the one thing worth avoiding here.
    """
    orth = orth or ORTHOGRAPHIES[lang]
    url = dump_url(KAIKKI_LANGUAGE[lang])
    proc = subprocess.Popen(
        ["curl", "-sL", "--compressed", url],
        stdout=subprocess.PIPE,
        bufsize=1 << 20,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if not _maybe_relevant(line, keep_pos):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            word = entry.get("word")
            if not word or " " in word or "-" in word:
                continue
            letters = orth.segment(word)
            if letters is None:
                continue
            k = len(letters)
            if k not in lengths or len(set(letters)) != k:
                continue
            if _eligible(entry, keep_pos, lemmas_only):
                yield word, entry["pos"], k
    finally:
        proc.stdout.close()
        proc.terminate()


def harvest(lang: str, **kw) -> Path:
    """Stream once, write kaikki/<lang>.tsv covering every length."""
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"{lang}.tsv"
    seen: dict[str, tuple[str, int]] = {}
    for word, pos, k in stream(lang, **kw):
        previous = seen.get(word)
        if previous is None or POS_RANK[pos] < POS_RANK[previous[0]]:
            seen[word] = (pos, k)
    with out.open("w", encoding="utf-8") as fh:
        fh.write("surface\tpos\tn\n")
        for word, (pos, k) in seen.items():
            fh.write(f"{word}\t{pos}\t{k}\n")
    return out


def load(lang: str, n: int | None = None) -> dict[str, str]:
    """surface -> pos, optionally restricted to n-letter words."""
    path = CACHE / f"{lang}.tsv"
    if not path.exists():
        return {}
    out = {}
    for row in path.read_text(encoding="utf-8").splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) == 3 and (n is None or int(parts[2]) == n):
            out[parts[0]] = parts[1]
    return out


if __name__ == "__main__":
    for lang in sys.argv[1:] or list(KAIKKI_LANGUAGE):
        harvest(lang)
        counts = {n: len(load(lang, n)) for n in LENGTHS}
        summary = "  ".join(f"n{n}={c}" for n, c in counts.items())
        print(f"{lang:5} {summary}", flush=True)
