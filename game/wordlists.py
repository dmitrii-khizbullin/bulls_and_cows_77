"""Multilingual wordlist extraction for a Bulls & Cows RL environment.

Single segmentation path for every language; orthography is data, not code.
Adding a language means adding one `Orthography` entry.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Literal, Protocol

import regex

NormalForm = Literal["NFC", "NFD", "NFKC", "NFKD"]

# --------------------------------------------------------------------------
# folds: applied to the whole string before segmentation
# --------------------------------------------------------------------------

_VN_TONES = frozenset("\u0300\u0301\u0303\u0309\u0323")  # ` ´ ~ hook dot-below


def identity(s: str) -> str:
    return s


def strip_vietnamese_tones(s: str) -> str:
    """Drop the 5 tone marks, keep breve/circumflex/horn (ă â ê ô ơ ư)."""
    decomposed = unicodedata.normalize("NFD", s)
    kept = "".join(c for c in decomposed if c not in _VN_TONES)
    return unicodedata.normalize("NFC", kept)


@cache
def _zh_simplify_table() -> dict[int, str]:
    """Traditional -> simplified, derived from kaikki's own `Simplified-Chinese`
    form tags (115,121 word pairs -> 4,409 character mappings).

    kaikki lemmatises Chinese in traditional characters while both the frequency
    corpus and the models overwhelmingly use simplified, so without this fold
    78.1% of guesses were rejected: the answer set held 中國 while every model
    guessed 中国. The same dual-script hazard the Serbian fold handles.
    """
    path = Path(__file__).parent / "data" / "zh_simplify.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {ord(k): v for k, v in raw.items()}


def chinese_to_simplified(s: str) -> str:
    return s.translate(_zh_simplify_table())


def strip_tone_marks(s: str) -> str:
    """Drop acute/grave/macron only, keeping the dot below.

    Yoruba writes three tones with acute, grave and bare vowels, but `e` and
    `e-dot-below` are *different letters*. `strip_marks` would erase both; this
    keeps the letter distinction and drops only the tone, which is the
    documented convention for this registry (the Vietnamese entry goes the
    other way and is tone-exact; the pair is deliberate).
    """
    TONE = {"\u0301", "\u0300", "\u0304"}
    return unicodedata.normalize(
        "NFC",
        "".join(c for c in unicodedata.normalize("NFD", s) if c not in TONE),
    )


def strip_marks(s: str) -> str:
    """Drop every combining mark. Only safe where diacritics are not letters."""
    return unicodedata.normalize(
        "NFC",
        "".join(
            c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)
        ),
    )


# Serbian is officially digraphic: Cyrillic and Latin are both standard and map
# one-to-one. A model told only "Serbian" answers in either, so accepting one
# script would score correct words as grapheme failures: 19% of Serbian
# guesses in the first sweep were valid Latin words rejected as malformed.
# Digraphs first: dž/lj/nj are single Cyrillic letters.
_SR_LATIN = (
    ("dž", "џ"), ("lj", "љ"), ("nj", "њ"),
    ("a", "а"), ("b", "б"), ("c", "ц"), ("č", "ч"), ("ć", "ћ"), ("d", "д"),
    ("đ", "ђ"), ("e", "е"), ("f", "ф"), ("g", "г"), ("h", "х"), ("i", "и"),
    ("j", "ј"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"),
    ("p", "п"), ("r", "р"), ("s", "с"), ("š", "ш"), ("t", "т"), ("u", "у"),
    ("v", "в"), ("z", "з"), ("ž", "ж"),
)


def serbian_to_cyrillic(s: str) -> str:
    """Transliterate Latin Serbian to Cyrillic. Cyrillic input passes through."""
    for latin, cyrillic in _SR_LATIN:
        s = s.replace(latin, cyrillic)
    return s


def chain(*folds: Callable[[str], str]) -> Callable[[str], str]:
    def _fold(s: str) -> str:
        for f in folds:
            s = f(s)
        return s

    return _fold


def replace(pairs: Mapping[str, str]) -> Callable[[str], str]:
    # dict() because str.maketrans is typed for dict, not Mapping
    table = str.maketrans(dict(pairs))
    return lambda s: s.translate(table)



# --------------------------------------------------------------------------
# Korean: two definitions of "letter", shipped as separate env-ids
# --------------------------------------------------------------------------

# Compatibility jamo (U+31xx). Unicode NFD yields *conjoining* jamo, where the
# same letter has different codepoints in initial and final position (ᄒ vs ᇂ),
# which is positional allomorphy of the Hebrew-final kind. Mapping to
# the compatibility block collapses that, so ㅎ is one letter wherever it sits.
_KO_CHOSEONG = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_KO_JUNGSEONG = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
_KO_JONGSEONG = "_ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ"

_HANGUL_BASE, _HANGUL_LAST = 0xAC00, 0xD7A3


def hangul_to_jamo(s: str) -> str:
    """Decompose Hangul syllable blocks into compatibility jamo.

    Extended inventory: compound jamo stay whole (ㄲ is one letter, not ㄱㄱ;
    ㅘ is one letter, not ㅗㅏ; the cluster ㄺ is one letter). Fully decomposing
    them would manufacture repeated letters and the distinct-letter rule would
    then reject ordinary words.
    """
    out = []
    for ch in s:
        code = ord(ch)
        if _HANGUL_BASE <= code <= _HANGUL_LAST:
            i = code - _HANGUL_BASE
            out.append(_KO_CHOSEONG[i // 588])
            out.append(_KO_JUNGSEONG[(i % 588) // 28])
            if i % 28:
                out.append(_KO_JONGSEONG[i % 28])
        else:
            out.append(ch)
    return "".join(out)


def _korean_jamo_alphabet() -> frozenset[str]:
    return frozenset(_KO_CHOSEONG + _KO_JUNGSEONG + _KO_JONGSEONG[1:])


def _korean_syllable_alphabet() -> frozenset[str]:
    """All 11,172 modern Hangul syllable blocks."""
    return frozenset(chr(c) for c in range(_HANGUL_BASE, _HANGUL_LAST + 1))



# --------------------------------------------------------------------------
# Japanese: kana as letters
# --------------------------------------------------------------------------

_KATAKANA_START, _KATAKANA_END, _KANA_OFFSET = 0x30A1, 0x30F6, 0x60


@cache
def _ja_readings() -> dict[str, str]:
    """Kanji spelling -> hiragana reading, 42,395 pairs from kaikki's
    `head_templates` args.

    Without this the Japanese dictionary is 90% katakana loanwords: kaikki
    lemmatises native words under their *kanji* spelling (猫, 学校), so a
    kana-only harvest keeps only what is natively written in kana, which is
    overwhelmingly transliterated English: シリーズ, アルバム, システム.
    Folding the kanji onto its reading puts ねこ and がっこう back in the
    answer set and makes 猫 and ねこ the same word, so a guess in either
    script is accepted.
    """
    path = Path(__file__).parent / "data" / "ja_readings.json"
    return json.loads(path.read_text(encoding="utf-8"))


def japanese_reading(s: str) -> str:
    """Resolve a kanji spelling to its reading, then fold katakana to hiragana."""
    return katakana_to_hiragana(_ja_readings().get(s, s))


def katakana_to_hiragana(s: str) -> str:
    """Fold katakana onto hiragana: カ and か are one letter written two ways.

    The same relationship as Serbian Cyrillic/Latin, two scripts over one
    inventory, so collapsing them keeps ラーメン and らーめん from being
    different words.
    """
    return "".join(
        chr(ord(c) - _KANA_OFFSET)
        if _KATAKANA_START <= ord(c) <= _KATAKANA_END
        else c
        for c in s
    )


def _japanese_alphabet() -> frozenset[str]:
    """Every hiragana glyph plus the long-vowel mark.

    Glyph-level, not mora-level: きょ counts as two letters (き, ょ) rather than
    one mora. Mora counting is a defensible alternative and a natural ablation,
    but glyphs are what a reader sees and what a model must manipulate.
    """
    return frozenset([chr(c) for c in range(0x3041, 0x3097)] + ["ー"])


# --------------------------------------------------------------------------
# orthography
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Orthography:
    """Per-language definition of what counts as a *letter*."""

    lang: str
    alphabet: frozenset[str]
    digraphs: tuple[str, ...] = ()
    normalize: NormalForm = "NFC"
    fold: Callable[[str], str] = identity
    lower: Callable[[str], str] = str.lower  # override for tr/az (dotless i)
    #: True where ordinary nouns are capitalised (German). Everywhere else an
    #: initial capital marks a proper noun, which is not fair game as a secret.
    capitalises_nouns: bool = False
    #: Segment by extended grapheme cluster instead of codepoint. Abugidas write
    #: a syllable as a base consonant plus dependent vowel signs and viramas;
    #: the cluster (akshara) is the unit a reader perceives as a letter.
    cluster: bool = False
    #: (lo, hi) codepoint bounds used for validation when `cluster` is set,
    #: because an akshara inventory runs to thousands and cannot be enumerated.
    script_range: tuple[int, int] | None = None

    @cached_property
    def _units(self) -> tuple[str, ...]:
        """Multigraphs longest-first, so `ng` wins over `n` in longest-match."""
        return tuple(sorted(self.digraphs, key=len, reverse=True))

    def canonical(self, word: str) -> str:
        """The single normalization path. Any cross-source join MUST use this.

        Joining raw surface forms silently drops every word whose sources
        disagree on case or Unicode composition.
        """
        return self.fold(unicodedata.normalize(self.normalize, self.lower(word)))

    def _segment_clusters(self, s: str) -> tuple[str, ...] | None:
        """Akshara segmentation: one extended grapheme cluster is one letter.

        Validation is by script range rather than by alphabet membership --
        Hindi shows ~1,800 distinct aksharas across a noun list, so the
        inventory is discovered from the data, not declared.
        """
        assert self.script_range is not None
        lo, hi = self.script_range
        units = tuple(regex.findall(r"\X", s))
        if not units:
            return None
        ok = all(lo <= ord(ch) <= hi for unit in units for ch in unit)
        return units if ok else None

    def count_segmentations(self, word: str) -> int:
        """How many all-in-alphabet parses this word admits.

        `segment` returns one parse chosen greedily; this returns how many were
        available. >1 means the greedy choice was arbitrary and may be wrong
        (Welsh `dengar` parses as both `d.e.ng.a.r` and `d.e.n.g.a.r`; only the
        second is correct). 0 means the word is off-alphabet.

        Only languages with digraphs can exceed 1.
        """
        if self.cluster:
            # grapheme clustering is deterministic: exactly one parse, or none
            return 1 if self.segment(word) else 0
        s = self.canonical(word)
        memo: dict[int, int] = {}

        def walk(i: int) -> int:
            if i == len(s):
                return 1
            if i in memo:
                return memo[i]
            total = 0
            for unit in (*self._units, s[i]):
                if s.startswith(unit, i) and unit in self.alphabet:
                    total += walk(i + len(unit))
            memo[i] = total
            return total

        return walk(0)

    def segment(self, word: str) -> tuple[str, ...] | None:
        """Split into orthographic letters, or None if any unit is off-alphabet.

        Longest-match is greedy and therefore *wrong* wherever a digraph is
        ambiguous with a consonant sequence (Welsh `llongyfarch`: `n`+`g`, not
        `ng`). Greedy is the documented convention here, not a claim of
        correctness. Report the ambiguity rate per language.
        """
        s = self.fold(unicodedata.normalize(self.normalize, self.lower(word)))
        if self.cluster:
            return self._segment_clusters(s)
        units: list[str] = []
        i = 0
        while i < len(s):
            for unit in self._units:
                if s.startswith(unit, i):
                    units.append(unit)
                    i += len(unit)
                    break
            else:
                units.append(s[i])
                i += 1
        out = tuple(units)
        return out if all(u in self.alphabet for u in out) else None


# --------------------------------------------------------------------------
# sources: all yield raw surface forms
# --------------------------------------------------------------------------


class WordSource(Protocol):
    def __call__(self) -> Iterator[str]: ...


def from_wordfreq(lang: str, limit: int = 200_000) -> Iterator[str]:
    from wordfreq import top_n_list  # noqa: PLC0415, optional dep imported lazily

    return iter(top_n_list(lang, limit, wordlist="best"))


def from_kaikki(
    path: Path,
    lang_code: str,
    pos: frozenset[str] = frozenset({"noun"}),
) -> Iterator[str]:
    """Stream a kaikki.org / wiktextract JSONL dump (one JSON object per line)."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            entry = json.loads(line)
            if (
                entry.get("lang_code") == lang_code
                and entry.get("pos") in pos
                and (word := entry.get("word"))
            ):
                yield word


def from_lines(path: Path, column: int = 0, sep: str | None = None) -> Iterator[str]:
    """Leipzig / hermitdave style `word<sep>count` files."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if parts := line.split(sep):
                yield parts[column].strip()


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WordSet:
    orth: Orthography
    n: int
    by_surface: Mapping[str, tuple[str, ...]]

    @cached_property
    def by_letters(self) -> Mapping[tuple[str, ...], tuple[str, ...]]:
        groups: dict[tuple[str, ...], list[str]] = {}
        for surface, letters in self.by_surface.items():
            groups.setdefault(letters, []).append(surface)
        return {k: tuple(v) for k, v in groups.items()}

    @cached_property
    def collisions(self) -> Mapping[tuple[str, ...], tuple[str, ...]]:
        """Distinct surface forms sharing one letter tuple (vi: trắng/trăng).

        Non-empty here means the feedback function cannot identify the secret
        uniquely. Either tighten `fold` or accept letter-tuples as the answer.
        """
        return {k: v for k, v in self.by_letters.items() if len(v) > 1}

    def __len__(self) -> int:
        return len(self.by_surface)


def extract(
    orth: Orthography,
    source: Iterable[str],
    n: int,
    *,
    distinct: bool = True,
) -> WordSet:
    by_surface: dict[str, tuple[str, ...]] = {}
    for raw in source:
        letters = orth.segment(raw)
        if letters is None or len(letters) != n:
            continue
        if distinct and len(set(letters)) != n:
            continue
        by_surface.setdefault(raw, letters)
    return WordSet(orth=orth, n=n, by_surface=by_surface)


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------


def _letters(s: str) -> frozenset[str]:
    return frozenset(s.split())


def _turkish_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


_LATIN = "a b c d e f g h i j k l m n o p q r s t u v w x y z"

_VN_CONSONANTS = "b c d đ g h k l m n p q r s t v x"
_VN_VOWELS = "a ă â e ê i o ô ơ u ư y"


def _vietnamese_alphabet() -> frozenset[str]:
    """29 base letters, but each of the 12 vowels carries one of 6 tones.

    Tone-exact: `ắ` and `ă` are different letters, so `trắng`/`trăng` are
    distinguishable and no letter tuple is ambiguous. Costs a 89-symbol
    alphabet, which is why baseline.py cannot use a uint64 presence mask.
    """
    # annotated: splitting a literal infers set[LiteralString], which then
    # rejects the plain str that unicodedata.normalize returns
    letters: set[str] = set(_VN_CONSONANTS.split())
    for vowel in _VN_VOWELS.split():
        for tone in ("", *_VN_TONES):
            letters.add(unicodedata.normalize("NFC", vowel + tone))
    return frozenset(letters)

# Arabic: unify hamza-carriers and alef-maqsura, drop harakat/tatweel.
_AR_FOLD = chain(
    replace({"ـ": ""}),  # tatweel
    strip_marks,
    replace({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"}),
)
# Hebrew: final forms are positional allomorphs of the same letter.
_HE_FOLD = chain(strip_marks, replace({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"}))


ORTHOGRAPHIES: dict[str, Orthography] = {
    # --- Latin, low-hazard baselines ------------------------------------
    "en": Orthography("en", _letters(_LATIN)),
    "id": Orthography("id", _letters(_LATIN)),
    "es": Orthography(
        "es",
        _letters(_LATIN + " ñ"),
        fold=replace({"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u"}),
    ),
    "it": Orthography(
        "it",
        _letters(_LATIN),
        fold=replace(
            {"à": "a", "è": "e", "é": "e", "ì": "i", "ò": "o", "ó": "o", "ù": "u"}
        ),
    ),
    # --- Latin, diacritics ARE distinct letters --------------------------
    "pl": Orthography(
        "pl", _letters("a ą b c ć d e ę f g h i j k l ł m n ń o ó p r s ś t u w y z ź ż")
    ),
    "lt": Orthography(
        "lt", _letters("a ą b c č d e ę ė f g h i į y j k l m n o p r s š t u ų ū v z ž")
    ),
    "lv": Orthography(
        "lv",
        _letters("a ā b c č d e ē f g ģ h i ī j k ķ l ļ m n ņ o p r s š t u ū v z ž"),
    ),
    "is": Orthography(
        "is", _letters("a á b d ð e é f g h i í j k l m n o ó p r s t u ú v x y ý þ æ ö")
    ),
    "de": Orthography("de", _letters(_LATIN + " ä ö ü ß"), capitalises_nouns=True),
    # --- Latin, digraphs ARE distinct letters ----------------------------
    "hu": Orthography(
        "hu",
        _letters(
            "a á b c cs d dz dzs e é f g gy h i í j k l ly m n ny o ó ö ő p r s sz "
            "t ty u ú ü ű v z zs"
        ),
        digraphs=("dzs", "cs", "dz", "gy", "ly", "ny", "sz", "ty", "zs"),
    ),
    "cs": Orthography(
        "cs",
        _letters(
            "a á b c č d ď e é ě f g h ch i í j k l m n ň o ó p r ř s š t ť u ú ů "
            "v y ý z ž"
        ),
        digraphs=("ch",),
    ),
    "hr": Orthography(
        "hr",
        _letters("a b c č ć d dž đ e f g h i j k l lj m n nj o p r s š t u v z ž"),
        digraphs=("dž", "lj", "nj"),
    ),
    "fil": Orthography("fil", _letters(_LATIN + " ñ ng"), digraphs=("ng",)),
    # --- Latin, casing / tone hazards ------------------------------------
    "tr": Orthography(
        "tr",
        _letters("a b c ç d e f g ğ h ı i j k l m n o ö p r s ş t u ü v y z"),
        lower=_turkish_lower,
    ),
    # tone-exact: toned vowels are distinct letters (decision, 2026-08-16)
    "vi": Orthography("vi", _vietnamese_alphabet()),
    # tone-stripped ablation: a/ă/â collapse across tone; 19.4% of letter
    # tuples become ambiguous at n=5. Kept for the grapheme-hazard ablation.
    "vi_toneless": Orthography(
        "vi_toneless",
        _letters("a ă â b c d đ e ê g h i k l m n o ô ơ p q r s t u ư v x y"),
        fold=strip_vietnamese_tones,
    ),
    # --- Cyrillic ---------------------------------------------------------
    "ru": Orthography(
        "ru",
        _letters("а б в г д е ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я"),
        fold=replace({"ё": "е"}),
    ),
    "uk": Orthography(
        "uk",
        _letters("а б в г ґ д е є ж з и і ї й к л м н о п р с т у ф х ц ч ш щ ь ю я"),
    ),
    "bg": Orthography(
        "bg", _letters("а б в г д е ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ь ю я")
    ),
    "mk": Orthography(
        "mk",
        _letters("а б в г д ѓ е ж з ѕ и ј к л љ м н њ о п р с т ќ у ф х ц ч џ ш"),
    ),
    # --- other alphabets ---------------------------------------------------
    "el": Orthography(
        "el",
        _letters("α β γ δ ε ζ η θ ι κ λ μ ν ξ ο π ρ σ τ υ φ χ ψ ω"),
        fold=chain(replace({"ς": "σ"}), strip_marks),
    ),
    "ka": Orthography(  # unicameral: no casing hazard at all
        "ka",
        _letters("ა ბ გ დ ე ვ ზ თ ი კ ლ მ ნ ო პ ჟ რ ს ტ უ ფ ქ ღ ყ შ ჩ ც ძ წ ჭ ხ ჯ ჰ"),
    ),
    "cy": Orthography(
        "cy",
        _letters("a b c ch d dd e f ff g ng h i j l ll m n o p ph r rh s t th u w y"),
        digraphs=("ch", "dd", "ff", "ng", "ll", "ph", "rh", "th"),
    ),
    # ---- batch 1: recommended expansions -------------------------------
    # Serbian: same language as Croatian, Cyrillic script. The script control.
    # Served from the Serbo-Croatian dump; alphabet validation keeps Cyrillic.
    "sr": Orthography(
        "sr",
        _letters("а б в г д ђ е ж з и ј к л љ м н њ о п р с т ћ у ф х ц ч џ ш"),
        fold=serbian_to_cyrillic,
    ),
    # Albanian: 9 digraphs, the densest Latin orthography available.
    "sq": Orthography(
        "sq",
        _letters(
            "a b c ç d dh e ë f g gj h i j k l ll m n nj o p q r rr s sh t th "
            "u v x xh y z zh"
        ),
        digraphs=("dh", "gj", "ll", "nj", "rr", "sh", "th", "xh", "zh"),
    ),
    # Breton: the only orthography here in which a letter contains punctuation.
    # `c'h` (a voiceless velar fricative) is one letter, distinct from `ch`, and
    # `c` never stands alone: every `c` in the noun list is inside `ch` or
    # `c'h`. Longest-match therefore has to try the trigraph first, which
    # `_units` guarantees by sorting on length.
    #
    # `n~` is a letter (nasalisation); the acute/grave/circumflex vowels are
    # diacritic variants of their base and fold, matching how the other Latin
    # orthographies here treat accents. 77 of 1,198 harvestable nouns contain
    # `c'h`, so the hazard is not a curiosity.
    "br": Orthography(
        "br",
        _letters("a b ch c'h d e f g h i j k l m n ñ o p r s t u v w y z"),
        digraphs=("c'h", "ch"),
        # U+2019 and U+02BC are the typographic and modifier apostrophes. Breton
        # is written with all three interchangeably, so a guess spelled
        # `marc\u2019h` would score malformed against a U+0027-only alphabet.
        fold=replace({"é": "e", "è": "e", "ê": "e", "ô": "o", "ù": "u", "û": "u",
                      "\u2019": "'", "\u02bc": "'", "\u2018": "'"}),
    ),
    # Belarusian: 32 Cyrillic letters. `у` and `ў` are distinct letters, as are
    # `і` (not Russian `и`) and `э`. The apostrophe is a separator sign rather
    # than a letter (з'езd), so words carrying it fall out of the alphabet and
    # are dropped: 33 of 4,680 lemmas.
    "be": Orthography(
        "be",
        _letters("а б в г д е ё ж з і й к л м н о п р с т у ў ф х ц ч ш ы ь э ю я"),
    ),
    # Luxembourgish: Latin plus e-acute, a-umlaut and e-diaeresis, all three
    # frequent enough to be letters, not accent variants (893 / 517 / 460
    # occurrences). The remaining accents are rare imports and fold.
    "lb": Orthography(
        "lb",
        _letters("a ä b c d e é ë f g h i j k l m n o p q r s t u v w x y z"),
        fold=replace({"ö": "o", "ô": "o", "è": "e", "û": "u", "î": "i", "ü": "u"}),
        # Nouns are capitalised as in German. Without this the proper-noun
        # filter deletes the entire noun inventory: 392 lemmas at n=4 yielded
        # exactly one secret before this flag was set.
        capitalises_nouns=True,
    ),
    # Cebuano: `ng` is one letter, as in Tagalog. The two are the digraph
    # pair for the Philippine group. The dump mixes in Baybayin (U+1700 block)
    # for a few hundred entries; those fall out of the Latin alphabet and are
    # dropped, never transliterated.
    "ceb": Orthography("ceb", _letters(_LATIN + " ng"), digraphs=("ng",)),
    # Azerbaijani: 32 Latin letters, and the second language here with the
    # dotted/dotless i casing hazard, so it doubles as a replication of the
    # Turkish casing case, not a one-off. `e-schwa` is the commonest
    # letter after `a`. The dump carries a few hundred Arabic-script South
    # Azerbaijani forms, which fall out of the alphabet and are dropped.
    "az": Orthography(
        "az",
        _letters("a b c ç d e ə f g ğ h x ı i j k q l m n o ö p r s ş t u ü v y z"),
        lower=_turkish_lower,
    ),
    # Uzbek (Latin): five multigraphs, two of which carry U+02BB MODIFIER
    # LETTER TURNED COMMA: `o\u02bb` and `g\u02bb` are single letters. U+2018 and
    # the ASCII backtick are common substitutes and fold onto it.
    #
    # U+02BC (tutuq belgisi) is deliberately NOT folded: in Uzbek it marks a
    # glottal stop and is a different sign from U+02BB, unlike in Breton where
    # every apostrophe variant spells the same letter. Words carrying it fall
    # out of the alphabet: 47 of 2,845 lemmas.
    "uz": Orthography(
        "uz",
        _letters(
            "a b d e f g h i j k l m n o p q r s t u v x y z "
            "oʻ gʻ sh ch ng"
        ),
        digraphs=("oʻ", "gʻ", "sh", "ch", "ng"),
        fold=replace({"‘": "ʻ", "`": "ʻ", "’": "ʻ"}),
    ),
    # Mongolian (Cyrillic): 35 letters. The dump also carries traditional
    # Mongolian script (U+1800 block) for ~400 entries; those are a different
    # writing system, not a variant spelling, and are dropped by the alphabet.
    "mn": Orthography(
        "mn",
        _letters(
            "а б в г д е ё ж з и й к л м н о ө п р с т у ү ф х ц ч ш щ ъ ы ь э ю я"
        ),
    ),
    # Latin: 24 letters. Wiktionary lemmatises with macrons (a-macron marks
    # vowel length), which are a dictionary convention and not how Latin is
    # written, so they fold. `j` and `w` are post-classical and rare but real in
    # the dump, so they stay. Medieval scribal abbreviations fall out.
    "la": Orthography(
        "la",
        _letters("a b c d e f g h i j k l m n o p q r s t u v x y z"),
        fold=chain(strip_marks, replace({"æ": "ae", "œ": "oe"})),
    ),
    # Javanese (Latin orthography). The dump is mostly Javanese script, but the
    # only frequency corpus available is Latin (144,555 Latin types against 16
    # in Javanese script), so the script arm cannot be ranked at all.
    "jv": Orthography(
        "jv",
        _letters(_LATIN),
        fold=replace({"é": "e", "è": "e", "ê": "e", "ḍ": "d", "ṭ": "t"}),
    ),
    # Irish: the traditional 18-letter alphabet plus the five fada vowels,
    # which are distinct letters (`seán` and `sean` are different words). The
    # lenition digraphs (bh ch dh fh gh mh ph sh th) are NOT letters. Irish
    # counts them as two letters each, unlike Welsh `ch`. Documented decision.
    "ga": Orthography(
        "ga",
        _letters("a á b c d e é f g h i í l m n o ó p r s t u ú"),
    ),
    # Maltese: the only Semitic language written in Latin script. `għ` and `ie`
    # are single letters of the official alphabet, so both are digraphs here.
    "mt": Orthography(
        "mt",
        _letters(
            "a b ċ d e f ġ g għ h ħ i ie j k l m n o p q r s t u v w x ż z"
        ),
        digraphs=("għ", "ie"),
        fold=replace({"à": "a", "ù": "u", "ò": "o", "è": "e", "ì": "i"}),
    ),
    # Hausa (Boko): the hooked consonants b-hook, d-hook, k-hook and y-hook are
    # distinct letters, and `sh` and `ts` are digraphs. Tone is not written.
    "ha": Orthography(
        "ha",
        _letters(
            "a b ɓ c d ɗ e f g h i j k ƙ l m n o r s t u w y ƴ z sh ts"
        ),
        digraphs=("sh", "ts"),
        fold=chain(strip_marks, replace({"'": ""})),
    ),
    # Amharic: a Ge\u2018ez syllabary of ~270 signs, a script *type* the registry
    # otherwise lacks (between our alphabets and Korean's 11,172 syllables).
    # One codepoint is one sign, so cluster segmentation is exact here.
    "am": Orthography("am", frozenset(), cluster=True, script_range=(0x1200, 0x137F)),
    # Faroese: 29 letters; edh and the accented vowels are letters, as in
    # Icelandic.
    "fo": Orthography(
        "fo",
        _letters("a á b d ð e f g h i í j k l m n o ó p r s t u ú v y ý æ ø"),
    ),
    # Kyrgyz: Russian Cyrillic plus the Turkic vowels u-diaeresis, o-diaeresis
    # and eng.
    "ky": Orthography(
        "ky",
        _letters("а б в г д е ё ж з и й к л м н ң о ө п р с т у ү ф х ц ч ш щ ъ ы ь э ю я"),
    ),
    # Bashkir: 42 letters, the largest Cyrillic inventory in the registry --
    # nine letters that Russian does not have (a-schwa, q, z-descender, h, gh,
    # s-descender, eng, and the two Turkic vowels).
    "ba": Orthography(
        "ba",
        _letters("а ә б в г ғ д ҙ е ё ж з и й к ҡ л м н ң о ө п р с ҫ т у ү ф х һ ц ч ш щ ъ ы ь э ю я"),
    ),
    # Tajik: Persian in Cyrillic. Six letters carry macrons or descenders that
    # mark the Persian consonants Russian Cyrillic cannot write.
    "tg": Orthography(
        "tg",
        _letters("а б в г ғ д е ё ж з и ӣ й к қ л м н о п р с т у ӯ ф х ҳ ч ҷ ш ъ э ю я"),
    ),
    # Occitan: Latin with grave accents carrying the open/close vowel contrast,
    # so they are letters, not decoration; the acutes fold.
    "oc": Orthography(
        "oc",
        _letters("a à b c ç d e è f g h i j l m n o ò p q r s t u v x z"),
        fold=replace({"é": "e", "ó": "o", "í": "i", "ú": "u", "á": "a",
                      "ü": "u", "ï": "i", "y": "i"}),
    ),
    # Assamese: Bengali script with two extra letters (ra and wa). Same cluster
    # machinery as Bengali proper: the two share a script, so `as`/`bn` is a
    # second script-held-fixed pair alongside Hindi/Marathi/Nepali.
    "as": Orthography("as", frozenset(), cluster=True, script_range=(0x0980, 0x09FF)),
    # Yoruba: `gb` is one letter, and the dot-below vowels and `s-dot` are
    # distinct letters. Tone is written with acute/grave but folded away here --
    # the dotted vowels do not have precomposed toned forms in Unicode, so a
    # tone-exact Yoruba would need cluster segmentation over Latin. Recorded as
    # a limitation, and the deliberate opposite of the tone-exact Vietnamese
    # entry. The dump also carries Ajami (Arabic-script) forms, which drop.
    "yo": Orthography(
        "yo",
        _letters("a b d e ẹ f g gb h i j k l m n o ọ p r s ṣ t u w y"),
        digraphs=("gb",),
        fold=strip_tone_marks,
    ),
    # Quechua: ejective and aspirated stops are single letters written with an
    # apostrophe and an h respectively, giving 13 multigraphs, the densest
    # inventory in the registry, ahead of Hungarian's ten.
    "qu": Orthography(
        "qu",
        _letters(
            "a ch chh ch' h i k kh k' l ll m n ñ p ph p' q qh q' r s sh t th t' u w y"
        ),
        digraphs=("chh", "ch'", "ch", "kh", "k'", "ll", "ph", "p'",
                  "qh", "q'", "sh", "th", "t'"),
        fold=replace({"’": "'", "\u02bc": "'"}),
    ),
    # Yiddish: Hebrew script used alphabetically rather than as an abjad --
    # `alef`, `ayin` and `vov` spell vowels. Pointing (pasekh, komets, dagesh,
    # rafe) is stripped: it is obligatory in some words and optional in others,
    # so keeping it would make the same word two different letter strings.
    # The digraphs tsvey vovn, vov yud and tsvey yudn are single letters.
    "yi": Orthography(
        "yi",
        _letters(
            "א ב ג ד ה ו ז ח ט י כ ך ל מ ם נ ן ס ע פ ף צ ץ ק ר ש ת "
            "וו וי יי"
        ),
        digraphs=("וו", "וי", "יי"),
        fold=strip_marks,
    ),
    # --- batch 6: Turkic and Caucasian Cyrillic ---------------------------
    # Tatar: 39 Cyrillic letters. The dump also carries the Latin (Zamanalif)
    # orthography; the Leipzig corpus is Cyrillic, so Latin forms drop.
    "tt": Orthography(
        "tt",
        _letters("а ә б в г д е ё ж җ з и й к л м н ң о ө п р с т у ү ф х һ ц ч ш щ ъ ы ь э ю я"),
    ),
    # Chuvash: the only Oghur Turkic language, and the four extra letters
    # (a-breve, e-breve, s-cedilla, u-diaeresis) are unique to it.
    "cv": Orthography(
        "cv",
        _letters("а ӑ б в г д е ё ӗ ж з и й к л м н о п р с ҫ т у ӳ ф х ц ч ш щ ъ ы ь э ю я"),
    ),
    # Turkmen: Latin since 1993; y-acute and n-caron are letters.
    "tk": Orthography(
        "tk",
        _letters("a b ç d e ä f g h i j ž k l m n ň o ö p r s ş t u ü w y ý z"),
    ),
    # Chechen: Cyrillic plus the palochka, which marks ejectives.
    "ce": Orthography(
        "ce",
        _letters("а б в г д е ё ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я ӏ"),
    ),
    # Ossetian: Cyrillic plus ae, the commonest letter in the language.
    "os": Orthography(
        "os",
        _letters("а ӕ б в г д е ё ж з и й к л м н о п р с т у ф х ц ч ш щ ъ ы ь э ю я"),
    ),
    # Somali: Latin; `c` is the pharyngeal and `x` the pharyngeal fricative,
    # both ordinary letters here. Digraphs dh, kh, sh.
    "so": Orthography(
        "so",
        _letters("a b c d dh e f g h i j k kh l m n o q r s sh t u w x y"),
        digraphs=("dh", "kh", "sh"),
    ),
    # Sardinian: Latin with grave accents.
    "sc": Orthography(
        "sc",
        _letters("a à b c d e è f g h i ì j l m n o ò p r s t u ù v x z"),
        fold=replace({"é": "e", "í": "i", "ó": "o", "ú": "u", "y": "i"}),
    ),
    # Ilocano: Latin with the `ng` digraph, as Tagalog and Cebuano. Baybayin
    # forms in the dump drop.
    "ilo": Orthography("ilo", _letters(_LATIN + " ng"), digraphs=("ng",)),
    # Sundanese (Latin orthography): the dump mixes in Sundanese script, which
    # the Latin alphabet excludes.
    "su": Orthography("su", _letters(_LATIN), fold=replace({"é": "e", "è": "e"})),
    # Pashto: Arabic script with the retroflex and Pashto-specific letters.
    "ps": Orthography(
        "ps",
        _letters("ا ب پ ت ټ ث ج ځ چ څ ح خ د ډ ذ ر ړ ز ژ ږ س ش ښ ص ض ط ظ ع غ ف ق ک ګ ل م ن ڼ و ه ي ې ی ۍ ئ"),
        fold=chain(replace({"ـ": ""}), strip_marks),
    ),
    # Sindhi: Arabic script, 52 letters, the largest abjad inventory here.
    "sd": Orthography(
        "sd",
        _letters("ا ب ٻ ڀ پ ت ٿ ٽ ٺ ث ج ڄ جھ ڃ چ ڇ ح خ د ڌ ڏ ڊ ڍ ذ ر ڙ ز ھ ژ س ش ص ض ط ظ ع غ ف ڦ ق ڪ ک گ ڳ ڱ گھ ل م ن ڻ ه و ي"),
        fold=chain(replace({"ـ": ""}), strip_marks),
    ),
    # Odia and Dhivehi: abugida-family scripts, same cluster machinery.
    "or": Orthography("or", frozenset(), cluster=True, script_range=(0x0B00, 0x0B7F)),
    "dv": Orthography("dv", frozenset(), cluster=True, script_range=(0x0780, 0x07BF)),
    # Thai: abugida, cluster-segmented. Running Thai text is unspaced, but the
    # game never segments running text: kaikki supplies headwords and Leipzig
    # a pre-tokenised word list, so the unspaced-script problem the survey
    # flagged does not arise here.
    "th": Orthography("th", frozenset(), cluster=True, script_range=(0x0E00, 0x0E7F)),
    # Central Kurdish (Sorani): Arabic script written alphabetically. Vowels
    # are spelled out, unlike Arabic proper, so it is an abjad script used as
    # an alphabet, the mirror image of Yiddish.
    "ckb": Orthography(
        "ckb",
        _letters("ئ ا ب پ ت ج چ ح خ د ر ڕ ز ژ س ش ع غ ف ڤ ق ک گ ل ڵ م ن ه ە و ۆ وو ی ێ"),
        digraphs=("وو",),
        fold=chain(replace({"ـ": ""}), strip_marks),
    ),
    # West Frisian: Latin; the circumflex vowels are letters.
    "fy": Orthography(
        "fy",
        _letters("a â b d e ê f g h i î j k l m n o ô p r s t u û v w y z c"),
        fold=replace({"ú": "u", "ä": "a", "ï": "i", "ö": "o", "ü": "u", "é": "e"}),
    ),
    # Sinhalese: abugida, cluster-segmented like the Indic group.
    "si": Orthography("si", frozenset(), cluster=True, script_range=(0x0D80, 0x0DFF)),
    # Limburgish: Latin with a tone-mark tradition that is not consistently
    # written; the combining marks fold, the diaeresis vowels are letters.
    "li": Orthography(
        "li",
        _letters("a ä b c d e ë é f g h i j k l m n o ö p r s t u ü v w y z"),
        fold=chain(strip_tone_marks, replace({"â": "a", "ê": "e", "î": "i"})),
    ),
    # Chinese at the character tier. The survey graded Chinese "unsuitable --
    # no letters", but that predates `ko_syllable`: a Han character is a unit of
    # the writing system exactly as a Hangul block is, and the distinct-unit
    # rule applies unchanged. This is a second point on the
    # what-counts-as-a-letter axis, in a second language, which is what C0
    # actually claims. Pinyin would be a third tier and needs the reading index
    # Japanese is waiting on (3.1).
    "zh_char": Orthography(
        "zh_char", frozenset(), cluster=True, script_range=(0x4E00, 0x9FFF),
        fold=chinese_to_simplified,
    ),
    # Esperanto: constructed, perfectly regular. A negative control: if a model
    # struggles here the cause is not orthographic irregularity.
    "eo": Orthography(
        "eo",
        _letters("a b c ĉ d e f g ĝ h ĥ i j ĵ k l m n o p r s ŝ t u ŭ v z"),
    ),
    # Slovak: ch, dz, dž. Three digraphs against Hungarian's ten, the middle
    # of the digraph-density dose-response curve.
    "sk": Orthography(
        "sk",
        _letters(
            "a á ä b c č d ď dz dž e é f g h ch i í j k l ĺ ľ m n ň o ó ô p q r "
            "ŕ s š t ť u ú v w x y ý z ž"
        ),
        digraphs=("dž", "dz", "ch"),
    ),
    "ms": Orthography("ms", _letters(_LATIN)),
    "fi": Orthography("fi", _letters(_LATIN + " å ä ö")),
    "et": Orthography("et", _letters(_LATIN + " š ž õ ä ö ü")),
    # ---- batch 2: remaining A-list (drop-in Latin) ----------------------
    "fr": Orthography(
        "fr", _letters(_LATIN + " ç"),
        fold=replace({"à": "a", "â": "a", "é": "e", "è": "e", "ê": "e", "ë": "e",
                      "î": "i", "ï": "i", "ô": "o", "ù": "u", "û": "u", "ü": "u",
                      "ÿ": "y"}),
    ),
    "pt": Orthography(
        "pt", _letters(_LATIN + " ç"),
        fold=replace({"á": "a", "à": "a", "â": "a", "ã": "a", "é": "e", "ê": "e",
                      "í": "i", "ó": "o", "ô": "o", "õ": "o", "ú": "u"}),
    ),
    "ro": Orthography("ro", _letters(_LATIN + " ă â î ș ț")),
    "nl": Orthography("nl", _letters(_LATIN)),
    "ca": Orthography(
        "ca", _letters(_LATIN + " ç"),
        fold=replace({"à": "a", "é": "e", "è": "e", "í": "i", "ï": "i",
                      "ó": "o", "ò": "o", "ú": "u", "ü": "u", "·": ""}),
    ),
    "gl": Orthography(
        "gl", _letters(_LATIN + " ñ"),
        fold=replace({"á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u", "ü": "u"}),
    ),
    "eu": Orthography("eu", _letters(_LATIN + " ñ")),
    "sv": Orthography("sv", _letters(_LATIN + " å ä ö")),
    "da": Orthography("da", _letters(_LATIN + " æ ø å")),
    "af": Orthography(
        "af", _letters(_LATIN),
        fold=replace({"é": "e", "ê": "e", "ë": "e", "î": "i", "ï": "i",
                      "ô": "o", "û": "u"}),
    ),
    # ---- batch 2: remaining B-list --------------------------------------
    "sl": Orthography(
        "sl", _letters("a b c č d e f g h i j k l m n o p r s š t u v z ž")
    ),
    "bs": Orthography(
        "bs",
        _letters("a b c č ć d dž đ e f g h i j k l lj m n nj o p r s š t u v z ž"),
        digraphs=("dž", "lj", "nj"),
    ),
    "hy": Orthography(
        "hy",
        _letters(
            "ա բ գ դ ե զ է ը թ ժ ի լ խ ծ կ հ ձ ղ ճ մ յ ն շ ո չ պ ջ ռ ս վ տ ր "
            "ց ւ փ ք օ ֆ"
        ),
    ),
    "kk": Orthography(
        "kk",
        _letters(
            "а ә б в г ғ д е ж з и й к қ л м н ң о ө п р с т у ұ ү ф х һ ц ч "
            "ш щ ъ ы і ь э ю я"
        ),
    ),
    "ur": Orthography(
        "ur",
        _letters(
            "ا ب پ ت ٹ ث ج چ ح خ د ڈ ذ ر ڑ ز ژ س ش ص ض ط ظ ع غ ف ق ک گ ل م ن "
            "و ہ ھ ء ی ے ں"
        ),
        fold=chain(replace({"ـ": ""}), strip_marks,
                   replace({"أ": "ا", "إ": "ا", "آ": "ا", "ك": "ک", "ي": "ی",
                            "ى": "ی", "ة": "ہ", "ه": "ہ"})),
    ),
    # Swahili: Bantu, digraph-rich. ng' is a single phoneme and is written
    # with an apostrophe, so it is a three-codepoint letter.
    "sw": Orthography(
        "sw",
        _letters(
            "a b ch d dh e f g gh h i j k kh l m n ng' ny o p r s sh t th u v w y z"
        ),
        digraphs=("ng'", "ch", "dh", "gh", "kh", "ny", "sh", "th"),
    ),
    # ---- Korean: the same words under two definitions of "letter" ---------
    # The cleanest controlled comparison in the project: one language, one
    # corpus, two units. Reported as separate env-ids, never averaged.
    "ko_jamo": Orthography("ko_jamo", _korean_jamo_alphabet(), fold=hangul_to_jamo),
    "ko_syllable": Orthography("ko_syllable", _korean_syllable_alphabet()),
    # Japanese: only kana headwords survive alphabet validation, so the
    # dictionary is exactly the words a reader can spell out.
    "ja": Orthography("ja", _japanese_alphabet(), fold=japanese_reading),
    # ---- abugidas: the akshara is the letter ------------------------------
    # Alphabets of ~900-1,800 clusters, so two words rarely share a letter and
    # a guess buys ~1 bit instead of ~3. Optimal play needs ~10 turns rather
    # than ~4. That is a deliberately harder game, not a broken one: the
    # entropy-scaled action budget covers it, and the decision-quality metrics
    # are per-action and so unaffected by episode length.
    "hi": Orthography("hi", frozenset(), cluster=True, script_range=(0x0900, 0x097F)),
    "bn": Orthography("bn", frozenset(), cluster=True, script_range=(0x0980, 0x09FF)),
    "ta": Orthography("ta", frozenset(), cluster=True, script_range=(0x0B80, 0x0BFF)),
    "te": Orthography("te", frozenset(), cluster=True, script_range=(0x0C00, 0x0C7F)),
    "ml": Orthography("ml", frozenset(), cluster=True, script_range=(0x0D00, 0x0D7F)),
    # batch 3. Marathi and Nepali share Devanagari with Hindi, so the three are
    # a script-held-fixed / language-varied control that the Latin group cannot
    # supply at this scale.
    "mr": Orthography("mr", frozenset(), cluster=True, script_range=(0x0900, 0x097F)),
    "ne": Orthography("ne", frozenset(), cluster=True, script_range=(0x0900, 0x097F)),
    "gu": Orthography("gu", frozenset(), cluster=True, script_range=(0x0A80, 0x0AFF)),
    "pa": Orthography("pa", frozenset(), cluster=True, script_range=(0x0A00, 0x0A7F)),
    "kn": Orthography("kn", frozenset(), cluster=True, script_range=(0x0C80, 0x0CFF)),
    # --- abjads ------------------------------------------------------------
    "ar": Orthography(
        "ar",
        _letters("ا ب ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ه و ي ء ؤ ئ"),
        fold=_AR_FOLD,
    ),
    "fa": Orthography(
        "fa",
        _letters("ا ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش ص ض ط ظ ع غ ف ق ک گ ل م ن و ه ی ء"),
        fold=chain(replace({"ـ": ""}), strip_marks,
                   replace({"أ": "ا", "إ": "ا", "آ": "ا", "ك": "ک", "ي": "ی", "ى": "ی"})),
    ),
    "he": Orthography(
        "he",
        _letters("א ב ג ד ה ו ז ח ט י כ ל מ נ ס ע פ צ ק ר ש ת"),
        fold=_HE_FOLD,
    ),
}


# Human-readable names. Prompts and reports address a language by name; the
# bare ISO code is ambiguous to a reader and to a model ("fil" vs "tl", "ka").
LANGUAGE_NAMES: dict[str, str] = {
    "en": "English", "id": "Indonesian", "es": "Spanish", "it": "Italian",
    "pl": "Polish", "lt": "Lithuanian", "lv": "Latvian", "is": "Icelandic",
    "de": "German", "hu": "Hungarian", "cs": "Czech", "hr": "Croatian",
    "fil": "Tagalog", "cy": "Welsh", "tr": "Turkish", "vi": "Vietnamese",
    "vi_toneless": "Vietnamese (tone-stripped)", "ru": "Russian",
    "uk": "Ukrainian", "bg": "Bulgarian", "mk": "Macedonian", "el": "Greek",
    "ka": "Georgian", "ar": "Arabic", "fa": "Persian", "he": "Hebrew",
    "sr": "Serbian", "sq": "Albanian", "eo": "Esperanto", "sk": "Slovak",
    "ms": "Malay", "fi": "Finnish", "et": "Estonian",
    "fr": "French", "pt": "Portuguese", "ro": "Romanian", "nl": "Dutch",
    "ca": "Catalan", "gl": "Galician", "eu": "Basque", "sv": "Swedish",
    "da": "Danish", "af": "Afrikaans", "sl": "Slovene", "bs": "Bosnian",
    "hy": "Armenian", "kk": "Kazakh", "ur": "Urdu", "sw": "Swahili",
    "ko_jamo": "Korean (jamo)", "ko_syllable": "Korean (syllables)",
    "ja": "Japanese", "hi": "Hindi", "bn": "Bengali", "ta": "Tamil",
    "te": "Telugu", "ml": "Malayalam", "br": "Breton",
    "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi", "ne": "Nepali",
    "kn": "Kannada", "la": "Latin", "jv": "Javanese",
    "ga": "Irish", "mt": "Maltese", "ha": "Hausa", "am": "Amharic",
    "fo": "Faroese", "ky": "Kyrgyz", "ba": "Bashkir", "tg": "Tajik",
    "oc": "Occitan", "as": "Assamese", "yo": "Yoruba", "qu": "Quechua",
    "yi": "Yiddish", "tt": "Tatar", "cv": "Chuvash", "tk": "Turkmen",
    "ce": "Chechen", "os": "Ossetian", "so": "Somali", "sc": "Sardinian",
    "ilo": "Ilocano", "su": "Sundanese", "ps": "Pashto", "sd": "Sindhi",
    "or": "Odia", "dv": "Dhivehi", "th": "Thai",
    "ckb": "Central Kurdish", "fy": "West Frisian", "si": "Sinhalese",
    "li": "Limburgish", "zh_char": "Chinese (characters)",
    "be": "Belarusian", "lb": "Luxembourgish", "ceb": "Cebuano", "az": "Azerbaijani", "uz": "Uzbek", "mn": "Mongolian",
}


# Alternative orthographies of a language already in the registry. They are
# measured on request but never counted as separate languages, and the compose
# pipeline skips them. Lives here, not in report.py, because it is a
# property of the registry, and because the main pipeline must not import the
# wordfreq-based cross-check module to learn it.
ABLATIONS = frozenset({"vi_toneless"})


if __name__ == "__main__":
    orth = ORTHOGRAPHIES["vi"]
    for word in ("trắng", "trăng", "chuột", "tiếng", "trang"):
        print(f"{word:8} -> {orth.segment(word)}")
