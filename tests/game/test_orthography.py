"""Segmentation: what counts as a letter, and where greedy matching is arbitrary."""

from __future__ import annotations

import pytest

from game.dictionary import ambiguity
from game.wordlists import ORTHOGRAPHIES


def test_welsh_greedy_parse_is_the_documented_one() -> None:
    """specification.md section 4.2: `dengar` is the known-wrong greedy parse."""
    cy = ORTHOGRAPHIES["cy"]
    assert cy.segment("dengar") == ("d", "e", "ng", "a", "r")
    assert cy.count_segmentations("dengar") == 2, "should admit n+g as well as ng"
    assert cy.count_segmentations("brown") == 1, "should be unambiguous"


def test_longest_match_prefers_the_trigraph() -> None:
    hu = ORTHOGRAPHIES["hu"]
    parsed = hu.segment("dzsungel")
    assert parsed is not None
    assert parsed[0] == "dzs", "dzs must beat dz which must beat d"


def test_off_alphabet_words_are_rejected() -> None:
    assert ORTHOGRAPHIES["en"].segment("café") is None
    assert ORTHOGRAPHIES["ru"].segment("hello") is None


def test_canonical_is_idempotent() -> None:
    """Canonicalising twice must equal canonicalising once, or joins break."""
    for lang, sample in [
        ("ru", "ЁЛКА"),      # ЁЛКА -> ёлка -> елка
        ("tr", "Iİstanbul"),
        ("vi", "TrẮNG"),
        ("el", "ΟΔΟΣ"),      # final sigma
        ("he", "שלום"),      # final mem
    ]:
        orth = ORTHOGRAPHIES[lang]
        once = orth.canonical(sample)
        assert orth.canonical(once) == once, f"{lang} canonical is not idempotent"


def test_turkish_dotless_i_casing() -> None:
    tr = ORTHOGRAPHIES["tr"]
    assert tr.canonical("I") == "ı", "dotted-capital I lowercases to dotless"
    assert tr.canonical("İ") == "i", "dotted capital lowercases to dotted i"


def test_vietnamese_is_tone_exact() -> None:
    """Tone-bearing vowels are distinct letters, so trắng and trăng differ."""
    vi = ORTHOGRAPHIES["vi"]
    assert len(vi.alphabet) == 89
    assert vi.segment("trắng") != vi.segment("trăng")
    toneless = ORTHOGRAPHIES["vi_toneless"]
    assert toneless.segment("trắng") == toneless.segment("trăng")


@pytest.mark.parametrize("lang", ["en", "ru", "el", "he", "ar", "ka"])
def test_languages_without_digraphs_are_never_ambiguous(lang: str) -> None:
    assert ambiguity(lang, 5).ambiguous == 0


@pytest.mark.parametrize("lang", ["cs", "hu", "hr", "fil"])
def test_digraph_languages_report_an_ambiguity_rate(lang: str) -> None:
    """Non-zero and bounded: it is an upper bound on mis-segmentation."""
    result = ambiguity(lang, 5)
    assert result.total > 0
    assert 0.0 < result.rate < 0.5, f"{lang} rate {result.rate:.1%} is implausible"


def test_breton_trigraph_beats_the_digraph() -> None:
    """`c'h` is one letter and must win longest-match against `ch`.

    Breton is the only registry entry whose alphabet contains punctuation. If
    `_units` ever stopped sorting longest-first, `plac'h` would segment as
    p-l-a-c-'-h and every c'h word would be rejected as off-alphabet.
    """
    br = ORTHOGRAPHIES["br"]
    assert "c'h" in br.alphabet and "ch" in br.alphabet
    assert br._units == ("c'h", "ch")
    assert br.segment("plac'h") == ("p", "l", "a", "c'h")
    assert br.segment("chadenn") == ("ch", "a", "d", "e", "n", "n")
    assert br.segment("alc'hwez") == ("a", "l", "c'h", "w", "e", "z")
    # `c` never stands alone in Breton, so a bare c is off-alphabet.
    assert br.segment("cat") is None


def test_breton_folds_accents_but_keeps_enye() -> None:
    """n-tilde marks nasalisation and is a letter; the vowel accents are not."""
    br = ORTHOGRAPHIES["br"]
    assert br.segment("kuñv") == ("k", "u", "ñ", "v")
    assert br.canonical("hê") == "he"
    assert br.canonical("ùa") == "ua"


def test_breton_accepts_every_apostrophe_variant() -> None:
    """Breton is written with U+0027, U+2019 and U+02BC interchangeably.

    gpt-5.5 emitted `marc’h` during validation and it scored malformed,
    which is a harness artifact rather than a model error.
    """
    br = ORTHOGRAPHIES["br"]
    expected = ("m", "a", "r", "c'h")
    for apos in ("'", "’", "ʼ", "‘"):
        assert br.segment(br.canonical(f"marc{apos}h")) == expected, apos


def test_chinese_folds_traditional_to_simplified() -> None:
    """kaikki lemmatises Chinese in traditional characters while the corpus and
    the models use simplified. Without the fold 78.1% of guesses were rejected:
    the answer set held 中國 and every model guessed 中国.
    """
    zh = ORTHOGRAPHIES["zh_char"]
    for trad, simp in [("中國", "中国"), ("學生", "学生"), ("問題", "问题")]:
        assert zh.canonical(trad) == zh.canonical(simp)
        assert zh.segment(zh.canonical(trad)) == zh.segment(zh.canonical(simp))
    # characters identical in both scripts must be left alone -- kaikki's own
    # form data wrongly claims 中央 simplifies to 当央
    assert zh.canonical("中央") == "中央"


def test_japanese_resolves_kanji_to_its_reading() -> None:
    """kaikki lemmatises native Japanese under the kanji spelling, so a
    kana-only harvest kept 90% katakana loanwords (シリーズ, アルバム). Folding
    kanji onto the reading restores the native vocabulary and makes a guess in
    either script count as the same word.
    """
    ja = ORTHOGRAPHIES["ja"]
    for kanji, reading in [("猫", "ねこ"), ("学校", "がっこう"), ("時間", "じかん")]:
        assert ja.canonical(kanji) == reading
        assert ja.segment(ja.canonical(kanji)) == ja.segment(ja.canonical(reading))
    # 学校 is four kana, not two characters
    assert ja.segment(ja.canonical("学校")) == ("が", "っ", "こ", "う")
    # katakana still folds to hiragana
    assert ja.canonical("ラーメン") == "らーめん"
