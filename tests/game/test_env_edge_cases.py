"""Corner cases: malformed input, degenerate configs, and folding hazards.

The folding tests matter most. Each asserts that a guess written the way a
real model or keyboard would produce it reaches the same word the dictionary
stores -- Unicode composition, casing and positional allomorphy are exactly
where a multilingual environment silently rejects valid play.
"""

from __future__ import annotations

import unicodedata

import pytest

from game.dictionary import OPEN_CLASS, secret_dictionary
from game.env import Episode, Status, describe_repeats, select_index
from game.freqs import source_of
from game.scoring import feedback
from game.wordlists import ORTHOGRAPHIES

# -- malformed input --------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["", "   ", "12345", "!!!!!", "hello world", "a-b-c", "\n\t", "?"],
)
def test_junk_input_is_malformed_not_a_crash(text: str) -> None:
    ep = Episode("ru", 5, seed=1)
    outcome = ep.guess(text)
    assert outcome.status is Status.MALFORMED
    assert outcome.bits == 0.0
    assert outcome.feedback is None
    assert outcome.letters is None


def test_wrong_length_is_malformed_in_both_directions() -> None:
    ep = Episode("en", 5, seed=1)
    assert ep.guess("cat").status is Status.MALFORMED
    assert ep.guess("elephant").status is Status.MALFORMED


def test_repeated_letters_get_their_own_bin() -> None:
    """`allot` parses as 5 English letters but repeats `l`.

    Reported as REPEATED_LETTERS, not OUT_OF_VOCABULARY: breaking a rule the
    prompt stated is a constraint failure, while not sharing our word list is a
    lexical one, and the failure decomposition must keep them apart.
    """
    ep = Episode("en", 5, seed=1)
    outcome = ep.guess("allot")
    assert outcome.status is Status.REPEATED_LETTERS
    assert outcome.letters == ("a", "l", "l", "o", "t")
    assert "repeats 'l' at positions 2 and 3" in outcome.message
    assert outcome.bits == 0.0


def test_russian_chelovek_is_a_rule_violation_not_a_missing_word() -> None:
    """`человек` is among the commonest Russian nouns -- and repeats `е`."""
    ep = Episode("ru", 7, seed=0)
    outcome = ep.guess("человек")
    assert outcome.status is Status.REPEATED_LETTERS
    assert "vocabulary" not in outcome.message
    assert "'е' at positions 2 and 6" in outcome.message


def test_repeat_message_names_every_repeated_letter() -> None:
    """Three-way and multi-letter repeats must all be spelled out."""
    assert describe_repeats(("a", "b", "a")) == "'a' at positions 1 and 3"
    assert describe_repeats(("a", "a", "a")) == "'a' at positions 1, 2 and 3"
    assert describe_repeats(("a", "b", "a", "b")) == (
        "'a' at positions 1 and 3; 'b' at positions 2 and 4"
    )
    assert describe_repeats(("a", "b", "c")) == ""


def test_surrounding_whitespace_is_stripped() -> None:
    ep = Episode("ru", 5, seed=7)
    assert ep.guess(f"  {ep.secret.surface}\n").solved


def test_repeating_a_guess_yields_no_information() -> None:
    """Second identical guess: same feedback, no shrink, so zero bits."""
    ep = Episode("en", 5, seed=1)
    word = ep.words[0].surface
    first = ep.guess(word)
    assert first.bits > 0
    if not ep.done:
        second = ep.guess(word)
        assert second.status is Status.SCORED
        assert second.feedback == first.feedback
        assert second.bits == pytest.approx(0.0)
        assert second.regret == pytest.approx(second.optimal_bits)


# -- degenerate configuration ----------------------------------------------


def test_empty_dictionary_raises() -> None:
    """Vietnamese has no 8-letter distinct-letter syllables at all."""
    with pytest.raises(ValueError, match="no words"):
        Episode("vi", 8, seed=1)


def test_serbian_accepts_both_scripts() -> None:
    """Regression: Serbian is digraphic and Latin guesses were scored malformed.

    19% of Serbian guesses in the first sweep were valid Latin words like
    `korisnik` and `ministar`, rejected as grapheme failures. Serbian Cyrillic
    and Latin map one-to-one, so both must reach the same letters or the
    Cyrillic-vs-Latin control measures script guessing instead of script.
    """
    sr = ORTHOGRAPHIES["sr"]
    assert sr.segment("ljudi") == sr.segment("људи")
    assert sr.segment("džep") == sr.segment("џеп")
    assert sr.segment("korisnik") == tuple("корисник")
    ep = Episode("sr", 5, seed=1)
    latin = ep.secret.surface
    assert ep.guess(latin).solved


def test_welsh_is_playable_via_leipzig() -> None:
    """Regression: Welsh had no frequency source and composed to nothing.

    OpenSubtitles has no Welsh corpus at all. Leipzig supplies one, which
    matters because Welsh has 8 digraphs -- the densest hazard orthography
    available, and the case the grapheme section most needs.
    """
    assert source_of("cy") == "leipzig"
    ep = Episode("cy", 5, seed=1)
    assert len(ep.words) > 200
    assert ep.guess(ep.secret.surface).solved


def test_limit_of_one_is_a_degenerate_but_valid_game() -> None:
    ep = Episode("en", 5, seed=1, limit=1)
    assert len(ep.words) == 1
    assert ep.optimal_bits() == 0.0, "nothing left to learn"
    assert ep.guess(ep.secret.surface).solved


def test_limit_larger_than_the_dictionary_is_harmless() -> None:
    full = len(secret_dictionary("lt", 5))
    ep = Episode("lt", 5, seed=1, limit=10**9)
    assert len(ep.words) == full


def test_zero_max_actions_starts_finished() -> None:
    ep = Episode("ru", 5, seed=1, max_actions=0)
    assert ep.done and not ep.solved
    with pytest.raises(RuntimeError):
        ep.guess("время")


def test_solving_on_the_last_permitted_action_counts_as_solved() -> None:
    ep = Episode("ru", 5, seed=7, max_actions=1)
    assert ep.guess(ep.secret.surface).solved
    assert ep.solved and ep.done


@pytest.mark.parametrize("seed", [0, -1, 2**63, 10**18])
def test_extreme_seeds_are_accepted(seed: int) -> None:
    ep = Episode("en", 5, seed=seed)
    assert ep.secret in ep.words


def test_select_index_is_uniform_enough() -> None:
    """A biased selector would over-sample part of the dictionary."""
    counts = [0] * 10
    for seed in range(4000):
        counts[select_index(10, seed, "salt")] += 1
    assert min(counts) > 300, f"selection is lumpy: {counts}"


# -- folding hazards, one per script ---------------------------------------


def test_vietnamese_accepts_nfd_input() -> None:
    """macOS produces NFD, Windows NFC. Both must reach the same word."""
    ep = Episode("vi", 4, seed=0)
    nfd = unicodedata.normalize("NFD", ep.secret.surface)
    assert nfd != ep.secret.surface, "expected a decomposable secret"
    assert ep.guess(nfd).solved


def test_russian_yo_folds_to_ye() -> None:
    ru = ORTHOGRAPHIES["ru"]
    assert ru.canonical("ёлка") == ru.canonical("елка")
    ep = Episode("ru", 5, seed=1)
    spelled_with_yo = [
        w for w in ep.words if "е" in w.letters and ru.canonical("ё") not in w.surface
    ]
    assert spelled_with_yo, "sanity: some words contain е"


def test_turkish_dotted_and_dotless_i_are_distinct_letters() -> None:
    tr = ORTHOGRAPHIES["tr"]
    assert tr.canonical("I") == "ı"
    assert tr.canonical("İ") == "i"
    assert tr.canonical("ILIK") != tr.canonical("ilik")


def test_greek_final_sigma_folds() -> None:
    el = ORTHOGRAPHIES["el"]
    assert el.canonical("ΟΔΟΣ") == el.canonical("οδός") == "οδοσ"


def test_hebrew_final_forms_fold() -> None:
    he = ORTHOGRAPHIES["he"]
    assert he.canonical("שלום") == he.canonical("שלומ")


def test_arabic_hamza_carriers_fold_to_alef() -> None:
    ar = ORTHOGRAPHIES["ar"]
    assert ar.canonical("أحمد") == ar.canonical("احمد")


def test_uppercase_input_is_accepted_everywhere() -> None:
    for lang, n in [("en", 5), ("ru", 5), ("de", 5), ("cs", 5), ("el", 5)]:
        ep = Episode(lang, n, seed=2)
        assert ep.guess(ep.secret.surface.upper()).solved, lang


def test_hungarian_trigraph_is_one_letter_in_a_guess() -> None:
    """`dzs` must count as a single letter, or lengths never line up."""
    hu = ORTHOGRAPHIES["hu"]
    with_trigraph = [
        w for w in secret_dictionary("hu", 5) if "dzs" in w.letters or "cs" in w.letters
    ]
    assert with_trigraph, "expected some Hungarian digraph words"
    word = with_trigraph[0]
    assert len(word.surface) > 5, "a digraph word is longer in codepoints"
    assert hu.segment(word.surface) == word.letters


def test_digraph_word_is_playable_end_to_end() -> None:
    ep = Episode("hu", 5, seed=1)
    multi = [w for w in ep.words if len(w.surface) > 5]
    assert multi
    outcome = ep.guess(multi[0].surface)
    assert outcome.status is Status.SCORED
    assert outcome.letters is not None
    assert len(outcome.letters) == 5


# -- scoring properties -----------------------------------------------------


@pytest.mark.parametrize("lang,n", [("en", 5), ("ru", 5), ("vi", 4), ("ar", 4)])
def test_feedback_is_bounded_and_symmetric(lang: str, n: int) -> None:
    words = secret_dictionary(lang, n)[:40]
    for a in words[:12]:
        for b in words[:12]:
            fb = feedback(a.letters, b.letters)
            assert 0 <= fb.bulls <= n
            assert 0 <= fb.cows <= n
            assert fb.bulls + fb.cows <= n
            mirrored = feedback(b.letters, a.letters)
            assert (fb.bulls, fb.cows) == (mirrored.bulls, mirrored.cows)
            assert (fb.bulls == n) == (a.letters == b.letters)


def test_open_class_episode_admits_non_nouns() -> None:
    ep = Episode("en", 5, seed=1, pos=OPEN_CLASS)
    assert any(w.pos != "noun" for w in ep.words)
    non_noun = next(w for w in ep.words if w.pos != "noun")
    assert ep.guess(non_noun.surface).status is Status.SCORED


def test_noun_episode_rejects_a_word_only_present_as_a_verb() -> None:
    """The POS restriction is enforced at guess time, not just at build time."""
    nouns = {w.surface for w in secret_dictionary("en", 5)}
    every = secret_dictionary("en", 5, pos=OPEN_CLASS)
    verbs = [w for w in every if w.surface not in nouns]
    assert verbs, "expected some open-class words that are not nouns"
    ep = Episode("en", 5, seed=1)
    assert ep.guess(verbs[0].surface).status is Status.OUT_OF_VOCABULARY
