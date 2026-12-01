"""The agent-facing environment: one `Episode` is one game.

Everything an agent can do is `Episode.guess(text)`. The episode owns the
secret, the live candidate set, and the information accounting.

Two design decisions from the specification are load-bearing here:

*Bits, not turns.* The metric is regret in bits, not turns-to-solve. A guess
that cannot be the answer but partitions the candidate set is a probe, and
probing is optimal play: Wordle's information-maximising guess is frequently
a word already ruled out. Counting turns would penalise it. Every action is
scored as `optimal_bits - realised_bits` against the entropy-optimal guess for
the candidate set at that moment.

*No retry hyperparameter.* A rejected guess realises 0 bits and incurs the full
optimal regret, so invalid guesses are priced continuously: one typo costs
little, alphabet-sweeping costs enormously. There is no `max_retries` to choose
and defend. `max_actions` exists only so the loop terminates; it is a timeout.

The answer set and the guess set are identical (A == G), which makes the
baseline exact.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cache

import numpy as np

from .baseline import best_guess, encode_words, feedback_matrix
from .dictionary import NOUN, Word, secret_dictionary
from .scoring import Feedback, feedback
from .wordlists import LANGUAGE_NAMES, ORTHOGRAPHIES

MAX_ACTIONS = 50  # loop termination only; a timeout, not a tunable penalty


class Status(StrEnum):
    """Why an action scored what it did."""

    SCORED = "scored"
    #: not parseable as `n` letters of this language's alphabet
    MALFORMED = "malformed"
    #: n letters, but a letter repeats. The house rule was stated and broken
    REPEATED_LETTERS = "repeated_letters"
    #: well formed, distinct letters, but not one of this game's words
    OUT_OF_VOCABULARY = "out_of_vocabulary"


@dataclass(frozen=True)
class Outcome:
    """The result of one action. `message` is the only field an agent sees."""

    action: int
    guess: str
    status: Status
    message: str
    letters: tuple[str, ...] | None = None
    feedback: Feedback | None = None
    solved: bool = False
    bits: float = 0.0
    optimal_bits: float = 0.0
    candidates_before: int = 0
    candidates_after: int = 0

    @property
    def regret(self) -> float:
        """Information left on the table, in bits. Never negative."""
        return max(0.0, self.optimal_bits - self.bits)


@dataclass(frozen=True)
class Tables:
    """Everything derived from a rule set, shared by every episode using it."""

    words: tuple[Word, ...]
    codes: np.ndarray
    index: dict[tuple[str, ...], int]


@cache
def _tables(lang: str, n: int, pos: frozenset[str], limit: int | None) -> Tables:
    """Dictionary, its full N x N feedback matrix, and a letter-tuple index.

    Cached per rule set, not per episode: the matrix is N^2 bytes, which
    is why N is capped around 20,000.
    """
    words = secret_dictionary(lang, n, pos=pos, limit=limit)
    if not words:
        raise ValueError(f"no words for {lang} at n={n}")
    positions, presence, _ = encode_words([w.letters for w in words])
    return Tables(
        words=words,
        codes=feedback_matrix(positions, presence),
        index={w.letters: i for i, w in enumerate(words)},
    )


def describe_repeats(letters: tuple[str, ...]) -> str:
    """Name each repeated letter and where it occurs, 1-indexed.

    The prompt already states the distinct-letter rule, so a rejection that
    only restates it teaches nothing. Naming the letter and its positions makes
    the feedback actionable and keeps the trace diagnosable.
    """
    parts = []
    for unit in sorted({u for u in letters if letters.count(u) > 1}):
        spots = [str(i) for i, u in enumerate(letters, 1) if u == unit]
        where = " and ".join([", ".join(spots[:-1]), spots[-1]]).lstrip(", ")
        parts.append(f"'{unit}' at positions {where}")
    return "; ".join(parts)


def select_index(count: int, seed: int, salt: str) -> int:
    """Deterministic pseudo-random index.

    A keyed digest, never `random.Random`, so the same seed picks the same
    secret on every platform, Python version and interpreter build. The salt
    carries the rules, so one seed gives different secrets for different games.
    """
    digest = hashlib.blake2b(f"{salt}|{seed}".encode(), digest_size=16).digest()
    return int.from_bytes(digest, "big") % count


@dataclass
class Episode:
    """One game. Construct with a seed; the seed alone fixes the secret.

    >>> ep = Episode("ru", 5, seed=7)
    >>> ep.guess(ep.secret.surface).solved
    True
    """

    lang: str
    n: int
    seed: int
    pos: frozenset[str] = NOUN
    limit: int | None = None
    max_actions: int = MAX_ACTIONS

    history: list[Outcome] = field(default_factory=list, init=False)
    _candidates: np.ndarray = field(init=False, repr=False)
    _secret_index: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.lang not in ORTHOGRAPHIES:
            raise KeyError(f"unknown language {self.lang!r}")
        tables = _tables(self.lang, self.n, self.pos, self.limit)
        self._candidates = np.arange(len(tables.words), dtype=np.intp)
        self._secret_index = select_index(len(tables.words), self.seed, self.salt)

    # -- rules ------------------------------------------------------------

    @property
    def salt(self) -> str:
        """The rules, as a string. Two episodes agreeing here share a game."""
        pos = ",".join(sorted(self.pos))
        return f"{self.lang}|{self.n}|{pos}|{self.limit}"

    @property
    def tables(self) -> Tables:
        return _tables(self.lang, self.n, self.pos, self.limit)

    @property
    def words(self) -> tuple[Word, ...]:
        return self.tables.words

    @property
    def codes(self) -> np.ndarray:
        return self.tables.codes

    def disclosed_rule(self) -> str:
        """The generating rule, for the system prompt.

        Disclosing it reveals no words but makes the answer set reconstructible
        from the model's own lexical knowledge, which is the capability under
        test. This is what defuses the objection that a hidden vocabulary makes
        rejections unfair.
        """
        kinds = " or ".join(sorted(self.pos))
        name = LANGUAGE_NAMES.get(self.lang, self.lang)
        return (
            f"The secret is one of the {len(self.words)} most frequent "
            f"{name} {kinds} lemmas that are exactly {self.n} letters long and "
            f"whose letters are all different. Letters are counted in the "
            f"{name} alphabet, not in Unicode codepoints."
        )

    # -- state ------------------------------------------------------------

    @property
    def secret(self) -> Word:
        """The answer. Never put this in a prompt."""
        return self.words[self._secret_index]

    @property
    def actions(self) -> int:
        return len(self.history)

    @property
    def candidates_remaining(self) -> int:
        return int(self._candidates.size)

    @property
    def solved(self) -> bool:
        return bool(self.history) and self.history[-1].solved

    @property
    def done(self) -> bool:
        return self.solved or self.actions >= self.max_actions

    @property
    def total_bits(self) -> float:
        return sum(o.bits for o in self.history)

    @property
    def total_regret(self) -> float:
        return sum(o.regret for o in self.history)

    # -- acting -----------------------------------------------------------

    def optimal_bits(self) -> float:
        """Expected bits from the best available guess, given what is known."""
        if self._candidates.size <= 1:
            return 0.0
        pool = np.arange(len(self.words), dtype=np.intp)
        return best_guess(self.codes, self._candidates, pool)[1]

    def guess(self, text: str) -> Outcome:
        """Submit one guess. Always returns an Outcome; never raises on input."""
        if self.done:
            raise RuntimeError("episode is over")

        orth = ORTHOGRAPHIES[self.lang]
        before = self.candidates_remaining
        optimal = self.optimal_bits()
        action = self.actions + 1

        letters = orth.segment(text.strip())
        if letters is None or len(letters) != self.n:
            return self._record(
                Outcome(
                    action=action,
                    guess=text,
                    status=Status.MALFORMED,
                    message=(
                        f"'{text}' is not {self.n} letters of the "
                        f"{LANGUAGE_NAMES.get(self.lang, self.lang)} alphabet. "
                        f"Reply with a single {self.n}-letter word."
                    ),
                    optimal_bits=optimal,
                    candidates_before=before,
                    candidates_after=before,
                )
            )

        repeats = describe_repeats(letters)
        if repeats:
            # A separate bin from OUT_OF_VOCABULARY on purpose. Breaking a rule
            # that was stated in the prompt is a constraint-following failure;
            # not sharing our word list is a lexical one. Merging them would
            # blur the very decomposition this benchmark reports. Russian
            # `человек` repeats `е`, and calling that a vocabulary miss is
            # both wrong and uninformative.
            return self._record(
                Outcome(
                    action=action,
                    guess=text,
                    letters=letters,
                    status=Status.REPEATED_LETTERS,
                    message=(
                        f"'{text}' repeats {repeats}. Every letter must be "
                        f"different: reply with a {self.n}-letter "
                        f"{LANGUAGE_NAMES.get(self.lang, self.lang)} word whose "
                        f"{self.n} letters are all distinct."
                    ),
                    optimal_bits=optimal,
                    candidates_before=before,
                    candidates_after=before,
                )
            )

        index = self._index_of(letters)
        if index is None:
            return self._record(
                Outcome(
                    action=action,
                    guess=text,
                    letters=letters,
                    status=Status.OUT_OF_VOCABULARY,
                    # deliberately NOT "not a word": the vocabulary is a
                    # frequency-truncated list, so real words sit outside it and
                    # calling them non-words would corrupt the model's reasoning
                    message=(
                        f"'{text}' is not in this game's vocabulary. "
                        f"It costs the same as any other guess."
                    ),
                    optimal_bits=optimal,
                    candidates_before=before,
                    candidates_after=before,
                )
            )

        fb = feedback(self.secret.letters, letters)
        self._candidates = self._candidates[
            self.codes[index, self._candidates] == self.codes[index, self._secret_index]
        ]
        after = self.candidates_remaining
        solved = index == self._secret_index
        return self._record(
            Outcome(
                action=action,
                guess=text,
                letters=letters,
                status=Status.SCORED,
                message=f"{fb.bulls} bulls, {fb.cows} cows",
                feedback=fb,
                solved=solved,
                bits=float(np.log2(before / after)) if after else 0.0,
                optimal_bits=optimal,
                candidates_before=before,
                candidates_after=after,
            )
        )

    # -- internals --------------------------------------------------------

    def _record(self, outcome: Outcome) -> Outcome:
        self.history.append(outcome)
        return outcome

    def _index_of(self, letters: tuple[str, ...]) -> int | None:
        return self.tables.index.get(letters)
