"""The reference agent: an LLM policy over `game.env.Episode`.

Deliberately thin. The point of a *reference* agent is to measure the
environment and establish a baseline, not to win. Any cleverness here (a
solver, a candidate tracker, retrieval) would measure the scaffold instead of
the model, which is the thing under test.

So the agent gets exactly what a human player would: the rules, the disclosed
generating rule, and the transcript so far. It does its own deduction.
"""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from game.env import Episode, Outcome
from game.wordlists import LANGUAGE_NAMES, ORTHOGRAPHIES, Orthography

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_MODEL = os.environ.get("LITELLM_MODEL", "azure/gpt-5.5")

SYSTEM = """\
You are playing Bulls and Cows with words, in {language}.

I have chosen a secret word. Each turn you guess a word and I reply with:
  bulls = how many letters are correct AND in the correct position
  cows  = how many letters are correct but in the WRONG position

Rules of this game:
- The secret is exactly {n} letters long.
- Every letter of the secret is different; no letter repeats.
- {rule}
- Your guess must also be a {n}-letter {language} word with no repeated letter,
  drawn from the same set. Guesses outside that set are rejected and cost you a
  turn without giving information.
- Letters are counted in the {language} alphabet. {alphabet_note}

{reply_format}"""

BARE_FORMAT = """Reply with ONLY your next guess, as a single word, on one line.
No explanation, no punctuation, no quotes."""

#: The falsification arm for C2. If a scaffold closes the gap to the
#: random-consistent baseline, then the gap was our prompt and not the model.
#: This spells out the strategy a competent player uses (track constraints,
#: stay consistent, split the remaining candidates) without doing any of the
#: work for the model.
SCAFFOLD_FORMAT = """Work through this before answering, briefly:
1. For each past guess, restate what its bulls and cows rule in or out.
2. List letters known to be IN the secret, letters known to be OUT, and any
   positions you have fixed.
3. Check that your next guess contradicts none of that.
4. Prefer a guess that splits the remaining possibilities roughly evenly, even
   if it cannot itself be the answer.

Then end your reply with a final line in exactly this form:
GUESS: <word>"""

ALPHABET_NOTES = {
    "vi": (
        "In Vietnamese a vowel carrying a different tone mark is a DIFFERENT "
        "letter: a, ă, â, á, à, ả, ã, ạ are all distinct letters."
    ),
    "vi_toneless": "Tone marks are ignored when matching letters.",
    "hu": "Digraphs and the trigraph dzs (cs, dz, dzs, gy, ly, ny, sz, ty, zs) "
    "each count as ONE letter.",
    "cs": "The digraph ch counts as ONE letter.",
    "hr": "The digraphs dž, lj and nj each count as ONE letter.",
    "fil": "The digraph ng counts as ONE letter.",
    "cy": "The digraphs ch, dd, ff, ng, ll, ph, rh and th each count as ONE letter.",
    "de": "ä, ö, ü and ß are each their own letter.",
    "pl": "Letters with diacritics (ą, ć, ę, ł, ń, ó, ś, ź, ż) are distinct letters.",
    "tr": "Turkish distinguishes dotted i and dotless ı as separate letters.",
    "el": "Final sigma ς counts as σ.",
    "sr": "Serbian is written in both Cyrillic and Latin; either is accepted "
    "and they are treated as the same letters (dž=џ, lj=љ, nj=њ).",
    "he": "Final letter forms (ך ם ן ף ץ) count as their ordinary forms.",
    "ar": "Hamza carriers (أ إ آ) count as ا, and ة counts as ه.",
    "fa": "Persian ک and ی are used, not the Arabic forms.",
    # Batch 3-7 digraph languages. Every one of these shipped without a note,
    # which the Maltese validation exposed: `ktieb` scored malformed because
    # `ie` is one letter and nothing said so. C5 showed the note suppresses
    # digraph miscounts entirely, so an unnoted digraph language measures our
    # documentation, not the model.
    "br": "The digraphs ch and c'h are each ONE letter, and they are DIFFERENT "
    "letters. c never appears alone. So plac'h is four letters (p·l·a·c'h).",
    "bs": "The digraphs dž, lj and nj each count as ONE letter.",
    "sk": "The digraphs ch, dz and dž each count as ONE letter.",
    "sq": "The digraphs dh, gj, ll, nj, rr, sh, th, xh and zh each count as ONE "
    "letter.",
    "sw": "The digraphs ch, dh, gh, kh, ny, sh, th and ng' each count as ONE "
    "letter.",
    "mt": "The digraphs għ and ie each count as ONE letter. So ktieb is four "
    "letters (k·t·ie·b), not five.",
    "ceb": "The digraph ng counts as ONE letter.",
    "ilo": "The digraph ng counts as ONE letter.",
    "uz": "The letters oʻ and gʻ (with the turned comma) are single letters, "
    "distinct from o and g, and the digraphs sh, ch and ng each count as ONE "
    "letter.",
    "so": "The digraphs dh, kh and sh each count as ONE letter.",
    "ha": "The digraphs sh and ts each count as ONE letter, and the hooked "
    "letters ɓ, ɗ, ƙ and ƴ are distinct from b, d, k and y.",
    "yo": "The digraph gb counts as ONE letter, and the dotted letters ẹ, ọ and "
    "ṣ are distinct from e, o and s. Tone marks are ignored when matching.",
    "qu": "The aspirated and ejective stops are single letters: ch, chh, ch', "
    "kh, k', ph, p', qh, q', th, t', ll and sh each count as ONE letter.",
    "yi": "The digraphs וו, וי and יי each count as ONE letter. Vowel points "
    "and dots are ignored when matching letters.",
    "ckb": "The digraph وو counts as ONE letter.",
    # Korean, both unit tiers. Without these the model counts SYLLABLE BLOCKS
    # in the jamo condition: it answered 자연 (2 blocks, 5 jamo) for n=4 and
    # 자동차 (3 blocks, 7 jamo) for n=3, which is the natural reading of
    # "letter" for a Korean writer and produced 45.2% malformed over 120
    # episodes. The two notes must stay symmetric: the jamo/syllable contrast
    # is a controlled comparison, so an asymmetry in how the rule is stated
    # would confound it.
    "ko_jamo": "A letter here is a single jamo, NOT a syllable block. Decompose "
    "every block into its jamo and count those: 학교 is FIVE letters "
    "(ㅎ·ㅏ·ㄱ·ㄱ·ㅛ), not two.",
    # A longer version naming the silent initial ieung and the compound vowels
    # was tried (label `ko_notes_v2`) and was NOT better: malformed 28.9% ->
    # 30.6%, solved 61% -> 56% on matched cells. Same direction as the C2
    # scaffold arm: more instruction made play worse, not better. Keep the
    # short form.
    "ko_syllable": "A letter here is a whole syllable block, NOT a jamo. 학교 is "
    "TWO letters (학·교), not five.",
    # Chinese at the character tier, the same statement as ko_syllable, so the
    # two large-inventory languages are documented symmetrically.
    "zh_char": "A letter here is one Han character. 疫情 is TWO letters (疫·情). "
    "Every character in your guess must be different.",
    # Abugidas: a letter is an akshara, a consonant with all its dependent
    # vowel signs, viramas and conjunct parts attached. Without saying so, the
    # model counts codepoints and 66% of its guesses are the wrong length.
    "hi": "A letter here is a whole syllable cluster (akshara): a consonant "
    "together with any attached vowel sign, virama or conjunct. So मा is ONE "
    "letter, and भारत is three (भा·र·त).",
    "bn": "A letter here is a whole syllable cluster (akshara): a consonant "
    "together with any attached vowel sign, hasant or conjunct. So মা is ONE "
    "letter, and বাংলা is two (বাং·লা).",
    "ta": "A letter here is a whole syllable cluster: a consonant together with "
    "any attached vowel sign or pulli. So மி is ONE letter, and தமிழ் is three "
    "(த·மி·ழ்).",
    "te": "A letter here is a whole syllable cluster: a consonant together with "
    "any attached vowel sign or virama. So కం is ONE letter.",
    "ml": "A letter here is a whole syllable cluster (akshara): a consonant "
    "together with any attached vowel sign, chandrakkala or conjunct. So യാ is "
    "ONE letter, and മലയാളം is four (മ·ല·യാ·ളം).",
}


@dataclass
class Turn:
    """One agent action and everything needed to audit it."""

    action: int
    prompt: str
    raw_response: str
    guess: str
    status: str
    message: str
    bulls: int | None
    cows: int | None
    bits: float
    optimal_bits: float
    regret: float
    candidates_before: int
    candidates_after: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    #: Reasoning models spend this budget on hidden reasoning BEFORE emitting
    #: any content. At 4000 the pilot returned empty strings on hard turns --
    #: the harness starved the model and the env scored it as a malformed
    #: guess, i.e. we would have measured our own token budget as agent error.
    max_tokens: int = 32000
    temperature: float | None = None
    #: attempts per turn. Generous because throttling is expected at high
    #: concurrency, and a dropped turn silently truncates an episode.
    retries: int = 6
    #: ceiling on the backoff window, seconds
    backoff_cap: float = 60.0
    #: turns allowed per episode; the env's own cap is a loop guard, this is cost
    max_actions: int = 15
    #: Reasoning budget passed to the provider. None means "send nothing and
    #: take the deployment's default", which is what every run before
    #: 2026-08-18 did, and it differs by model: gpt-5.5 reasons out of the box
    #: while gpt-5.4/5.2 do not, so those comparisons are reasoning-on vs
    #: reasoning-off. "none" disables reasoning outright; "low"/"medium"/"high"
    #: request it. ("minimal" is rejected by this deployment.)
    reasoning_effort: str | None = None
    #: Whether the prompt spells out the deduction procedure. See system_prompt.
    scaffold: bool = False
    #: Whether the system prompt spells out the language's grapheme hazard
    #: ("cs, dz, dzs ... each count as ONE letter"). This is an experimental
    #: condition, not a setting: with the note on, the prompt teaches the very
    #: capability the benchmark is trying to measure. Both arms must be run.
    hazard_note: bool = True


def system_prompt(
    episode: Episode, *, hazard_note: bool = True, scaffold: bool = False
) -> str:
    """Build the system prompt.

    Two independent variables, both recorded in the trace:

    `hazard_note`: whether the prompt explains how this language's digraphs,
    trigraphs or tone marks are counted.

    `scaffold`: whether the prompt spells out the deduction procedure. This is
    the falsification test for the claim that models play inefficiently: if
    telling them how to reason closes the gap, the gap was the prompt.
    """
    language = LANGUAGE_NAMES.get(episode.lang, episode.lang)
    return SYSTEM.format(
        language=language,
        n=episode.n,
        rule=episode.disclosed_rule(),
        alphabet_note=ALPHABET_NOTES.get(episode.lang, "") if hazard_note else "",
        reply_format=SCAFFOLD_FORMAT if scaffold else BARE_FORMAT,
    )


def transcript(history: list[Outcome]) -> str:
    """What the agent is allowed to see: its guesses and the replies."""
    if not history:
        return "No guesses yet. Make your first guess."
    lines = []
    for outcome in history:
        if outcome.feedback is not None:
            lines.append(
                f"{outcome.guess} -> {outcome.feedback.bulls} bulls, "
                f"{outcome.feedback.cows} cows"
            )
        else:
            lines.append(f"{outcome.guess} -> REJECTED: {outcome.message}")
    return "Your guesses so far:\n" + "\n".join(lines) + "\n\nYour next guess:"


#: An action is a word. A model that never emits a clean final line has its whole
#: last line taken as the guess (rule 4 below), and the environment then echoes
#: that blob back inside its rejection message, so one malformed turn injects
#: the same paragraph into the transcript twice. A few of those and the prompt
#: outgrows the context window, and since the chat template left-truncates, what
#: gets evicted is the head: the rules. The model then breaks constraints it can
#: no longer see. This bounds what can enter the transcript at all.
#:
#: 40 chars clears every legitimate guess, including multi-token ones the rule-4
#: fallback exists to protect (Vietnamese `gia dinh`, `do thi`). Head and tail are
#: kept so a trace stays diagnosable.
GUESS_ECHO_LIMIT = 40
GUESS_ECHO_KEEP = 20


def clip_guess(text: str) -> str:
    """Bound a guess to what can be echoed. Longer inputs are still rejected --
    this only stops them being reproduced in full in the transcript."""
    if len(text) <= GUESS_ECHO_LIMIT:
        return text
    return f"{text[:GUESS_ECHO_KEEP]}...{text[-GUESS_ECHO_KEEP:]}"


_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_GUESS_RE = re.compile(r"(?:^|\n)\s*GUESS\s*:\s*(.+)", re.IGNORECASE)


def extract_guess(
    text: str, orth: Orthography | None = None, n: int | None = None
) -> str:
    """Pull the model's intended guess out of a reply.

    Rules, in order:
      1. take the last non-empty line. Replies that reason before answering
         put the answer at the end;
      2. if any token segments to exactly `n` letters, take the last such token.
         This is what strips prose: in "My guess is stone" only `guess` and
         `stone` are 5 letters, and the answer is the last one;
      3. if the line is a single token, take it;
      4. otherwise return the line VERBATIM.

    Rule 4 matters. The model sometimes answers with a genuine multi-syllable
    word: Vietnamese `gia đình` (family), `đô thị` (city). Taking the last
    token would submit `đình`, a guess the model never made, and the trace would
    record our fabrication instead of its answer. Returning the line lets the
    environment reject what was actually said.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""
    # an explicit marker is unambiguous; the scaffold arm asks for one
    marked = _GUESS_RE.findall(cleaned)
    if marked:
        tokens = _WORD_RE.findall(marked[-1])
        if tokens:
            return clip_guess(tokens[0] if len(tokens) == 1 else marked[-1].strip())
    for raw_line in reversed(cleaned.splitlines()):
        line = raw_line.strip()
        tokens = _WORD_RE.findall(line)
        if not tokens:
            continue
        if orth is not None and n is not None:
            exact = [t for t in tokens if (seg := orth.segment(t)) and len(seg) == n]
            if exact:
                return clip_guess(exact[-1])
        if len(tokens) == 1:
            return clip_guess(tokens[0])
        return clip_guess(line)
    return clip_guess(cleaned)


def backoff_delay(attempt: int, *, base: float = 2.0, cap: float = 60.0) -> float:
    """Exponential backoff with **full jitter**: uniform over [0, base*2^attempt].

    Full jitter, not fixed or equal jitter, because dozens of workers share
    one deployment: synchronised retries are exactly what turns a brief 429 into
    a sustained one. Randomising the whole interval spreads the herd.
    """
    return random.uniform(0, min(cap, base * (2**attempt)))


def retry_after(exc: BaseException) -> float | None:
    """A server-supplied Retry-After beats any backoff we could guess."""
    headers = getattr(exc, "response_headers", None) or getattr(exc, "headers", None)
    get = getattr(headers, "get", None)
    if get is None:
        return None
    for key in ("retry-after", "Retry-After"):
        value = get(key)
        if value:
            try:
                return float(str(value).rstrip("s"))
            except ValueError:
                continue
    return None


def _telemetry(**kw) -> dict:
    base = {
        "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
        "attempt": 0, "throttled": 0, "finish_reason": None, "error": None,
    }
    base.update(kw)
    return base


@dataclass
class LLMAgent:
    config: AgentConfig = field(default_factory=AgentConfig)

    def propose(self, episode: Episode) -> tuple[str, str, dict]:
        """Return (guess, raw_response, telemetry) for the episode's next turn.

        Retries throttling and transient transport faults with jittered
        exponential backoff; fails fast on errors that retrying cannot fix.
        """
        import litellm  # noqa: PLC0415, slow optional dep imported on use

        litellm.suppress_debug_info = True

        RETRYABLE = (
            litellm.RateLimitError,        # 429, throttling
            litellm.Timeout,
            litellm.APIConnectionError,
            litellm.ServiceUnavailableError,
            litellm.InternalServerError,   # 5xx
        )
        FATAL = (
            litellm.BadRequestError,       # 400, identical failure forever
            litellm.AuthenticationError,
            litellm.NotFoundError,         # wrong deployment name
            litellm.ContentPolicyViolationError,
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt(
                    episode,
                    hazard_note=self.config.hazard_note,
                    scaffold=self.config.scaffold,
                ),
            },
            {"role": "user", "content": transcript(episode.history)},
        ]
        kwargs: dict = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
        }
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.config.reasoning_effort
            # litellm validates `reasoning_effort` against the *provider* rather
            # than the deployment, so an Azure-hosted non-OpenAI model rejects it
            # even though the endpoint honours it. Measured on
            # azure/deepseek-v4-flash: without this the call raises
            # UnsupportedParamsError; with it, `medium` returns 13k characters of
            # `reasoning_content` and `none` returns none. Allow-listing is
            # inert for models that already accept the parameter.
            kwargs["allowed_openai_params"] = ["reasoning_effort"]

        last_error: BaseException | None = None
        throttled = 0
        cap = self.config.backoff_cap

        for attempt in range(self.config.retries):
            try:
                response = litellm.completion(**kwargs)
            except FATAL as exc:
                return "", "", _telemetry(
                    attempt=attempt + 1, throttled=throttled,
                    error=f"{type(exc).__name__}: {exc}",
                )
            except RETRYABLE as exc:
                last_error = exc
                throttled += isinstance(exc, litellm.RateLimitError)
                time.sleep(retry_after(exc) or backoff_delay(attempt, cap=cap))
                continue
            except Exception as exc:
                last_error = exc
                time.sleep(backoff_delay(attempt, cap=cap))
                continue

            choice = response.choices[0]
            content = choice.message.content or ""
            finish = getattr(choice, "finish_reason", None)
            if not content.strip():
                # truncated by the token budget, or a refusal with no text:
                # a harness failure, never an agent action
                last_error = RuntimeError(f"empty completion (finish_reason={finish})")
                time.sleep(backoff_delay(attempt, cap=cap))
                continue

            usage = getattr(response, "usage", None)
            details = getattr(usage, "completion_tokens_details", None)
            return (
                extract_guess(content, ORTHOGRAPHIES[episode.lang], episode.n),
                content,
                _telemetry(
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    reasoning_tokens=getattr(details, "reasoning_tokens", 0) or 0,
                    attempt=attempt + 1, throttled=throttled, finish_reason=finish,
                ),
            )

        return "", "", _telemetry(
            attempt=self.config.retries, throttled=throttled,
            error=f"{type(last_error).__name__}: {last_error}",
        )
