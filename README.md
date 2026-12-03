# BaC-77: Multilingual Bulls & Cows

A word-guessing environment in 77 languages for measuring how well a language
model chooses its moves, not only whether it finishes.

**Paper:** [Multilingual Bulls & Cows: Large Language Models Play Worse Than a
Simple Algorithmic Policy](https://arxiv.org/abs/2612.01210), Dmitrii Khizbullin
and David R. Pugh, arXiv:2612.01210, 2026. If you use this benchmark, please
cite it:

```bibtex
@misc{khizbullin2026bac77,
  title         = {Multilingual Bulls \& Cows: Large Language Models Play Worse Than a Simple Algorithmic Policy},
  author        = {Khizbullin, Dmitrii and Pugh, David R.},
  year          = {2026},
  eprint        = {2612.01210},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.01210}
}
```

The environment draws a secret word. The player guesses a word of the same
length and is told two numbers: how many letters are correct and in place
(bulls) and how many occur elsewhere in the secret (cows). The set of legal
guesses equals the set of possible answers, so the most informative guess at
every turn is computable by enumeration, and the information a player throws
away can be counted exactly, in bits.

## Install

Python 3.12 or newer.

```bash
git clone https://github.com/dmitrii-khizbullin/bulls_and_cows_77
cd bulls_and_cows_77
pip install -e .            # environment, scorer, reference policies
pip install -e '.[agent]'   # adds LiteLLM, to run a language model
pip install -e '.[dev]'     # adds pytest; run the suite with `pytest`
```

`regex` is capped at 2025.11.3 on purpose. Later releases split Indic scripts
into grapheme clusters differently, and the answer sets were built with the
earlier behaviour.

## Play one episode

```python
from game.env import Episode

ep = Episode("en", 4, seed=0)      # language, word length, seed
out = ep.guess("ramp")
print(out.status, out.feedback)    # scored Feedback(bulls=1, cows=0)
print(out.bits, out.optimal_bits)  # information gained, and the best available
print(out.candidates_after)        # words still consistent with every reply
print(ep.total_regret, ep.solved)
```

A guess that is malformed, out of vocabulary or repeated gains 0 bits and is
charged the full optimum for that turn.

To play in a browser, run `python webui/server.py` and open
`http://127.0.0.1:8765/`.

## Evaluate a model

```bash
# credentials for your provider go in ref_agent/.env, read by LiteLLM
python -m ref_agent.sweep --model <litellm-model-name> --seeds 3
python -m ref_agent.sweep --langs ru vi --seeds 3     # a subset of languages
python -m ref_agent.stats ref_agent/traces/<stamp>    # eta, OPR@1bit, OPR@0 with CIs
```

The reference agent is deliberately thin: the model receives the rules and the
transcript so far, with no candidate tracker, solver or word list.

## Reproduce the paper's numbers

```bash
# per-arm eta, OPR@1bit, OPR@0 with cluster-bootstrap confidence intervals
python -m ref_agent.stats ref_agent/traces/<stamp>

# paired comparison between two arms
python -m ref_agent.stats ref_agent/traces/<a> ref_agent/traces/<b>

# the two reference policies
python -m ref_agent.anchors --policy random_consistent --seeds 3
python -m ref_agent.anchors --policy entropy_optimal   --seeds 3
```

The episode traces behind the paper (13 arms, 9,454 episodes, one JSON file per
episode) are in `bac77-traces.zip` at the repository root. Unpack them before
running the commands above:

```bash
unzip -q bac77-traces.zip      # creates ref_agent/traces/<stamp>/
```

`anchors/random_consistent.json` and `anchors/entropy_optimal.json` hold the
scored output of the two reference-policy commands. `entropy_optimal` returns
eta of exactly 1.000 by construction and doubles as a self-test of the scorer.

## Training and validation split

For reinforcement-learning use the benchmark has an official split on the
episode seed: even seeds are the training half and odd seeds the held-out
validation half. Every language, word length and difficulty appears in both
halves, so the validation half has the same distribution as the full mix. The
paper's numbers are on the full mix, seeds 0, 1 and 2 of every cell.

```python
from game.env import Episode
from game.splits import episodes

for lang, n, seed in episodes("train", seeds_per_cell=2, shuffle=True):
    ep = Episode(lang, n, seed=seed)     # 305 cells per seed, even seeds only
    ...

validation = episodes("validation", seeds_per_cell=1)   # odd seeds
```

`python -m game.splits train --seeds 2` prints the same list, one episode per
line, for use outside Python.

## Layout

```
game/                the environment
  data/dict/         721 answer sets (.tsv), language x word length
  data/kaikki/       the Wiktionary harvest the answer sets are built from
  CORPUS.lock        every input artifact pinned by SHA-256
ref_agent/           the reference player, the scorer, the sweep driver
anchors/             the two reference policies, scored on the paper's mix
corpora/             fetch script and hashes for the third-party sources
webui/               play by hand in a browser
tests/               the test suite
bac77-traces.zip     the paper's episode traces
```

Answer sets are one file per language and word length, `<lang>-<n>.tsv`:

```
rank    zipf    word    graphemes            part-of-speech
899     3.50    ramp    r a m p              noun
```

`graphemes` is the word split into the units the game scores, which is what
lets the same rules apply to alphabets, abugidas, abjads and syllabaries.

## Third-party corpora

The Wiktionary dumps and frequency lists the answer sets derive from are not
redistributed. `corpora/fetch.sh` retrieves them and `corpora/SHA256SUMS` pins
the exact versions, the same ones recorded in `game/CORPUS.lock`.

## Licence

Code: MIT (`LICENSE`). Data: see `DATA_LICENSE.md`; the answer sets derive from
Wiktionary and are CC BY-SA 4.0.
