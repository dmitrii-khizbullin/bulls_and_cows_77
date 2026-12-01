# Data licence

The code in this repository is under the MIT licence (`LICENSE`). The data is
not: it derives from third-party sources and carries their terms.

| data | derived from | licence |
|---|---|---|
| `game/data/dict/*.tsv` (answer sets) | Wiktionary, via kaikki.org; ranked with the frequency lists below | CC BY-SA 4.0 |
| `game/data/kaikki/*.tsv` (Wiktionary harvest) | Wiktionary, via kaikki.org | CC BY-SA 4.0 |
| `game/data/ja_readings.json`, `game/data/zh_simplify.json` | Wiktionary, via kaikki.org | CC BY-SA 4.0 |

Frequency ranks come from hermitdave/FrequencyWords (OpenSubtitles 2018) and,
for the languages it cannot rank, from the Leipzig Corpora Collection. Neither
is redistributed here; `corpora/fetch.sh` retrieves them and
`corpora/SHA256SUMS` pins the versions used. Check each source's own terms
before redistributing anything fetched that way.

Episode traces and the scored reference-policy outputs in `anchors/` are our
own and are released under CC BY 4.0.
