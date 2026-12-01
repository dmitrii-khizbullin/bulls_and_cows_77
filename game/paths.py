"""Filesystem layout, anchored to the package and never to the CWD.

Every data path is derived from this module, so the pipeline can be run from
anywhere (`python -m game.compose`) without silently writing caches into
whatever directory the shell happened to be in.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOCS = ROOT / "docs"

KAIKKI = DATA / "kaikki"   # streamed wiktextract lemmas, one TSV per language
FREQ = DATA / "freq"       # hermitdave frequency lists, one TXT per language
DICT = DATA / "dict"       # the secret dictionaries A, one TSV per (lang, n)
POOLS = DATA / "pools"     # wordfreq-only cross-check; generated on demand by build.py
