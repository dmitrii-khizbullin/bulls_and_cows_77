"""Structural guarantees the specification makes about the package itself."""

from __future__ import annotations

import subprocess
import sys

from game.paths import DATA, DICT, FREQ, KAIKKI, ROOT
from game.wordlists import ORTHOGRAPHIES

BLOCK_WORDFREQ = """
import sys
class Blocker:
    def find_module(self, name, path=None):
        if name == "wordfreq":
            return self
    def load_module(self, name):
        raise ImportError("wordfreq is blocked")
sys.meta_path.insert(0, Blocker())
import game.compose, game.kaikki, game.freqs
import game.dictionary, game.scoring, game.baseline
assert "wordfreq" not in sys.modules
"""


def test_main_pipeline_does_not_import_wordfreq() -> None:
    """specification.md sections 1 and 5: wordfreq is the cross-check path only.

    Run in a subprocess because this process has almost certainly imported it
    already via game.report.
    """
    proc = subprocess.run(
        [sys.executable, "-c", BLOCK_WORDFREQ],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.strip()


def test_paths_are_package_anchored() -> None:
    """Caches must not depend on the working directory."""
    assert DATA.parent == ROOT
    for path in (KAIKKI, FREQ, DICT):
        assert path.parent == DATA
        assert path.is_absolute()


def test_no_orphan_data_files() -> None:
    """Every data file maps to a live registry entry."""
    for path in KAIKKI.glob("*.tsv"):
        assert path.stem in ORTHOGRAPHIES, f"orphan harvest: {path.name}"
    for path in DICT.glob("*.tsv"):
        lang = path.stem.rsplit("-", 1)[0]
        assert lang in ORTHOGRAPHIES, f"orphan dictionary: {path.name}"
