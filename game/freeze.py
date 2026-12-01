"""Write CORPUS.lock: the fingerprint of every artifact the answer sets depend on.

    python -m game.freeze            # regenerate
    python -m game.freeze --check    # verify nothing drifted

The answer sets are the paper's artifact, so a reader must be able to tell
whether the dictionaries they hold are the ones the numbers were measured on.
Committing `data/dict/` covers that directly. The two upstream sources cannot be
committed (3.4 GB of wiktextract dumps and 678 MB of frequency corpora) and
kaikki *regenerates its dumps in place*, so "download Wiktionary" is not a
reproducible instruction. Their hashes are pinned here instead.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .paths import DATA

LOCK = Path(__file__).resolve().parent / "CORPUS.lock"


def digest(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def snapshot() -> dict:
    out: dict = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "committed": {},
        "pinned": {},
    }
    for group, pattern in (("dict", "dict/*.tsv"),
                           ("kaikki_harvest", "kaikki/*.tsv"),
                           ("derived", "*.json")):
        files = sorted(DATA.glob(pattern))
        out["committed"][group] = {
            "files": len(files),
            "bytes": sum(f.stat().st_size for f in files),
            "sha256": {f.name: digest(f) for f in files},
        }
    for group, pattern in (("kaikki_dumps", "kaikki/*.jsonl"),
                           ("frequency", "freq/*.txt")):
        files = sorted(DATA.glob(pattern))
        out["pinned"][group] = {
            "files": len(files),
            "bytes": sum(f.stat().st_size for f in files),
            "sha256": {f.name: digest(f) for f in files},
        }
    return out


def main(argv: list[str]) -> int:
    fresh = snapshot()
    if "--check" not in argv:
        LOCK.write_text(json.dumps(fresh, indent=1, sort_keys=True), encoding="utf-8")
        for kind in ("committed", "pinned"):
            for g, v in fresh[kind].items():
                print(f"  {kind:9} {g:15} {v['files']:4d} files  {v['bytes']/1e6:8.1f} MB")
        print(f"wrote {LOCK}")
        return 0
    if not LOCK.exists():
        print("no CORPUS.lock; run `python -m game.freeze` first")
        return 1
    old = json.loads(LOCK.read_text(encoding="utf-8"))
    drift = []
    for kind in ("committed", "pinned"):
        for g in old[kind]:
            a, b = old[kind][g]["sha256"], fresh[kind].get(g, {}).get("sha256", {})
            for name in sorted(set(a) | set(b)):
                if a.get(name) != b.get(name):
                    drift.append(f"{kind}/{g}/{name}")
    if drift:
        print(f"DRIFT: {len(drift)} artifacts differ from the lock")
        for d in drift[:20]:
            print("   ", d)
        return 1
    print(f"clean: every artifact matches CORPUS.lock (generated {old['generated']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
