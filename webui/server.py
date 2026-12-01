"""A local chat-style web UI for playing Bulls & Cows manually.

Run from the repository root:

    python webui/server.py [port]

Pure stdlib on top of `game.env.Episode`; no extra dependencies. Episodes
live in memory keyed by a session id, so restarting the server forgets games.
"""

from __future__ import annotations

import json
import re
import sys
import uuid
from collections import defaultdict
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from game.compose import SANE_MIN
from game.dictionary import secret_dictionary
from game.env import Episode
from game.paths import DICT
from game.wordlists import LANGUAGE_NAMES, ORTHOGRAPHIES

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "index.html"

EPISODES: dict[str, Episode] = {}


def available_cells() -> dict[str, list[int]]:
    """lang -> sorted word lengths, from the frozen pool files on disk."""
    cells: dict[str, list[int]] = defaultdict(list)
    for path in DICT.glob("*.tsv"):
        match = re.fullmatch(r"([a-z_-]+)-(\d+)", path.stem)
        if match and match.group(1) in ORTHOGRAPHIES:
            cells[match.group(1)].append(int(match.group(2)))
    return {lang: sorted(ns) for lang, ns in cells.items()}


@cache
def playable_cells() -> dict[str, dict[int, int]]:
    """lang -> {length: word count}, only for cells an Episode can play.

    A pool file existing is not enough: the noun filter can leave the
    dictionary empty (28 of 721 cells at last count), and Episode refuses
    those. Scanning every cell reads ~15 MB of TSV once (~2 s), so cache it.
    """
    playable: dict[str, dict[int, int]] = {}
    for lang, ns in available_cells().items():
        counts = {}
        for n in ns:
            try:
                count = len(secret_dictionary(lang, n))
            except ValueError:
                count = 0
            if count:
                counts[n] = count
        if counts:
            playable[lang] = counts
    return playable


def languages_payload() -> dict:
    langs = [
        {
            "code": code,
            "name": LANGUAGE_NAMES.get(code, code),
            "lengths": sorted(counts),
            "counts": counts,
        }
        for code, counts in playable_cells().items()
    ]
    langs.sort(key=lambda entry: str(entry["name"]))
    # SANE_MIN separates the main game set from merely-playable cells; the UI
    # greys out buckets (and languages) below it rather than hiding them
    return {"threshold": SANE_MIN, "languages": langs}


def outcome_payload(episode: Episode) -> dict:
    outcome = episode.history[-1]
    return {
        "action": outcome.action,
        "guess": outcome.guess,
        "status": str(outcome.status),
        "message": outcome.message,
        "bulls": outcome.feedback.bulls if outcome.feedback else None,
        "cows": outcome.feedback.cows if outcome.feedback else None,
        "solved": outcome.solved,
        "bits": outcome.bits,
        "optimal_bits": outcome.optimal_bits,
        "regret": outcome.regret,
        "candidates_before": outcome.candidates_before,
        "candidates_after": outcome.candidates_after,
        "done": episode.done,
        "actions": episode.actions,
        "max_actions": episode.max_actions,
        "total_bits": episode.total_bits,
        "total_regret": episode.total_regret,
        "secret": episode.secret.surface if episode.done else None,
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # matches the stdlib name
        sys.stderr.write(f"{self.address_string()} - {format % args}\n")

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, payload: dict | list) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self._send(code, body, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self) -> None:
        if self.path in {"/", "/index.html"}:
            self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/languages":
            self._json(200, languages_payload())
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        try:
            if self.path == "/api/new":
                self._new_game(self._read_json())
            elif self.path == "/api/guess":
                self._guess(self._read_json())
            elif self.path == "/api/reveal":
                self._reveal(self._read_json())
            else:
                self._json(404, {"error": "not found"})
        except (KeyError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})

    def _new_game(self, req: dict) -> None:
        lang = str(req["lang"])
        n = int(req["n"])
        seed = int(req["seed"])
        try:
            episode = Episode(lang, n, seed=seed)
        except (KeyError, ValueError) as exc:
            self._json(400, {"error": str(exc)})
            return
        session = uuid.uuid4().hex
        EPISODES[session] = episode
        self._json(
            200,
            {
                "session": session,
                "rule": episode.disclosed_rule(),
                "words": len(episode.words),
                "language": LANGUAGE_NAMES.get(lang, lang),
                "n": n,
                "seed": seed,
                "max_actions": episode.max_actions,
            },
        )

    def _guess(self, req: dict) -> None:
        episode = EPISODES.get(str(req.get("session")))
        if episode is None:
            self._json(400, {"error": "unknown session; start a new game"})
            return
        if episode.done:
            self._json(400, {"error": "episode is over; start a new game"})
            return
        episode.guess(str(req["text"]))
        self._json(200, outcome_payload(episode))

    def _reveal(self, req: dict) -> None:
        # Giving up ends the game: the episode is dropped so it cannot be
        # continued after the secret has been seen.
        episode = EPISODES.pop(str(req.get("session")), None)
        if episode is None:
            self._json(400, {"error": "unknown session; start a new game"})
            return
        self._json(
            200,
            {
                "secret": episode.secret.surface,
                "actions": episode.actions,
                "candidates_remaining": episode.candidates_remaining,
            },
        )


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    cells = playable_cells()  # warm the cache before serving
    print(f"{len(cells)} languages, {sum(len(c) for c in cells.values())} playable cells")
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Bulls & Cows UI at http://127.0.0.1:{port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
