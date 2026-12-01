#!/usr/bin/env bash
# Retrieve the third-party corpora the answer sets derive from.
#
# These are not redistributed with the bundle: the Wiktionary dumps are 3.4 GB
# and regenerate in place upstream, and the frequency lists carry their own
# licences. SHA256SUMS pins the exact versions the paper's numbers were
# measured on, and the same digests appear in game/CORPUS.lock.
#
#   corpora/fetch.sh            fetch everything
#   corpora/fetch.sh en de fr   fetch these languages only
#
# Writes into game/data/kaikki/ and game/data/freq/. Requires curl.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -m game.kaikki "$@"
python3 -m game.freqs  "$@"
echo
echo "Verify against the pinned versions, from this bundle's root:"
echo "  shasum -a 256 -c corpora/SHA256SUMS"
