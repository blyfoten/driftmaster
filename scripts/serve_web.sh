#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${1:-8080}"

if [[ ! -f "$REPO_DIR/web/pkg/driftmaster_wasm.wasm" ]]; then
    "$REPO_DIR/scripts/build_wasm.sh"
fi

echo "Serving DriftMaster WebAssembly at http://127.0.0.1:${PORT}/web/"
cd "$REPO_DIR"
exec python3 -m http.server "$PORT" --bind 127.0.0.1
