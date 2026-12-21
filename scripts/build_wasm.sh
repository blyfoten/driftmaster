#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

CARGO_BIN="${CARGO_WASM_BIN:-$HOME/.cargo/bin/cargo}"
if [[ ! -x "$CARGO_BIN" ]]; then
    CARGO_BIN="cargo"
fi

echo "Building driftmaster-wasm (wasm32-unknown-unknown --release)..."
"$CARGO_BIN" build -p driftmaster-wasm --target wasm32-unknown-unknown --release

mkdir -p "$REPO_DIR/web/pkg"
cp "$REPO_DIR/target/wasm32-unknown-unknown/release/driftmaster_wasm.wasm" \
   "$REPO_DIR/web/pkg/driftmaster_wasm.wasm"

ls -lh "$REPO_DIR/web/pkg/driftmaster_wasm.wasm"
