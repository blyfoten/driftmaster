#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="/home/pappa/git/driftmaster"
cd "$REPO_DIR"

REL_BIN="$REPO_DIR/target/release/driftmaster"
DBG_BIN="$REPO_DIR/target/debug/driftmaster"

if [[ $# -eq 0 ]]; then
    set -- --vehicle summit --cam chase
fi

if [[ -x "$REL_BIN" && ( ! -x "$DBG_BIN" || "$REL_BIN" -nt "$DBG_BIN" ) ]]; then
    exec "$REL_BIN" "$@"
elif [[ -x "$DBG_BIN" ]]; then
    exec "$DBG_BIN" "$@"
else
    exec cargo run -- "$@"
fi
