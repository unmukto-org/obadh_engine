#!/usr/bin/env bash
# The C-vs-web parity check: the same script of calls through the C ABI (ctypes) and the web
# build (Node), compared for exact equality.
#
#   tools/parity/run.sh               the test bundle (tests/support/bundle.rs), as CI runs it
#   tools/parity/run.sh <model dir>   a directory holding the fixed file names, e.g. the release set
set -euo pipefail
cd "$(dirname "$0")/../.."
work=${PARITY_WORK:-target/parity}
mkdir -p "$work"
if [ $# -ge 1 ]; then
    models=$1
else
    models=$work/fixture
    cargo run --locked --quiet --example fixture_bundle -- "$models"
fi
cargo build --locked --quiet --release --features cabi --lib
case "$(uname)" in
    Darwin) lib=target/release/libobadh_engine.dylib ;;
    *) lib=target/release/libobadh_engine.so ;;
esac
wasm-pack --quiet build --target web --release --no-pack --out-name obadh \
    --out-dir "$work/pkg" -- --locked --features wasm
python3 tools/parity/generate.py > "$work/ops.json"
python3 tools/parity/run_c.py "$lib" "$models" "$work/ops.json" > "$work/c.jsonl"
node tools/parity/run_wasm.mjs "$work/pkg" "$models" "$work/ops.json" > "$work/wasm.jsonl"
python3 tools/parity/compare.py "$work/c.jsonl" "$work/wasm.jsonl"
