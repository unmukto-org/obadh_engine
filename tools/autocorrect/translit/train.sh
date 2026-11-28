#!/usr/bin/env bash
# Rebuild the transliteration channel artifact from source data.
#
#   tools/autocorrect/translit/train.sh [OUT]
#
# OBADH_EVAL_DATA points at the downloaded datasets (default
# ~/Dev/obadh-romanization-data; see tools/eval/romanization/README.md).
# OUT defaults to data/autocorrect/models/translit.bin.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data="${OBADH_EVAL_DATA:-$HOME/Dev/obadh-romanization-data}"
out="${1:-$repo/data/autocorrect/models/translit.bin}"
work="$data/translit-train"

python3 -I "$here/prepare_training.py" --data-root "$data" --out "$work" >/dev/null
cargo build --release --quiet --manifest-path "$here/trainer/Cargo.toml"
"$here/trainer/target/release/obadh_translit_trainer" \
    --pairs "$work/pairs.banglatlit.tsv:1" \
    --pairs "$work/pairs.aksharantar.tsv:0.5" \
    --max-roman 2 --max-bangla 3 --iterations 6 --min-count 3 --prune 1e-5 \
    --out "$out"
cp "$work/manifest.json" "$(dirname "$out")/translit.manifest.json"
