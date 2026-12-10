#!/usr/bin/env bash
# Run the romanization benchmark end to end.
#
#   tools/eval/romanization/run.sh [test|dev]
#
# Environment:
#   OBADH_EVAL_DATA  dataset root (default ~/Dev/obadh-romanization-data)
#   OBADH_MODELS     the model files (default: this checkout's models/, from
#                    tools/fetch-models.sh)
#   OBADH_LM         obadh-lm (default: obadh-lm.obnlm under OBADH_MODELS)
#   OBADH_EVAL_OUT   output directory (default $OBADH_EVAL_DATA/runs/<commit>-<split>)
#   OBADH_TRANSLIT   transliteration artifact (default: translit.bin under
#                    OBADH_MODELS; set it empty to measure without the channel)
#
# Raw and prepared datasets stay outside the repository; see README.md.
set -euo pipefail

split="${1:-test}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
data_root="${OBADH_EVAL_DATA:-$HOME/Dev/obadh-romanization-data}"
models="${OBADH_MODELS:-$repo/models}"
commit="$(git -C "$repo" rev-parse --short HEAD)"
out="${OBADH_EVAL_OUT:-$data_root/runs/$commit-$split}"

fst="$models/bn.fst"
loanwords="$models/en_bn_loanwords.fst"
lm="${OBADH_LM:-$models/obadh-lm.obnlm}"
translit="${OBADH_TRANSLIT-$models/translit.bin}"
for f in "$fst" "$loanwords" "$lm" ${translit:+"$translit"}; do
    if [ ! -s "$f" ]; then
        echo "missing artifact: $f (run tools/fetch-models.sh, or set OBADH_MODELS)" >&2
        exit 1
    fi
done

python3 -I "$here/prepare.py" --data-root "$data_root" >/dev/null
cargo build --release --quiet --manifest-path "$here/harness/Cargo.toml"
bin="$here/harness/target/release/obadh_romanization_eval"

mkdir -p "$out"
"$bin" bands --fst "$fst" >"$out/bands.json"
prepared="$data_root/prepared"
for set in dakshina-lex dakshina-sent banglatlit aksharantar-freq; do
    echo "active: $set.$split" >&2
    "$bin" active --fst "$fst" --loanwords "$loanwords" --translit "$translit" \
        <"$prepared/$set.$split.tsv" >"$out/$set.active.jsonl" 2>"$out/$set.active.log"
done
for set in dakshina-sent banglatlit; do
    echo "next: $set.$split" >&2
    "$bin" next --fst "$fst" --lm "$lm" \
        <"$prepared/$set-next.$split.tsv" >"$out/$set.next.jsonl" 2>"$out/$set.next.log"
done

python3 -I "$here/score.py" --run "$out" --prepared "$prepared" --split "$split"
echo "report: $out/report.md" >&2
