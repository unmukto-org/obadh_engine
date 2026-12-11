#!/bin/sh
# Fuzz every target in fuzz/ for FUZZ_SECONDS each (default one hour), all at once, built with
# AddressSanitizer (cargo-fuzz's default). Each target's log goes to fuzz/logs/<target>.log; the
# script fails when any target finds a crash, a leak, a timeout or runs out of memory, and the
# finding is written to fuzz/artifacts/<target>/. Needs the nightly toolchain and cargo-fuzz.
set -eu
cd "$(dirname "$0")/../../fuzz"
seconds="${FUZZ_SECONDS:-3600}"
cargo +nightly fuzz build -O
bin="target/$(rustc +nightly -vV | sed -n 's/^host: //p')/release"
mkdir -p logs
targets=$(cargo +nightly fuzz list)
for t in $targets; do
  mkdir -p "corpus/$t" "artifacts/$t"
  (
    status=0
    "$bin/$t" "corpus/$t" -artifact_prefix="artifacts/$t/" -max_total_time="$seconds" \
      -rss_limit_mb=2048 -timeout=60 -print_final_stats=1 >"logs/$t.log" 2>&1 || status=$?
    echo "$status" >"logs/$t.status"
  ) &
done
wait
failed=0
for t in $targets; do
  status=$(cat "logs/$t.status")
  runs=$(sed -n 's/^stat::number_of_executed_units: *//p' "logs/$t.log")
  rss=$(sed -n 's/^stat::peak_rss_mb: *//p' "logs/$t.log")
  echo "$t: exit $status, ${runs:-?} inputs, peak RSS ${rss:-?} MB"
  [ "$status" = 0 ] || failed=1
done
exit "$failed"
