#!/usr/bin/env bash
# Fetch the model files listed in models.lock into models/ and verify their SHA-256.
# Files already present with the right hash are kept. Usage: tools/fetch-models.sh [--check]
#   --check  verify only; exit 1 if a file is missing or does not match.
set -euo pipefail
cd "$(dirname "$0")/.."
LOCK=models.lock
DEST=models
check_only=0
[ "${1:-}" = "--check" ] && check_only=1

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

url_of() {  # hf:OWNER/REPO@REVISION/PATH -> resolve URL
  local src=${1#hf:}
  local repo=${src%%@*} rest=${src#*@}
  local rev=${rest%%/*} path=${rest#*/}
  echo "https://huggingface.co/${repo}/resolve/${rev}/${path}"
}

mkdir -p "$DEST"
status=0
while read -r name source sha bytes; do
  case "$name" in ''|'#'*) continue ;; esac
  out="$DEST/$name"
  if [ -f "$out" ] && [ "$(sha256_of "$out")" = "$sha" ]; then
    echo "ok       $name"
    continue
  fi
  if [ "$source" = "-" ]; then
    echo "MISSING  $name: not published yet; copy it into $DEST/ (SHA-256 $sha)" >&2; status=1; continue
  fi
  if [ "$check_only" = 1 ]; then
    echo "MISSING  $name (run tools/fetch-models.sh)" >&2; status=1; continue
  fi
  echo "fetching $name ($bytes bytes) from $source"
  tmp="$out.part"
  curl -fL --retry 3 -o "$tmp" "$(url_of "$source")"
  got=$(sha256_of "$tmp")
  if [ "$got" != "$sha" ]; then
    rm -f "$tmp"
    echo "SHA-256 mismatch for $name: expected $sha, got $got" >&2; exit 1
  fi
  mv "$tmp" "$out"
  echo "ok       $name"
done < "$LOCK"
exit $status
