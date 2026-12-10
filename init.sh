#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

AUTOCORRECT_PATH="data/autocorrect"
# The sentence corpus the language-model tooling reads; fetched only with --full-data.
CORPUS_PATH="data/autosuggest"

# By default only the lexicon artifacts under data/autocorrect/models/ are
# downloaded. The source lexicons and the sentence corpus (data/autosuggest) are
# needed only to rebuild datasets and train models; pass --full-data to fetch them. The data repos are
# public, so every LFS download counts against the org's bandwidth quota.
RUNTIME_LFS_INCLUDE="models/**"
FULL_DATA=0

usage() {
  cat <<'USAGE'
Usage: ./init.sh [--full-data]

  --full-data  also download the source lexicons and the sentence corpus
               (needed only to rebuild datasets and train models)
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --full-data) FULL_DATA=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
  shift
done

info() {
  printf '==> %s\n' "$1"
}

warn() {
  printf 'warning: %s\n' "$*" >&2
}

die() {
  printf 'ERROR: %s\n' "$1" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || die "$1 is required"
}

ensure_git_lfs() {
  if git lfs version >/dev/null 2>&1; then
    return
  fi

  if command -v brew >/dev/null 2>&1; then
    info "Installing git-lfs with Homebrew"
    brew install git-lfs
  fi

  git lfs version >/dev/null 2>&1 || die "git-lfs is required; install it, then rerun ./init.sh"
}

path_has_git_metadata() {
  [ -d "$1/.git" ] || [ -f "$1/.git" ]
}

path_is_empty_dir() {
  [ -d "$1" ] && [ -z "$(find "$1" -mindepth 1 -maxdepth 1 -print -quit)" ]
}

prepare_submodule_path() {
  local path="$1"

  if [ ! -e "$path" ]; then
    return
  fi

  if path_has_git_metadata "$path"; then
    return
  fi

  if path_is_empty_dir "$path"; then
    rm -rf "$path"
    return
  fi

  local backup="${path}.backup.$(date +%Y%m%d%H%M%S)"
  info "Moving existing non-submodule $path to $backup"
  mv "$path" "$backup"
}

pull_lfs() {
  local path="$1"
  [ -d "$path" ] || die "missing submodule path: $path"
  # Stored in the submodule's own config so later `git submodule update` and
  # `git lfs pull` runs keep the same scope.
  if [ "$FULL_DATA" -eq 1 ]; then
    git -C "$path" config --unset lfs.fetchinclude || true
    info "Resolving all LFS objects in $path"
  else
    git -C "$path" config lfs.fetchinclude "$RUNTIME_LFS_INCLUDE"
    info "Resolving runtime LFS objects ($RUNTIME_LFS_INCLUDE) in $path"
  fi
  git -C "$path" lfs pull
}

verify_file() {
  [ -s "$1" ] || die "expected file is missing or empty: $1"
}

verify_resolved_file() {
  verify_file "$1"
  if head -n 1 "$1" | grep -q '^version https://git-lfs.github.com/spec/v1$'; then
    die "Git LFS pointer was not resolved: $1"
  fi
}

require_command git
require_command npm
ensure_git_lfs

[ -f ".gitmodules" ] || die ".gitmodules is missing; the data submodules are not configured"

info "Initializing data submodules"
git lfs install
prepare_submodule_path "$AUTOCORRECT_PATH"
git submodule sync --recursive -- "$AUTOCORRECT_PATH"
# Skip the smudge filter here: otherwise checkout downloads every LFS object
# before pull_lfs can scope the fetch.
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive -- "$AUTOCORRECT_PATH"
pull_lfs "$AUTOCORRECT_PATH"
verify_resolved_file "$AUTOCORRECT_PATH/models/bn.fst"
verify_resolved_file "$AUTOCORRECT_PATH/models/en_bn_loanwords.fst"

if [ "$FULL_DATA" -eq 1 ]; then
  prepare_submodule_path "$CORPUS_PATH"
  git submodule sync --recursive -- "$CORPUS_PATH"
  GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive -- "$CORPUS_PATH"
  pull_lfs "$CORPUS_PATH"
  verify_file "$CORPUS_PATH/corpus/manifest.json"
fi

info "Fetching runtime models (models.lock)"
./tools/fetch-models.sh || warn "Some runtime models are missing from models/; the features that need them are off"

info "Installing web dependencies"
npm --prefix www install

info "Obadh workspace is initialized"
