# Releasing obadh_engine

The release and branching process for `obadh_engine`. Follow it exactly. It exists
because the one time it was not followed, a feature branch cut from an out-of-date
local `main` swept two unrelated commits into a squash merge and left `main`
diverged from `origin`.

## Golden rules

1. **Branch only from an up-to-date `origin/main`.** Run `git fetch origin` and cut
   work branches from `origin/main`, never from a local `main` that may carry
   unpushed commits. A squash merge diffs your branch against `origin/main`, so
   anything on your local `main` that origin lacks gets bundled into the merge.
2. **Never strand a release-bound change.** A change meant for the next release
   lives in exactly one of two places: a commit pushed to `origin/main`, or an
   entry under `## [Unreleased]` in `CHANGELOG.md` backed by a pushed commit. Never
   leave it as a local-only commit or an uncommitted working-tree edit.
3. **Start every release, branch, and merge from a clean working tree.** `git
   status` is empty first.

## Two kinds of change

### A. Ship-now fix or feature (goes through a PR)

1. `git fetch origin && git switch -c <type>/<slug> origin/main`
2. Implement, add tests, add a `## [Unreleased]` entry to `CHANGELOG.md`.
3. Push, open a PR that closes the issue, let CI pass.
4. Squash-merge to `main` (admin override only if branch protection blocks a
   green PR).

### B. Change waiting for the next release

Small docs, terminology, or polish that should ride the next version:

1. `git fetch origin && git switch main && git pull --ff-only`.
2. Commit it straight to `main` with a `## [Unreleased]` CHANGELOG entry, and
   **push immediately**. Do not keep it local-only.

`## [Unreleased]` is the ledger of everything on `main` that has not shipped yet.
When a release is cut, that whole section becomes the new version's entry.

## Cutting a release

SemVer: a major version for a breaking change to the Rust API, the C ABI, the npm
package's API or a file format; a minor version for features and for a new model
set without a code change; a patch version for fixes.

One tag releases three things from the tagged commit: the crate on crates.io, the
`obadh-engine` package on npm and the GitHub Release (`.github/workflows/release.yml`).
The model files are released before, to Hugging Face, and pinned in
`models.lock` (docs/design/web-1.0.md, section 4.1); a release cannot start
without a complete pinned set.

1. From an up-to-date `origin/main`, on a `release/vX.Y.Z` branch: bump the
   version together in `Cargo.toml`, `Cargo.lock` (run `cargo build` to refresh
   it), `web/packages/obadh/package.json` and the install snippets in `README.md`
   (tests in `tests/rule_source_tests.rs` check both), and
   `tools/eval/romanization/harness/Cargo.lock` (run `cargo build
   --manifest-path tools/eval/romanization/harness/Cargo.toml`). In
   `CHANGELOG.md`, rename `## [Unreleased]` to `## [X.Y.Z]` and add a fresh empty
   `## [Unreleased]` above it. Commit it as `Release vX.Y.Z`, open a PR, let CI
   pass, merge.
2. `git fetch origin && git switch main && git reset --hard origin/main`, then tag
   the merge commit and push the tag: `git tag -a vX.Y.Z -m vX.Y.Z` and `git push
   origin vX.Y.Z`.
3. The Release workflow checks the tagged commit: one version everywhere and a
   CHANGELOG entry, the Rust checks and `cargo publish --dry-run`, every pinned
   model file downloaded again and compared with `models.lock`, the C-vs-web
   parity check on that set, and the library's build, budgets and tests in Node,
   Chromium, Firefox and WebKit. It packs the npm tarball once.
4. Approve the `release` environment in the workflow run. It publishes the crate
   (crates.io versions are immutable; there is no undo, only yank), then stages
   the tested tarball on npm: approve it on npmjs.com with two-factor
   authentication. The GitHub Release follows with the CHANGELOG entry, the
   tarball and its SHA-256.
5. Move the website's `obadh-engine` dependency to the new version; its own Pages
   workflow deploys the playground.

### Publishing a model set

The model files go to Hugging Face before the code release that pins them, in the
order of docs/design/web-1.0.md, section 4.1:

1. obadh-lm is published from the `obadh-lm` repository to `unmukto/obadh-lm`;
   its line in `models.lock` takes the source `hf:unmukto/obadh-lm@COMMIT/PATH`, with the
   pinned remote filename as `PATH` and the local filename `obadh-lm.obnlm`.
   To pack a row-major binary16 rare-word table, run
   `python3 tools/models/repack_lm.py SOURCE_MODEL SOURCE_RANKER OUTPUT_DIR`. This changes the
   tensor layout and model fingerprint, and binds the ranker to the packed model without changing
   its trees or calibration.
2. With all six files in `models/` (each matching `models.lock`),
   `tools/models/publish.py stage` opens them as one bundle with every part loaded
   and the ranker bound, runs the C-vs-web parity check on them, and writes the
   repository's content to `target/models-release/`: the five engine files,
   `manifest.json` (sizes, SHA-256, `tools/models/provenance.json` and the pinned
   obadh-lm) and the card (`tools/models/card.md`, which the owner approves).
3. `tools/models/publish.py upload --yes` uploads it to `unmukto/obadh_engine`
   (after `hf auth login`) and records the commit in `models.lock`.
4. `tools/models/publish.py verify` downloads every pinned file again and compares
   it with `models.lock`. Commit `models.lock` through a PR; the next code release
   pins the set.

One-time setup, by the owner: crates.io and npm trusted publishers for this
repository's `release.yml` in the `release` environment, and the `release`
environment in the repository settings with the owner as its required reviewer.

Do not publish a behavior change that is data-dependent (frequency, ranking) until
the downstream keyboard (`obadh-ios`) has validated it on the real `bn.fst`. CI
runs without the artifacts and cannot test that class of change.

## The failure this prevents

`main` carried two unpushed local commits. A branch cut from that local `main` was
squash-merged onto `origin/main`, which did not have them, so the squash bundled
the two unrelated commits, and `main` then diverged from `origin`. Fetching first,
branching from `origin/main`, and never stranding release-bound work each avoid it
on their own; do all three.
