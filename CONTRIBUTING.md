# Contributing

## Setup

```bash
git clone https://github.com/unmukto-org/obadh_engine.git
cd obadh_engine
make setup
```

`make setup` fetches the model files `models.lock` pins into `models/`, checking each SHA-256,
and installs the web workspace's dependencies. Rust 1.89.0 and the wasm32 target come from
`rust-toolchain.toml`; rustup installs them on the first cargo call. The web side also needs
Node 22 or later and [wasm-pack](https://rustwasm.github.io/wasm-pack/) 0.15.

## Seeing a change

```bash
make playground
```

This serves the playground at http://127.0.0.1:4321 on the engine in your checkout: it builds
the `obadh-engine` library from the crate, serves the page with the model files in `models/`, and after
every change to the crate (`src/`, `Cargo.toml`) or to the library (`web/packages/obadh/src`)
builds again and reloads the page. A failed build is printed and the page keeps the last good one.

Type Roman letters and the Bangla appears; the candidate window and the next word at the caret
are the engine's answers. Ctrl+I opens the inspector for the word under the caret: the generator's
order beside the ranker's, each candidate's evidence, the next words with their probabilities, the
timing of every call and the raw responses. It is the reliable place to read Bangla output, which
many terminals render badly. Ctrl+. switches between Bangla and English typing.

The text and the learned words stay in the browser between runs (the address is fixed for that
reason). The inspector's Forget clears the learned words. To serve other model files, set
`OBADH_MODELS` to their directory: `OBADH_MODELS=~/my-models make playground`.

## Checks

Every task has a name in the `Makefile`, and CI runs the same targets, so what passes here passes
there. `make` lists them.

| Target | What it runs |
|---|---|
| `make lint` | `cargo fmt --check`, then Clippy on every target and feature, native and on wasm32 |
| `make test` | the Rust tests: the library, the command-line tools (`cli`) and the C ABI (`cabi`) |
| `make wasm-test` | the web build's tests in Node (needs `wasm-bindgen-test-runner` at the `wasm-bindgen` version in `Cargo.lock`) |
| `make parity` | one script through the C ABI and the web build, every answer compared exactly |
| `make bench-build` | the hot-path benchmarks compile (`make bench` runs them) |
| `make web` | the `obadh-engine` library: the wasm, then the TypeScript |
| `make web-test` | the library's types, size budgets, Node tests and browser tests (Chromium, Firefox, WebKit) |
| `make consumers` | the packed library built into plain, Vite, webpack, esbuild and Next.js projects |
| `make playground-test` | the playground's types, then the page end to end in Chromium, Firefox and WebKit |
| `make check` | every check above, in CI's order |

Browser tests need Playwright's browsers once: `cd web && npx playwright install`.

Before a release, with the nightly toolchain:

| command | what it checks |
| --- | --- |
| `make fuzz` | every fuzz target for an hour, in parallel, with AddressSanitizer: each C ABI entry point, the obadh-lm loader and cache, the ranker file, personal import (`FUZZ_SECONDS` shortens it) |
| `make miri` | the tests of the engine's unsafe code under Miri: the C ABI and the model that owns its bytes (Miri reads model files instead of mapping them; the WebAssembly kernels are checked bit for bit against the scalar code by `make parity`) |
| `make soak` | 100,000 keystrokes with random edits over the release files: memory and latency stay flat |

One target alone: `cargo +nightly fuzz run <target>` (`cargo fuzz list` names them).

## Where things are

```text
src/                 the crate: engine, model features, C ABI (src/cabi.rs), web build (src/wasm/)
tests/, benches/     Rust tests and benchmarks
fuzz/                fuzz targets
tools/               dataset builders, training, evaluation, the parity check, model publishing
web/packages/obadh   the obadh-engine npm package: the engine in a worker, model files, the input layer
web/apps/playground  the playground: a Bangla editor on the library, published at obadh.im
web/fixtures         projects that consume the packed library
docs/design          design documents
models.lock          the model files on Hugging Face, by source and SHA-256
```

## Rules of the code

- The default feature set is empty, so a native app pays for no CLI, browser or C dependencies.
  Code reachable from the default library API compiles with no features and on wasm32.
- The engine ranks and never replaces text: applying a candidate is the app's decision.
- Model files never go into git, npm or a GitHub Release. They live on Hugging Face and
  `models.lock` pins them; `tools/models/publish.py` publishes a new set.
- The C ABI and the web build are transports over the same functions in `src/api.rs`, and
  `make parity` holds them to the same answers.

## Changes

`main` takes changes through pull requests, and CI runs `make check`'s targets on every one.
Releasing the crate and the npm package together is in [RELEASING.md](RELEASING.md).
