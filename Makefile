# The engine's tasks, one name each; `make` lists them. CI runs these same targets
# (.github/workflows/ci.yml), so what passes here passes there.
#
# Rust 1.89.0 and the wasm32 target come from rust-toolchain.toml; rustup installs them on the
# first cargo call. The web targets also need Node 22 or later and wasm-pack 0.15, and
# `wasm-test` needs wasm-bindgen-test-runner at the wasm-bindgen version in Cargo.lock.

CARGO ?= cargo
NPM ?= npm

.DEFAULT_GOAL := help
.PHONY: help setup models web-deps build test lint wasm-test parity bench bench-build \
	soak miri fuzz web web-test consumers playground playground-build playground-test check clean

##@ Setup

setup: models web-deps ## Fetch the model files and install the web dependencies

models: ## Fetch the model files models.lock pins into models/, checking each SHA-256
	tools/fetch-models.sh

web-deps: ## Install the web workspace's dependencies
	cd web && $(NPM) ci

##@ Rust

build: ## Build the library and the command-line tools
	$(CARGO) build --locked --features cli

test: ## Run the Rust tests: the library, the command-line tools and the C ABI
	$(CARGO) test --locked
	$(CARGO) test --locked --features cli
	$(CARGO) test --locked --features cabi

lint: ## Check formatting and run Clippy, native and on wasm32
	$(CARGO) fmt --check
	$(CARGO) clippy --locked --all-targets --all-features -- -D warnings
	$(CARGO) clippy --locked --target wasm32-unknown-unknown --features wasm --lib --test wasm -- -D warnings

wasm-test: ## Run the web build's tests in Node
	$(CARGO) test --locked --target wasm32-unknown-unknown --features wasm --test wasm

parity: ## Run one script through the C ABI and the web build and compare every answer
	tools/parity/run.sh

bench: ## Run the hot-path benchmarks
	$(CARGO) bench --locked --bench hot_path

bench-build: ## Compile the benchmarks without running them
	$(CARGO) bench --locked --bench hot_path --no-run

##@ Release checks

soak: ## Type 100,000 keystrokes over the release files; memory and latency must stay flat
	$(CARGO) test --locked --release --test soak -- --ignored --nocapture

miri: ## Run the tests of the unsafe code (the C ABI, the model's owned bytes) under Miri (nightly)
	MIRIFLAGS=-Zmiri-disable-isolation $(CARGO) +nightly miri test --lib --features cabi,libm/force-soft-floats -- cabi:: session::

fuzz: ## Fuzz every target for FUZZ_SECONDS each (default 3600), in parallel, with AddressSanitizer
	tools/fuzz/run-all.sh

##@ Web

web: ## Build the obadh-engine library: the wasm, then the TypeScript
	cd web && $(NPM) run build -w obadh-engine

web-test: ## Typecheck the library, check its size budgets and run its Node and browser tests
	cd web && $(NPM) run typecheck -w obadh-engine
	cd web && $(NPM) run size -w obadh-engine
	cd web && $(NPM) test -w obadh-engine
	cd web && $(NPM) run test:browser -w obadh-engine

consumers: ## Build the packed library into plain, Vite, webpack, esbuild and Next.js projects
	cd web && $(NPM) run consumers

playground: ## Serve the playground on this checkout at http://127.0.0.1:4321, rebuilding on change
	cd web && $(NPM) run playground

playground-build: ## Build the playground for deployment, into web/apps/playground/dist
	cd web && $(NPM) run build -w obadh-playground

playground-test: ## Check the playground's types and run it end to end in three browsers
	cd web && $(NPM) run check -w obadh-playground
	cd web && $(NPM) test -w obadh-playground

##@ Everything

check: lint test wasm-test parity bench-build web web-test playground-test ## Run every check CI runs

clean: ## Remove the build output
	$(CARGO) clean
	rm -rf web/packages/obadh/dist web/apps/playground/dist

help:
	@awk 'BEGIN { FS = ":.*## " } \
		/^##@/ { printf "\n%s\n", substr($$0, 5) } \
		/^[a-z-]+:.*## / { printf "  make %-18s %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@echo
