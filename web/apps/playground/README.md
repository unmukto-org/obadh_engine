# The Obadh playground

A plain-text editor that types Bangla from Roman letters, on the [`obadh-engine`](../../packages/obadh)
library. It has three uses: the public Bangla editor at [obadh.im](https://obadh.im), an example of
the library in a real app, and the place to see a change to the engine in a browser. Ctrl+I opens
the inspector, which shows everything the engine answered for the word under the caret.

Vite and Svelte 5, with no other dependencies. It uses the library exactly as any website would:
no direct access to the wasm.

## Running it

From the repository root:

```bash
make playground
```

`npm run dev` here does the same. It builds the library from this checkout (the wasm from the
crate, then the TypeScript), serves the page at http://127.0.0.1:4321, and after every change to
the crate or to the library's `src/` builds again and reloads the page.

| Option | |
|---|---|
| `npm run dev -- --no-build` | serve the library as last built |
| `npm run dev -- --no-watch` | no rebuilds while serving |

The address is fixed: the text and the learned words are kept per address, so another port or
host name would start empty.

## Model files

The dev and preview servers serve a model directory at `/models/` (`scripts/models.mjs`), with a
model list at `/models/manifest.json` that names each file with its size, SHA-256 and tier. The
directory is `OBADH_MODELS`, or the checkout's `models/` (`make models`). Without a `bn.fst` there
the page uses the library's pinned set from Hugging Face.

The production build reads the set `models.lock` pins, from Hugging Face. `VITE_OBADH_MODELS` at
build time names another model list instead.

## Building and testing

```bash
npm run build     # the static site, into dist/
npm run preview   # serve dist/ at http://127.0.0.1:4322
npm run check     # svelte-check over the components and modules
npm test          # the built page end to end in Chromium, Firefox and WebKit
```

The tests read the page's structure, not particular words, so any model set serves them; CI uses
the test bundle (`cargo run --example fixture_bundle -- <dir>` with `OBADH_MODELS=<dir>`). The
built page carries its content security policy as a meta element: scripts and the worker from its
own origin, model files from Hugging Face.

## Layout

```text
index.html            the page, with the editor's empty frame drawn before the script runs
src/main.ts           mounts the editor
src/components/       the editor, its controls, the find bar and the inspector's views
src/lib/              stores and the work behind them: the engine, the document, the writer, the inspector's state
src/copy.ts           every word the page shows
src/styles/           the editor's and the inspector's styles
public/fonts/         Anek Bangla, Tiro Bangla and IBM Plex Mono (SIL Open Font License)
scripts/dev.mjs       npm run dev: build, serve, rebuild
scripts/models.mjs    the model directory on the dev and preview servers
tests/                end-to-end tests
```

## Deployment

`.github/workflows/pages.yml` builds the page from `main` whenever the crate, the lock or the web
workspace changes, and publishes it to GitHub Pages at obadh.im.
