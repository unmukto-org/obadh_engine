# Obadh on the web

An npm workspace with two members:

| Path | Package | What it is |
|---|---|---|
| [`packages/obadh`](packages/obadh/README.md) | `obadh-engine` (published to npm) | The engine for web pages: the crate's web build in a worker, the model files from Hugging Face, the personal store and the input layer. |
| [`apps/playground`](apps/playground/README.md) | `obadh-playground` (private) | A Bangla plain-text editor on the library, with an inspector for every answer. Published at [obadh.im](https://obadh.im). |

`packages/` holds what is published to npm and `apps/` what is deployed. The playground depends on
the library by name, and the workspace links the one in this checkout, so the playground always
runs the engine you are working on. [`fixtures/consumers`](fixtures/consumers/README.md) builds
the packed library into plain, Vite, webpack, esbuild and Next.js projects.

The repository's `Makefile` runs everything from the root (`make` lists the targets). The same
work from this directory:

```bash
npm ci                      # install the workspace (make web-deps)
npm run build -w obadh-engine      # the library: wasm-pack, then TypeScript (make web)
npm run playground          # the playground on this checkout, rebuilding on change (make playground)
npm run check               # types of both members
npm test                    # the library's tests and the playground's end-to-end tests
```
