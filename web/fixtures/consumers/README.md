# Consumer projects

Each project here uses the `obadh-engine` package the way an app would: a plain page with an import map,
Vite (its build and its dev server), webpack, esbuild and a statically exported Next.js app. They
share `app.js`, which starts the library, attaches it to a textarea with `<obadh-bar>`, and types
nothing on its own.

`run.mjs` installs the packed tarball into a copy of each project under `target/consumers/`,
builds it, serves the output, and types a word in it with Chromium: the engine must start in a
worker with both model tiers, the bar must fill, and the field must hold the Bangla. The model
files are the engine's test bundle, served from another origin with the CORS headers a model host
sends.

```sh
cd web/packages/obadh && npm run build       # the package to pack
cd web && npm run consumers                   # every project
node fixtures/consumers/run.mjs vite next     # some of them
node fixtures/consumers/run.mjs obadh-engine-1.0.0.tgz   # a given tarball (the release does this)
```

esbuild does not resolve `new URL(..., import.meta.url)`, so its project copies `obadh-engine/obadh.wasm`
and `obadh-engine/worker.js` next to its bundle and passes their URLs, as the package README describes.
