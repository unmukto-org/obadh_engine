# Obadh for the web: design

Status: decided by the owner on 2026-12-10 (section 11). Nothing here is built yet.

Obadh on the web is three layers over one engine. The Rust engine compiles to WebAssembly and is
the only engine the web runs. A TypeScript library, `obadh`, loads it, runs it, downloads and
caches the model files, and keeps the personal store. Its input layer turns any text field into an
Obadh field. The playground is an app built on that library, like the iOS keyboard is an app built
on the C ABI. It is a page of the Obadh website (obadh.unmukto.org), which installs the library
from npm like any other website.

```
 playground (app)             any website (app)
        \                          /
         obadh/input   (composition behaviour for web text fields)
              |
         obadh         (start, sessions, personal store, models, worker)
              |
         obadh_bg.wasm (src/wasm: the engine's api, the same calls as the C ABI)
```

## 0. Constraints

- WebAssembly is mandatory. No engine logic is written in TypeScript: the library moves bytes,
  schedules calls and renders; every answer comes from `api` in Rust.
- The web answers exactly like the C ABI for the same files and inputs (engine design 10). A test
  compares the two on the real bundle (section 8).
- Every engine feature reaches the web: transliteration, corrections with their evidence, learned
  ranking, next words, scores, the personal store (engine design 13).
- Model files never go in the npm package and never in git. They are fetched at run time from
  pinned URLs and checked against SHA-256 before use.
- Nothing typed leaves the browser. The library makes no network request except the wasm and the
  model files named in its manifest. No telemetry, no analytics.
- Composition behaviour belongs to the apps (engine design 10.1). On the web, `obadh/input` is that
  app layer, and it follows the iOS keyboard's behaviour (`KeyboardComposer.swift`,
  `AutoInsertGate.swift`) unless a web platform rule forces a difference, which is written down.
- No hand-written linguistic rules anywhere in the web layers.

## 1. The wasm layer (`src/wasm/`)

A transport over `api`, as `cabi.rs` is. It adds no behaviour of its own.

- `Model.open(files)`: `files` is an object keyed by the bundle's fixed names (`bn.fst` required;
  `en_bn_loanwords.fst`, `translit.bin`, `obadh-lm.obnlm`, `ranker.obrank` optional), each a
  `Uint8Array`. It calls `Bundle::load`, the loader the native directory open uses. Also
  `parts()`, `fingerprint()` (16 hex digits), `detailed(keys, limit)`, `alternatives(word,
  limit)`, `frequency(word)`.
- `Personal`: `import(bytes, clearMarker, now)`, `export()`, `generation`, `clear(generation)`,
  `learn(model, committed, word, event, now)` returning the receipt, `unlearn(receipt)`,
  `restoreProtection(word, score, updated, now)`, `isProtected(word, now)`.
- `Session(model, personal?)`: `sync(committed)`, `suggest(committed, keys, limit, now)`,
  `score(committed, words)`, `rank(committed, keys, mode, gateLimit)`.
- Free functions: `transliterate`, `transliterateLenient`, `transliterateKeys`, `engineVersion`.
- Results are plain JavaScript objects with the fields of the C ABI's records, in camelCase, under
  one frozen TypeScript schema: every optional field is `null` when absent (where the C records
  use sentinels), flags are named booleans, and original generator indices and gate lists are
  kept.
- Every 64-bit value is a `bigint`: receipts (the store's generation sits in their top 16 bits, so
  they pass 2^53 from generation 32), generations and clear markers, frequencies, fingerprints.
  Times are whole seconds as numbers and must be safe non-negative integers; anything else is
  `InvalidArgument`, never read as the epoch.
- Strings must be well-formed UTF-16 (`isWellFormed()`); an unpaired surrogate is `InvalidUtf8`
  instead of being replaced silently during conversion. Input bounds are the C ABI's, enforced in
  `api` so both transports share them; `score`'s word limits move from the C parser into
  `api::score`.
- One table maps every status of every call to its result. Errors throw an `ObadhError` with
  `status` (the shared code) and `name`. Outcomes that are not errors return values, each named in
  the table: `sync` returns whether obadh-lm read the text (`false` without obadh-lm); `learn`
  returns `0n` when nothing was learned; `rank` without a ranker returns the generator's order with
  `probabilities: false` and the reason flags; `suggest` with an open word is `UnsupportedMode`.
- A session holds its model by shared ownership and the personal store by shared ownership
  (`Rc<RefCell>`), so freeing a JavaScript object never leaves a dangling handle.

## 2. The library: `obadh`

TypeScript, ES modules only, no runtime dependencies. Three entry points in one package, so one
version covers them all and a bundler keeps only what is imported:

| Entry | Holds |
|---|---|
| `obadh` | `start()`, the client API, errors, types |
| `obadh/input` | `attach()`: Obadh typing in a text field, and the candidate bar element |
| `obadh/models` | the manifest type, the default manifest, download and cache helpers for apps that manage files themselves |

### 2.1 Where the engine runs

The engine runs in a dedicated module worker by default. Opening obadh-lm and running it take
time a page cannot spend on its main thread (one obadh-lm step is about 1 ms on a Mac core, a next
word list about 5 ms; a phone is slower), and the page must answer every keystroke.

The main thread compiles the `WebAssembly.Module` once, keeps one instance for the deterministic
preview only, and posts the module to the worker, which instantiates it with the generated glue and
checks a handshake (engine version and ABI). The two instances share no state or memory, and model
bytes go to the worker only. So the Bangla preview of the word being typed is synchronous
(`transliterateKeys`, no model needed), and only the candidates arrive asynchronously. Posting the
module is the fast path: if cloning or worker start fails, the worker compiles the same verified
wasm bytes itself and the client reports the slower mode.

`start()` resolves when the preview is ready; each tier's readiness is a separate event and
promise. Without module workers the preview still runs on the main thread, and the full engine on
the main thread is an explicit option (`start({ worker: false })`) for tests, Node and pages that
accept the cost.

### 2.2 The client API

```ts
import { start } from 'obadh';

const obadh = await start({
  models: 'default',          // the pinned manifest; a Manifest of the app's own; or false
  worker: true,
  personal: 'indexeddb',      // or null (keep nothing), or { load, save } of the app's own
  signal,                     // aborts downloads
});

obadh.preview('bhalo');       // synchronous: exactly the literal rank returns
obadh.parts;                  // { lexicon, loanwords, transliteration, languageModel, ranker }
obadh.addEventListener('parts', ...);     // a part loaded or failed
obadh.addEventListener('progress', ...);  // { file, loaded, total }

const session = obadh.session();
const ranked = await session.rank({ committed, keys, gate: 3 });
const next = await session.suggest({ committed, limit: 3 });
const scores = await session.score({ committed, words });

await obadh.personal.learn({ committed, word, event: 'typed' }); // 'typed' | 'autoKept' | 'tapped' | 'keptLiteral' | 'undo'
await obadh.personal.forget();             // clear with a new marker, and delete the saved bytes
const bytes = await obadh.personal.export();
```

Every call that reaches the worker is a promise. Each request carries its session, the input
revision and the model generation it was answered from. Only queries coalesce: for each session a
new `rank`, `suggest` or `score` supersedes a queued one, and the superseded promise rejects with
an `AbortError`. A result for an old revision or an old generation never updates the bar and never
drives a commit. `learn`, `unlearn`, `import` and `forget` are delivered in order and never
dropped. If the worker crashes or the client is disposed, every outstanding promise settles with
an error.

Errors: `ObadhError` (an engine status, with `status` and `name`), `DownloadError` (file, HTTP
status, cause), `IntegrityError` (file, expected and actual SHA-256), `StorageError`. Messages say
what failed and what to do next.

### 2.3 Model generations

The files arrive in two tiers, so typing works long before obadh-lm has downloaded:

| Tier | Files | Size | What works |
|---|---|---|---|
| 0 | `obadh_bg.wasm` | about 200 KB compressed | the Bangla preview, deterministic transliteration |
| 1 | `bn.fst`, `en_bn_loanwords.fst`, `translit.bin` | 12.5 MB | corrections in the generator's order |
| 2 | `obadh-lm.obnlm`, `ranker.obrank` | 31.2 MB | learned ranking, next words, scores |

The tiers are two profiles of one pinned release manifest, which names the parts each profile
must have. Tier 1 activates the verified generator set. Tier 2 adds the verified obadh-lm and the
ranker trained on it, and activates only when the whole intended set is ready; a release without a
ranker says so in its manifest. A failed, cancelled or mismatched tier 2 leaves tier 1 active and
says why.

Activation builds the new `Model` before publishing it. Each later request opens or rebinds its
session on the new generation from that request's committed text; the personal store belongs to no
generation and is shared. A ranker is only ever opened with the obadh-lm it was trained on: they
come from one manifest and the engine checks the binding (engine design 10.1).

With `navigator.connection.saveData` set, tier 2 waits until the app asks for it.

### 2.4 Downloads, integrity and the cache

- The manifest has its own identity (a hash of its file list) and lists, per file: its fixed name,
  URL, size, SHA-256 and tier, plus the parts each profile needs. The package ships the default
  manifest, generated in CI from `models.lock`. Apps can pass their own (self-hosting) or only a
  different base URL.
- The default manifest points at the model package on jsDelivr
  (`https://cdn.jsdelivr.net/npm/@unmukto/obadh-models@<exact version>/<name>`), with unpkg as a
  second mirror of the same package. Both serve npm files with `Access-Control-Allow-Origin: *`;
  jsDelivr adds a year of immutable caching. The bytes are the same everywhere, so the SHA-256
  check covers either mirror. The library's own Cache API store still holds the files, so a start
  needs no network once they are cached. A response may be compressed, so progress counts decoded
  bytes against the manifest's size.
- Downloads stream with progress, retry with backoff, and stop on the caller's `AbortSignal`. A
  download that passes its declared size stops at once, before it is buffered, hashed or parsed.
- Every file is hashed with SHA-256 (`crypto.subtle`, which needs a secure context; there is no
  streaming digest, so a file is hashed whole) before the engine sees it, including a file read
  back from the cache. A mismatch is an `IntegrityError`; the bytes are dropped and never cached.
- Verified files go to the Cache API under a key made from their SHA-256, so a cached file is
  immutable and a new release downloads only the files that changed. Cleanup is release-aware and
  never eager: files named by the current or the previous manifest stay, so another tab or an
  offline client on the previous release keeps working, and the total is bounded separately.
- The wasm is fetched with `fetch(url, { integrity })`, so a tampered copy fails to load. The
  measured peak memory of the worker while a tier activates (download buffers, wasm copies and the
  old generation can overlap) is a release check.

### 2.5 The personal store

Saved as bytes in IndexedDB with the clear marker, after `learn` (debounced) and when the page is
hidden. Several tabs of one site share it, so it has the same clear-marker ownership as the apps
(engine design 5.4):

- Writers are serialized per store with a Web Lock. Every save checks the marker inside its
  IndexedDB transaction and is refused if a clear happened after the snapshot it carries.
- `forget()` raises the marker, deletes the saved bytes and any copy kept aside, invalidates live
  sessions in every tab (a `BroadcastChannel` message) and drops queued learns.
- On start, `import` with the marker; a corrupt or newer file is kept aside under another key and
  the store starts empty.
- A custom storage hook supplies the same compare-and-save and clear operations, or declares
  itself single-writer.
- Tests: two real tabs, a write queued across `forget`, reload, and an import racing a clear.

Browsers may evict site storage (section 7), so the personal store is a convenience and never the
only copy of anything the user wrote.

### 2.6 The input layer: `obadh/input`

```ts
import { attach, defineObadhBar } from 'obadh/input';
defineObadhBar();                       // registers <obadh-bar>; importing registers nothing
const field = attach(textarea, obadh, { autoReplace: false });
field.detach();                         // restores the field's own attributes
```

The behaviour comes from shared typing cases, not from a line-by-line port of iOS. First, the
cases are frozen as data from the iOS composer and gate (`KeyboardComposer.swift`,
`AutoInsertGate.swift`): input events, field kind, raw keys and literal, the generator's order with
provenance, what commits, and the learn and unlearn events that follow. iOS and the web both test
against them. The gate's thresholds sit in one small app-policy module. Transliteration, candidate
order, protection and smiley recognition stay in wasm; the input layer only applies event and UI
policy.

- Events: `beforeinput` where it is cancelable, reconciled with `input` and the native composition
  lifecycle. It never reads `keydown` key names, which phone keyboards report as "Unidentified".
  It sets `autocomplete`, `autocorrect`, `autocapitalize` and `spellcheck` off on the field.
- What it leaves alone: native IME composition, autofill, paste and the browser's own undo pass
  through untouched and teach nothing by default. A selection change, blur, paste, an outside
  change to the value, or detach invalidates every pending result.
- Commit: space, Enter and punctuation commit the open word (every punctuation mark is a shared
  case, the playground's `?` and `!` failure included); the khanda-ta escape; literal mode;
  deletion units; exact-loanword commits; smileys stay as typed with the emoji offered in the bar,
  tap only (emoji decisions A and B). The emoji lookups the engine gains with the emoji work reach
  the web in the same release that adds them.
- A commit before the worker answers commits the current literal and is never rewritten later.
  This can differ from iOS, which answers synchronously, for an exact loanword; the difference is
  written down and measured.
- Auto-replace is off by default (offers only) until the web event matrix passes on the target
  browsers and keyboards; then `autoReplace: true` applies the shared gate to the generator's order
  through the gate list (engine design 12.3). Obadh's undo of a replacement restores the literal,
  learns `undo` and unlearns the replacement's receipt, exactly once. Password, email, URL, number
  and one-time-code fields never replace and never learn.
- The candidate bar is a custom element, `<obadh-bar>`: a `listbox` the field controls as a
  combobox (`aria-activedescendant`). Arrow keys choose and Escape closes only while the list is
  active; digits type digits unless the list is active. Tab is never taken: it moves focus, as
  everywhere on the web. Touch and a screen reader are tested paths. Styling is through CSS custom
  properties and `::part`.
- Writing text: `setRangeText` with an `input` event, so controlled fields of frameworks see the
  edit. `execCommand('insertText')`, which keeps the browser's undo, is an optional adapter behind
  a reentrancy guard and its own tests; browser undo is promised only where those tests pass.
- 1.0 covers `textarea` and text-like `input` types. `contenteditable` is a later adapter with its
  own tests.

## 3. Packaging and the build

```
web/
  package.json            npm workspaces, private
  packages/obadh/         the library: src/, test/, package.json
  playground/             the app (section 9)
  fixtures/consumers/     smoke projects: Vite, webpack, esbuild, Next.js, plain HTML
scripts/build-wasm.sh     cargo, wasm-bindgen, wasm-opt; pinned versions
```

- `scripts/build-wasm.sh`: `cargo build --target wasm32-unknown-unknown --profile wasm-release
  --features wasm`, then the `wasm-bindgen` CLI at exactly the version in `Cargo.lock` (`--target
  web`, which needs no bundler support for wasm imports), then `wasm-opt`. Output goes into
  `web/packages/obadh/wasm/`, which git ignores. (wasm-bindgen and wasm-pack are maintained by the
  wasm-bindgen organisation since the rustwasm group closed in 2025; calling the CLI directly keeps
  one pinned tool.)
- The package: ES modules with `.d.ts`, an `exports` map for the three entries, `sideEffects:
  false` (so custom elements register explicitly), a `files` list (no tests). Importing any entry
  touches no browser API, so it is safe under Node and server rendering; `start()` and `attach()`
  do the browser work. The wasm and the worker are located with `new URL(..., import.meta.url)`,
  which plain browsers, Vite 8 and later, webpack 5, Next.js and Parcel resolve. esbuild (and so
  Angular's default builder), Bun, and Vite before 8 without `optimizeDeps.exclude` do not; for
  them an app passes `wasmUrl` (or the bytes) and `workerUrl` to `start()`, and the README shows
  how for each.
- Budgets checked in CI: wasm at most 600 KB raw and 250 KB compressed; the `obadh` entry at most
  15 KB compressed; `obadh/input` at most 15 KB compressed.
- Versions: the package version is the crate version (1.0.0), released from the same tag. A
  model change without a code change is a new minor version with a new default manifest. The
  manifest's set fingerprint is visible at run time (`obadh.fingerprint`).

## 4. Releases and distribution

- One tag (`v1.x.y`) releases the crate, the `obadh` npm package and the GitHub Release. Model sets
  have their own release (section 4.1), and the website follows a library release (below).
- npm: published from a GitHub-hosted Actions runner with trusted publishing (OIDC, no stored
  token; npm CLI 11.5.1 or later, Node 22.14 or later, `repository.url` matching the repository).
  Provenance follows automatically for a public package from a public repository, so every tarball
  links to the commit and workflow that built it. New trusted publishers default to staged
  publishing: the workflow stages the release and the owner approves it on npm with 2FA. npm's
  long-lived tokens are gone (classic tokens revoked in 2025, granular tokens limited to staging
  from 2027), so this is the only path. The GitHub Release carries the same tarball and its
  SHA-256.
- CDN: jsDelivr and esm.sh serve the npm package without any work from us (jsDelivr serves npm
  files with a year of immutable caching and `Access-Control-Allow-Origin: *`). A worker cannot
  start from another origin, so a page loading the library straight from a CDN either passes a
  worker file it serves itself, opts in to a `blob:` module wrapper (which needs `worker-src
  blob:` in its CSP), or runs the main-thread engine; the README says exactly that. An
  integrity attribute on the entry script does not cover its imports or the worker, so integrity
  claims are made only for deployments that are tested.
- Models: one model set, two channels, released together by one workflow (section 4.1). The
  native apps read GitHub Release files of this repository; the web reads the npm package
  `@unmukto/obadh-models` through jsDelivr. GitHub Release files cannot serve browsers (no CORS
  headers, tested), and jsDelivr refuses GitHub files over 20 MB, which is why the web has its own
  channel. No Git LFS anywhere, and no model file in any git history.
- The playground ships with the website: after a library release, the website moves its `obadh`
  dependency to the new version and deploys through its own Pages workflow, which keeps the
  previous artifact for rollback. The engine's own Pages site becomes a redirect to that page.
- Release preflight, before anything is published: the packed tarball in every consumer project;
  the exact hosted model files and worker URLs from the real playground origin; cold start, cached
  start, a cancelled tier 2, recovery after going offline; and one real phone (an iPhone in Safari
  and an Android phone in Chrome) for keystroke latency and peak memory. The web release is
  published only when its named files are hosted and verified.

### 4.1 The model release

A model set has its own version line, `1.N.0`: the major is the engine's data format, the minor
counts model sets, a patch changes only metadata. `models.lock` pins the set: per file its fixed
name, size and SHA-256, and the release `models-v1.N.0`. Both channels are derived from it:

- GitHub: `https://github.com/unmukto-org/obadh_engine/releases/download/models-v1.N.0/<name>`
- npm and jsDelivr: `https://cdn.jsdelivr.net/npm/@unmukto/obadh-models@1.N.0/<name>`

The steps, each stopping the release if it fails:

1. A maintainer attaches the files to a draft GitHub Release `models-v1.N.0` and commits the
   matching `models.lock`. The files come from the lab and the lexicon builds, never from git.
2. A manually started workflow downloads the draft's files and checks each against `models.lock`
   (size and SHA-256).
3. It opens them as a bundle with the engine and requires the intended parts (the ranker bound to
   exactly this obadh-lm and lexicon), then runs the C ABI and wasm parity check on them.
4. It builds `@unmukto/obadh-models`: the five files, `manifest.json` generated from
   `models.lock` (names, sizes, SHA-256, profiles, set identity, the engine versions it fits), the
   model card (data provenance, licences, measured results) and the licence. It stages the npm
   publish; the owner approves it with 2FA.
5. It publishes the GitHub Release.
6. It downloads every file again from the GitHub Release, jsDelivr and unpkg and requires each to
   match `models.lock` byte for byte. Only then can a library release pin the set.

A library release pins one model set exactly; its default manifest is generated from
`models.lock` at the release commit. Apps that host the files themselves install
`@unmukto/obadh-models` and serve its directory, or download the GitHub Release files.

## 5. Security and privacy

- The library needs `script-src 'wasm-unsafe-eval'` (Chrome 97, Firefox 102, Safari 16),
  `worker-src 'self'` (the worker is a file unless the app opts in to the `blob:` wrapper) and
  `connect-src` for the model mirrors (`https://cdn.jsdelivr.net https://unpkg.com`, or the app's
  own host). The README gives the exact policy. GitHub Pages cannot send headers, so the
  playground's policy is a `<meta>` element.
- No third-party script at run time in the playground; every dependency is bundled at a pinned
  version.
- The personal store stays in the browser. Export gives the user their bytes; forget deletes them.
- No typed text goes into URLs, storage keys or logs.

## 6. Browser support

Current Chrome, Edge, Firefox and Safari, on desktop and phones. Start fails with a clear error
when WebAssembly or module workers are missing, and falls back to the main thread when only
workers are missing.

## 7. Storage limits

Browsers may evict Cache API and IndexedDB data under storage pressure (least recently used origin
first; persisted origins are skipped), and Safari deletes all script-written storage of a site
after 7 days of browser use without the user interacting with it, unless the site is a Home Screen
web app. Whether `navigator.storage.persist()` exempts a site from Safari's rule is not
documented. The library therefore treats the cache as
a cache: a missing file downloads again, verified as before. The playground asks for persistent
storage only when the user chooses to keep Obadh offline.

## 8. Testing

- Rust: `wasm-bindgen-test` under Node for the wasm layer (conversions, errors, ownership).
- Parity: one script runs the same inputs through the C ABI (the native library through ctypes,
  records decoded) and through the public JS objects of the wasm build in Node, at the same
  scripted times. Exact equality for strings, order, flags, statuses, optional fields and 64-bit
  values; float tolerances, if any are needed, are declared before the run, and the decision and
  the order must still match exactly. Inputs: the real bundle, plus fixtures with missing and
  invalid optional parts, equal-score ties, suppressed words, long and malformed input, smileys
  (and word emoji once they exist), and import, learn, undo and clear across non-zero
  generations. Malformed packed input on the C side and the equivalent validation on the JS side
  are each tested; the encodings differ by design.
- Library: unit tests (Vitest) for the scheduler, manifest, cache, integrity and storage; the
  input layer's state machine runs on recorded `beforeinput` sequences, including phone
  keyboards' composition sequences, with shared commit and gate cases taken from the iOS tests.
- Browsers: Playwright in Chromium, Firefox and WebKit: start, tiered loading, offline from cache,
  integrity failure, typing sessions, the bar by keyboard and pointer.
- Consumers: each project in `fixtures/consumers/` installs the packed tarball and must build and
  run, so the wasm and worker URLs resolve under every bundler we name.
- Fuzzing: the wasm layer adds no parsing of its own; its inputs reach the fuzzed `api` calls.

## 9. The playground

### 9.1 Direction

- Product: a page where anyone types Bangla with Roman letters and a developer sees exactly what
  the engine answered for each word.
- Use: a first-time visitor at a desk or on a phone, typing a few sentences; a developer at a desk
  with the inspector open for many words in a row.
- Character: bookish, exact, plain-spoken.
- The bright spot: the word being written. Its Bangla preview and its candidates get the brand
  teal and the care; the rest of the page stays quiet.
- Signature: the Roman keys that made a word, set small beneath the Bangla, wherever a word is
  shown: in the bar, in the inspector, and under a committed word on request. Only for words
  composed through Obadh on this page: pasted or edited text cannot be traced back to keys, and an
  edit drops the inspector's record of the words it touched.

### 9.2 What it shows

- The writing surface is the page, not a card on a page. Bangla type leads (Anek Bangla, the
  brand's face), with the Roman keys under the open word.
- The inspector, docked beside the text, for the word under the caret: the learned order with
  probabilities and "none of these"; the generator's order the auto-replace gate reads, side by
  side, because that difference is what Obadh's design is about; each candidate's evidence in
  words (exact word, spelling edit, loanword, transliteration) with the source code beside it;
  next words with scores; timings with the clock's real resolution; the raw response.
- Model status in words and sizes: "Lexicon loaded (12.5 MB). Language model 18 of 31 MB.",
  with a cancel. Typing works from the first moment.
- States: downloading, partly loaded, offline from cache, download failed (cause and retry),
  integrity failure, storage full, browser not supported.
- The personal store: what it holds, export, import, and forget.

### 9.3 Structure

- A page of the website repository (`obadh-website`, Astro): `/playground`, with the site's header
  and footer around a tool layout of its own, denser than the marketing pages and with its own
  tokens, keeping the brand's type (Anek Bangla) and teal.
- The tool is a Svelte 5 island loaded only in the browser. All engine work goes through the
  `obadh` package from npm; the page has no direct wasm access, so it uses the library exactly as
  any website would. Astro 5 builds with Vite 6, which needs `optimizeDeps.exclude: ['obadh']` (or
  explicit `wasmUrl` and `workerUrl`) until the site moves to Vite 8.
- State lives in Svelte stores (engine status, document, open word, inspector selection); views
  only render stores and send intents. The inspector tab and options live in the URL hash; typed
  text never does.
- Its copy follows the website's rules and goes to the owner for review before release.
- Budgets: first input usable within 1 second on a fast connection; interaction to next paint
  under 100 ms on a mid-range phone; no layout shift as models arrive.

## 10. Repository changes

- `obadh_engine`: add `src/wasm/` bindings, `scripts/build-wasm.sh` and `web/` (the library and the
  consumer fixtures). Remove `www/`, the playground files and committed model files under `docs/`
  (`docs/assets/autocorrect`, `docs/assets/autosuggest`, `docs/js`, `docs/css`,
  `docs/index.html`), `build.sh`'s wasm mode and the playground part of `init.sh`; `docs/` keeps
  the written documentation. The Pages site becomes a redirect to the website's playground.
- `obadh_engine`: drop the `data/autocorrect` and `data/autosuggest` submodules. Tools and tests
  that read real model files get them through `models.lock` (`tools/fetch-models.sh`).
- `obadh-website`: the `/playground` page and its island.
- Retire, each only after its replacement works: archive `obadh_autosuggest_dataset` (the engine
  reads no n-gram files; the lab can still read its sentences from the archive) and
  `obadh_autocorrect_dataset` (once its built files ship in the model release; the lexicon sources
  stay readable for a later rebuild). Archiving ends their Git LFS use.
- No new repository.
- README: the web install and usage, the CSP, both release processes.

## 11. Decisions

Made by the owner on 2026-12-10:

1. The playground serves writers first, with the direction of section 9.1, in a tool look of its
   own inside the website's header and footer, as a page of the Obadh website.
2. Svelte 5 for the playground.
3. The library is `obadh` on npm; the `@unmukto` organisation is reserved. The model package is
   `@unmukto/obadh-models`.
4. Models: GitHub Release files for the native apps and the npm package through jsDelivr for the
   web, released together by one workflow that verifies both channels (section 4.1).
5. Automatic replacement on the web: offers only in 1.0, opt-in once the web event matrix passes.
6. Accounts and settings are set up at the 1.0 release: the npm names and organisation, trusted
   publishers for both packages, the engine's Pages redirect.
7. The live playground stays as it is until the website page replaces it.
8. Retire `obadh_autosuggest_dataset`, `obadh_autocorrect_dataset` and the engine's Pages
   playground.
