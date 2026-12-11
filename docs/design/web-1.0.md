# Obadh for the web: design

Status: decided by the owner on 2026-12-10 (section 11). Nothing here is built yet.

Obadh on the web is three layers over one engine. The Rust engine compiles to WebAssembly and is
the only engine the web runs. A TypeScript library, `obadh-engine`, loads it, runs it, downloads and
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
- Composition behaviour belongs to the apps (engine design 10.1). On the web, `obadh-engine/input` is that
  app layer, and it follows the iOS keyboard's behaviour (`KeyboardComposer.swift`,
  `AutoInsertGate.swift`) unless a web platform rule forces a difference, which is written down.
- No hand-written linguistic rules anywhere in the web layers.

## 1. The wasm layer (`src/wasm/`)

A transport over `api`, as `cabi.rs` is. It adds no behaviour of its own.

- `Model.open(files)`: `files` is an object keyed by the bundle's fixed names (`bn.fst` required;
  `en_bn_loanwords.fst`, `translit.bin`, `obadh-lm.obnlm`, `ranker.obrank`, `bn_emoji.bin`
  optional), each a `Uint8Array`, copied in. It calls `Bundle::load`, the loader the native
  directory open uses. An unknown name or a value that is not a `Uint8Array` is
  `InvalidArgument`. Also `parts()` (each part's status name), `fingerprint()`,
  `detailed(keys, limit)`, `alternatives(word, limit)`, `frequency(word)`, `wordEmoji(text)`.
  The free function `smiley(keys, mode)` answers the smiley probe (docs/design/emoji-1.0.md).
- `Personal`: `import(bytes, clearMarker, now)`, `export()`, `generation`, `clear(generation)`,
  `learn(model, committed, word, event, now)` returning the receipt, `learnWithoutModel(committed,
  word, event, now)` before a model is open, `unlearn(receipt)`, `restoreProtection(word, score,
  updated, now)`, `isProtected(word, now)`.
- `new Session(model)` and `Session.withPersonal(model, personal)`: `sync(committed)`,
  `suggest(committed, keys, limit, now)`, `score(committed, words)`, `rank(committed, keys, mode,
  gateLimit)`. (wasm-bindgen takes no optional borrowed handle, so a call with and without the
  optional object is two calls.)
- Free functions: `transliterate`, `transliterateLenient`, `transliterateKeys`, `engineVersion`,
  `statusNames()` (indexed by code) and `limits()` (the input bounds).
- Results are plain JavaScript objects with the fields of the C ABI's records, in camelCase, under
  one frozen TypeScript schema: every optional field is `null` when absent (where the C records
  use sentinels), flags are named booleans, and original generator indices and gate lists are
  kept.
- Every 64-bit value is a `bigint`: receipts (the store's generation sits in their top 16 bits, so
  they pass 2^53 from generation 32), generations and clear markers, frequencies, fingerprints.
  Times are whole seconds as numbers and must be safe non-negative integers; limits, modes and
  event codes must be integers from 0 to 2^32 - 1; a 64-bit argument must be a `bigint` from 0 to
  2^64 - 1. Anything else is `InvalidArgument`: no argument is wrapped or read as the epoch.
- Strings must be well-formed UTF-16 (`isWellFormed()`); an unpaired surrogate is `InvalidUtf8`
  instead of being replaced silently during conversion. Input bounds are the C ABI's, enforced in
  `api` so both transports share them; `score`'s word limits move from the C parser into
  `api::score`.
- One table maps every status of every call to its result. A failure throws an `Error` whose
  `name` is the status name and whose `status` is the shared code; the library rethrows it as an
  `ObadhError`. Outcomes that are not failures return values: `sync` returns whether obadh-lm read
  the text (`false` without obadh-lm); `learn` returns `0n` when nothing was learned; `unlearn`
  returns `false` for a receipt that no longer applies (undone already, or the store was cleared
  or replaced since); `rank` without a ranker returns the generator's order with `probabilities:
  false` and the reason flags. `suggest` with an open word is `UnsupportedMode`.
- A session holds its model by shared ownership and the personal store by shared ownership
  (`Rc<RefCell>`), so freeing a JavaScript object never leaves a dangling handle.

## 2. The library: `obadh-engine`

TypeScript, ES modules only, no runtime dependencies. Three entry points in one package, so one
version covers them all and a bundler keeps only what is imported:

| Entry | Holds |
|---|---|
| `obadh-engine` | `start()`, the client API, errors, types |
| `obadh-engine/input` | `attach()`: Obadh typing in a text field, and the candidate bar element |
| `obadh-engine/models` | the manifest type, the default manifest, download and cache helpers for apps that manage files themselves |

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
import { start } from 'obadh-engine';

const obadh = await start({
  models: 'default',          // the pinned manifest; a Manifest of the app's own; or false
  worker: true,
  personal: 'indexeddb',      // or null (keep nothing), or { load, save } of the app's own
  signal,                     // aborts downloads
});

obadh.preview('bhalo');       // synchronous: exactly the literal rank returns
obadh.smiley(':)');           // synchronous: { emoji, longer }
await obadh.wordEmoji('রাগ'); // word emoji, with the start option wordEmoji: true
obadh.parts;                  // { lexicon, loanwords, transliteration, languageModel, ranker, wordEmoji }
obadh.addEventListener('parts', ...);     // a part loaded or failed
obadh.addEventListener('progress', ...);  // { file, loaded, total }

const session = obadh.session();
const ranked = await session.rank({ committed, keys, gate: 3 });
const next = await session.suggest({ committed, limit: 3 });
const scores = await session.score({ committed, words });

await obadh.personal.learn({ committed, word, event: 'typed' }); // 'typed' | 'autoKept' | 'tapped' | 'keptLiteral' | 'undo'
await obadh.personal.forget();             // clear with a new marker, and delete the saved bytes
const bytes = await obadh.personal.export();
const load = await obadh.personal.loaded(); // { restored, keptAside, storageError, saving }
```

The other options: `wasmUrl`, `wasmBytes` and `workerUrl` for bundlers that do not resolve
`new URL(..., import.meta.url)` (section 3), `fullModel: 'later'` to hold tier 2 until
`loadFullModel()`, `wordEmoji: true` to load the word emoji file with tier 1, `cache: false`, and
`fetch`. The package README documents each.

Every call that reaches the worker is a promise. Each request carries its session, the input
revision and the model generation it was answered from. Only queries coalesce: for each session a
new `rank`, `suggest` or `score` supersedes a queued one, and the superseded promise rejects with
an `AbortError`. A result for an old revision or an old generation never updates the bar and never
drives a commit. `learn`, `unlearn`, `import` and `forget` are delivered in order and never
dropped. If the worker crashes or the client is disposed, every outstanding promise settles with
an error.

Errors: `ObadhError` (an engine status, with `status` and `name`), `DownloadError` (file, HTTP
status, cause), `IntegrityError` (file, expected and actual SHA-256), `StorageError`, and
`WorkerError` (the worker failed to start or stopped; after a trap in the engine the worker answers
nothing more). Messages say what failed and what to do next.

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
- The default manifest points at the Hugging Face repositories at pinned commits (section 4.1):
  `https://huggingface.co/unmukto/obadh_engine/resolve/<commit>/<name>` and
  `https://huggingface.co/unmukto/obadh-lm/resolve/<commit>/obadh-lm.obnlm`. Tested on
  2026-12-10: cross-origin requests and Range work through every redirect.
- The browser's HTTP cache cannot hold these files: the resolver answers with `no-store` and
  redirects to a signed URL that changes on every request. The library's own Cache API store is
  therefore the only cache, and a start needs no network once the files are cached. Hugging Face
  allows 3,000 anonymous resolver requests per 5 minutes per IP, so a start makes at most one
  request per file it lacks. Progress counts decoded bytes against the manifest's size.
- Downloads stream with progress, retry with backoff, and stop on the caller's `AbortSignal`. The
  first file of a tier that fails stops the tier's other downloads; no progress follows it, and
  tier 2 then rejects with tier 1's error as its `cause`. A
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
- On start, `import` with the marker. A snapshot from before the marker imports as an empty store
  at the marker (the clear stands); a corrupt or newer file, or one newer than the marker, is kept
  aside under another key and the store starts empty. The outcome is `personal.loaded()`, since it
  is known before an app can listen for events.
- A custom storage hook supplies the same compare-and-save and clear operations, or declares
  itself single-writer.
- Tests: two real tabs, a write queued across `forget`, reload, and an import racing a clear.

Browsers may evict site storage (section 7), so the personal store is a convenience and never the
only copy of anything the user wrote.

### 2.6 The input layer: `obadh-engine/input`

```ts
import { attach, defineObadhBar } from 'obadh-engine/input';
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
  change to the value, or detach invalidates every pending result. One exception: a phone
  keyboard that composes Roman letters natively (Gboard does, for every word) hands the word over
  when the composition ends, and what it typed then becomes keys; a composition of anything a key
  cannot type (another script, an accent) stays as it is.
- Commit: space, Enter and punctuation commit the open word (every punctuation mark is a shared
  case, the playground's `?` and `!` failure included); the khanda-ta escape; literal mode;
  deletion units; exact-loanword commits; smileys stay as typed with the emoji offered in the bar,
  tap only (emoji decisions A and B). A Bangla digit continues a smiley as typed (`<৩`, with ❤️
  offered) and never starts one. `attach()` takes smileys from the engine's probe.
- Keys the engine writes: a browser types with a computer keyboard or a phone's system keyboard,
  where these keys sit on the main page, so in a Bangla field they work as in the macOS input
  method and the bar offers what was typed. `.` is the dari key: it commits the open word with ।,
  and the bar offers the dot itself first until the next event (a tap puts it in the dari's
  place); a second `.` right after gives `..`, a third the ellipsis. Digits, `$` and `^` join the
  word as letters do and the engine writes them (১২৩, ৳, ঁ), a colon or a dot between digits
  included (১০:৩০, ৩.৫, and ১। for a list number). A token without letters that the engine
  changed is offered as typed beside it and is never learned. The iOS symbols pages insert these
  marks as they are.
- Word emoji, with the word emoji file loaded: the bar ends with up to three emoji for the word or
  phrase before the caret, in place of its last text entry (two text entries always stay), as on
  the Obadh keyboards. Before the space, an emoji for the word alone replaces the open word and
  nothing is learned; an emoji for a phrase follows the phrase, whose open word commits as its
  literal and is learned once as typed. After a commit by a space, Return or a mark, as on iOS
  and Android, the emoji are looked up again for the word that committed (a replacement has its
  own) and stay beside the next words; a pick inserts at the caret. More spaces keep them, a
  double-space dari included. They go at the next key other than a space, any tap, a backspace, a
  model change and any change the composer did not make. An answer counts only for the exact text it was asked for, and
  only a whole word is asked about: nothing attached before the open word or after the caret.
- A commit before the worker answers commits the current literal and is never rewritten later.
  This can differ from iOS, which answers synchronously, for an exact loanword; the difference is
  written down and measured.
- Auto-replace is off by default (offers only) until the web event matrix passes on the target
  browsers and keyboards; then `autoReplace: true` applies the shared gate to the generator's order
  through the gate list (engine design 12.3). An exact English loanword, which iOS commits even
  with auto-replace off, follows `autoReplace` on the web unless `loanwords` says otherwise.
  Obadh's undo of a replacement restores the literal,
  learns `undo` and unlearns the replacement's receipt, exactly once. Password, email, URL, number
  and one-time-code fields never replace and never learn.
- The candidate bar is a custom element, `<obadh-bar>`: a `listbox` the field controls through
  `aria-activedescendant` (an `input` as a combobox; a `textarea` keeps its textbox role, which
  takes `aria-activedescendant`, because ARIA allows no combobox role on it). Whenever the bar
  shows, as a desktop input method's prediction window works: down enters it on the entry a commit
  would take by choice, left and right move along it, up leaves it, and Return, the space bar or a
  digit takes an entry; Escape puts the bar away until the next key or caret move. Outside the
  bar the arrows move the caret and digits type. Tab is never taken: it moves focus, as everywhere
  on the web. Touch and a screen reader are tested paths. The options are the element's own
  children, not shadow content, because the field's `aria-activedescendant` must reach them and
  an ID reference does not cross into a shadow root; styling is through CSS custom properties and
  plain selectors on the options (`obadh-bar [data-kind=literal]`).
- Writing text: `setRangeText` with an `input` event, so controlled fields of frameworks see the
  edit. `execCommand('insertText')`, which keeps the browser's undo, is an optional adapter behind
  a reentrancy guard and its own tests; browser undo is promised only where those tests pass.
- 1.0 covers `textarea` and text-like `input` types. `contenteditable` is a later adapter with its
  own tests.

## 3. Packaging and the build

```
web/
  package.json            npm workspaces, private
  packages/obadh/         the library: src/, test/ (Vitest, Node), browser/ (Playwright: Chromium,
                          Firefox, WebKit), scripts/ (build, generated sources, size budgets)
  fixtures/consumers/     smoke projects: Vite, webpack, esbuild, Next.js, plain HTML
```

- The wasm is built with wasm-pack, the standard tool (maintained by the wasm-bindgen
  organisation since the rustwasm group closed in 2025): `wasm-pack build --target web --release
  --no-pack --out-name obadh --out-dir web/packages/obadh/wasm -- --features wasm`. `--target
  web` needs no bundler support for wasm imports. The wasm-opt flags, which name the WebAssembly
  features rustc's wasm32 target emits, are in `Cargo.toml` (`package.metadata.wasm-pack`). The
  output is git-ignored.
- The web build's Rust tests run under Node with wasm-bindgen's runner (`.cargo/config.toml`):
  `cargo test --target wasm32-unknown-unknown --features wasm --test wasm`, with
  `wasm-bindgen-cli` installed at exactly the wasm-bindgen version in `Cargo.lock`.
- The build is optimized for speed. Measured on 2026-12-10 (Node, Apple Silicon, the real model
  files): opt-level 3 gives 801 KB raw and 266 KB brotli; opt-level `z` saves 43 KB brotli but
  makes ranking 7.0 ms per key instead of 4.9 and next words 19.0 ms instead of 10.1. Three
  quarters of next words is obadh-lm's int8 and half-float kernels, which the compiler does not
  vectorize well for wasm, so they have explicit 128-bit SIMD versions (`src/neural.rs`) that do
  the scalar versions' arithmetic lane for lane, so the results are equal to the bit (the parity
  check proves it). With them: 783 KB raw, ranking 4.6 ms per key and next words 5.4 ms at the
  median, against 3.1 ms and 3.8 ms native. The web build therefore needs WebAssembly SIMD, which
  every browser in section 6 has.
- The package: ES modules with `.d.ts`, an `exports` map for the three entries, `sideEffects:
  false` (so custom elements register explicitly), a `files` list (no tests). Importing any entry
  touches no browser API, so it is safe under Node and server rendering; `start()` and `attach()`
  do the browser work. The wasm and the worker are located with `new URL(..., import.meta.url)`,
  which plain browsers, Vite 8 and later, webpack 5, Next.js and Parcel resolve. esbuild (and so
  Angular's default builder), Bun, and Vite before 8 without `optimizeDeps.exclude` do not; for
  them an app passes `wasmUrl` (or the bytes) and `workerUrl` to `start()`, and the README shows
  how for each.
- Budgets checked in CI, set from the measurement above with room for growth: wasm at most 900 KB
  raw and 300 KB brotli; the `obadh-engine` entry at most 15 KB compressed; `obadh-engine/input` at most 15 KB
  compressed.
- Versions: the package version is the crate version (1.0.0), released from the same tag. A
  model change without a code change is a new minor version with a new default manifest. The
  manifest's set fingerprint is visible at run time (`obadh.fingerprint`).

## 4. Releases and distribution

- One tag (`v1.x.y`) releases the crate, the `obadh-engine` npm package and the GitHub Release. Model sets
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
- Models: on Hugging Face, never in git and never on GitHub Releases (section 4.1). GitHub
  Release files also cannot serve browsers (no CORS headers, tested).
- The playground ships with the engine: `.github/workflows/pages.yml` builds it from `main`
  against the library of the same commit and publishes it to the engine's GitHub Pages site at
  obadh.im, which keeps the previous deployment for rollback.
- Release preflight, before anything is published: the packed tarball in every consumer project;
  the exact hosted model files and worker URLs from the real playground origin; cold start, cached
  start, a cancelled tier 2, recovery after going offline; and one real phone (an iPhone in Safari
  and an Android phone in Chrome) for keystroke latency and peak memory. The web release is
  published only when its named files are hosted and verified.

### 4.1 Where every file comes from

One rule across the project: code on GitHub; model files on Hugging Face, in one repository per
GitHub repository that produces them, under the same name; packages on crates.io and npm; apps in
their stores.

| GitHub (code) | Hugging Face (files) | Packages and apps |
|---|---|---|
| `obadh_engine`: engine, C ABI, wasm, the `obadh-engine` library, the playground, the lexicon, loanword and transliteration builders, the ranker trainer | `unmukto/obadh_engine`: `bn.fst`, `en_bn_loanwords.fst`, `translit.bin`, `ranker.obrank`, `bn_emoji.bin` | crates.io `obadh_engine`; npm `obadh-engine` |
| `obadh-lm`: training code | `unmukto/obadh-lm`: `obadh-lm.obnlm` and its card | |
| `obadh-speech`: voice model build | `unmukto/obadh-speech`: the voice model | |
| `obadh-ios`, `obadh-macos`, `obadh-android` | | App Store; DMG and pkg on GitHub Releases; APK on GitHub Releases, Play later |
| `obadh-website` | | GitHub Pages: obadh.unmukto.org |

The builders of the engine's files stay beside the engine code that reads them, so a file format
and its reader change in one commit. The four engine files share one Hugging Face repository
because the ranker is bound to the exact fingerprints of the other three and of obadh-lm: changing
any of them makes a new ranker, so one commit there is one consistent set. That repository's
`manifest.json` pins the obadh-lm it was trained with (repository, commit, SHA-256) and lists, per
file, its size, SHA-256 and what built it from which inputs.

`models.lock` in this repository pins both commits and every file's size and SHA-256. Every
consumer reads it: the apps download the files at build time (no model file in any app
repository), the engine's tools and tests fetch them with `tools/fetch-models.sh`, and the
library's default manifest is generated from it.

A data release, each step stopping it if it fails:

1. obadh-lm is published first, from `obadh-lm`, to `unmukto/obadh-lm`.
2. The engine's files are built (the lexicon and transliteration tools, the ranker trained against
   that obadh-lm) and opened as a bundle with the engine, which must report the intended parts
   with the ranker bound; the C ABI and wasm parity check runs on them.
3. They are uploaded to `unmukto/obadh_engine` with the manifest and the card (data provenance,
   licences, measured results); the commit is recorded in `models.lock` with every SHA-256.
4. A check downloads every file again from both repositories at the pinned commits and requires
   each to match `models.lock` byte for byte. Only then can an engine or library release pin the
   set.

## 5. Security and privacy

- The library needs `script-src 'wasm-unsafe-eval'` (Chrome 97, Firefox 102, Safari 16),
  `worker-src 'self'` (the worker is a file unless the app opts in to the `blob:` wrapper) and
  `connect-src` for every redirect hop of the model host (`https://huggingface.co
  https://*.hf.co`, or the app's own host). The README gives the exact policy. GitHub Pages cannot send headers, so the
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
- Parity (`tools/parity`): one script of calls runs through the C ABI (the native library
  through ctypes, records decoded) and through the public JS objects of the wasm build in Node,
  at the same scripted times, and the results must be equal exactly: strings, order, flags,
  statuses, optional fields, 64-bit values and every float to the bit. Floats can be equal
  because every transcendental function the engine computes comes from one Rust port of musl's
  math library (`src/math.rs`; `clippy.toml` forbids the platform versions), so every platform
  computes the same bits; sqrt and the basic operations are exactly rounded everywhere. The script
  types words key by key after the text committed so far, takes next words, learns, undoes,
  exports, imports and clears across non-zero generations, and covers missing, invalid and
  bound-elsewhere parts, long input, the committed-text window, and every refusal both
  transports share. CI runs it on the test bundle (`tests/support/bundle.rs`); the release runs
  it on the release set. Malformed text and malformed packed input are each transport's own
  tests: UTF-8 bytes and UTF-16 strings fail differently by design.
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

- The page is the document: a title and the text, with nothing around them while keys go in. A
  few controls float at the top right and step back while typing: the typing language (Ctrl+.),
  a menu for the file, find and replace, copy, undo and the text size, and the inspector.
- The open word's candidates in a small window under the word, up to five. The down arrow enters
  it on the top correction, the left and right arrows move along it, the up arrow leaves it; Tab,
  Return, the space bar or a digit takes the entry, and Tab takes the top correction without
  entering. After a committed word the likeliest next word waits in grey at the caret: Tab writes
  it, Shift+Tab shows the next one.
- The inspector (Ctrl+I), for the word under the caret: the generator's order beside the ranker's
  with probabilities and "none of these", each word joined to its other place, and the
  auto-replace cut; each candidate's evidence; next words with their probabilities and the
  learned ones marked; every call's timing on one axis with the clock's resolution; and the raw
  responses as a tree.
- Problems only, in words, with what to do: retry, restart or download again. Typing works from
  the first moment, before the language model arrives.
- The personal store: its size, export, import and forget.

### 9.3 Structure

- An app of the engine repository, `web/apps/playground`, beside the library in the `web/` npm
  workspace, with a design language of its own: the page is the document, with no site header or
  footer. Published at https://obadh.im by the engine's Pages workflow. Its three uses: the
  public Bangla editor, an example of the library in a real app, and the place a contributor sees
  a change to the engine in a browser (`make playground` builds the library from the checkout,
  serves the page with the model files in `models/`, and rebuilds and reloads on every change).
- Vite and Svelte 5. All engine work goes through the `obadh-engine` package, linked from the
  workspace; the page has no direct wasm access, so it uses the library exactly as any website
  would. `defineObadhBar()` runs before the first render, because WebKit does not upgrade an
  element a template created before its definition existed.
- The dev and preview servers serve a model directory at `/models/` with a model list; the
  production build reads the set `models.lock` pins, from Hugging Face.
- State lives in Svelte stores (engine status, document, open word, inspector selection); views
  only render stores and send intents. The inspector tab lives in the URL hash; typed text never
  does.
- Its copy goes to the owner for review before release.
- Budgets: first input usable within 1 second on a fast connection; interaction to next paint
  under 100 ms on a mid-range phone; no layout shift as models arrive.

## 10. Repository changes

- `obadh_engine`: add `src/wasm/` bindings, `scripts/build-wasm.sh` and `web/` (the library and the
  consumer fixtures). Remove `www/`, the playground files and committed model files under `docs/`
  (`docs/assets/autocorrect`, `docs/assets/autosuggest`, `docs/js`, `docs/css`,
  `docs/index.html`), `build.sh` and `init.sh`; `docs/` keeps the written documentation. The
  `Makefile` names every build, test and check, and CI runs its targets. The Pages site serves the
  playground (`web/apps/playground`) at obadh.im, deployed by GitHub Actions.
- `obadh_engine`: drop the `data/autocorrect` and `data/autosuggest` submodules. Tools and tests
  that read real model files get them through `models.lock` (`tools/fetch-models.sh`).
- `obadh-website`: its `/playground` page redirects to obadh.im.
- Retire, each only after its replacement works: archive `obadh_autosuggest_dataset` (the engine
  reads no n-gram files; the lab can still read its sentences from the archive) and
  `obadh_autocorrect_dataset` (once its built files are on Hugging Face; the sources of the shipped
  lexicon stay readable there as its provenance). Archiving ends their Git LFS use. `obadh-stickers`,
  which no app used, is deleted.
- New: the GitHub repository `obadh-lm` (its code is ready) and the Hugging Face repositories
  `unmukto/obadh_engine`, `unmukto/obadh-lm` and `unmukto/obadh-speech`. The voice model's GitHub
  release stays until no app in use downloads from it.
- README: the web install and usage, the CSP, both release processes.

## 11. Decisions

Made by the owner on 2026-12-10:

1. The playground serves writers first, with the direction of section 9.1, as an app of the
   engine repository with a design language of its own, published at obadh.im. It is also the
   library's example and the way a contributor sees the engine in a browser.
2. Svelte 5 for the playground.
3. The library is `obadh-engine` on npm, named like the crate: npm refuses `obadh` as too close to an
   existing package (2026-12-11).
4. Code on GitHub, model files on Hugging Face (section 4.1): `unmukto/obadh_engine` for the
   engine's files, `unmukto/obadh-lm`, `unmukto/obadh-speech`. Apps and the web pin the same
   commits through `models.lock`.
5. Automatic replacement on the web: offers only in 1.0, opt-in once the web event matrix passes.
6. The Hugging Face repositories `unmukto/obadh_engine` and `unmukto/obadh-lm` and the GitHub
   repository `obadh-lm` are public (2026-12-10). At the 1.0 release: the npm name and
   organisation, the npm trusted publisher, and the engine's Pages site on obadh.im.
7. The live playground at unmukto.org/obadh_engine stays as it is until obadh.im serves this one;
   GitHub then sends the old address to the custom domain.
8. Archive `obadh_autosuggest_dataset` and `obadh_autocorrect_dataset`, and delete
   `obadh-stickers` (done 2026-12-10).
