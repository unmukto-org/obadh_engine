# obadh

Obadh, the Bangla typing engine, for the web. Type Bangla on Roman keys: the library shows the
Bangla of the word being typed at once, ranks corrections for it, offers next words, and learns
from what the user commits. The engine is the same Rust code the Obadh apps run, compiled to
WebAssembly; the web build and the native library give the same answers to the bit.

```sh
npm install obadh-engine
```

```ts
import { start } from 'obadh-engine';

const obadh = await start();               // resolves when the preview works
obadh.preview('ami');                      // 'আমি', synchronously

const session = obadh.session();           // one per text field
const ranked = await session.rank({ committed: 'আমি ', keys: 'bhalo' });
ranked.items;                              // best first; exactly one item is the literal
const next = await session.suggest({ committed: 'আমি ভালো ' });
next.words;                                // next words, best first
```

## Starting

`start()` compiles the wasm, starts the engine in a module worker, and resolves when the preview
works. The model files then load in two tiers:

| Tier | Files | What works |
|---|---|---|
| 0 | the wasm | the preview (`preview`, `transliterate`) |
| 1 | `bn.fst`, `en_bn_loanwords.fst`, `translit.bin`; `bn_emoji.bin` when asked for | corrections in the generator's order; word emoji |
| 2 | `obadh-lm.obnlm`, `ranker.obrank` | learned ranking, next words, `score` |

`await obadh.ready(1)` and `await obadh.ready(2)` resolve when a tier is in use and reject with
the reason when it failed; a failed tier 2 leaves tier 1 in use. When tier 1 fails, tier 2 rejects
with an error whose `cause` is tier 1's error; a cancel rejects both with its reason. The first
file of a tier that fails stops the tier's other downloads, and no `progress` follows it.
`obadh.tier`, `obadh.parts` and
`obadh.fingerprint` describe the model in use. Events:

- `parts`: a tier was activated or failed (`{ tier, activated, error }`);
- `progress`: `{ file, loaded, total }` while files download;
- `personal`: the personal store was cleared (here or in another tab) or could not be saved;
- `failure`: the engine stopped; every outstanding call has rejected.

Options:

| Option | Default | |
|---|---|---|
| `models` | `'default'` | the release's pinned model set; `{ baseUrl }` for the same files from your own host; a `Manifest`; or `false` for the preview alone |
| `worker` | `true` | `false` runs the engine on the main thread; `'blob'` starts the worker from a `blob:` module, for pages that load the library from another origin |
| `personal` | `'indexeddb'` | where the personal store is kept: IndexedDB, a `PersonalStorage` of your own, or `null` |
| `fullModel` | `'auto'` | `'later'` waits for `obadh.loadFullModel()` before tier 2; `'auto'` waits only when the browser asks to save data |
| `wordEmoji` | `false` | `true` loads the word emoji file with tier 1, for `obadh.wordEmoji()` |
| `signal` | | aborts the downloads |
| `cache` | `true` | keep verified model files in the Cache API |
| `wasmUrl`, `wasmBytes`, `workerUrl` | | for bundlers that do not resolve `new URL(..., import.meta.url)`; see below |
| `fetch` | the global one | for the wasm and the model files |

## Sessions

A session is one text field. `rank`, `suggest` and `score` are queries: for each session, a new
query supersedes a queued one, which rejects with an `AbortError`. Every answer carries the model
`generation` it came from and the `revision` you passed, so a late answer for an old state of the
field can be recognized and dropped.

```ts
const ranked = await session.rank({ committed, keys, gate: 3, revision });
ranked.gate;     // with gate: the generator's own list, for an auto-insert decision
```

## Smileys and emoji

```ts
obadh.smiley(':)');                         // { emoji: '😃', longer: false }, synchronously
obadh.smiley(':');                          // { emoji: null, longer: true }
obadh.smiley('<৩', { banglaDigits: true }); // { emoji: '❤️', longer: false }
await obadh.wordEmoji('আমার রাগ');          // { words: 1, emoji: ['😠', ...] }, with wordEmoji: true
```

`smiley` answers for a whole token as typed, before any model loads: its emoji when it is a
smiley, and whether a longer smiley starts with it. It never trims, repairs or matches part of a
token. `wordEmoji` takes the text before the caret, ending where a word ends, and answers for the words
that end it: of the last three words, the longest phrase with emoji wins (শুভ জন্মদিন before
জন্মদিন). White space joins the words of a phrase; a line break, punctuation, a symbol or a word
that is not Bangla ends it. Text of any length is taken, and its last 4,096 UTF-8 bytes are read.
`words` is how many words the match covers, so an app that replaces the typed word with a tapped
emoji can insert after a phrase instead; `emoji` is best
first, at most three. Before the word emoji file loads, or with no match, `words` is 0 and `emoji`
is empty. The engine learns from neither; [typing in a field](#typing-in-a-field) offers them in
the bar.

## Typing in a field

```ts
import { attach, defineObadhBar } from 'obadh-engine/input';

defineObadhBar();                          // registers <obadh-bar>; importing registers nothing
const field = attach(textarea, obadh, { bar: document.querySelector('obadh-bar') });
field.addEventListener('commit', (e) => console.log(e.detail));   // { word, by }
field.detach();                            // restores the field
```

Call `defineObadhBar()` before a framework renders an `<obadh-bar>`. Safari does not upgrade an
element a template created before its definition existed, so a bar registered afterwards stays a
plain element there.

`attach()` types Bangla in a `textarea` or a text `input`. Each Roman key shows the open word's
Bangla at once; space, Return and punctuation commit it. Backspace inside the open word removes
one key (`qq`, the chandrabindu, is one key). The bar shows the word as typed first, then the
engine's candidates, and after a committed word its alternatives or the next words. While a word
is open, the down arrow enters its list on the first entry that is not the word as typed, the left
and right arrows move along it, and the up arrow or Escape leaves it; Enter, the space bar or a
digit takes the entry; a click or a tap takes one without moving the focus. Tab is never taken.

The field's own attributes: `autocomplete` (unless the page set one), `autocorrect`,
`autocapitalize` and `spellcheck` are turned off, so the Roman keys arrive as typed. With a bar,
the field controls it (`aria-controls`, `aria-activedescendant`; an `input` is a combobox).
`detach()` restores every attribute.

The browser keeps native composition, paste, drop, undo and redo, forward deletion and a backspace
into committed text; any such change ends the open word where it stands. A phone keyboard that
composes a word of Roman letters natively hands it over when the composition ends, and its letters
then become keys. Edits are written with `setRangeText` and announced with an `input` event, so
frameworks that control a field's value see them.

| Option | Default | |
|---|---|---|
| `bar` | none | the `<obadh-bar>` the field drives |
| `kind` | from the element | `'text'`, `'search'`, `'personName'`, `'password'`, `'email'`, `'url'`, `'number'` or `'oneTimeCode'` |
| `autoReplace` | `false` | replace a misspelled word when it commits |
| `loanwords` | as `autoReplace` | commit an exact English loanword (`computer`) as its Bangla |
| `slots` | `3` | text entries the bar shows, 1 to 7 |
| `learn` | `true` | teach the personal store what is committed and chosen |
| `smartPunctuation` | `true` | curly quotes, `--` to a dash, `...` to an ellipsis, a double space to a dari |
| `showKeys` | `false` | the open word's Roman keys on a second line of its entry (`[data-part=detail]`) |
| `wordEmoji` | `true` | emoji for the word or phrase being typed, when the word emoji file is loaded |

With `autoReplace` off the bar offers corrections and nothing is replaced. With it on, a word
commits as the generator's top correction when the shared rule accepts it
([`tests/typing-cases/gate.json`](https://github.com/unmukto-org/obadh_engine/blob/main/tests/typing-cases/gate.json)),
and a backspace right after the commit restores the word as typed, once, and teaches the store to
keep it. A word committed before the engine has answered commits as typed.

With the word emoji file loaded (`start({ wordEmoji: true })`), the bar ends with up to three emoji
for the word or phrase before the caret, in place of its last text entry (two text entries always
stay), as on the Obadh keyboards. Before the space, an emoji for the word alone takes the word's
place (`রাগ` to 😠), and an emoji for a phrase follows it (`শুভ কামনা` to `শুভ কামনা 🍀`). After a
commit the emoji of the committed word or phrase stay beside the next words, and taking one puts it
at the caret; they go at the next key other than a space, any tap, and any change the field did not
make. Neither the emoji nor a word it replaced is learned; a phrase's last word is learned as
typed. The `commit` event reports an emoji taken with `by: 'emoji'`.

Password, email, URL, number and one-time-code fields are left alone. Name fields type Bangla but
never replace or learn, and offer no word emoji. Search fields have no double-space dari.

`field.open` is the word being typed, `field.offered` what the bar shows and `field.ranking` the
engine's answer for the open word; the `change` event follows each of them, `commit` reports each
committed word (`{ word, by, keys }`), and `error` an engine call that failed. What typing does is stated as data in
[`tests/typing-cases`](https://github.com/unmukto-org/obadh_engine/tree/main/tests/typing-cases),
shared with the Obadh iOS keyboard, and the library's tests run every case.

## The personal store

```ts
const receipt = await obadh.personal.learn({ committed, word, event: 'typed' });
await obadh.personal.unlearn(receipt);     // undo, once
const bytes = await obadh.personal.export();
await obadh.personal.import(bytes);
await obadh.personal.forget();             // clears it in every tab and deletes the saved bytes
const load = await obadh.personal.loaded(); // { restored, keptAside, storageError, saving }
```

Events are `'typed'`, `'autoKept'`, `'tapped'`, `'keptLiteral'` and `'undo'`. The store is saved
after learning and when the page is hidden. Tabs of one site share it: writes are serialized, and a
save from before a `forget()` in any tab is refused, so a forgotten store never comes back. A saved
store that does not import (corrupt, from a newer version) is kept apart and the store starts
empty. Browsers may evict site storage, so the store is a convenience, not a backup.

## Model files

The default set is pinned to exact files on Hugging Face (`unmukto/obadh_engine` and
`unmukto/obadh-lm`). Every file is checked against its SHA-256 before the engine reads it, also
when it comes from the cache; a mismatch is an `IntegrityError` and the bytes are never used or
cached. To serve the files yourself, host the same files and pass `models: { baseUrl }`.

## Bundlers

The wasm and the worker are found with `new URL(..., import.meta.url)`, which plain browsers,
Vite 8 and later, webpack 5, Next.js and Parcel resolve. Where it is not resolved (esbuild and
Angular's default builder, Bun, Vite before 8 without `optimizeDeps.exclude: ['obadh-engine']`), copy
`obadh-engine/obadh.wasm` and `obadh-engine/worker.js` to your public files and pass their URLs:

```ts
await start({ wasmUrl: '/obadh/obadh.wasm', workerUrl: '/obadh/worker.js' });
```

## Content Security Policy

```
script-src 'self' 'wasm-unsafe-eval';
worker-src 'self';
connect-src 'self' https://huggingface.co https://*.hf.co;
```

Add `blob:` to `worker-src` for `worker: 'blob'`; with your own model host, name it in
`connect-src` instead of Hugging Face. Model downloads need a secure context (https or
localhost), where `crypto.subtle` verifies them.

## Errors

- `ObadhError`: the engine refused a call; `name` is the status (`NoModel`, `InputTooLong`, ...)
  and `status` its code.
- `DownloadError`: a file did not download (`file`, `httpStatus`).
- `IntegrityError`: a file is not the one the manifest names (`file`, `expected`, `actual`).
- `StorageError`: the personal store could not be read or written.
- `WorkerError`: the engine's worker stopped.

## Browsers

Current Chrome, Edge, Firefox and Safari, on desktop and phones, with WebAssembly SIMD. Without
module workers the engine runs on the main thread (`obadh.mode` says where it runs).

## License

MIT
