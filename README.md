# Obadh Engine

Obadh turns Roman keystrokes into Bangla. Its core is a deterministic
transliterator: Roman input becomes Bangla because an Obadh rule says so, not
because a dictionary or a model guessed a word. Above that core, the engine
offers what a keyboard shows around the word being typed: spelling candidates
with their provenance, a learned order over them, next-word suggestions from
obadh-lm, and on-device personal learning.

The engine ranks; it never replaces text. Whether a candidate is applied, and
when, is the app's decision.

Playground: [obadh.im](https://obadh.im), a Bangla editor on the engine with an inspector for
every answer (Ctrl+I). On the web, the engine is the [`obadh-engine`](web/packages/obadh/README.md) npm
package.

Version history: [CHANGELOG.md](CHANGELOG.md). Design:
[docs/design/engine-1.0.md](docs/design/engine-1.0.md).

## Index

- [Install](#install)
- [Architecture](#architecture)
- [Deterministic Core](#deterministic-core)
- [Model Bundle](#model-bundle)
- [Candidates](#candidates)
- [Ranking](#ranking)
- [Next Words](#next-words)
- [Personal Learning](#personal-learning)
- [Emoticons](#emoticons)
- [C ABI](#c-abi)
- [Runtime Data](#runtime-data)
- [Command-Line Tools](#command-line-tools)
- [Web](#web)
- [Rust Usage](#rust-usage)
- [Project Layout](#project-layout)
- [Development](#development)

## Install

The Rust library crate:

```toml
obadh_engine = "1.0.0"
```

The default feature set is empty, so a native app pays for no CLI, browser or C
dependencies. Optional features:

```toml
# Command-line tools and artifact builders.
obadh_engine = { version = "1.0.0", features = ["cli"] }

# The web build, which the `obadh-engine` npm package wraps.
obadh_engine = { version = "1.0.0", features = ["wasm"] }

# The C ABI for native apps (iOS, macOS, Android).
obadh_engine = { version = "1.0.0", features = ["cabi"] }
```

| Feature | Purpose | Pulls in |
| --- | --- | --- |
| default | the Rust library | no CLI, browser or C dependencies |
| `cli` | command-line tools and corpus and artifact builders | `clap`, ZIP and EPUB readers |
| `wasm` | the web build ([Web](#web)) | `wasm-bindgen`, `js-sys` |
| `cabi` | the C ABI ([C ABI](#c-abi)) | nothing extra |

To work on the engine itself, see [Development](#development).

## Architecture

```
apps            UI, field policy, file I/O of opaque bytes, the auto-replace decision
------------------------------------------------------------------------------------ C ABI / wasm
L3  features    suggest (next word)   rank (corrections)
L2  session     context window and cache, personal model, protection, safety, combination
L1  model       obadh-lm: vocabulary, embeddings, softmax bands, scoring, top-k
L0  trunk       CPU int8
------------------------------------------------------------------------------------------- fixed
    deterministic core; candidate generator (FST lexicon, loanwords, transliteration channel)
```

Three handles carry the state:

- **Model** (`ObadhModel`): every artifact, opened together and never changed
  afterwards. Immutable, so threads may share it.
- **Personal** (`ObadhPersonal`): the user's learned words and protections, as
  bytes the app stores. One writer process.
- **Session** (`ObadhSession`): the context before the cursor and its cache, for
  one thread at a time.

L2 is the only layer that combines sources. Every call is bounded in its inputs,
its work and its output.

## Deterministic Core

The core is dictionary-free and stays that way.

- No whole-word compatibility table in transliteration.
- No hidden aliases just because another keyboard accepts them.
- No model or corpus on the Roman-to-Bangla path.
- A rule alias needs an Obadh-specific phonetic, orthographic or ergonomic
  reason.
- Spelling correction and ranking sit above the core.

Representative deliberate signals:

Representative deliberate signals:

| Roman Signal | Bengali Rule Intent |
| --- | --- |
| `o` | inherent অ / lowercase cluster separator |
| `a` / `A` | visible আ / া, including before clusters |
| `I`, `U`, `O` | long ঈ / ঊ and ও |
| `aY` / `AY` | অ্যা / ্যা, e.g. `aYp` -> `অ্যাপ` |
| `ng`, `M`, `Ng` | anusvar / explicit anusvar escape / velar nasal |
| `ngg`, `nggh` | ঙ্গ / ঙ্ঘ shorthand |
| `jNG`, `gg` | জ্ঞ paths |
| `NGj`, `nj`, `nJ` | ঞ্জ paths |
| `rr` + cluster | reph over a valid cluster |
| `rY` / `rZ` (also `rZy`) | reph-ya র‍্য marker after a leading র; RAB = `rYab`/`rZab`; a trailing `y` adds the য় glide (`rZy` → র‍্যয়) |
| `y` / `Y` | য-ফলা after a consonant base (productive): `ply` -> `প্ল্য`, `plYan` -> `প্ল্যান`; standalone য় |
| `w` | ব-ফলা after a consonant (`kw` -> `ক্ব`); standalone ওয় glide (`waTar` -> `ওয়াটার`) |
| `q`, `qq` | ক (qaf): `iraq` -> `ইরাক`; `qq` -> চন্দ্রবিন্দু ঁ, resolved ahead of `q` by longest match (`baqq` -> `বাঁ`) |
| `x` | ক্স: `box` -> `বক্স`, `fix` -> `ফিক্স` |
| `,,` | explicit hasant / conjunct boundary command |
| <code>t``</code> | খণ্ড ত / ৎ |
| <code>T``</code> | খণ্ড ত / ৎ |
| `^` | chandrabindu |
| `:` | bisarga |
| `.` | dari, while decimal periods stay ASCII periods |
| `$` | taka sign |

Rule sources live under `data/rules/` and are checked by tests.

## Model Bundle

A model is a directory of fixed file names, opened as one set:

| File | Part | Required |
| --- | --- | --- |
| `bn.fst` | Bangla lexicon with word frequencies | yes |
| `en_bn_loanwords.fst` | English loanwords in Bangla spelling | no |
| `translit.bin` | learned transliteration channel | no |
| `obadh-lm.obnlm` | obadh-lm, the word language model | no |
| `ranker.obrank` | the learned candidate ranker | no |
| `bn_emoji.bin` | emoji for typed Bangla words | no |

Opening fails only when the lexicon is missing or invalid. Any other part that is
missing, unreadable or invalid is left out and reported, and the features that
need it are off. The ranker records the exact obadh-lm, transliteration, lexicon
and loanword files it was trained with; it loads only beside those files, and
ranking otherwise keeps the generator's order. The model's fingerprint covers
every loaded part, so an app can tell exactly which set it runs.

## Candidates

For the word being typed, the generator searches the lexicon from the
deterministic baseline and returns real words, each with its provenance:

| Code | Source |
| ---: | --- |
| 0 | exact lexicon word |
| 1 | weighted Bangla edit |
| 2 | diacritic (chandrabindu, anusvar, bisarga) |
| 3 | vowel length |
| 4 | prefix completion |
| 5 | stem and suffix completion |
| 6 | consonant skeleton with a dropped vowel |
| 7 | consonant confusion |
| 8 | Roman repair, such as a missing `o` separator |
| 9 | exact English loanword |
| 10 | fuzzy English loanword |
| 11 | exact emoticon ([Emoticons](#emoticons)) |
| 12 | transliteration channel |

Each candidate also carries its Bangla edit cost, its Roman repair cost (for a
Roman repair), its lexicon frequency and, from the transliteration channel only,
a calibrated confidence. Codes are fixed; an app treats a code it does not know
as not eligible for automatic replacement.

The transliteration channel reads casual romanization (`valo` for ভালো, `korce`
for করছে, `plz` for প্লিজ). It is a graphone trigram (a Roman chunk of up to two
letters paired with a Bangla chunk of up to three code points) searched as a beam
over the lexicon, so only real words come out. It reads plain letters only: a
capital after the first letter, a digit or a symbol is a deliberate Obadh signal
and stays with the core. The artifact (format `OBTRANS1`, documented in
`src/autocorrect/translit.rs`) is rebuilt deterministically by
`tools/autocorrect/translit/train.sh`. Training data and licences are listed in
`translit.manifest.json` beside it:

- [AI4Bharat Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar)
  `ben` train (CC BY 4.0 manual data, CC0 mined data), without its rows sourced
  from Dakshina;
- [BanglaTLit](https://github.com/farhanishmam/BanglaTLit) train (MIT), word
  pairs aligned within sentences, without any sentence in its val or test files.

Dakshina is evaluation-only (CC BY-SA 4.0) and never used for training.

## Ranking

`rank` orders the candidates for the word being typed, in its sentence. Its
first item is always the literal: the deterministic transliteration of the keys.
With obadh-lm and a bound ranker loaded, the list also holds words obadh-lm
proposes for the context, and every item carries a calibrated probability, plus
the probability that none of them is the intended word. Without them, the order
is the generator's. Rank reads no personal evidence and returns words only.

Each app owns its automatic replacement. A gate reads the generator's own order
and the fields above, and the rank call can return that list beside the ranked
one, so the bar shows the learned order while the gate keeps its own evidence.
The reference gate splits on whether the typed baseline is itself a lexicon word
(`obadh_model_frequency`, 0 for a non-word):

- **Non-word baseline:** apply the top candidate when its source is a confident
  channel (codes 1, 2, 3, 7, 8, 9), its effective cost (Roman repair cost when
  present, else edit cost) is within tolerance, its frequency clears a floor and
  the word is not protected.
- **Rare real-word baseline:** apply it only when a confident candidate is far
  more frequent than the typed word (`মানুস`, 49, to `মানুষ`, 95,278), within a
  looser cost bound, and not protected.
- **Transliteration channel** (code 12): apply it when its confidence reaches the
  app's threshold and the word is not protected.

Two rules come first: no automatic replacement for Roman input shorter than
three letters, and a capital the user typed (not the keyboard's
auto-capitalization) is deliberate.

## Next Words

`suggest` returns next words for the committed text before the cursor: obadh-lm's
top words merged with the user's personal evidence, filtered by the safety list
(words never offered, and pairs never offered after a given word). `score` gives
obadh-lm's log-probability for caller-supplied words in the same context. The
session keeps the context window and the model's cache, so a call after one more
word reuses the work already done.

## Personal Learning

The personal store learns from what the user commits: a typed literal, an
automatic substitution kept, a tapped suggestion, an explicit keep, and undo. A
learn call returns a receipt; `unlearn(receipt)` removes that event's surviving
contribution within a bounded window. Undo of an automatic correction protects
the restored word, so the gate leaves it alone. Words are stored in their
canonical spelling, listed words are never learned, and every value is bounded.
The store is bytes the app keeps; import checks its version, checksum and size,
and a clear marker lets an app clear the store while the keyboard is not running.

## Smileys and word emoji

ASCII smileys have an exact table of 322 aliases (`:)` and `:-)` to 😃, `:D`
and `:-D` to 😄), generated by `tools/emoticons/generate_table.py`
([provenance](data/emoticons/README.md)). The smiley probe (`obadh_smiley`)
answers for a whole token as typed: its emoji when it is a smiley, and whether a
longer smiley starts with it. It is case-sensitive and never trims or repairs
input; in mode 1 a Bangla digit matches the ASCII digit in its place. The
optional `bn_emoji.bin` gives up to three emoji for a typed Bangla word or
phrase (`obadh_model_word_emoji`): given the text before the caret, the longest
key among its last three words wins (শুভ জন্মদিন before জন্মদিন), and the
answer says how many words it covers. The generator offers spellings only, so neither rank
nor the detailed list carries an emoji. Offering and applying an emoji is the
app's choice ([design](docs/design/emoji-1.0.md)); an app commits it directly
rather than through lenient transliteration, which drops unsupported
characters.

## C ABI

The `cabi` feature compiles the `extern "C"` surface into the crate's `cdylib`
and `staticlib`. The header is [`include/obadh.h`](include/obadh.h); section 10
of the design specifies every call.

| Area | Functions |
| --- | --- |
| Version | `obadh_abi_version`, `obadh_engine_version` |
| Deterministic engine | `obadh_engine_new`, `obadh_engine_free`, `obadh_transliterate`, `obadh_transliterate_lenient` |
| Model | `obadh_model_open`, `obadh_model_free`, `obadh_model_fingerprint`, `obadh_model_part_status`, `obadh_model_detailed`, `obadh_model_alternatives`, `obadh_model_frequency`, `obadh_model_word_emoji`, `obadh_transliterate_keys`, `obadh_smiley` |
| Personal | `obadh_personal_new`, `obadh_personal_free`, `obadh_personal_import`, `obadh_personal_export`, `obadh_personal_generation`, `obadh_personal_clear`, `obadh_personal_learn`, `obadh_personal_unlearn`, `obadh_personal_restore_protection`, `obadh_personal_is_protected` |
| Session | `obadh_session_new`, `obadh_session_free`, `obadh_session_sync`, `obadh_session_suggest`, `obadh_session_score`, `obadh_session_rank` |

Conventions:

- **Inputs** are UTF-8 `(pointer, length)` spans. Keys are the word as typed, at
  most 64 characters and 256 bytes; the engine reads the last 4,096 bytes of
  committed text without cutting a word.
- **Results** are snprintf-style: a call returns the bytes its result needs and
  copies only when the buffer is large enough, so a caller passes a small
  scratch buffer and calls again only on overflow.
- **Records** are little-endian. A string is `[u32 length][utf8]` with no
  delimiter, so any text survives; a list is `[u32 count]` and its records.
- **Status:** a call that can fail writes one of 18 codes (0 is ok) and returns
  its empty result. Every call accepts NULL handles.
- **Panics** do not unwind into the caller: the call returns its empty result.

`obadh_abi_version` is 4 and changes whenever a symbol or a layout changes.

## Runtime Data

The crate carries code, tests and the small rule tables (`data/`). The model
files are on Hugging Face: `models.lock` names each with its source and SHA-256,
and `tools/fetch-models.sh` (run by `make models`) puts them in `models/`.
`tools/models/provenance.json` records what built each file from which inputs.

An app pins an engine version and the matching model files, and ships only the
bundle files. Corpora, source lexicons and training outputs never ship in an app.

The lexicon and loanword files are built from the word lists of
[`unmukto-org/obadh_autocorrect_dataset`](https://github.com/unmukto-org/obadh_autocorrect_dataset),
an archived, read-only repository kept as the record of where the shipped lexicon came from; the
built files come from Hugging Face. The dataset's loanword audit,
`lexicons/loanwords/verified_expansion_2026-10-09.json`, records published Bangla usage, pinned
localization message IDs, corpus counts and curation decisions. Check it against the shipped
files, with a checkout of the dataset at `OBADH_AUTOCORRECT_DATA` (default `~/Dev/obadh_autocorrect_dataset`):

```bash
cargo build --features cli --bin obadh-autocorrect
node tools/autocorrect/verify_loanword_dataset.mjs
# Also fetch and check the pinned localization snapshots:
node tools/autocorrect/verify_loanword_dataset.mjs --verify-sources
```

## Command-Line Tools

All need the `cli` feature.

| Binary | Purpose |
| --- | --- |
| `obadh` | transliterate text |
| `tokenizer` | show the tokenizer's view of input |
| `obadh-autocorrect` | build, audit and inspect the lexicon and loanword artifacts; `suggest-fst` probes the generator |
| `obadh-rank-features` | the ranker's inputs, computed by the engine's own code, for training and evaluation |
| `obadh-rank-pack` | pack a trained ranker into `ranker.obrank`, or check one against the trainer's golden scores |
| `obadh-personal-replay` | prequential replay of personal learning |
| `obadh-typing-oracle` | candidate recall at every prefix of a word |

```bash
cargo run --release --features cli --bin obadh-autocorrect -- inspect-fst-lexicon \
  --input models/bn.fst --pretty

cargo run --release --features cli --bin obadh-autocorrect -- suggest-fst \
  --lexicon models/bn.fst \
  --loanwords models/en_bn_loanwords.fst \
  --input sushil --response-candidates 8 --pretty
```

Evaluation and training tools live in `tools/eval/` (romanization, ranking,
personal learning and typing studies).

## Web

The `wasm` feature is the web build: `Model`, `Personal` and `Session` over the
same operations as the C ABI, with the same answers to the bit (`tools/parity`
runs one script through both and compares every result exactly). The `obadh-engine`
npm package in `web/packages/obadh` wraps it for pages: the engine in a worker,
the model files from Hugging Face checked against their SHA-256 and cached, and
the personal store in IndexedDB. [Its README](web/packages/obadh/README.md) is
the reference.

```javascript
import { start } from 'obadh-engine';

const obadh = await start();
obadh.transliterate('aji e probhate robir kor');
// আজি এ প্রভাতে রবির কর
```

The playground in [`web/apps/playground`](web/apps/playground/README.md) is an app on that
library, as any website would build one: a plain-text editor with the engine's answers in an
inspector. It is published at [obadh.im](https://obadh.im) and runs from a checkout with
`make playground` ([Development](#development)).

```bash
make web               # the library: wasm-pack, then TypeScript
make web-test          # its types, size budgets, Node and browser tests
make playground-test   # the playground end to end in Chromium, Firefox and WebKit
```

## Rust Usage

```rust
use obadh_engine::ObadhEngine;

let engine = ObadhEngine::new();
let bangla = engine.transliterate("aji e probhate robir kor");

assert_eq!(bangla, "আজি এ প্রভাতে রবির কর");
```

Strict transliteration returns the input unchanged when it holds an unsupported
character; `transliterate_lenient` drops such characters first.
`transliterate_tokens` is best effort: it renders supported tokens and passes
the rest through (`ké` gives `কé`). For editor loops, `tokenize_phonetic_into`
reuses a caller-owned buffer.

The model features are plain Rust functions in `obadh_engine::api` over a
`bundle::Bundle`, a `session::Session` and a `personal::Personal`; the C ABI and
the browser bindings are transports over the same functions.

## Project Layout

```text
src/engine/          deterministic tokenizer and transliterator
src/definitions/     compiled rule tables
src/autocorrect/     candidate generator: FST lexicon, loanwords, transliteration channel, emoticons
src/bundle.rs        model bundle: fixed names, optional parts, ranker binding, fingerprint
src/session.rs       obadh-lm loading, context window and cache
src/neural.rs        obadh-lm scoring
src/rank/            ranker inputs and the ranker
src/suggest.rs       next words
src/personal.rs      personal store
src/safety/          words and pairs never offered
src/api.rs           the operations shared by the C ABI and the browser bindings
src/cabi.rs          C ABI (include/obadh.h)
src/wasm/            the web build (wasm-bindgen)
src/bin/             command-line tools
data/rules/          deterministic rule sources
tools/               dataset builders, training, evaluation, the C-vs-web parity check
web/packages/obadh   the obadh-engine npm package
web/apps/playground  the playground (obadh.im)
docs/                design documents
tests/, benches/, fuzz/
```

## Development

```bash
git clone https://github.com/unmukto-org/obadh_engine.git
cd obadh_engine
make setup        # the model files models.lock pins, and the web dependencies
make playground   # the engine of this checkout in a browser, at http://127.0.0.1:4321
make check        # every check CI runs
```

Every build, test and check has a name in the `Makefile`; `make` lists them, and CI runs the
same targets. `make playground` rebuilds and reloads the page after every change to the crate or
the library, and its inspector shows each answer the engine gave, in Bangla a terminal often
cannot render. [CONTRIBUTING.md](CONTRIBUTING.md) has the targets, the toolchain and the rules of
the code.

For a release: bump the Cargo and npm versions together, run the checks and
`cargo publish --dry-run`, commit, publish the crate, then tag the published
commit ([RELEASING.md](RELEASING.md)). A new model set is published with
`tools/models/publish.py` and pinned in `models.lock`.
