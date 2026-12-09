# Engine 1.0: design

Status: revision 2, after an adversarial review (appendix A maps every finding to its resolution).
Branch `feature/engine-1.0`.

Engine 1.0 replaces the n-gram with obadh-lm, a neural word language model, and makes it the single
source of context for every feature that ranks words: next-word suggestions, mid-word suggestions,
autocorrect, swipe typing and personal learning. It also moves the autocorrect decision, today
copied into each app, into the engine.

Order of work (owner, 2026-12-09): the engine and the model are finished, tested, fuzzed and
stable first; the apps adopt 1.0 only after that. obadh-lm is published only once the engine's own
autocorrect decider is measured, so its paper reports numbers users actually get.

## 1. Goals and non-goals

Goals

1. One context model for all ranking: suggestions, autocorrect, swipe, personal learning.
2. Autocorrect that uses sentence context, decided in one place (the engine) for every platform.
3. Personal learning that works with the new model, including words outside its vocabulary, and
   that later model updates never invalidate.
4. Run the model on the best hardware each platform offers, chosen by measurement (section 9).
5. The same decisions on every platform for the same input (section 9.3 defines "the same").
6. No regression on any shipped metric: suggestion accuracy, autocorrect accuracy and
   wrong-change rate, swipe accuracy, keystroke latency, memory.

Non-goals for 1.0

- Training-time changes to obadh-lm (v1 weights are fixed).
- Context across sentences (measured later; section 4.1).
- Phrase or multi-word prediction.
- Cloud anything. The keyboard never uses the network.

## 2. Invariants

Every invariant has a test (section 11).

- I1. **Context is a pure function of the text before the cursor.** Given the same text, a session
  that has been typing for an hour and a fresh session produce bit-identical outputs. The engine
  keeps no history of commits; its cache only memoizes the function (section 4).
- I2. **Learning is explicit.** Only `learn` and `unlearn` change personal state. Scoring,
  suggesting and deciding never do.
- I3. **No suppressed word is offered or inserted by the engine.** Suggestions, completions,
  autocorrect decisions and swipe results are filtered after every source (model, personal) is
  merged. One exemption, from the safety contract (`safety/mod.rs`): the user's own literal (the
  deterministic transliteration of what they typed) is never hidden or changed because it is
  listed.
- I4. **No feature depends on the model being present.** If the model is missing, fails its hash,
  fails to load or exceeds its memory budget, autocorrect still decides (no-context branch), swipe
  uses the decoder alone, and next-word suggestions come from the personal store only. Apps must
  not gate other features on it (Android `modelsReady` today).
- I5. **One reference.** The Rust int8 CPU path is the reference: the decider is calibrated on it,
  golden tests are written against it, and any accelerated backend is accepted only by its
  agreement with it (section 9.3).
- I6. **Personal data is never silently lost.** A store that cannot be read is moved aside under a
  quarantine name and reported, never deleted and never overwritten (section 5.4).
- I7. **One word rule per purpose.** The model sees words only through `neural_text` (the exact
  port of its training rule: sentence split, NFC, joiners removed, non-Bangla separates; verified
  against the training code on 4,000 random mixed strings). Storage and safety use
  `safety::canonical_word`. Nothing else turns text into model words.
- I8. **Untrusted bytes never crash the engine.** Model files, personal stores, decider artifacts
  and every ABI argument are validated; malformed input is refused with an error, never a panic, an
  out-of-bounds read or an unbounded allocation. Every parser has a fuzz target.

## 3. Architecture

```
apps (iOS, macOS, Android, web)   UI, field policy, file I/O of opaque bytes, platform trunk backend
------------------------------------------------------------------------------------------- C ABI v4
L3  features    suggest (next word, mid-word)   decide (autocorrect)   rescore (swipe)
L2  session     context function + cache, personal scores, word protection, safety, combination
L1  model       obadh-lm runtime: vocabulary, embeddings, softmax bands, scoring, top-k, prefix search
L0  trunk       CPU (Rust, int8, reference)  |  native trunk (Core ML / LiteRT), registered by the app
------------------------------------------------------------------------------------------- existing
    autocorrect candidates (FST lexicon, loanwords, transliteration channel)   unchanged in 1.0
```

- L0 computes the hidden vector for one position given the cache of earlier positions.
- L1 owns the vocabulary, word tables and softmax, identical on every platform whatever L0 is.
- L2 is the only layer that combines sources. L3 features (including the decider) read personal
  counts and word protection only through L2.

Handles (section 10): `ObadhModel` (immutable, shared across threads), `ObadhPersonal` (the user's
store, internally locked, shared), `ObadhSession` (one per thread or input connection: the cache;
cheap). This removes the two failure modes of a single handle: input blocked behind another
thread's replay, and two copies of the personal store diverging.

## 4. Context

### 4.1 The context function

For 1.0 the context is **the current sentence only**, the setting every published number was
measured in and the one the decider is trained in:

1. Take the text before the cursor. Remove the **current word**: the suffix after the last
   whitespace or sentence boundary character. It is what is being typed (on iOS the in-progress
   preview is already in the document), never context.
2. Split the rest with `neural_text::sentences`. If the text ends at a sentence boundary, the
   current sentence is empty; otherwise it is the last sentence.
3. The model input is `<s>` followed by the current sentence's words from index `s`, where
   `s = 32 * max(0, ceil((n - 63) / 32))` for a sentence of `n` words. Sentences of up to 63 words
   are used whole; longer ones start at a multiple of 32, so the window moves once per 32 words,
   not on every word. Training cut long sentences into pieces that each began with `<s>`, so a
   piece starting with `<s>` matches training.

Out-of-vocabulary words enter as `<unk>`. Text with no Bangla word contributes nothing.

Context across sentences is a later experiment: the model was trained on windows that cross
sentences, so it may help, but nothing has measured it yet.

### 4.2 The cache

A session caches, for the token sequence it last computed, the keys, values and **hidden vector of
every position** (about 80 KB). For each request it computes the context function, finds the
longest common prefix with its cached sequence, truncates to it and runs only the remaining
positions. Truncation is now exact (the hidden vector of the new last position is kept), and
because the window start is quantized, typing forward costs one position per word.

The cost of a change is the number of positions after the first difference: deleting or editing
the last word costs one or two positions, moving the cursor into another sentence costs that
sentence's length. Apps call `obadh_session_sync(context)` from their engine queue when the
selection or field changes, so the cost is paid before the next keystroke needs it (section 11
budgets are per event class).

### 4.3 Threading and lifetime

A session is used by one thread at a time (documented; the Rust type is `Send`, not `Sync`).
Models are `Send + Sync` and shared. The personal store is shared and locks internally; learning
never blocks scoring for longer than one entry update.

## 5. Personal learning

### 5.1 What is learned

A per-user store of decayed counts, keyed by `canonical_word` strings, never by model ids:

- unigram entries (word);
- context entries ((previous word, word) and (previous two words, word)), with the previous words
  in model form, within the sentence, as the context function sees them;
- counts decay with a half-life of 2,000 learned words (event time, not wall time, so learning is
  deterministic and testable); entries below a floor are evicted, weakest first;
- caps: 20,000 entries and 1 MiB serialized; a full store evicts before it grows.

### 5.2 Events (app responsibility to call; engine responsibility to apply)

- `learn(context, word, kind)` with `kind` = commit (a word was typed and kept), keep (the user
  rejected a correction: also teaches word protection, 5.5) or accept (the user tapped a
  suggestion).
- `unlearn(context, word)` when the user undoes a commit that was learned; exact inverse of the
  last `learn` of that word in that context.
- Apps skip learning in secure and password fields, in Android incognito or with personalization
  off, for pasted text and dictated text (field policy stays in the apps; the ABI has no
  "probably fine" path).
- A word the safety list suppresses is never learned.

### 5.3 Scoring

For a word `w` after context `c`, all quantities natural-log:

`score(w | c) = lp_lm(w | c) + λ1 · ln(1 + n_ctx(c, w)) + λ2 · ln(1 + n_uni(w))`

- `lp_lm` is the model log-probability for a known word. For a word the model does not know,
  `lp_lm = lp(<unk> | c) + ln((n_uni(w) + 1) / (N_oov + V_oov))`, where `N_oov` is the store's total
  out-of-vocabulary count and `V_oov` its number of such words: the unknown-word mass split by how
  often the user typed each one. A word that is neither in the model nor in the store gets no
  model score at all (`known = 0` and a fixed floor in every consumer; section 7.2 uses the lab's
  sentinel).
- λ1 and λ2 are fitted offline on simulated users: each held-out book is a user; the first half is
  learned, the second half scored. The objective is next-word top-3. Guards: no loss on a fresh
  user (trivially zero contribution), and no more than 0.5 point loss when the second half is a
  different book (topic switch).
- Contract test: a learned word in a learned context reaches the top 3 suggestions after at most 3
  commits, for 95% of words in the test.

### 5.4 Storage

Format `OBPERSONAL_V4`: magic, version, byte length, generation counter, CRC-32, a UTF-8 string
pool, fixed-size entries referencing it. No model ids, no model fingerprint.

- `obadh_personal_import` returns a status: ok, corrupt (CRC, framing or bounds), newer version,
  too large. On anything but ok the app renames the file to `<name>.unreadable-<timestamp>` before
  it saves again (I6), and reports it in DEBUG logs.
- The generation counter increases on every clear. An app process that finds a file with a higher
  generation than its in-memory store reloads it before saving, so a clear in the containing app
  cannot be undone by a running keyboard (apps also post a notification; app phase).
- 0.x snapshots (owner, 2026-12-09): not migrated. A 1.0 app identifies a 0.x file by its magic
  (`OBPERSUGLM_V1`), deletes it once, and uses a new file name for v4, so a v4 store can never be
  mistaken for 0.x.

### 5.5 Word protection

`LearnedWordStore` (words the user insisted on) moves into the engine as part of the personal
store: string-keyed, a 30-day half-life as today, with time passed in by the app (`now` seconds;
the engine never reads a clock). It is exported and imported with the personal store. For 1.0 the
apps migrate their existing protected words once by calling `protect(word, last_seen)` for each, so
corrections the user already rejected stay rejected after the upgrade.

## 6. Suggestions

### 6.1 Next word (cursor after a space)

1. Model top-k (k = 16) after the context; personal context and unigram candidates.
2. Score every candidate with 5.3; drop suppressed words and suppressed pairs after the previous
   word (I3); drop words equal to one of the last three words of the sentence (repetition guard).
3. Return the best `limit` (at most 8).

macOS does not show this list (owner decision): the Mac candidate window has no place for it.

### 6.2 While a word is typed

The bar shows, in this order:

1. the literal transliteration, pinned as today;
2. the decider's choice for the word if it differs (what space will insert);
3. completions: vocabulary words with the leading candidate's Bangla text as a prefix, found by a
   prefix range in the sorted vocabulary index (capped at 64 scanned, best 8 by 5.3), plus personal
   words with that prefix.

Space inserts the decider's choice, never a completion. A completion is inserted only when tapped.

## 7. Autocorrect decision

### 7.1 Inputs, all computed by the engine

- the candidate list for the typed word, with provenance (existing generator, unchanged);
- the context (4.1) and the model score of each candidate (`lp`, `known`);
- lexicon frequency and the literal's frequency;
- personal counts and word protection (5.5).

No input comes from the lab that the engine cannot compute. In particular the lab decider's
character n-gram gain, its word 5-gram features and its synthetic touch features are excluded:
clients measure no touch evidence today, and 1.0 has no n-gram. Touch evidence may come later as a
new, separately measured input.

### 7.2 Model and training

A candidate scorer and a keep-or-change classifier (LightGBM in the lab), evaluated in the engine by
a small tree-ensemble evaluator. The artifact `decider-v1.bin` is small (hundreds of kilobytes) and
is versioned with the features, so it lives in the engine repository as a plain-git file, embedded
at build time; it is validated like every other untrusted input (I8).

Training must see exactly what the engine will see:

- features are produced by the engine itself: a Rust tool runs the replay sets through the real
  candidate generator, context function and int8 model and writes feature rows; the lab only trains
  on those rows;
- context is the committed text (what the user would have on screen), not the gold words;
- thresholds are chosen on the dev split and reported on the test split, both by replay.

Gate before porting: this engine-faithful decider must end with more words correct than the shipped
client gate on every replay set, at no higher wrong-change rate. If it cannot, 1.0 ships a port of
the client gate into the engine (one rule for every platform, with context added only as a
tie-break), and the decider waits.

Definitions used everywhere: a word is **correct** if the final text equals the gold word; a
**wrong change** is a word the engine changed whose result is not the gold word, counted per
eligible word (a word with at least one candidate other than the literal).

### 7.3 Policy outside the model

- secure and password fields: no autocorrect (app field policy);
- explicit keep (tap on the literal): never changed, and protection is learned;
- suppressed words are never inserted (I3);
- an undo of an autocorrection calls `unlearn` and `protect`.

### 7.4 Rollout in the apps

The engine decision first runs in DEBUG builds next to the app's existing gate, logging both. An
app switches when, on its own replay of the test sets through the app's code path, the engine
decision meets the gate of 7.2. Platform differences that exist today (macOS trusted loanwords,
Android exact-loanword bypass) become explicit engine policies or are dropped, each with a recorded
measurement.

## 8. Swipe

The iOS rescorer's n-gram features (cost, order, unlisted, backoff) are replaced by the session's
score of each decoder candidate: `lp`, `known`, personal score, suppression. The weights are
refitted with `Tools/Swipe/fit_context.py` on the same swiped-sentence set; swipe top-1 must not
regress, and swipe outputs are covered by I3.

## 9. Hardware backends

### 9.1 The seam

L0 can run outside Rust. The interface is one call per position:

```
step(embedding[d], rope_cos[dh/2], rope_sin[dh/2], mask[ctx], k_cache[L][ctx][dh], v_cache[L][ctx][dh])
  -> hidden[d], k_new[L][dh], v_new[L][dh]
```

- The engine owns the cache (f32); a backend converts to its own precision.
- Registration: `obadh_session_set_trunk(session, const ObadhTrunk *)`, where `ObadhTrunk` begins
  with its own size and version and carries a context pointer and a destroy hook. It applies to the
  session's next sync and causes a full replay, so a cache never mixes backends.
- A backend that fails a step makes the session fall back to the CPU trunk and replay. Loading is
  the app's job and happens off the keyboard's critical path; a backend is registered only once it
  is loaded, so a slow compile is never a hang.
- On Android the LiteRT C API is called from Rust directly, not through a Kotlin callback, so the
  caches never cross JNI.

### 9.2 Measured so far (M3 Max, Python harness, obadh-lm `tools/coreml_trunk.py`)

| backend | per word | load | placement |
|---|---:|---:|---|
| Rust, int8, CPU | 1.08 ms | 13 ms | CPU |
| Core ML, stateful cache | 0.57 to 0.88 ms | 0.3 to 0.6 s | all 775 ops on CPU (Neural Engine rejects it) |
| Core ML, stateless, conv layout | 1.16 ms (p90 1.24) | about 3 s per new process | all 717 ops on the Neural Engine |
| Core ML, same model, GPU | 5.3 ms | 0.6 s | GPU |

The per-word floor is call overhead, not compute. A float16 Core ML trunk adds about 26 MB of
weights to a keyboard that measures 44 to 51 MB in Release, so its footprint must be measured
before anything else; a palettized (int8 or smaller) Core ML trunk is the likely requirement.

### 9.3 Choosing and accepting a backend

Measured per platform inside the real keyboard process on device: cold and warm load, per-word
latency (p50, p99), footprint, energy per 1,000 words. A backend ships only if it wins on energy or
latency without losing on load or memory, and agrees with the reference (I5): top-1 next word
identical on at least 99.5% of positions and autocorrect decisions identical on at least 99.9% of
words of the replay sets. Outputs of a non-reference backend are deterministic for a given device,
OS build and backend only.

## 10. C ABI v4

Version 4. Removed: every `obadh_autosuggest_*` function. Kept: engine, transliteration,
autocorrect candidates, compose, and the existing conventions (UTF-8 in, packed little-endian
records out, snprintf-style sizing: a call returns the bytes it needs and writes nothing if `cap` is
smaller). New:

```c
typedef struct ObadhModel    ObadhModel;     /* immutable, thread-safe */
typedef struct ObadhPersonal ObadhPersonal;  /* the user's store, internally locked */
typedef struct ObadhSession  ObadhSession;   /* one thread at a time */

ObadhModel   *obadh_model_open(const uint8_t *path, size_t len, uint32_t *status_out);
void          obadh_model_free(ObadhModel *m);
uint64_t      obadh_model_fingerprint(const ObadhModel *m);

ObadhPersonal *obadh_personal_new(void);
void           obadh_personal_free(ObadhPersonal *p);
uint32_t       obadh_personal_import(ObadhPersonal *p, const uint8_t *bytes, size_t len); /* status */
size_t         obadh_personal_export(const ObadhPersonal *p, uint8_t *out, size_t cap);
uint64_t       obadh_personal_generation(const ObadhPersonal *p);
void           obadh_personal_clear(ObadhPersonal *p);
uint32_t       obadh_personal_learn(ObadhPersonal *p, const ObadhModel *m, const uint8_t *context,
                                    size_t clen, const uint8_t *word, size_t wlen, uint32_t kind);
uint32_t       obadh_personal_unlearn(ObadhPersonal *p, const ObadhModel *m, const uint8_t *context,
                                      size_t clen, const uint8_t *word, size_t wlen);
uint32_t       obadh_personal_protect(ObadhPersonal *p, const uint8_t *word, size_t wlen,
                                      uint64_t now_seconds);

/* model and personal may be NULL: the session then works without them (I4) */
ObadhSession *obadh_session_new(const ObadhModel *m, ObadhPersonal *p);
void          obadh_session_free(ObadhSession *s);
uint32_t      obadh_session_sync(ObadhSession *s, const uint8_t *before_cursor, size_t len);
size_t        obadh_session_suggest(ObadhSession *s, const uint8_t *before_cursor, size_t len,
                                    uint32_t limit, uint8_t *out, size_t cap);
size_t        obadh_session_score(ObadhSession *s, const uint8_t *before_cursor, size_t len,
                                  const uint8_t *words, size_t wlen, uint8_t *out, size_t cap);
size_t        obadh_session_decide(ObadhSession *s, const ObadhAutocorrect *a,
                                   const uint8_t *before_cursor, size_t len,
                                   const uint8_t *typed, size_t tlen, uint64_t now_seconds,
                                   uint8_t *out, size_t cap);
uint32_t      obadh_session_set_trunk(ObadhSession *s, const ObadhTrunk *trunk);
```

- `before_cursor` is the raw text before the cursor; the engine applies 4.1 (including removing the
  current word). For `suggest` the current word, if any, selects mid-word mode (6.2).
- Every output has a documented maximum size (`OBADH_MAX_SUGGEST_BYTES` and so on), so a client
  allocates once and never calls twice; the sizing convention remains as a safety net.
- `decide` returns one record: chosen text, the index of the chosen candidate, an action code (keep
  literal, change, no candidates) and a reason code for logging.
- Status codes are a shared enum (`OBADH_OK`, `OBADH_ERR_CORRUPT`, `OBADH_ERR_VERSION`,
  `OBADH_ERR_TOO_LARGE`, `OBADH_ERR_IO`, `OBADH_ERR_INVALID_ARG`, ...).
- Every function accepts NULL handles and returns its documented empty result. Panics are caught
  at the boundary on native targets; the code is written and fuzzed to have none, because the web
  build aborts on panic.

The web build exposes the same operations through `wasm-bindgen` (the C ABI is native-only).

## 11. Acceptance tests (release gates)

Engine phase (before any app adopts 1.0):

1. **Tokenizer parity** with the training code (done: 4,000 random strings).
2. **Context function:** incremental and fresh sessions give bit-identical outputs over random
   edit scripts (type, delete, move cursor, paste, cross sentence boundaries, sentences over 63
   words).
3. **Golden vectors:** model outputs (done), decider features and decisions written by the engine
   feature tool and re-read, personal-store round trips.
4. **Replay through the engine:** the romanization replay sets run through the Rust engine reproduce
   the engine-faithful lab numbers exactly (same features, same decisions), and meet the 7.2 gate.
5. **Next-word accuracy through the engine** equals the README numbers for the int8 model, within
   0.1 point, and is not below the 0.12 n-gram on any of the four tests.
6. **Fuzzing:** a fuzz target for the model loader (done), the neural ABI (done), the tokenizer and
   context function, personal import, the decider artifact, and every v4 entry point; at least
   1 hour per target with no finding before release, and every finding kept as a regression test.
7. **Invariant tests:** I1 (item 2), I3 (no suppressed word in any output over a large random set of
   contexts, literal exemption included), I4 (every entry point without a model and without a
   personal store), I6 (corrupt, truncated and future-version stores), I8 (fuzzing).
8. **Soak:** 100,000 simulated keystrokes per session with random edits: no growth in memory, no
   change in latency.
9. **Builds:** native targets, wasm32, `cargo clippy -D warnings`, Miri on the pure-Rust modules,
   and AddressSanitizer through the fuzz builds.

App phase (per app, after the engine phase):

10. Device budgets on the oldest supported device of each platform, per event class: letter
    (suggest) p99 at most 8 ms; space (decide, learn, next suggestions) p99 at most 16 ms; sync after
    a cursor move runs on the engine queue and must finish before the next keystroke at a typing
    speed of 10 keys per second; cold open at most 150 ms on CPU; footprint growth at most 20 MB.
11. A host matrix for the text before the cursor (iOS: Messages, WhatsApp, Safari and WebKit fields,
    Chrome, Notes; macOS: native, Electron, Terminal; Android: Chrome, WhatsApp, Gmail), including
    the first word of a field and the word after a newline, a danda and a full stop.
12. Learning and clearing across app and extension, Full Access on and off, a locked device, and a
    kill during save.
13. The decider on real typing logs from the owner's devices, not only synthetic noise.

## 12. Rollout

1. Engine phase: everything in 11.1 to 11.9 on this branch; then obadh-lm is published with its
   autocorrect section measured through the engine, and `models.lock` pins its Hugging Face
   revision.
2. iOS: context from `documentContextBeforeInput` (4.1), the three handles, decide advisory then
   switched, swipe refit, protected-word migration, 0.x snapshot removal; app-phase gates.
3. macOS: context read through `IMKTextInput` (`attributedSubstring(from:)` before the marked
   range, up to 512 characters); when a client returns nothing, the session runs without context
   (I4). The decision and mid-word suggestions only (no next-word list). The model adds 31 MB to the
   app bundle.
4. Android: `getTextBeforeCursor(512)` replaces the 40-character read and the bridge's own context
   deque; `modelsReady` is decoupled first; after its Play gate.
5. Web: every feature through `wasm-bindgen`, built with SIMD128. The model is stored with the
   Cache API and checked against its SHA-256 on load; personal bytes are stored in IndexedDB.
6. 0.x n-gram code is deleted from the engine in 1.0; apps on 0.x keep their pinned 0.x engine
   until they adopt 1.0.

## 13. Decisions

Owner, 2026-12-09:

- No migration of 0.x personal snapshots (5.4); protected words are migrated (5.5).
- macOS: no next-word suggestions; context-ranked suggestions once a word is started.
- Web: every feature.
- obadh-lm is published after the engine's decider is measured.

Technical, this revision:

- Context is within the current sentence for 1.0 (4.1); across sentences is a later experiment.
- The Rust int8 CPU path is the reference (I5).
- The decider artifact lives in the engine repository (7.2).
- The decider uses only engine-computed inputs, and has a fallback if it cannot beat the gate (7.2).

Open, decided by measurement:

- The hardware backend per platform (9.3).
- λ1 and λ2 (5.3).

## Appendix A. Review findings and resolutions

| finding | resolution |
|---|---|
| B1 context sync replays every word past 48 words; rollover text wrong; truncation not exact | 4.1 window with a quantized start; 4.2 per-position hidden cache; test 11.2 |
| B2 tokenization differs from training (joiners, non-Bangla, NFC) | `neural_text` (I7), already in the C ABI; parity test 11.1 |
| B3 decider trained on gold context and float scores | 7.2: engine-produced features, committed context, int8 reference |
| B4 decider uses inputs the engine cannot compute | 7.1 excludes them; 7.2 gate and fallback |
| B5 out-of-vocabulary scoring undefined | 5.3 rule; `known` flag in every score record |
| B6 int8 fails the 99.5% float agreement | I5: int8 is the reference, other backends are measured against it |
| B7 macOS has no context source | 12.3: IMKTextInput read, no-context fallback, bundle size stated |
| B8 context includes the word being typed | 4.1 step 1 |
| B9 unreadable store overwritten; clear race; word protection | 5.4 quarantine rename and generation; 5.5 protection in the engine |
| B10 latency unproven, replays on the keystroke path | 4.2 sync off the keystroke path; 11.10 per event class on the oldest devices |
| S1 text contradicted the no-migration decision | goals, I6, 11 and 12 rewritten |
| S2 single handle; outputs, statuses, records unspecified | 3 and 10: three handles, maximum sizes, decide record, status enum |
| S3 trunk lifetime, fallback, footprint | 9.1 and 9.2 |
| S4 learning semantics | 5.2 and 5.3 |
| S5 safety literal exemption | I3 |
| S6 mid-word order contradicted the pinned literal | 6.2 |
| S7 rollout criteria, wrong-change definition | 7.2 definitions, 7.4 |
| S8 Android context | 12.4 |
| S9 web storage and panics | 10 and 12.5 |
| S10 missing tests | 11 |
| nits | models.lock pins by hash until publication; cache dtype in 9.1; L2/L3 rule in 3; context measured setting in 4.1 |
