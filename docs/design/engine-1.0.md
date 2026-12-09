# Engine 1.0: design

Status: draft for review. Branch `feature/engine-1.0`.

Engine 1.0 replaces the n-gram with obadh-lm, a neural word language model, and makes it the single
source of context for every feature that ranks words: next-word suggestions, mid-word suggestions,
autocorrect, swipe typing and personal learning. It also moves the autocorrect decision, today
copied into each app, into the engine.

This document fixes the architecture, the interfaces, the invariants and the acceptance tests
before implementation. Anything not settled here is listed in section 13.

## 1. Goals and non-goals

Goals

1. One context model for all ranking: suggestions, autocorrect, swipe, personal learning.
2. Autocorrect that uses sentence context, decided in one place (the engine) for every platform.
3. Personal learning that survives the upgrade and works with the new model, including words
   outside its vocabulary.
4. Run the model on the best hardware each platform offers, chosen by measurement (section 9).
5. Identical behaviour on every platform for the same input, up to the documented backend
   tolerance.
6. No regression on any shipped metric: suggestion accuracy, autocorrect accuracy and
   wrong-change rate, swipe accuracy, keystroke latency, memory.

Non-goals for 1.0

- Training-time changes to obadh-lm (v1 weights are fixed).
- Phrase or multi-word prediction.
- Cloud anything. The keyboard never uses the network.

## 2. Invariants

These hold at every layer and every test checks the ones it can.

- I1. **The text before the cursor is the only source of context.** The engine never infers
  context from a stream of commit events. Every request carries (or names) the context; the
  engine's model state is a cache of that context, never the truth (section 4.2).
- I2. **Learning is explicit.** Only an explicit `learn` call changes personal state. Scoring,
  suggesting and deciding are pure with respect to personal state.
- I3. **No suppressed word is ever shown or inserted** by any engine output: suggestion lists,
  autocorrect decisions, swipe results. Suppression is applied in the engine, after every source
  (model, personal) is merged, so no path can bypass it.
- I4. **Fallback is total.** If the model is missing, fails its fingerprint, fails to load or
  exceeds its memory budget, the engine reports `context_available = false` and every feature
  degrades instead of failing: autocorrect works at its 0.12 level (the decider's no-context
  branch), swipe uses the decoder alone, and next-word suggestions come from the personal store
  only (empty for a new user; 1.0 has no n-gram to fall back on). No feature is gated on the model
  being present (this fixes the Android `modelsReady` coupling).
- I5. **Determinism per backend.** For a given model file, backend and input, outputs are
  bit-identical across runs. Across backends (CPU int8, Core ML float16, others), outputs differ
  by at most the tolerance in section 9.3, and decisions are tested for agreement.
- I6. **Personal data is never lost by an upgrade or a failed load.** A snapshot that cannot be
  read is kept on disk untouched and reported, never deleted by the engine or by an app.
- I7. **Words are canonical everywhere.** Every word that enters the engine (context, candidates,
  learning) passes `safety::canonical_word` (NFC, joiner rules) before lookup or storage.

## 3. Architecture

```
apps (iOS, macOS, Android, web)      UI, field policy, persistence of opaque bytes, platform backend
---------------------------------------------------------------------------------------------- C ABI v4
L3  features      suggest (next word, mid-word)   decide (autocorrect)   rescore (swipe)
L2  context       ContextSession: context sync, personal model, safety, combination
L1  model         obadh-lm runtime: vocabulary, embeddings, softmax bands, scoring, top-k
L0  trunk backend CPU (Rust, int8)  |  native trunk (Core ML / LiteRT), supplied by the app
---------------------------------------------------------------------------------------------- existing
    autocorrect candidates (FST lexicon, loanwords, transliteration channel)   unchanged in 1.0
```

- L0 computes one thing: the 320-value hidden vector after a word, given the cache of earlier
  positions. It owns the key/value cache layout.
- L1 owns the vocabulary, the word tables and the softmax. It is identical on every platform,
  whatever L0 is.
- L2 is the only place that combines sources (model, personal, safety). L3 features never talk to
  L1 directly.
- Autocorrect candidate generation is unchanged in 1.0. The decision on top of it is new.

## 4. Context

### 4.1 What the model sees

The model was trained on running text with `<s>` before every sentence and 64-word windows that
cross sentence boundaries. The engine reproduces that:

- context = the last `N` words before the cursor, with `<s>` inserted at every sentence boundary
  (`analyze_context_token` and the existing punctuation and boundary helpers decide boundaries);
- `N` = 48 by default (section 13, Q4: measured choice between within-sentence context and
  cross-sentence context);
- words are canonicalized (I7) and mapped to vocabulary ids; out-of-vocabulary words map to
  `<unk>`, as in training.

### 4.2 Context sync

`ContextSession` keeps the word-id sequence its cache represents. Each request passes the current
context; the session computes the longest common prefix with its cached sequence, truncates the
cache to it (truncation is free: the cache length is an index) and pushes the remaining words.

Consequences, all by construction:

- typing forward costs one push per word;
- deleting a word, moving the cursor, undo, paste, switching fields or apps: the next request
  truncates and replays only what changed;
- no app-side bookkeeping of "what the engine has seen", so no drift.

Window rollover: when the context exceeds the model's 64 positions, the session keeps the last 32
words and replays them (about 32 ms on CPU today). Because `N` is 48, a rollover happens at most
once per 16 words; section 9 measures whether to precompute it off the keystroke path.

### 4.3 Threading

A session is single-threaded. Apps already serialize engine calls on one queue (iOS
`engineQueue`); the ABI documents that a session handle must not be used from two threads at once.
Model files are shared read-only between sessions.

## 5. Personal learning

### 5.1 Model

A per-user store of word counts, keyed by canonical strings (not model ids), so it works for words
the model does not know and survives model updates:

- unigram entries: word, count, last seen;
- context entries: (previous word, word) and (previous two words, word), count, last seen;
- recency: counts decay with a half-life in words typed, not wall time;
- capacity limits and eviction as in 0.12 (weakest entry first), with a hard byte cap.

### 5.2 Combination with the model

A cache language model (Kuhn and De Mori, 1990), log-linear:

`score(w | ctx) = ln P_lm(w | ctx) + λ_ctx · f_ctx(w, ctx) + λ_uni · f_uni(w)`

with `f` = log of the decayed personal counts. For words the model does not know, `ln P_lm` is
replaced by the `<unk>` probability split by the word's personal share, so a learned name can
outrank common words after enough uses.

The weights are not guessed. They are fitted offline on simulated users: each held-out book is one
"user"; the first half is learned, the second half is scored. The target is next-word top-3 on the
second half, with a guard that the personal model never lowers accuracy on a fresh user.

### 5.3 Storage format v4

- magic, version, byte length, CRC-32;
- strings in a single UTF-8 pool, entries reference offsets;
- no model ids and no model fingerprint: the store is valid with any model.

### 5.4 0.x snapshots

Decision (owner, 2026-12-09): no migration. The user base is small, so 0.x personal snapshots
(n-gram token ids) are not converted. On first launch of a 1.0 app, the app removes the 0.x
snapshot file by its known 0.x path and starts a v4 store; the engine never reads 0.x bytes.

From 1.0 on, I6 holds: a v4 store that cannot be read is kept on disk and reported, never deleted.
Apps stop deleting snapshot files on import failure (iOS `KeyboardViewController.swift`, Android
`PersonalAutosuggestStore.kt`). Because v4 is keyed by strings, later model updates need no
migration.

### 5.5 Word protection

`LearnedWordStore` (words the user insisted on) stays string-keyed. In 1.0 it moves into the
engine next to the personal store, so the decider sees it directly; apps persist its bytes like
the personal snapshot.

## 6. Suggestions

### 6.1 Next word (cursor after a space)

1. Model top-k over the vocabulary (k = 16), from the synced context.
2. Personal candidates from the context entries.
3. Combine scores (5.2), drop suppressed words and bigrams (I3), drop repeats of the last
   words (repetition guard), return the top `limit`.

### 6.2 Mid-word

While a word is being typed, the bar shows what the current letters can become:

1. the autocorrect candidates for the partial input (existing generator);
2. completions: vocabulary words that start with the leading candidate's Bangla prefix;
3. ranked by the combined context score, with the literal transliteration pinned as today.

The ranking of mid-word candidates and the space-key decision use the same scorer (7.2), so what
the bar shows first is what space inserts.

## 7. Autocorrect decision

### 7.1 Inputs

For the word being committed: the candidate list with provenance (unchanged), the synced context,
personal counts, word protection, and the per-word typing evidence the client already measures
(touch cost, variant source).

### 7.2 Model

The decider learned in the lab (`context_decide.py`, LightGBM): a candidate scorer and a
keep-or-change classifier, with dev-chosen thresholds. In the engine it is a tree ensemble
evaluator over a small versioned artifact (`decider-v1`), produced by the lab and pinned in
`models.lock` with obadh-lm.

- Features are computed in Rust. Every feature has a golden test: the lab writes features and
  decisions for a fixed set of words; the Rust implementation must reproduce features exactly and
  decisions identically.
- Only features the engine can compute are allowed. The lab's 5-gram features are excluded (run
  exp8 measures the cost of that).
- The decider is calibrated on the scores of the backend that ships. If two backends ship, the
  decision agreement between them is an acceptance test (section 11).

### 7.3 Policy layers kept outside the model

- secure and password fields: no autocorrect (app field policy, unchanged);
- explicit user keep (tap on the quoted literal): never changed;
- suppressed words are never inserted (I3);
- an undo of an autocorrection teaches word protection.

### 7.4 Retiring the app gates

`AutoInsertGate` in iOS, macOS and Android is replaced by `obadh_autocorrect_decide`. Until an app
adopts it, the app keeps its gate; the engine decision is advisory and logged in DEBUG builds, so
the two can be compared on real typing before switching.

## 8. Swipe

The iOS rescorer's features (`SwipeContextScore`: n-gram cost, order, unlisted, backoff) are
replaced by the context session's score for each decoder candidate: model log-probability,
in-vocabulary flag, personal score, suppression. The linear weights are refitted with
`Tools/Swipe/fit_context.py` on the same swiped-sentence set, and the swipe evaluation must not
regress (section 11).

## 9. Hardware backends

### 9.1 Split

L0 (the transformer trunk) can run on an accelerator; L1 to L3 stay in the engine. The trunk
interface is one call per position:

`step(embedding[320], rope_cos[32], rope_sin[32], mask[64], k_cache[12,64,64], v_cache[12,64,64])
 -> hidden[320], k_new[12,64], v_new[12,64]`

The engine owns the cache, so truncation (4.2) works the same for every backend. The native
backend registers through the C ABI as a callback set; the engine falls back to the CPU trunk if
the callback fails.

### 9.2 Measured so far (M3 Max, Python harness, see obadh-lm `tools/coreml_trunk.py`)

| backend | per word | load | placement |
|---|---:|---:|---|
| Rust, int8, CPU | 1.08 ms | 13 ms | CPU |
| Core ML, stateful cache | 0.57 to 0.88 ms | 0.3 to 0.6 s | all 775 ops on CPU (Neural Engine rejects it) |
| Core ML, stateless, conv layout, Neural Engine | 1.16 ms (p90 1.24) | about 3 s per new process | all 717 ops on the Neural Engine |
| Core ML, same model, GPU | 5.3 ms | 0.6 s | GPU |

The per-word floor is call overhead, not compute. The Neural Engine's possible advantage is
energy. Its load time is the main risk for a keyboard that is started cold often.

### 9.3 Choosing

Per platform, measured inside the real keyboard process on device: cold and warm load, per-word
latency (p50, p99), footprint, and energy per 1,000 words (Instruments). Tolerance against the
float model: top-1 agreement at least 99.5% and decider agreement at least 99.9% on the replay
set. A backend ships only if it wins on energy or latency without losing on load or memory.

## 10. C ABI v4

Version 4. Removed: all `obadh_autosuggest_*` functions. Kept: engine, transliteration,
autocorrect candidates, compose. New handles:

```c
typedef struct ObadhContext ObadhContext;   /* model + personal store + session */

ObadhContext *obadh_context_open(const uint8_t *model_path, size_t len);   /* NULL model: no-context mode */
void          obadh_context_free(ObadhContext *c);
bool          obadh_context_available(const ObadhContext *c);
uint64_t      obadh_context_model_fingerprint(const ObadhContext *c);

/* context = UTF-8 text before the cursor; the engine tokenizes and syncs (4.2) */
size_t obadh_context_suggest(ObadhContext *c, const uint8_t *context, size_t len,
                             const uint8_t *partial, size_t plen, uint32_t limit,
                             uint8_t *out, size_t cap);
size_t obadh_context_score(ObadhContext *c, const uint8_t *context, size_t len,
                           const uint8_t *words, size_t wlen, uint8_t *out, size_t cap);
size_t obadh_autocorrect_decide(const ObadhAutocorrect *a, ObadhContext *c,
                                const uint8_t *context, size_t len, /* typed word + evidence */ ...);

void   obadh_context_learn(ObadhContext *c, const uint8_t *context, size_t len,
                           const uint8_t *word, size_t wlen, uint32_t flags);  /* commit / keep / undo */
size_t obadh_context_export(const ObadhContext *c, uint8_t *out, size_t cap);
int    obadh_context_import(ObadhContext *c, const uint8_t *bytes, size_t len); /* never destructive */
void   obadh_context_clear_personal(ObadhContext *c);
void   obadh_context_set_trunk(ObadhContext *c, const ObadhTrunkCallbacks *cb);
```

Exact record layouts are specified with the implementation and checked by the header test, as in
0.x. Every function is safe with a NULL or no-context handle (I4).

## 11. Acceptance tests (release gates)

1. **Rust replay = lab replay.** The romanization benchmark replayed through the Rust engine
   (not Python) reproduces the lab's exp8 numbers within 0.1 point, on every set.
2. **No regression vs 0.12** on: next-word top-1 and top-3 (all four tests), autocorrect words
   ending correct and wrong changes per eligible word (all sets), swipe top-1 on the swipe set.
3. **Golden vectors:** model outputs (exists), decider features and decisions, personal-store
   round trips, snapshot migration from real 0.x files of each version.
4. **Backend agreement** (9.3) for every backend that ships.
5. **Device budgets** on the oldest supported iPhone and on the iPad: keystroke path p99 under
   8 ms (suggest after a letter), space path p99 under 12 ms (decide + learn + next suggestions),
   cold open under 150 ms on CPU, footprint growth under 20 MB.
6. **Fuzzing** of every ABI entry point (malformed UTF-8, huge inputs, NULLs) and of snapshot
   import.
7. **Invariant tests:** I1 (cursor moves and deletions give the same outputs as a fresh session),
   I3 (no suppressed word in any output over a large random context set), I4 (every feature
   without the model), I6 (corrupt snapshots survive).

## 12. Rollout

1. Engine 1.0.0-rc on this branch, with the lab decider artifact and obadh-lm v1 pinned.
2. iOS adopts it on a branch: context session, decide (advisory first, then switched), swipe
   refit, snapshot migration. Device budgets measured.
3. macOS adopts it: the autocorrect decision and context-ranked mid-word suggestions. The Mac
   candidate window has no place for a suggestion before the next word is started, so macOS does
   not show next-word suggestions (6.1); it shows suggestions once the user has typed at least one
   letter of the next word (6.2), with the previous words as context.
4. Android adopts it after its Play gate; `modelsReady` decoupled first.
5. Web playground gets every feature: a neural WASM binding (CPU trunk), next-word and mid-word
   suggestions, the autocorrect decision, swipe if present, and personal learning persisted in
   localStorage as v4 bytes. The model is a 31 MB download, fetched once and cached by the browser.
6. 0.x n-gram code is deleted from the engine in 1.0; apps on 0.x keep using their pinned 0.x
   engine until they adopt 1.0.

## 13. Open questions

Decided (owner, 2026-12-09):

- Q1. No migration of 0.x personal snapshots (5.4).
- Q2. macOS: no next-word suggestions; context-ranked suggestions once the next word is started
  (rollout step 3).
- Q3. Web playground gets every feature (rollout step 5).

Open:

- Q4. Context span: within-sentence only or cross-sentence (N = 48)? To be measured on the replay
  set and the next-word tests before 7.2 is trained.
- Q5. Decider artifact home: inside the obadh-lm Hugging Face repo (versioned with the model) or a
  separate pinned file?
- Q6. Hardware backend per platform: decided by section 9.3 measurements.
