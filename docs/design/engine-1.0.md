# Engine 1.0: design

Status: revision 3. Revision 2 answered an adversarial review (appendix A). Revision 3 records
the design discussion with Codex (appendix B) and the owner's constraints below. Branch
`feature/engine-1.0`.

Engine 1.0 replaces the n-gram with obadh-lm, a neural word language model, and makes it the source
of context for every feature that ranks words: next-word suggestions, suggestions while a word is
typed, autocorrect, swipe and personal learning. It also gives every platform one autocorrect
decision computed in the engine.

## 0. Constraints from the owner

- The engine will be used to write a whole language. Optimize for accuracy on real Bangla typing
  in general; never tune for isolated test cases or for one benchmark.
- No hand-written linguistic rules. What decides language behaviour is learned from data, or
  copied exactly from what the model was trained on. Inherited engineered parts (the candidate
  generator's channels and costs) stay fixed for 1.0 and are used only as inputs to learned
  models; they are described as what they are.
- Engine and model first: finished, tested, fuzzed and stable before any app adopts 1.0.
- obadh-lm is published only once the engine's own autocorrect has been measured, so the paper
  reports what users get.
- The model runs on the best hardware block of each platform, chosen by measurement.

## 1. Goals and non-goals

Goals

1. One context model for all ranking.
2. An autocorrect decision learned from data and computed in the engine, used by every platform.
3. Personal learning that works for words outside the model's vocabulary and that model updates
   never invalidate.
4. Accuracy gains on every feature, measured on data that represents real typing, with the
   limits of that data stated.
5. The CPU path is the reference; accelerated backends are accepted against it (section 9).

Non-goals for 1.0

- Changes to obadh-lm's weights or to the autocorrect candidate generator.
- Context across sentences (measured later, 4.3).
- Phrase prediction. Any use of the network.

## 2. Invariants

Every invariant has a test (section 11).

- I1. **Determinism.** Outputs are a pure function of (committed text before the cursor, the
  composition, model, policy artifact, personal state). A session that has been typing for an hour
  and a fresh one give bit-identical results on the CPU reference.
- I2. **Learning is explicit.** Only learning events change personal state; scoring, suggesting and
  deciding never do.
- I3. **No suppressed word is offered or inserted.** Suggestions, completions, decisions and swipe
  results are filtered after all sources are merged. Exemption from the safety contract: the
  user's own literal is never hidden or changed because it is listed.
- I4. **No feature depends on the model being present.** Without a model, the engine returns an
  explicit `Unavailable` status for decisions, the decoder's result for swipe, and personal-only
  suggestions. Apps never gate unrelated features on the model.
- I5. **Keep is a decision, Unavailable is not.** A protected literal, an explicit keep and a
  learned abstention are decisions and are final. Only `Unavailable` (no model, no policy, disabled,
  deadline missed) lets an app fall back to its legacy gate, and explicit protection still applies
  on that path.
- I6. **Personal data is never silently lost or resurrected.** An unreadable store is moved aside
  and reported; a clear is never undone by a running keyboard.
- I7. **One word rule per purpose.** The model sees words only through `neural_text` (exact port of
  the training rule, verified against the training code on 4,000 random strings). Storage and
  safety use `safety::canonical_word`.
- I8. **Untrusted bytes never crash the engine.** Every parser and every entry point is validated
  and fuzzed; malformed input gives an error, never a panic, an out-of-bounds read or an unbounded
  allocation.

## 3. Architecture

```
apps            UI, field policy, file I/O of opaque bytes, legacy gate (fallback only)
--------------------------------------------------------------------------------- C ABI v4 / wasm
L3  features    suggest (next word, while typing)   decide (autocorrect)   rerank (swipe)
L2  session     context window + cache, personal model, protection, safety, combination
L1  model       obadh-lm: vocabulary, embeddings, softmax bands, scoring, top-k, prefix search
L0  trunk       CPU int8 (reference)   |   accelerated trunk behind an internal seam (section 9)
--------------------------------------------------------------------------------- existing, fixed
    candidate generator (FST lexicon, loanwords, transliteration channel), provenance and costs
```

Handles: `ObadhModel` (immutable, shared), `ObadhPersonal` (the user's store; one writer process),
`ObadhSession` (one thread at a time). L2 is the only layer that combines sources.

## 4. Context

### 4.1 Inputs

The host passes two things separately, so the engine never guesses which letters are still being
typed:

- `committed`: the committed text before the cursor, without the composition (on iOS the
  in-progress preview is removed from `documentContextBeforeInput`; on macOS the marked text is
  already separate);
- `preedit`: the raw Roman letters of the word being typed, possibly empty.

### 4.2 The window

The model input is `<s>` followed by the words of the current sentence of `committed` (text after
the last sentence boundary, split as in training), from index `s`, where for a sentence of `n`
words `s = 32 * ceil((n - 63) / 32)` when `n > 63`, else 0. The start moves once per 32 words.
The cost of that move (a context drop from 63 to 32 words and a 32-position replay) is measured on
long held-out sentences; if it matters, the replacement window is built off the keystroke path.

The session caches keys, values and the hidden vector of every position of the last window, and
reruns only the positions after the first difference (implemented: `src/session.rs`, with a
600-step random-edit test showing bit-identical results against fresh sessions).

### 4.3 Across sentences (measured, not shipped)

Compared later on held-out documents: current sentence only, against one and two previous
sentences with `<s>` markers as in training; slices for sentence starts, chat turn changes,
paragraphs, topic changes and field switches, at host-sized truncations. Missing host context is
never filled from another field or app.

## 5. Personal learning

### 5.1 Events

Every learning event carries its provenance:

| event | ranking counts | protection evidence |
|---|---|---|
| typed literal committed (the user's own spelling, kept as typed) | yes | weak, only for words absent from the built-in lexicon |
| automatic substitution kept | yes, own provenance | none |
| suggestion tapped | yes, own provenance | none |
| explicit keep (literal chosen over an offered correction) | yes | protects at once |
| undo of an automatic correction | removes that event | protects the restored literal at once |

Apps never learn in secure or password fields, Android incognito or with personalization off, or
from pasted or dictated text. A suppressed word is never learned. `learn` returns an opaque receipt;
`unlearn(receipt)` removes that event's surviving contribution within a bounded window and reports
a stale receipt explicitly.

### 5.2 Model

An interpolated cache language model:

`P(w | c) = (1 - a) · P_LM(w | c) + a · Q(w | c)`

- `Q` is a decayed bigram cache (previous word, word) backed off to a decayed unigram cache with a
  fitted shrinkage; a trigram level is added only if it lifts held-out results.
- Words absent from the model get probability only from `Q`; the model's `<unk>` mass is not
  given to them, so one learned name does not inherit all unknown-word mass.
- Context keys are normalized strings; unfamiliar previous words keep their identity.
- Counts decay with event time; the half-life, `a` and the shrinkage are fitted.

Fitting is prequential (each word is predicted before it is learned) on chronological episodes
built from held-out text: repeated names, sparse learning, interleaved conversations, topic and
name changes, long gaps, mislearned words, fresh fields. Reported: conditional recall and
keystrokes saved in matching contexts, intrusion of stale names, fresh-user parity, harm after topic
shifts. Larger mechanisms (nearest neighbours over hidden states, a per-user output bias) are
considered only if this cache fails.

### 5.3 Protection

Protection is a user-control contract, separate from ranking. Today's shipped behaviour is kept,
with tighter provenance: explicit keep or undo protects at once (even a lexicon word); weak evidence
accumulates only from genuine typed-literal commits of words absent from the built-in lexicon
(three close uses cross the threshold, with a 30-day half-life, as today). Existing protected words
migrate with their score and timestamp, epoch converted. The engine never reads a clock; apps pass
`now`.

### 5.4 Storage

Format `OBPERSONAL_V4`: magic, version, length, generation, CRC-32, string pool, fixed entries; no
model ids or fingerprints. Caps: 20,000 entries, 1 MiB.

- One writer process (the keyboard). The containing app requests a clear through a durable
  generation marker; the writer applies it before its next save, invalidates queued learning from
  older generations, and acknowledges. Where two processes could write, the check and the atomic
  replace are serialized by an interprocess lock.
- `import` returns ok, corrupt, newer version or too large; on anything but ok the app moves the
  file to `<name>.unreadable-<timestamp>` before saving again.
- 0.x snapshots (owner): not migrated; identified by magic, deleted once; v4 uses a new file name.

## 6. Suggestions

### 6.1 Next word

Candidates: the model's top words, drawn as a beam and filtered for safety while drawing, refilled
until the visible slots are full; plus personal candidates. Ranked by 5.2. No repetition rule
(Bangla repeats words on purpose: না না, ধীরে ধীরে); only duplicates in the list are removed.
macOS does not show this list (owner).

### 6.2 While a word is typed

- Candidates: a bounded union of a Roman-prefix index over observed Roman spellings of words (from
  aligned romanization data), the literal, the generator's correction candidates, and personal
  words matching the preedit. Shortlisted by input compatibility and a frequency prior with a
  stable order; the loss from the cap (oracle recall) is measured.
- Score: fitted input compatibility plus the contextual score of 5.2, trained listwise on keystroke
  replays at every prefix length, on writers and sources disjoint from evaluation.
- The bar keeps the pinned literal and shows the auto-insert target if any; metrics are computed
  on the visible slots. Space never inserts a completion.

## 7. Autocorrect

### 7.1 Inputs (production allowlist)

Only what the engine computes: candidate provenance, per-channel input and repair costs with
missing flags, calibrated transliteration confidence, literal and candidate log frequencies, input
length and edit count, the model's log-probability of each candidate in the committed context,
its rank within the candidate set, margins to the literal and to the runner-up, the contextual lift
against `<s>`, known flags (no model margin when either side is unknown), personal evidence as a
separate feature, protection. Excluded: the lab's character and word n-grams, synthetic touch
features, and every feature computed from hand-written phonetic keys (`sounds_same`,
`sounds_near`, `skel_sim`, `vowel_dist`). No source-name feature.

### 7.2 Models and training

- Stage 1, a ranker over the literal and the alternatives (small boosted trees).
- Stage 2, a keep head over the proposed change: help, harm or neither, trained on every row
  where a non-literal action is proposed, both-wrong and both-acceptable rows included. A
  regularized logistic head and a small boosted-tree head are compared; the smallest that meets the
  risk curve ships. Calibration is inspected near the operating point.
- Both stages are retrained on the allowlist; features are written by the engine itself; context is
  the committed text (out-of-fold rollouts for synthetic training data); one operating point is
  chosen on dev under a predeclared breakage budget and evaluated once on the frozen test.
- The policy artifact is bound to its feature version, the candidate generator and lexicon
  fingerprints and the model fingerprint; on any mismatch the engine returns `Unavailable`.

### 7.3 Measurement

Reported with raw counts and paired confidence intervals clustered by source sentence or
conversation, over all commits:

- words ending correct; acceptance rate;
- breakage: an initially correct literal changed to something wrong;
- wrong substitutions per 1,000 commits and per accepted change;
- unperturbed human romanizations separately from synthetic keystroke noise (c6, s6, s9), with
  sentences shared across noise variants grouped, not counted as independent;
- a blinded content audit of the cases where the new policy and the legacy gate disagree.

### 7.4 Dialect and standardization

A change from a dialect or casual spelling to a standard form (করসেন to করছেন or করেছেন) can change
tense or register, and standard-form labels alone cannot show that harm. Such changes are applied
automatically only after a native-reader review set (held-out text; meaning preservation and
desired standardization judged separately; top-confidence and random samples) shows the operating
point within a predeclared harm limit. Until then the standard form is offered in the bar for a tap.
If these changes cannot be isolated reliably, the legacy gate stays the default overall.

### 7.5 Shipping default

The engine always computes its decision. Whether it replaces an app's legacy gate by default is a
separate, evidence-based decision: it needs a useful gain on human romanizations, no demonstrated
increase in breakage on the predeclared slices, and, for a default replacement of silent commits, a
small multi-writer prompted typing replay (chat, short and edited words, code-switching,
deliberate variants, iOS and Mac). Without that, 1.0 ships the engine and the new suggestions with
the legacy gate as the default and the engine decision advisory. The owner's own typing is an
app-path check, not evidence for a global default.

## 8. Swipe

An engine-owned reranker over the decoder's n-best: geometry score and rank kept, plus the model's
margin or rank, known flag, context lift and bounded personal evidence; fitted separately from
taps; interactions with path length and top-two margin only if dev shows they help. The decoder's
result is used if the model misses its deadline. Replacing the default swipe commit needs prompted
gestures from several people; synthetic gestures and the owner's gestures support an advisory path.

## 9. Hardware

1. The CPU int8 path, the feature schema and the decision semantics are frozen first.
2. Accelerated trunks (Core ML on Apple, LiteRT on Android) sit behind an internal seam; a public
   registration ABI is defined only if a shipping backend needs one.
3. A backend ships on a device class only if it improves the whole app workflow there: energy per
   fixed replay and end-to-end p95/p99 including cold start and compile, transfers, softmax,
   contention and a forced fallback, with the Release app and the exact model. CPU stays wherever
   acceleration loses on load or memory.
4. Acceptance against the CPU reference is by final outcomes: identical suggestion order and
   auto-insert actions, with keep-to-change flips and their damage reported, including cases near
   the operating point. On failure the session replays the same committed prefix on the CPU, so a
   cache never mixes backends. No key waits for an optional backend.

Measured so far (M3 Max, Python harness): Rust int8 CPU 1.08 ms per word and 13 ms load; Core ML
on the Neural Engine 1.16 ms per word with about 3 s compile-load per new process. A float16 Core ML
trunk adds about 26 MB to a keyboard measuring 44 to 51 MB, so a smaller-precision trunk is the
likely requirement.

## 10. C ABI v4

Removed: every `obadh_autosuggest_*` function. Kept: engine, transliteration, candidates, compose,
and the existing conventions (UTF-8 in, packed little-endian records out, snprintf-style sizing
with documented maximum output sizes so a client allocates once).

```c
typedef struct ObadhModel    ObadhModel;     /* immutable, thread-safe */
typedef struct ObadhPersonal ObadhPersonal;  /* the user's store */
typedef struct ObadhSession  ObadhSession;   /* one thread at a time */

ObadhModel    *obadh_model_open(const uint8_t *path, size_t len, uint32_t *status);
void           obadh_model_free(ObadhModel *m);
uint64_t       obadh_model_fingerprint(const ObadhModel *m);

ObadhPersonal *obadh_personal_new(void);
void           obadh_personal_free(ObadhPersonal *p);
uint32_t       obadh_personal_import(ObadhPersonal *p, const uint8_t *bytes, size_t len);
size_t         obadh_personal_export(const ObadhPersonal *p, uint8_t *out, size_t cap);
uint64_t       obadh_personal_generation(const ObadhPersonal *p);
void           obadh_personal_clear(ObadhPersonal *p, uint64_t generation);
uint64_t       obadh_personal_learn(ObadhPersonal *p, const uint8_t *committed, size_t clen,
                                    const uint8_t *word, size_t wlen, uint32_t event,
                                    uint64_t now_seconds);                 /* returns a receipt */
uint32_t       obadh_personal_unlearn(ObadhPersonal *p, uint64_t receipt);
uint32_t       obadh_personal_restore_protection(ObadhPersonal *p, const uint8_t *word, size_t wlen,
                                                 double score, uint64_t updated_seconds);

ObadhSession  *obadh_session_new(const ObadhModel *m, ObadhPersonal *p);   /* either may be NULL */
void           obadh_session_free(ObadhSession *s);
uint32_t       obadh_session_sync(ObadhSession *s, const uint8_t *committed, size_t len);
size_t         obadh_session_suggest(ObadhSession *s, const uint8_t *committed, size_t clen,
                                     const uint8_t *preedit, size_t plen, uint32_t limit,
                                     uint8_t *out, size_t cap);
size_t         obadh_session_score(ObadhSession *s, const uint8_t *committed, size_t clen,
                                   const uint8_t *words, size_t wlen, uint8_t *out, size_t cap);
size_t         obadh_session_decide(ObadhSession *s, const ObadhAutocorrect *a,
                                    const uint8_t *committed, size_t clen,
                                    const uint8_t *preedit, size_t plen, uint64_t now_seconds,
                                    uint8_t *out, size_t cap);
```

- `decide` returns one record: a status (`Change`, `Keep`, `Unavailable`), the chosen text, the
  index of the chosen candidate and a reason code. `Keep` is final (I5).
- Status codes are one shared enum. Every function accepts NULL handles and returns its documented
  empty result. Panics are caught at the native boundary, and the code is fuzzed to have none,
  because the web build aborts on panic. The web build exposes the same operations through
  `wasm-bindgen`.

## 11. Acceptance tests

Engine phase (before any app adopts 1.0):

1. Tokenizer parity with the training code (done).
2. Determinism: incremental against fresh sessions over random edit scripts (done for scoring and
   next words; extended to every feature), including 63/64 and 95/96 word sentences.
3. Golden vectors: model outputs (done), decision features and decisions written by the engine and
   reproduced by the lab, personal-store round trips, protection migration.
4. Autocorrect through the engine: the measurements of 7.3 on dev and frozen test, against the
   legacy gate on the same candidates.
5. Next-word and while-typing accuracy through the engine, as the bar shows it, reported separately
   from model-only accuracy; no regression against 0.12.
6. Personal learning: the prequential results of 5.2; clear while the keyboard is absent, a stale
   in-flight save across a clear, kill during save, undo across eviction, repeated name, repeated
   automatic substitutions, repeated taps, decay around the threshold.
7. Fuzzing: model loader and neural ABI (done), tokenizer and context, personal import, policy
   artifact, every v4 entry point; at least one hour per target with no finding before release;
   every finding kept as a regression test.
8. Invariants I1 to I8 as stated.
9. Soak: 100,000 simulated keystrokes with random edits per session, flat memory and latency.
10. Builds: native, wasm32, clippy with warnings as errors, Miri on the pure modules, AddressSanitizer
    through the fuzz builds.

App phase (per app):

11. Budgets on the oldest supported device per event class: letter p99 at most 8 ms; space (decide,
    learn, next words) p99 at most 16 ms; sync after a cursor move finishes before the next key at
    10 keys per second; cold open at most 150 ms on CPU; footprint growth at most 20 MB.
12. A host matrix for the committed text before the cursor, including field starts and the word
    after a newline, a danda and a full stop.
13. Learning and clearing across app and keyboard, Full Access on and off, locked device.

## 12. Rollout

1. Engine phase: section 11.1 to 11.10. Then obadh-lm is published with its autocorrect section
   measured through the engine, and `models.lock` pins its revision.
2. iOS, then macOS (decision and while-typing suggestions only; context from `IMKTextInput`, none if
   the client gives none), then Android (`getTextBeforeCursor(512)`, `modelsReady` decoupled, after
   its Play gate), then the web playground (every feature; model in the Cache API with its SHA-256
   checked; personal bytes in IndexedDB).
3. Each app adopts the engine decision as advisory first; the default changes only under 7.5.
4. 0.x n-gram code is deleted from the engine in 1.0.

## 13. Decisions

Owner, 2026-12-09: no 0.x snapshot migration (protected words are migrated); no next-word list on
macOS; the web gets every feature; publish obadh-lm after the engine's decision is measured; no
hand-written linguistic rules; accuracy for the whole language, not for test cases.

Agreed with Codex (appendix B): everything in sections 4 to 10 of this revision.

Waiting on the owner:

- D1. A native-reader review set for dialect and standardization changes (7.4): a few hundred
  held-out cases judged for meaning preservation and desired standardization. Without it, these
  changes stay tap-only.
- D2. Whether to promote the engine decision to the default (7.5), which needs a small prompted
  typing replay from several writers. Without it, 1.0 ships with the legacy gate as default.

Decided by measurement: the hardware per device class (9); the personal parameters (5.2); the
window move (4.2); cross-sentence context (4.3).

## Appendix A. Review findings (revision 2) and resolutions

| finding | resolution |
|---|---|
| B1 context sync and window | 4.2: quantized start, per-position cache; determinism test |
| B2 tokenization differs from training | `neural_text` (I7), parity test |
| B3 decider trained on gold context and float scores | 7.2 |
| B4 inputs the engine cannot compute | 7.1 allowlist |
| B5 out-of-vocabulary scoring | 5.2 (personal mass only), known flags in 7.1 |
| B6 int8 against float agreement | 9: CPU int8 is the reference |
| B7 macOS context source | 12 |
| B8 context included the word being typed | 4.1: committed text and preedit are separate inputs |
| B9 persistence and protection | 5.3, 5.4 |
| B10 latency | 4.2, 11.11 |
| S1 to S10 | sections 5 to 11 |

## Appendix B. Design discussion with Codex (2026-12-09)

Codex reviewed revision 2, the lab decider and the exp8 result. Changes it brought, all adopted:

- The lab's "broke" counts damage to a correct literal over all rows, which differs from the
  design's "wrong change"; both are reported now, with acceptance rate and raw counts (7.3).
- The lab keep model dropped both-wrong rows, so its threshold was not a calibrated probability of
  helping; the keep head now trains on every proposed change with help, harm and neither (7.2).
- The fallback is the untouched legacy gate, not a ported gate with a context tie-break, which would
  have been a third unmeasured baseline; `Keep` and `Unavailable` are distinct (I5).
- Personal learning: interpolation instead of a log-linear bonus, `<unk>` mass not given to learned
  words, prequential fitting on realistic episodes, receipts for undo, one writer (5).
- While typing: the Bangla prefix of the leading candidate loses valid words (k is ক while kh is
  খ); candidates come from Roman-prefix coverage and a fitted score (6.2).
- The "last three words" repetition rule would have blocked না না and ধীরে ধীরে; removed (6.1).
- Dialect standardization needs native-reader evidence before it is automatic (7.4); a default
  replacement of the legacy gate needs prompted typing from several writers (7.5).
- Features computed from hand-written phonetic keys, including `vowel_dist`, are excluded, and both
  stages are retrained on the allowlist so no excluded rule is carried in indirectly (7.1).
- The accelerator is measured within 1.0 behind an internal seam, after the CPU reference is frozen
  (9).
