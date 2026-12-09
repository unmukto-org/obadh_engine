# Engine 1.0: design

Status: revision 4. Revision 2 answered an adversarial review (appendix A). Revision 3 recorded
the design discussion with Codex (appendix B). Revision 4 applies the owner's simplification: the
engine ranks, the apps decide. Branch `feature/engine-1.0`.

Engine 1.0 replaces the n-gram with obadh-lm, a neural word language model, and makes it the source
of context for every feature that ranks words: next-word suggestions, suggestions while a word is
typed, correction candidates, swipe and personal learning.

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
- The engine never replaces what the user typed. It always returns the deterministic
  transliteration (the literal) and ranks the alternatives as well as possible; whether anything is
  replaced automatically is the app's decision, as it is today. The target is accuracy of that
  ranking: the intended word in the top two.

## 1. Goals and non-goals

Goals

1. One context model for all ranking.
2. Correction candidates ranked by a model learned from data, with the intended word in the top two
   as often as possible, identical on every platform.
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
- I4. **No feature depends on the model being present.** Without a model, correction candidates
  come in the generator's order with no probabilities, swipe uses the decoder alone, and next-word
  suggestions come from the personal store only. Every result says whether the model contributed.
  Apps never gate unrelated features on the model.
- I5. **The engine never replaces text.** The literal is always returned; the engine ranks and
  scores, and the app decides what is inserted.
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
apps            UI, field policy, file I/O of opaque bytes, the auto-replace decision
--------------------------------------------------------------------------------- C ABI v4 / wasm
L3  features    suggest (next word, while typing)   rank (corrections)   rerank (swipe)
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
`unlearn(receipt)` removes that event's surviving contribution within a bounded window (64 events)
and reports a stale receipt explicitly. Every word, protection and pair entry has an incarnation
number that receipts record, so an undo after an entry was evicted and learned again takes nothing
from the new entry.

Words are stored in their canonical spelling (`safety::canonical_word`, joiners kept, I7); the
previous word of a pair is context, kept in the model's form. Time is the store's own: the latest
`now` it has seen. Every change happens at that time, so a clock set back neither decays evidence
nor breaks an undo, and reads at an earlier `now` read at the store's time.

### 5.2 Model

An interpolated cache language model:

`P(w | c) = (1 - a) · P_LM(w | c) + a · Q(w | c)`

- `Q` is a decayed bigram cache (previous word, word) backed off to a decayed unigram cache with a
  fitted shrinkage; a trigram level is added only if it lifts held-out results.
- Words absent from the model get probability only from `Q`; the model's `<unk>` mass is not
  given to them, so one learned name does not inherit all unknown-word mass.
- Context keys are normalized strings; unfamiliar previous words keep their identity.
- Counts decay with event time; the half-life, `a` and the shrinkage are fitted. The weight grows
  with the evidence, `a = a_max · C / (C + κ)` for decayed count `C`, so an empty or long-unused
  store leaves the model alone.

Fitting is prequential (each word is predicted before it is learned) on chronological episodes
built from held-out text: repeated names, sparse learning, interleaved conversations, topic and
name changes, long gaps, mislearned words, fresh fields. Reported: conditional recall and
keystrokes saved in matching contexts, intrusion of stale names, fresh-user parity, harm after topic
shifts. Larger mechanisms (nearest neighbours over hidden states, a per-user output bias) are
considered only if this cache fails.

Ranking with personal evidence. Next-word suggestions use the mixture above. Correction ranking
keeps every obadh-lm input unchanged (known flags, log-probabilities, lifts, margins) and adds
separate personal inputs: `Q`, the decayed word count and the count after the previous word (as
`log1p`), and the store's evidence weight `a`, so one sighting and a well-supported cache read
differently. Protection is not a ranking input: it is the user's direct control, can exist with no
ranking evidence, and would tie what the bar shows to the protection policy. A store with no
ranking evidence (empty, cleared or switched off) takes the cold path exactly: the shipped
generator, ranker and calibration with the same candidates and ties, not a retrained model given
zeros, since a retrained ensemble does not reproduce the cold order or probabilities. For a warm
store two forms are compared: a small fitted correction on top of the frozen cold scores, scaled by
`a`, and a separate warm ranker. Either is fitted and calibrated on the episodes above with personal
proposals in the pool and "none of these" as an outcome, and reported on warm unknown words, sparse
stores and stores just above empty. Candidate generation (personal words added to the pool) and
scoring are measured apart: personal words rescued against valid suggestions displaced. Episodes
are split by writer before they are composed, keep the store across field boundaries while resetting
the typed context, and run on several timing schedules; synthetic schedules show which settings are
robust to gaps but cannot identify a real-world half-life.

Selection, fixed before any evaluation run. Configurations (weight, warmup, shrinkage, half-life)
are fitted on the fit writers of the literature development split (held out from obadh-lm) under
three schedules: steady typing, daily sessions, weekly sessions. A configuration is eligible only
if, on every schedule, the lower 95% bound of its bar2 and bar5 change from cold on words the model
knows is at least -0.10 points, and it pushes the next word out of the cold bar at no more than 0.5%
of positions, at width 2 and at width 5. Among eligible ones, the best worst-schedule bar2 change
wins if that gain is resolved (interval above 0) on every schedule; otherwise the engine ships
cold. Among eligible configurations whose own gain is resolved on every schedule and that are not
resolved worse than the winner, the one that takes the fewest bar slots is chosen. It is then evaluated once, on the eval writers under the same schedules, reported
weighted by words and by writers with position and writer counts, for writers known by author
and writers that are a single document, and on these slices: known words, repeated unknown words,
early use, the first field after an hour without typing, and the first fields after a topic
change. Books decide what goes on to a conversational check; they do not set the shipping default
alone.

### 5.3 Protection

Protection is a user-control contract, separate from ranking. Today's shipped behaviour is kept,
with tighter provenance: explicit keep or undo protects at once (even a lexicon word); weak evidence
accumulates only from genuine typed-literal commits of words absent from the built-in lexicon
(three close uses cross the threshold, with a 30-day half-life, as today). Existing protected words
migrate with their score and timestamp, epoch converted. The engine never reads a clock; apps pass
`now`.

### 5.4 Storage

Format `OBPERSONAL_V4` (`src/personal.rs`): magic, version, length, generation, the store's time,
receipt and incarnation counters, string pool, fixed entries, receipts, and a trailing CRC-32 over
everything before it; no model ids or fingerprints. Values are written as of the store's time;
evidence that has decayed to nothing is not written. Caps: 20,000 entries, 1 MiB; over a cap, the
weakest entries go first (pairs and words by count, protected words last) until it is 5% under.

`import(bytes, params, marker, now)` loads against the app's durable clear marker: a snapshot from
an older generation loads as an empty store of the marker's generation; a newer one is an error. A
snapshot whose time is ahead of `now` is read as of `now`, every receipt keeping its age, so an
undo after a clock was set back removes what it would have removed before. Every value is bounded
(evidence stops at its bound, and an event that could not be added in full keeps no claim on that
entry, so undo never takes another event's evidence) and every structural invariant is checked:
derived sums match their parts, every pair's word exists and has a ranking count,
incarnations are unique, receipts are increasing and consistent with their events. Load accepts
everything the store's own operations can produce (fuzzed: load, learn, unlearn, clear, save, load
again), so properties that hold only up to rounding (a word outweighs its pairs; a receipt takes
no more than its entry holds) are kept by construction and checked exactly against a reference
ledger in tests, not required on load, where a tolerance would let a later subtraction make the
user's own store unloadable. A word the safety list hides now (a newer list than the one that
learned it) is dropped on load, with its pairs, rather than losing the whole store.

- One writer process (the keyboard). The containing app requests a clear through a durable
  generation marker. From the moment the marker is written, every reader treats older generations
  as empty and ignores queued events from them, even while the keyboard is not running; the writer
  then applies the clear and acknowledges. If the app reports the data as physically deleted, it
  waits for that acknowledgement or deletes in the same serialized transaction. Where two
  processes could write, the check and the atomic replace are serialized by an interprocess lock.
- `import` returns ok, corrupt, newer version or too large; on anything but ok the app moves the
  file to `<name>.unreadable-<timestamp>` before saving again.
- 0.x snapshots (owner): not migrated; identified by magic, deleted once; v4 uses a new file name.

## 6. Suggestions

### 6.1 Next word

Candidates: the model's top words, drawn as a beam and filtered for safety while drawing, refilled
until the visible slots are full; plus personal candidates. Ranked by 5.2. No repetition rule
(Bangla repeats words on purpose: না না, ধীরে ধীরে); only duplicates in the list are removed.
Spellings of one word (with or without a joiner) are one entry, scored with the cache probability
of all of them and shown in the one typed most. Every request draws the same depth, so a shorter bar
is always the start of a longer one (`src/suggest.rs`).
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
- A learned spelling retrieval source, tested at its step and not before: a small character-level
  encoder that maps Roman keys and Bangla words to one vector space, searched for the nearest
  words, as one more candidate source beside the lexicon search (never in its place: the edit
  search is exact within its radius and carries the frequencies the gates read). It is built
  only if the 6.2 oracle shows a material share of misses that are many edits from the literal
  yet close in sound (`kmn` for কেমন), and adopted only if it raises pool recall on dev within
  the keyboard extension's memory and the per-keystroke latency budget, measured on device.

## 7. Correction candidates

### 7.1 What the engine returns

For the word being typed: the literal (the deterministic transliteration, always present, flagged,
and ranked once among the candidates like any other), then the alternatives in the learned order.
Every candidate also carries its provenance and its index in the generator's original order.

Two consumers, kept apart:

- the suggestion bar shows the learned order;
- each app's auto-replace gate keeps consuming the original order, provenance and eligibility, so
  automatic replacement is genuinely unchanged in 1.0. Feeding the learned order into a gate is a
  change to automatic behaviour: it is made per app only after a replay of that app's actual code
  path shows it helps (7.4). Candidates that only normalize a valid spelling stay available for a
  tap and gain no auto-eligible provenance.

### 7.2 Candidates and ranker inputs (production allowlist)

Candidates: the literal, the generator's candidates, and up to three words the model proposes: the
model's 200 most likely next words are searched with the transliteration channel (its lexicon
search run over a lexicon of just those words), and the best by channel score plus model score are
added. This is a retrieval step in the spirit of the noisy-channel pairing typing systems use (the
model says which words fit the sentence, the channel which words explain the letters typed); the
sum is not a factored posterior, and the ranker sees both scores separately. The caps (draw 200,
20 matches, keep 3) are resource bounds; widening the draw is measured on dev for bar gain and
latency before it changes. No item but the literal may be a word the safety list hides, alone or
after the previous word, whichever source offered it.

Inputs (`src/rank/mod.rs`, `FEATURES`), all computed by the engine: candidate provenance including
"proposed by the model", per-channel input and repair costs with missing flags, calibrated
transliteration confidence, literal and candidate log frequencies, input length and edit count;
the channel's joint log-probability of the typed letters and each candidate (an exact forward pass
over graphone segmentations, so every candidate is scored the same way), its margin to the best
and its rank; the model's log-probability of each candidate in the committed context, its rank,
margins to the literal and to the best, the lift against `<s>`, known flags; the sum of channel and
model scores and its margin to the best; the number of words before; the context's total
probability of a word the model does not know. A word the model does not know carries no
word-level model evidence (its known flag is 0 and its model inputs are missing), and every
relative model input compares known words only, so an unknown candidate never moves a known
candidate's inputs. The channel's forward pass prunes a partial path only against paths that have
read the same letters and written the same part of the word; the unpruned sum is kept as a test
oracle. Personal learning enters
through the model probability itself (5.2), not as a separate input, because no training data
exists for a separate one. Excluded: the lab's character and word n-grams, synthetic touch
features, and every feature computed from hand-written phonetic keys (`sounds_same`,
`sounds_near`, `skel_sim`, `vowel_dist`). No source-name feature.

### 7.3 Model and training

A listwise ranker (small boosted trees or a regularized linear model, the smaller if it matches)
over the literal and the alternatives, trained on features written by the engine itself, with the
committed text as context (out-of-fold rollouts for synthetic noise).

The probability returned with each candidate means: the probability that it is the intended
reading, given the input and the context, with "none of the candidates" as an explicit outcome (a
null candidate in the listwise model), calibrated on engine replay disjoint from training and
checked on held-out rows including unknown words and rows where the intended word is missing from
the pool. It is not a probability that replacing the user's text is safe, and the engine gives it no
replacement meaning. The ranker artifact is bound to its feature version, the generator and
lexicon fingerprints and the model fingerprint; on a mismatch the engine returns the generator's
order without probabilities (I4).

The artifact (`OBRANK01`, `src/rank/ranker.rs`) holds the trees with split thresholds rounded down
to f32 (inputs are f32, so every split decides as in training) and leaves as the trainer's doubles
summed in tree order, so the engine's scores equal the trainer's bit for bit;
`obadh-rank-pack --check` verifies that against golden scores written at export. The loader checks
sizes, checksum, forward-only links (evaluation always ends) and calibration values.

Calibration is a temperature softmax over the items and "none of these", whose score is a bias plus
weights on inputs that describe the query (item count, Roman length, whether the literal is a
lexicon word, words of context, the context's unknown-word probability), read from the first item.
It was compared, fitted on the calibration part and measured on the selection part, with a
constant "none" score and a two-part form (a logistic probability that the intended word is among
the items, from the scores and item aggregates, times a softmax). NLL: linear 0.414, constant
0.420, two-part 0.410; paired over sentences, linear beats constant by 0.005 [0.004, 0.007] and
two-part beats linear by 0.004 [0.003, 0.006]. On "none", linear is the best calibrated overall
(ECE 0.003 against 0.005; predicted 10.7% where 10.8% happened when the literal is not a lexicon
word, 2.0% for 2.1% when it is; the constant form said 9.1% and 3.0%), while two-part is better
when the literal is not a lexicon word (ECE 0.007 against 0.011). So two-part wins held-out NLL and the
slice where the literal is not a lexicon word, and linear wins the aggregate calibration of "none".
Linear is kept for 1.0 because nothing acts on the probabilities yet: the order of the items is the
same under every form, which makes the choice low-impact today rather than showing that linear's
probabilities are better. A consumer that uses a "none" cutoff or acts on a probability must first
state its loss and reliability at its operating point, with two-part as the leading comparator.
Linear's "none" reads only the five query inputs, and the format enforces that.

### 7.4 Measurement

On dev for choices, once on the frozen test for the report, with raw counts and paired confidence
intervals clustered by source sentence or conversation:

- what the bar shows, as the headline: the literal is always visible, so "top k" is the literal
  plus the first k-1 alternatives; k=2 is the iPhone bar with an emoji slot, k=3 the iPhone bar
  without one, k=5 desktop and iPad;
- raw ranking over the same eligible pool, the literal competing once and an absent intended word
  counted as a miss: top-1, top-2, top-5, mean reciprocal rank, and the pool ceiling beside them; split into words whose literal is already correct and words that need a
  correction, so keeping valid words cannot hide a ranking regression; the pool frozen when the
  ranker is measured alone;
- what the bar actually shows, after filtering, pinning of the literal and of a commit target,
  truncation and reserved slots, reported separately from the raw ranking;
- the contextual gain: bar top 2, 3 and 5 by the number of words committed before the word in
  its sentence (0, 1, 2 to 3, 4 to 7, 8 or more), for all words and for words that need a
  correction, with the committed text rebuilt as the app would have committed it (and, as a
  ceiling, with every earlier word correct), against the same ranker without the model;
- unperturbed human romanizations separately from synthetic keystroke noise (c6, s6, s9), with
  sentences shared across noise variants grouped;
- for any app that considers feeding the learned order to its gate: a paired replay of the app's
  actual path, old order against new, reporting new changes, lost fixes, breakage per initially
  correct literal, wrong substitutions per 1,000 commits and per accepted change, and acceptance
  rate;
- real typing: the owner and one or two more people type prompted sentences in a test build;
  reported as an integration check with its size stated, not as a population-level result.

Dialect and casual spellings need no special treatment: a standard form is a ranked candidate like
any other, and nothing changes in the text unless the app decides so.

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
4. Acceptance against the CPU reference is by final outcomes, with tolerances declared before
   measuring: agreement of the visible suggestion order and of the top two correction candidates,
   and of what each app's gate would insert, with every flip examined. On failure the session
   replays the same committed prefix on the CPU, so a cache never mixes backends. No key waits for
   an optional backend.

Measured so far (M3 Max, Python harness): Rust int8 CPU 1.08 ms per word and 13 ms load; Core ML
on the Neural Engine 1.16 ms per word with about 3 s compile-load per new process. A float16 Core ML
trunk adds about 26 MB to a keyboard measuring 44 to 51 MB, so a smaller-precision trunk is the
likely requirement.

## 10. C ABI v4

A clean break (owner, 2026-12-09): every 0.x function goes (autosuggest, the autocorrect handle,
the neural probe); the deterministic transliteration call stays for callers that send escapes on
purpose. Kept conventions: UTF-8 in, packed little-endian records out, snprintf-style sizing with
documented maximum output sizes so a client allocates once.

```c
typedef struct ObadhModel    ObadhModel;     /* immutable, thread-safe; optional ranker inside */
typedef struct ObadhPersonal ObadhPersonal;  /* the user's store */
typedef struct ObadhSession  ObadhSession;   /* one thread at a time */
/* uint32_t *status: optional (may be NULL) on every call below that has it. */

ObadhModel    *obadh_model_open(const uint8_t *dir, size_t len,       /* every artifact */
                                uint32_t *status, uint32_t *parts);
void           obadh_model_free(ObadhModel *m);
uint64_t       obadh_model_fingerprint(const ObadhModel *m);
size_t         obadh_model_detailed(const ObadhModel *m, const uint8_t *keys, size_t klen,
                                    uint32_t limit, uint8_t *out, size_t cap,
                                    uint32_t *status);                         /* app gates */
size_t         obadh_model_alternatives(const ObadhModel *m, const uint8_t *word, size_t wlen,
                                        uint32_t limit, uint8_t *out, size_t cap);
uint64_t       obadh_model_frequency(const ObadhModel *m, const uint8_t *word, size_t wlen);

ObadhPersonal *obadh_personal_new(void);
void           obadh_personal_free(ObadhPersonal *p);
uint32_t       obadh_personal_import(ObadhPersonal *p, const uint8_t *bytes, size_t len,
                                     uint64_t clear_marker, uint64_t now_seconds);
size_t         obadh_personal_export(const ObadhPersonal *p, uint8_t *out, size_t cap);
uint64_t       obadh_personal_generation(const ObadhPersonal *p);
void           obadh_personal_clear(ObadhPersonal *p, uint64_t generation);
uint64_t       obadh_personal_learn(ObadhPersonal *p, const ObadhModel *m,
                                    const uint8_t *committed, size_t clen,
                                    const uint8_t *word, size_t wlen, uint32_t event,
                                    uint64_t now_seconds, uint32_t *status);  /* a receipt */
uint32_t       obadh_personal_unlearn(ObadhPersonal *p, uint64_t receipt);
uint32_t       obadh_personal_restore_protection(ObadhPersonal *p, const uint8_t *word, size_t wlen,
                                                 double score, uint64_t updated_seconds,
                                                 uint64_t now_seconds);
uint32_t       obadh_personal_is_protected(const ObadhPersonal *p, const uint8_t *word, size_t wlen,
                                           uint64_t now_seconds);

ObadhSession  *obadh_session_new(const ObadhModel *m, ObadhPersonal *p);   /* p may be NULL */
void           obadh_session_free(ObadhSession *s);
uint32_t       obadh_session_sync(ObadhSession *s, const uint8_t *committed, size_t len);
size_t         obadh_transliterate_keys(const uint8_t *keys, size_t klen,
                                        uint8_t *out, size_t cap, uint32_t *status);
size_t         obadh_session_suggest(ObadhSession *s, const uint8_t *committed, size_t clen,
                                     const uint8_t *keys, size_t klen, uint32_t limit,
                                     uint64_t now_seconds, uint8_t *out, size_t cap,
                                     uint32_t *status);
size_t         obadh_session_score(ObadhSession *s, const uint8_t *committed, size_t clen,
                                   const uint8_t *words, size_t wlen, uint8_t *out, size_t cap,
                                   uint32_t *status);
size_t         obadh_session_rank(ObadhSession *s, const uint8_t *committed, size_t clen,
                                  const uint8_t *keys, size_t klen, uint64_t now_seconds,
                                  uint32_t mode, uint32_t gate_limit,
                                  uint8_t *out, size_t cap, uint32_t *status);
```

- `rank` returns every candidate once in the learned order, the literal flagged, each with its
  provenance record, its index in the generator's original order, and the probability of 7.3
  (absent when the model did not contribute, I4), plus the probability of "none of these".
- Status codes are one shared enum. Every function accepts NULL handles and returns its documented
  empty result. Panics are caught at the native boundary, and the code is fuzzed to have none,
  because the web build aborts on panic. The web build exposes the same operations through
  `wasm-bindgen`.

### 10.1 Details (revision 4.3)

Owner, 2026-12-09: no backward compatibility; the best design for accuracy and efficiency, and the
apps take a major release. Revision 4.3 therefore folds the generator into the model handle.

**One handle for every artifact.** `obadh_model_open(dir, dir_len, &status, &parts)` opens a
directory of fixed names: `bn.fst` (lexicon, required), `en_bn_loanwords.fst`, `translit.bin`,
`obadh-lm.obnlm`, `ranker.obrank` (each optional). The handle holds the generator and, when
present, obadh-lm and the ranker; the ranker's whole binding (model, transliteration, lexicon,
loanwords, feature version) is checked once at open against the files actually opened, so a
mismatch cannot arise later. A non-null handle always belongs to the caller; `status` says why a
null handle was returned (lexicon missing or invalid); `parts` is a bit set of what loaded and a
ranker outcome (loaded, not supplied, unreadable, invalid, bound to other files). A missing or
mismatched optional part is never fatal: next words need obadh-lm, ranking falls back without the
ranker (below). The web build opens the same files from bytes through the same Rust code. The
`ObadhAutocorrect` handle and its per-call binding check are gone; `rank`, `learn` and the
generator's own detailed list (for the apps' existing auto-insert gate) take the model handle.

**Packaging.** Native clients pass a versioned directory of fixed names (explicit paths or buffers
sit below it, for tools and tests); the web passes the same named byte inputs; both reach one Rust
loader. An app bundles its directory read-only, or for downloads stages a new versioned directory,
validates it (open succeeds and `parts` has the intended components), and switches one
current-generation reference atomically; open resolves that reference once and reads every file
from it; sessions keep the handle they opened; old directories are removed only after their
readers are gone. A new obadh-lm ships with the ranker trained on it, or with none (then
ranking falls back), never with a stale one. The web assembles one generation from a manifest of
versioned URLs. `obadh_model_fingerprint` identifies the whole opened set: a hash of every part's
fingerprint and the `parts` mask, not the bytes of one file. Diagnostics report every optional part
that was missing or invalid, because a fallback changes what the generator offers and therefore
what the apps' gates see.

**Ownership and threads.** A session retains its model (shared ownership) and borrows its
personal store: the store must outlive every session attached to it, and learn, unlearn, import,
clear, export and free must not run concurrently with those sessions (the app's keyboard queue).
Import replaces the store only when parsing succeeds, including the deliberate result that a
snapshot older than the clear marker gives an empty store; every path reports a status.

**One raw-key preparation path.** Every v4 call that reads typing takes the Roman keys as typed.
The engine prepares them once: the escaped input (today the khanda-ta escape, `t` or `T` followed
by a single lower-case `q`, whose `q` becomes two backticks; `tqq` and `Q` are unchanged) goes to
the literal and the generator; the raw keys go to the Roman-length input and to the
transliteration channel. The deterministic preview (`obadh_transliterate_keys`, sessionless, so it
works before a model is open) uses the same path, so the marked text and the literal `rank` returns
cannot disagree. iOS, Android
(`RomanInputRules.kt`) and macOS (`CompositionSession.swift`) move their preview and ranking to
it together; the low-level transliterate call keeps its contract for callers that send escapes on
purpose. Composition behaviour stays in the apps: emoticons, literal mode, the single-quote
preview, fragment and resume exclusions, exact-loanword commits, Roman numeric alternatives,
deletion units. The web's Bangla normalization output is never fed back as Roman keys. Tests:
`t`/`T` plus a single `q`, `qq` precedence, `Q`, matches inside a word, already escaped input,
punctuation.

**The query `rank` builds is the measured one**, from one Rust builder shared by the C ABI, the
web build and `obadh-rank-features`: the literal (the default engine's transliteration of the
escaped input) and its lexicon frequency; the generator's detailed list at response depth 8 (its
internal search budget stays 24), engine channels only; the transliteration channel if loaded;
proposals at the engine defaults. The ranker's feature version is bound to that generator profile
and those proposal defaults. At most 1 + 8 + the proposal keep items before duplicates are
removed; the literal is item 0 in the builder's input order (the response is best first and marks
the literal by its flag); on a duplicate, the first generator occurrence keeps its
provenance. Fallback (no ranker, or a binding mismatch): no proposals; the literal and the
generator's alternatives in its order, with their original indices, no probabilities, status ok,
and a flag that says which fallback, so callers decode it as usual. An empty ranking on a usable query is a separate outcome. Until an
adoption replay clears it, apps keep sourcing auto-insert from their existing detailed query and
gate (12.3).

**Time and membership.** `suggest` and `rank` take `now_seconds` from the query snapshot (personal
evidence decays with it). `obadh_personal_learn` takes the model handle too, so the engine looks
up lexicon membership itself; with a null handle membership is unknown and the weak protection of
non-lexicon typed literals is skipped (ranking evidence, explicit keep and undo still work).

**Inputs and bounds.** Spans are `(ptr, len)`; NULL with length 0 is the empty string, NULL with a
non-zero length is an invalid argument. Preedit: at most 64 Unicode scalar values and 256 bytes.
Committed text is the text before the cursor; the engine reads at most its last 4096 bytes (the
model reads only the last sentence window, far shorter). When it cuts: a start inside a UTF-8
sequence moves to the next character; a start right after whitespace keeps the first word (the
cut fell on a real boundary); otherwise the text up to and including the first whitespace is
dropped, so no word is cut and no boundary is invented; a tail with no whitespace is one partial
token and gives an empty context. Sync, suggest, score, rank, and learn's previous-word lookup all
use this same effective start, so learning and querying see the same previous word. `score` takes
the words as a count-prefixed string list: at most 64 words of at most 256 bytes each and 16 KiB
of word bytes in all (at most 16,644 bytes with the count and length prefixes), consumed exactly.
Anything else returns the empty result with a status. Fixtures cover each boundary, including a
clipped tail with sentence punctuation.

**Results.** Every new entry point returns the bytes needed (`size_t`, including for a sizing call
with a short or null buffer, which writes nothing) and takes an optional `uint32_t *status`.
Records are little-endian, floats IEEE 754 binary32, strings `[u32 byte_len][utf8]`, and a clean
empty result is `[u32 0]` (plus the fixed header where a record has one).
- `transliterate_keys`: the literal as raw UTF-8 (no framing); a clean empty result is zero bytes.
- `model_detailed`: the generator's corrections in its own order, cut to the caller's `limit` after
  generation (as the 0.x call did), with provenance as in `rank`; the apps' gates read this list,
  including exact loanwords, at the limit they use today.
- `model_alternatives`: other spellings for a committed Bangla word (the re-correction menu iOS and
  Android show for the word at the cursor), lexicon only, as a string list.
- `suggest`: `[u32 count]`, then per entry `[str text][u8 flags][f32 score]`. Flags bit 0: personal
  evidence supplied score (Q > 0); bit 1: the model's list offered it. `score` orders the list
  (5.2) and is not a probability. `limit` is clamped to 8. An empty preedit gives next words (6.1);
  a non-empty one returns status "unsupported" and `[u32 0]` until 6.2 ships, and apps fall back.
- `rank` is the one call per keystroke while a word is typed: the ranked display list plus, when
  the caller asks with `GATE` in `mode`, the generator's original list at the caller's `gate_limit`,
  appended as a second section, computed from the same generation (before contextual filtering,
  deduplication or proposals), so the gate needs no second call. Next words stay a separate call
  at the commit boundary; `score` stays separate for swipe and batches. Layout of the first section:
  `[u32 count][u32 flags][f32 none]`, then per item `[str text][u8 item_flags]
  [u32 generator_index][u8 source][u16 edit_cost][u16 roman_repair_cost][u64 frequency]
  [u16 confidence][f32 probability]`, best first. Flags bit 0: probabilities present; bit 1:
  ranker bound to other files; bit 2: no ranker; bit 3: no obadh-lm. item_flags bit 0: the literal; bit
  1: proposed by the model. Sentinels: `generator_index` `0xFFFFFFFF`, then `0xFF` / `0` /
  `0xFFFF` / `0` / `0xFFFF` for an item the generator did not offer. Without probabilities,
  `none` and every `probability` are 0.
- `score`: `[u32 count]`, then per word in the order given `[f32 log_probability][u8 flags]`. Flags
  bit 0: in the model's vocabulary (else the value is the unknown-word estimate); bit 1: the safety
  list holds it after the context (the value is still the model's). Without a model: status "no
  model" and `[u32 0]`, never zeros that look like scores.

**Status** (one enum): 0 ok, 1 null handle, 2 invalid argument, 3 invalid UTF-8, 4 malformed
packed input, 5 input too long, 6 unsupported mode, 7 no model, 8 unreadable file, 9 invalid
artifact, 10 ranker bound to other files, 11 personal store from a newer engine, 12 personal
store corrupt, 13 personal store newer than the clear marker, 14 personal store too large, 15
unknown event code, 16 unknown receipt, 17 not supplied. `parts`: bit 0 loanwords, bit 1
transliteration, bit 2 obadh-lm, bit 3 ranker loaded; bits 8 to 15 the ranker's outcome in the
same enum (0 loaded, 17 not supplied, 8, 9 or 10).

**Equivalence.** Beside the shared builder, frozen fixtures from the existing harness (literal
bytes and frequency, ordered candidates with provenance, selected proposals, input f32 bits) on
the same artifacts and committed text, so shared code cannot drift and still agree with itself;
plus fallback (no ranker, generator mismatch), empty and short-buffer fixtures, and cold and warm
checks once warm ranking lands. `obadh_abi_version` becomes 4; the 0.x `obadh_autosuggest_*` and
`obadh_neural_*` probe functions are removed with the n-gram code.

## 11. Acceptance tests

Engine phase (before any app adopts 1.0):

1. Tokenizer parity with the training code (done).
2. Determinism: incremental against fresh sessions over random edit scripts (done for scoring and
   next words; extended to every feature), including 63/64 and 95/96 word sentences.
3. Golden vectors: model outputs (done), decision features and decisions written by the engine and
   reproduced by the lab, personal-store round trips, protection migration.
4. Correction ranking through the engine: the measurements of 7.4 on dev and the frozen test,
   against the current order on the same candidates.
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

11. Budgets on the oldest supported device per event class: letter p99 at most 8 ms; space (rank,
    learn, next words) p99 at most 16 ms; sync after a cursor move finishes before the next key at
    10 keys per second; cold open at most 150 ms on CPU; footprint growth at most 20 MB.
12. A host matrix for the committed text before the cursor, including field starts and the word
    after a newline, a danda and a full stop.
13. Learning and clearing across app and keyboard, Full Access on and off, locked device.

## 12. Rollout

1. Engine phase: section 11.1 to 11.10. Then obadh-lm is published with its correction ranking
   measured through the engine, and `models.lock` pins its revision.
2. iOS, then macOS (decision and while-typing suggestions only; context from `IMKTextInput`, none if
   the client gives none), then Android (`getTextBeforeCursor(512)`, `modelsReady` decoupled, after
   its Play gate), then the web playground (every feature; model in the Cache API with its SHA-256
   checked; personal bytes in IndexedDB).
3. Each app keeps its own auto-replace gate on the original order; the bar shows the learned order.
   Moving a gate to the learned order is a separate per-app change that needs its replay (7.4).
4. 0.x n-gram code is deleted from the engine in 1.0.

## 13. Decisions

Owner, 2026-12-09: no 0.x snapshot migration (protected words are migrated); no next-word list on
macOS; the web gets every feature; publish obadh-lm after the engine's ranking is measured; no
hand-written linguistic rules; accuracy for the whole language, not for test cases; the engine
ranks and never replaces text, the apps decide, and the target is top-two accuracy; the owner and
one or two more people do the real-typing check.

Design choices discussed with Codex are recorded in appendix B.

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
  helping; the keep head was to train on every proposed change with help, harm and neither
  (superseded by revision 4: no keep head).
- The fallback is the untouched legacy gate, not a ported gate with a context tie-break, which would
  have been a third unmeasured baseline (superseded by revision 4: the apps keep their gates and
  the engine only ranks).
- Personal learning: interpolation instead of a log-linear bonus, `<unk>` mass not given to learned
  words, prequential fitting on realistic episodes, receipts for undo, one writer (5).
- While typing: the Bangla prefix of the leading candidate loses valid words (k is ক while kh is
  খ); candidates come from Roman-prefix coverage and a fitted score (6.2).
- The "last three words" repetition rule would have blocked না না and ধীরে ধীরে; removed (6.1).
- Dialect standardization needs native-reader evidence before it is automatic (7.4); a default
  replacement of the legacy gate needs prompted typing from several writers (superseded by revision
  4: nothing changes automatically from the engine).
- Features computed from hand-written phonetic keys, including `vowel_dist`, are excluded, and both
  stages are retrained on the allowlist so no excluded rule is carried in indirectly (7.1).
- The accelerator is measured within 1.0 behind an internal seam, after the CPU reference is frozen
  (9), accepted against predeclared tolerances rather than identity.

After revision 3 the owner simplified the scope: the engine ranks and the apps decide. This removed
the keep-or-change head, the `Keep` and `Unavailable` statuses, the dialect review set and the
question of promoting an engine decision to the default. Codex then added: the gates keep the
original order so automatic behaviour is genuinely unchanged, the raw ranking and the visible bar
are measured separately, and the returned probability models "none of these" and carries no
replacement meaning (7.1, 7.3, 7.4).
