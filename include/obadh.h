/*
 * obadh.h: stable C ABI for the Obadh transliteration engine.
 *
 * Built when the crate is compiled with the `cabi` feature (native targets only).
 * Link the resulting cdylib/staticlib and include this header.
 *
 * This header is the authoritative *signature*; the project README is the
 * authoritative *behavior*: the linguistic rules, per-function semantics, and a
 * copy-ready client-side auto-insert policy built on suggest_detailed +
 * word_frequency. See its "C ABI", "Autocorrect", and "Autosuggest" sections:
 *   https://github.com/nsssayom/obadh_engine#c-abi
 *
 * Conventions
 * -----------
 * Sizing (snprintf-style): every function that writes bytes takes an output
 *   pointer and capacity and returns the number of bytes the result needs. It
 *   copies only when the buffer is large enough. Pass a small stack scratch;
 *   reallocate and call again only if the return exceeds the capacity.
 *
 * String lists (count + length-prefixed records, no delimiter): a list is packed
 *   into one buffer as little-endian [uint32 count] followed by `count` records
 *   of [uint32 byte_len][utf8 bytes]. No in-band separator: a candidate may
 *   contain any bytes, and an empty string is faithful.
 *
 * Handles: opaque pointers from *_open / *_new, released by the matching *_free.
 *   Do not use a handle after freeing it, and do not use one handle from multiple
 *   threads at once (no internal locking; the caller owns synchronization).
 *
 * UTF-8: inputs are (ptr, len) UTF-8 spans. Invalid UTF-8 makes the call a no-op
 *   (returns 0 / false / null). A zero length is the empty string.
 *
 * Panics: none is expected. If engine code panics, the call returns 0 / false /
 *   null instead of unwinding into the caller. This needs a build with
 *   unwinding panics (the default).
 *
 * The ABI version (obadh_abi_version) is independent of the crate's semver:
 * additive symbols do not bump it.
 */
#ifndef OBADH_H
#define OBADH_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OBADH_ABI_VERSION 3

/* Opaque handles. */
typedef struct ObadhEngine ObadhEngine;
typedef struct ObadhAutocorrect ObadhAutocorrect;
typedef struct ObadhAutosuggest ObadhAutosuggest;
typedef struct ObadhNeural ObadhNeural;

/* ----------------------------------------------------------------- version */

uint32_t obadh_abi_version(void);
size_t   obadh_engine_version(uint8_t *out, size_t cap);

/* ------------------------------------------------------ deterministic engine */

ObadhEngine *obadh_engine_new(void);
void         obadh_engine_free(ObadhEngine *engine);

size_t obadh_transliterate(const ObadhEngine *engine,
                           const uint8_t *input, size_t input_len,
                           uint8_t *out, size_t cap);
size_t obadh_transliterate_lenient(const ObadhEngine *engine,
                                   const uint8_t *input, size_t input_len,
                                   uint8_t *out, size_t cap);

/* ----------------------------------------------------------------- autocorrect */

/* Open from a bn.fst path and an optional loanword FST path (length 0 to omit).
 * Returns NULL on failure, including a file that fails its checksum. The check
 * reads the whole lexicon once. */
ObadhAutocorrect *obadh_autocorrect_open(const uint8_t *fst_path, size_t fst_path_len,
                                         const uint8_t *loanword_path, size_t loanword_path_len);
void              obadh_autocorrect_free(ObadhAutocorrect *autocorrect);

/* Content fingerprint of the loaded lexicon FST (crate <-> artifact check). */
uint64_t obadh_autocorrect_fingerprint(const ObadhAutocorrect *autocorrect);

/* Load the learned transliteration channel (translit.bin). Afterwards the
 * active-word calls rank its words first, with source 12 and a confidence.
 * Returns false and leaves the handle unchanged on failure; loading again
 * replaces the model. */
bool     obadh_autocorrect_load_transliteration(ObadhAutocorrect *autocorrect,
                                                const uint8_t *path, size_t path_len);
/* Fingerprint of the loaded transliteration artifact, 0 when none is loaded. */
uint64_t obadh_autocorrect_transliteration_fingerprint(const ObadhAutocorrect *autocorrect);

/* Lexicon frequency of `word`: the stored count, on the same scale as
 * suggest_detailed's per-candidate `frequency` (one table). 0 if `word` is not an
 * exact entry (or on invalid input), so presence is `> 0`. This is the baseline
 * signal for a client auto-insert gate's frequency-ratio override; it subsumes a
 * plain membership check. No entry is stored with frequency 0. */
uint64_t obadh_autocorrect_word_frequency(const ObadhAutocorrect *autocorrect,
                                          const uint8_t *word, size_t word_len);

/* Ranked corrections for `roman` with full provenance, as a packed record list:
 *   [uint32 count]
 *     per candidate:
 *       [uint32 text_len][text utf8]
 *       [uint8  source]              // FstCandidateSource code, frozen/append-only:
 *                                    //  0 exact  1 edit_distance  2 diacritic_edit
 *                                    //  3 orthographic_vowel_length  4 prefix_completion
 *                                    //  5 stem_suffix_completion  6 skeleton_vowel_drop
 *                                    //  7 consonant_confusion  8 roman_repair_exact
 *                                    //  9 english_loanword_exact  10 english_loanword_fuzzy
 *                                    // 11 emoticon_exact (opt-in conversion only)
 *                                    // 12 transliteration (learned channel)
 *                                    // treat an UNKNOWN code as not-auto-replaceable.
 *       [uint16 edit_cost]           // Bangla-side edit distance
 *       [uint16 roman_repair_cost]   // 0xFFFF = none (native-side edit)
 *       [uint64 frequency]           // lexicon frequency of the candidate word
 *       [uint16 confidence]          // posterior in thousandths (0..1000), 0xFFFF = none
 * The field a client builds its own auto-insert gate on. snprintf-style. */
size_t obadh_autocorrect_suggest_detailed(const ObadhAutocorrect *autocorrect,
                                          const uint8_t *roman, size_t roman_len,
                                          size_t limit, uint8_t *out, size_t cap);

/* Active-typing candidate bar for `roman`: the deterministic baseline first,
 * then corrections. Exact emoticons return the intact literal first, then its
 * emoji. The baseline is always present so the user can keep what they typed
 * even when it is not a lexicon word. Packed string list. */
size_t obadh_compose_suggestions(const ObadhAutocorrect *autocorrect,
                                 const uint8_t *roman, size_t roman_len,
                                 size_t limit, uint8_t *out, size_t cap);

/* Alternative spellings for an already-composed Bengali `word` (a re-correction
 * menu for a committed word). Input is Bengali. Packed string list. */
size_t obadh_autocorrect_word_alternatives(const ObadhAutocorrect *autocorrect,
                                           const uint8_t *word, size_t word_len,
                                           size_t limit, uint8_t *out, size_t cap);

/* ----------------------------------------------------------------- autosuggest */

/* Open from an n-gram artifact path. Returns NULL on failure. */
ObadhAutosuggest *obadh_autosuggest_open(const uint8_t *path, size_t path_len);
void              obadh_autosuggest_free(ObadhAutosuggest *autosuggest);

/* Content fingerprint of the loaded n-gram artifact. */
uint64_t obadh_autosuggest_fingerprint(const ObadhAutosuggest *autosuggest);

/* Commit a token, learning it into the personal overlay. Returns 1 if learned,
 * else 0. */
int32_t obadh_autosuggest_commit(ObadhAutosuggest *autosuggest,
                                 const uint8_t *token, size_t token_len);

/* Next-word suggestions for the current session context as a packed string list.
 * Merges the personal overlay's learned words with the model's. */
size_t obadh_autosuggest_suggest(ObadhAutosuggest *autosuggest, size_t limit,
                                 uint8_t *out, size_t cap);

/* Stateless next-word suggestions for an explicit Bengali `context` string.
 * Model-only: does not use or update the session's learned state. */
size_t obadh_autosuggest_suggest_for_context(const ObadhAutosuggest *autosuggest,
                                             const uint8_t *context, size_t context_len,
                                             size_t limit, uint8_t *out, size_t cap);

/* How likely each of the caller's own candidate words is after an explicit
 * Bengali `context` string. `candidates` is a packed string list (the framing
 * string lists are returned in: [u32 count] then [u32 byte_len][utf8] each) of
 * at most 256 words. The answer is [u32 count] and one 10-byte record per
 * candidate, in order, little-endian:
 *   [u32 cost][u32 unigram_cost][u8 order][u8 flags]
 * order 1..4: the longest n-gram listing the word after the context (1 is the
 *   unigram list); cost is -ln P(word | context) * 2048.
 * order 0: listed nowhere; cost is only the price of backing off from the
 *   context rows that matched. Add your own estimate of the unigram cost.
 * unigram_cost: the word's cost with no context, 0xFFFFFFFF when unlisted.
 * flags: bit 0 in the model's vocabulary, bit 1 on the suggestion safety list
 *   (alone or after the context's last word; then always order 0).
 * Model-only and stateless. Returns 0 on malformed input or when the artifact
 * predates V4 and so stores no scaled costs, even for an empty list. */
size_t obadh_autosuggest_score_candidates(const ObadhAutosuggest *autosuggest,
                                          const uint8_t *context, size_t context_len,
                                          const uint8_t *candidates, size_t candidates_len,
                                          uint8_t *out, size_t cap);

void obadh_autosuggest_clear_session(ObadhAutosuggest *autosuggest);
void obadh_autosuggest_clear_personal(ObadhAutosuggest *autosuggest);

/* Export/import the personal overlay snapshot. Export is snprintf-style; import
 * returns 1 on success, else 0. */
size_t  obadh_autosuggest_export_personal(const ObadhAutosuggest *autosuggest,
                                          uint8_t *out, size_t cap);
int32_t obadh_autosuggest_import_personal(ObadhAutosuggest *autosuggest,
                                          const uint8_t *input, size_t input_len);

/* ---- Neural word LM (OBNEURALLM_V1) ----------------------------------------
 * One handle holds the memory-mapped model and the running sentence. Open
 * returns null on failure; a new handle starts at the sentence start. */
ObadhNeural *obadh_neural_open(const uint8_t *path, size_t path_len);
void         obadh_neural_free(ObadhNeural *neural);

/* Start a new sentence. */
void obadh_neural_reset(ObadhNeural *neural);

/* Append one committed Bengali word. Returns 1 when the model knows the word,
 * 0 otherwise (it then enters as <unk>). */
uint32_t obadh_neural_push(ObadhNeural *neural, const uint8_t *word, size_t word_len);

/* Score candidate next words (packed string list, at most 256). The answer is
 * [u32 count] then per candidate, in order: [f32 ln P(word | sentence)][u8 known].
 * snprintf-style. */
size_t obadh_neural_score(ObadhNeural *neural,
                          const uint8_t *candidates, size_t candidates_len,
                          uint8_t *out, size_t cap);

/* The k (at most 32) most likely next words, most likely first, as a packed
 * string list. snprintf-style. */
size_t obadh_neural_next(const ObadhNeural *neural, uint32_t k, uint8_t *out, size_t cap);


/* ------------------------------------------------------------ model handle
 *
 * Design 10 and 10.1 of docs/design/engine-1.0.md. Every call accepts NULL
 * handles and returns its documented empty result. `status` (optional, may be
 * NULL) receives one shared code: 0 ok, 1 null handle, 2 invalid argument,
 * 3 invalid UTF-8, 4 malformed packed input, 5 input too long, 6 unsupported
 * mode, 7 no model, 8 unreadable file, 9 invalid artifact, 10 ranker bound to
 * other files, 11 personal store from a newer engine, 12 personal store
 * corrupt, 13 personal store newer than the clear marker, 14 personal store too
 * large, 15 unknown event code, 16 unknown receipt, 17 not supplied.
 *
 * Spans are (ptr, len): NULL with len 0 is the empty string, NULL with a
 * non-zero len is an invalid argument. Keys (the word being typed, raw as
 * typed): at most 64 Unicode scalars and 256 bytes. Committed text: the engine
 * reads its last 4096 bytes without cutting a word. Records are little-endian,
 * floats IEEE 754 binary32, strings [u32 byte_len][utf8].
 *
 * ObadhModel is immutable and may be shared across threads. A session retains
 * its model and borrows its personal store, which must outlive it and must not
 * change while a call on the session runs. One session per thread.
 */

typedef struct ObadhModel ObadhModel;
typedef struct ObadhPersonal ObadhPersonal;
typedef struct ObadhSession ObadhSession;

/* A directory of fixed names: bn.fst (required), en_bn_loanwords.fst,
 * translit.bin, obadh-lm.obnlm, ranker.obrank. NULL when the lexicon is
 * missing (8) or invalid (9). parts: bit 0 loanwords, 1 transliteration,
 * 2 obadh-lm, 3 ranker loaded; bits 8-15 the ranker's outcome (0, 17, 8, 9, 10).
 * The ranker is loaded only when it was trained with exactly these files. */
ObadhModel *obadh_model_open(const uint8_t *dir, size_t dir_len,
                             uint32_t *status, uint32_t *parts);
void obadh_model_free(ObadhModel *model);
/* Identity of the whole opened set; 0 for NULL. */
uint64_t obadh_model_fingerprint(const ObadhModel *model);
/* Part 0 loanwords, 1 transliteration, 2 obadh-lm, 3 ranker: its outcome code. */
uint32_t obadh_model_part_status(const ObadhModel *model, uint32_t part);
/* The generator's corrections in its own order, cut to limit (1-8):
 * [u32 count] then [str text][u8 source][u16 edit_cost]
 * [u16 roman_repair_cost (0xFFFF none)][u64 frequency][u16 confidence (0xFFFF none)]. */
size_t obadh_model_detailed(const ObadhModel *model, const uint8_t *keys, size_t keys_len,
                            uint32_t limit, uint8_t *out, size_t cap, uint32_t *status);
/* Other spellings for a committed Bangla word, as a string list (limit 1-8). */
size_t obadh_model_alternatives(const ObadhModel *model, const uint8_t *word, size_t word_len,
                                uint32_t limit, uint8_t *out, size_t cap);
uint64_t obadh_model_frequency(const ObadhModel *model, const uint8_t *word, size_t word_len);
/* The literal rank returns for these keys, as raw UTF-8; needs no model. */
size_t obadh_transliterate_keys(const uint8_t *keys, size_t keys_len,
                                uint8_t *out, size_t cap, uint32_t *status);

ObadhPersonal *obadh_personal_new(void);
void obadh_personal_free(ObadhPersonal *personal);
uint32_t obadh_personal_import(ObadhPersonal *personal, const uint8_t *bytes, size_t len,
                               uint64_t clear_marker, uint64_t now_seconds);
size_t obadh_personal_export(const ObadhPersonal *personal, uint8_t *out, size_t cap);
uint64_t obadh_personal_generation(const ObadhPersonal *personal);
void obadh_personal_clear(ObadhPersonal *personal, uint64_t generation);
/* event: 0 typed literal, 1 automatic substitution kept, 2 tapped suggestion,
 * 3 explicit keep, 4 undo. Returns a receipt, or 0 when nothing was learned. */
uint64_t obadh_personal_learn(ObadhPersonal *personal, const ObadhModel *model,
                              const uint8_t *committed, size_t committed_len,
                              const uint8_t *word, size_t word_len, uint32_t event,
                              uint64_t now_seconds, uint32_t *status);
uint32_t obadh_personal_unlearn(ObadhPersonal *personal, uint64_t receipt);
uint32_t obadh_personal_restore_protection(ObadhPersonal *personal, const uint8_t *word,
                                           size_t word_len, double score,
                                           uint64_t updated_seconds, uint64_t now_seconds);
uint32_t obadh_personal_is_protected(const ObadhPersonal *personal, const uint8_t *word,
                                     size_t word_len, uint64_t now_seconds);

ObadhSession *obadh_session_new(const ObadhModel *model, ObadhPersonal *personal);
void obadh_session_free(ObadhSession *session);
uint32_t obadh_session_sync(ObadhSession *session, const uint8_t *committed, size_t committed_len);
/* Next words (empty keys): [u32 count] then [str text][u8 flags][f32 score];
 * flags bit 0 personal evidence, bit 1 offered by obadh-lm. limit clamped to 8.
 * Next words only: non-empty keys give status 6 and an empty list. */
size_t obadh_session_suggest(ObadhSession *session, const uint8_t *committed, size_t committed_len,
                             const uint8_t *keys, size_t keys_len, uint32_t limit,
                             uint64_t now_seconds, uint8_t *out, size_t cap, uint32_t *status);
/* words: [u32 count] then [u32 len][utf8] (<= 64 words, <= 256 bytes each,
 * <= 16 KiB in all). Result: [u32 count] then [f32 log_probability][u8 flags]
 * (bit 0 known, bit 1 hidden by the safety list). No model: status 7. */
size_t obadh_session_score(ObadhSession *session, const uint8_t *committed, size_t committed_len,
                           const uint8_t *words, size_t words_len, uint8_t *out, size_t cap,
                           uint32_t *status);
/* [u32 count][u32 flags][f32 none], then per item best first [str text]
 * [u8 item_flags][u32 generator_index][u8 source][u16 edit_cost]
 * [u16 roman_repair_cost][u64 frequency][u16 confidence][f32 probability].
 * flags: bit 0 probabilities, 1 ranker bound to other files, 2 no ranker,
 * 3 no obadh-lm. item_flags: bit 0 literal, 1 proposed by the model. An item
 * the generator did not offer: 0xFFFFFFFF, 0xFF, 0, 0xFFFF, 0, 0xFFFF.
 * mode bit 0 (gate): the generator's original list at gate_limit follows, in
 * the obadh_model_detailed layout. */
size_t obadh_session_rank(ObadhSession *session, const uint8_t *committed, size_t committed_len,
                          const uint8_t *keys, size_t keys_len, uint64_t now_seconds,
                          uint32_t mode, uint32_t gate_limit, uint8_t *out, size_t cap,
                          uint32_t *status);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* OBADH_H */
