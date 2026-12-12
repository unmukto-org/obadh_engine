/*
 * obadh.h: the C ABI of the Obadh engine.
 *
 * Built when the crate is compiled with the `cabi` feature (native targets
 * only). Link the cdylib or staticlib and include this header. Behaviour is
 * specified in section 10 of docs/design/engine-1.0.md.
 *
 * Conventions
 * -----------
 * Handles: ObadhModel holds every artifact, opened together; it is immutable
 *   and may be shared across threads. ObadhPersonal is the user's store.
 *   ObadhSession answers about the text before the cursor for one thread at a
 *   time; it retains its model and borrows its personal store, which must
 *   outlive it and must not change while a call on the session runs.
 *   ObadhEngine is the deterministic transliteration engine. Each handle comes
 *   from its _open or _new and is released by its _free; every call accepts
 *   NULL handles and returns its documented empty result.
 *
 * Inputs: text is UTF-8 in (ptr, len) spans. NULL with len 0 is the empty
 *   string; NULL with a non-zero len is an invalid argument. Keys (the word
 *   being typed, raw as typed): at most 64 Unicode scalars and 256 bytes.
 *   Committed text: the engine reads its last 4096 bytes without cutting a
 *   word.
 *
 * Results (snprintf-style): a call that writes bytes takes an output pointer
 *   and capacity and returns the number of bytes its result needs, copying
 *   only when the buffer is large enough; a sizing call with a short or NULL
 *   buffer writes nothing. Pass a small scratch buffer and call again only when
 *   the result is larger.
 *
 * Status: calls that can fail take an optional uint32_t *status (may be NULL)
 *   and write their empty result on an error. Codes: 0 ok, 1 null handle,
 *   2 invalid argument, 3 invalid UTF-8, 4 malformed packed input, 5 input too
 *   long, 6 unsupported mode, 7 no model, 8 unreadable file, 9 invalid
 *   artifact, 10 ranker bound to other files, 11 personal store from a newer
 *   engine, 12 personal store corrupt, 13 personal store newer than the clear
 *   marker, 14 personal store too large, 15 unknown event code, 16 unknown
 *   receipt, 17 not supplied.
 *
 * Records: little-endian; floats IEEE 754 binary32; a string is
 *   [u32 byte_len][utf8] with no delimiter, so any text survives; a list is
 *   [u32 count] followed by its records.
 *
 * Panics: none is expected. If engine code panics, the call returns its empty
 *   result instead of unwinding into the caller (needs a build with unwinding
 *   panics, the default).
 */
#ifndef OBADH_H
#define OBADH_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OBADH_ABI_VERSION 4
/* The largest results of obadh_smiley and obadh_model_word_emoji. */
#define OBADH_SMILEY_MAX_BYTES 8
#define OBADH_WORD_EMOJI_MAX_BYTES 770

/* Opaque handles. */
typedef struct ObadhEngine ObadhEngine;
typedef struct ObadhModel ObadhModel;
typedef struct ObadhPersonal ObadhPersonal;
typedef struct ObadhSession ObadhSession;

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

/* ------------------------------------------------------------ model handle */

/* A directory of fixed names: bn.fst (required), en_bn_loanwords.fst,
 * translit.bin, obadh-lm.obnlm, ranker.obrank, bn_emoji.bin. NULL when the
 * lexicon is missing (8) or invalid (9). parts: bit 0 loanwords,
 * 1 transliteration, 2 obadh-lm, 3 ranker, 4 word emoji loaded; bits 8-15 the
 * ranker's outcome (0, 17, 8, 9, 10). The ranker is loaded only when it was
 * trained with exactly these files. */
ObadhModel *obadh_model_open(const uint8_t *dir, size_t dir_len,
                             uint32_t *status, uint32_t *parts);
void obadh_model_free(ObadhModel *model);
/* Identity of the whole opened set; 0 for NULL. */
uint64_t obadh_model_fingerprint(const ObadhModel *model);
/* Part 0 loanwords, 1 transliteration, 2 obadh-lm, 3 ranker, 4 word emoji:
 * its outcome code. */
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
/* The emoji for the words that end text. text ends where its last word ends:
 * the text before the caret when the caret is not inside a word. Of the last
 * three words the longest key wins (three, then two, then one), after
 * normalization (ZWJ and ZWNJ removed, NFC). Horizontal white space separates
 * the words of a phrase and may follow the last one; a line break, punctuation,
 * a symbol or a run that is not a Bangla word ends it. Any length is taken: the
 * last 4096 bytes are read, never a word the window cuts. [u8 words] (the words
 * the key covers, 0 when none matched), [u8 count] (0-3), then per emoji
 * [u8 len][utf8], best first. No match, or no bn_emoji.bin: the empty answer
 * with status 0. */
size_t obadh_model_word_emoji(const ObadhModel *model, const uint8_t *text, size_t text_len,
                              uint8_t *out, size_t cap, uint32_t *status);
/* Is this whole token, as typed, a smiley, and does a longer smiley start
 * with it? [u8 flags] (bit 0 exact, bit 1 longer), [u8 len], then the emoji
 * when exact. mode 0 strict; 1 a Bangla digit also matches the ASCII digit in
 * its place; other modes give status 6. Case-sensitive, no trimming. Needs no
 * model. */
size_t obadh_smiley(const uint8_t *keys, size_t keys_len, uint32_t mode,
                    uint8_t *out, size_t cap, uint32_t *status);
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
