//! Stable C ABI for native downstreams (iOS/Android keyboards).
//!
//! Enabled by the `cabi` feature (off by default). Every entry point is
//! `extern "C"` with a versioned, C-friendly contract so the FFI surface is the
//! engine's to evolve rather than being re-derived, subtly differently, in each
//! downstream.
//!
//! # Conventions
//!
//! **Sizing (snprintf-style).** Every function that writes bytes takes an output
//! pointer and capacity and *returns the number of bytes the result needs*. It
//! copies only when the buffer is large enough. A caller passes a small stack
//! scratch, and reallocates and calls again only if the return exceeds the
//! capacity, a single crossing in the common case.
//!
//! **String lists (count + length-prefixed records, no delimiter).** A list is
//! packed into one buffer as little-endian `[u32 count]` followed by `count`
//! records of `[u32 byte_len][utf8 bytes]`. There is no in-band separator, so a
//! candidate may contain any bytes (including a newline) without corrupting the
//! framing, and an empty string is represented faithfully.
//!
//! **Detailed candidate lists (`obadh_autocorrect_suggest_detailed`).** Same
//! `[u32 count]` framing, but each record carries the provenance a client gate
//! needs, all little-endian:
//! `[u32 text_len][text utf8][u8 source][u16 edit_cost][u16 roman_repair_cost][u64 frequency][u16 confidence]`.
//! `source` is [`FstCandidateSource::stable_code`](crate::FstCandidateSource::stable_code)
//! (frozen, append-only); `roman_repair_cost` is `0xFFFF` when the candidate is a
//! native-side edit (no roman repair); `frequency` is the lexicon frequency of
//! the candidate word; `confidence` is the calibrated posterior in thousandths
//! (0 to 1000) from channels that provide one (the transliteration channel), and
//! `0xFFFF` otherwise.
//!
//! **Candidate context scores (`obadh_autosuggest_score_candidates`).** The
//! candidates go in as a string list in the framing above. The answer is
//! `[u32 count]` followed by one 10-byte record per candidate, in the order
//! given, all little-endian: `[u32 cost][u32 unigram_cost][u8 order][u8 flags]`.
//! `cost` is `-ln P(word | context)` multiplied by 2048 when `order` is 1 to 4
//! (the longest n-gram that lists the word after the context; 1 is the unigram
//! list). When `order` is 0 the model lists the word nowhere and `cost` is only
//! the price of backing off from the context rows that matched; the caller
//! adds its own estimate of the word's unigram cost. `unigram_cost` is the
//! word's cost with no context, or `0xFFFFFFFF` when the unigram list does not
//! have it. `flags` bit 0 is set when the word is in the model's vocabulary and
//! bit 1 when the suggestion safety list holds it (alone or after the
//! context's last word); such a word is always `order` 0.
//!
//! **Handles.** Opaque pointers created by `*_open` / `*_new` and released by the
//! matching `*_free`. A handle must not be used after it is freed, and a single
//! handle must not be used from multiple threads concurrently (there is no
//! internal locking; the caller owns synchronization).
//!
//! **UTF-8.** Inputs are `(ptr, len)` UTF-8 byte spans; invalid UTF-8 makes the
//! call a no-op (returns 0 / false / null). A zero length is the empty string.

#![allow(clippy::missing_safety_doc)]

use std::fs::File;
use std::path::Path;
use std::slice;

use crate::api;
use crate::autocorrect::{FstCandidate, TranslitModel};
use crate::autosuggest::{
    AutosuggestContext, AutosuggestContextScore, AutosuggestLm, AutosuggestOptions,
    AutosuggestSession, PersonalAutosuggestConfig, PersonalAutosuggestTextSuggestion,
};
use crate::bundle::{Bundle, Status};
use crate::generator::{self, Bytes, Generator};
use crate::personal::Personal;
use crate::session::Session;
use crate::ObadhEngine;
use std::sync::Arc;

/// Version of this C ABI contract. Bumped when the ABI changes in a way a
/// compiled downstream must notice; independent of the crate's semver so
/// additive symbols do not force downstreams to rebuild.
pub const OBADH_ABI_VERSION: u32 = 3;

// --------------------------------------------------------------- marshalling

/// Run one entry point's body and return `fallback` if it panics.
///
/// A panic that unwinds out of an `extern "C"` function aborts the process,
/// which for a keyboard means the host loses its input method. No panic is
/// expected; this keeps an unforeseen one from being fatal. The handle stays
/// valid afterwards, though a mutating call may have been cut short. Builds
/// with `panic = "abort"` get no protection from it.
fn guard<T>(fallback: T, body: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)).unwrap_or(fallback)
}

/// Borrow a UTF-8 string from a raw `(ptr, len)` span. `None` on invalid UTF-8;
/// a zero length is the empty string (pointer may be null).
unsafe fn input_str<'a>(ptr: *const u8, len: usize) -> Option<&'a str> {
    if len == 0 {
        return Some("");
    }
    if ptr.is_null() {
        return None;
    }
    std::str::from_utf8(slice::from_raw_parts(ptr, len)).ok()
}

/// snprintf-style writer: copy `bytes` into `out`/`cap` only if they fit, and
/// always return the number of bytes needed.
unsafe fn write_bytes(bytes: &[u8], out: *mut u8, cap: usize) -> usize {
    if !out.is_null() && cap >= bytes.len() {
        slice::from_raw_parts_mut(out, cap)[..bytes.len()].copy_from_slice(bytes);
    }
    bytes.len()
}

/// Pack a list of strings into `[u32 count][ (u32 len)(bytes) ... ]` and write it
/// with [`write_bytes`]. Returns the total bytes needed.
unsafe fn write_str_list(items: &[String], out: *mut u8, cap: usize) -> usize {
    let mut packed = Vec::with_capacity(4 + items.iter().map(|s| 4 + s.len()).sum::<usize>());
    packed.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for item in items {
        packed.extend_from_slice(&(item.len() as u32).to_le_bytes());
        packed.extend_from_slice(item.as_bytes());
    }
    write_bytes(&packed, out, cap)
}

/// Pack detailed candidate records (see the module docs) and write them with
/// [`write_bytes`]. `0xFFFF` marks a candidate with no roman repair cost.
unsafe fn write_detailed_list(candidates: &[FstCandidate], out: *mut u8, cap: usize) -> usize {
    let mut packed = Vec::with_capacity(4 + candidates.len() * 23);
    packed.extend_from_slice(&(candidates.len() as u32).to_le_bytes());
    for candidate in candidates {
        packed.extend_from_slice(&(candidate.text.len() as u32).to_le_bytes());
        packed.extend_from_slice(candidate.text.as_bytes());
        packed.push(candidate.source.stable_code());
        packed.extend_from_slice(&candidate.edit_cost.to_le_bytes());
        packed.extend_from_slice(&candidate.roman_repair_cost.unwrap_or(0xFFFF).to_le_bytes());
        packed.extend_from_slice(&candidate.frequency.to_le_bytes());
        packed.extend_from_slice(&candidate.confidence.unwrap_or(0xFFFF).to_le_bytes());
    }
    write_bytes(&packed, out, cap)
}

// -------------------------------------------------------------------- version

/// The C ABI contract version. See [`OBADH_ABI_VERSION`].
#[no_mangle]
pub extern "C" fn obadh_abi_version() -> u32 {
    OBADH_ABI_VERSION
}

/// The crate version string (e.g. `"0.8.0"`), snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_engine_version(out: *mut u8, cap: usize) -> usize {
    write_bytes(env!("CARGO_PKG_VERSION").as_bytes(), out, cap)
}

// ------------------------------------------------------- deterministic engine

/// Create a deterministic transliteration engine handle. Free with
/// [`obadh_engine_free`].
#[no_mangle]
pub extern "C" fn obadh_engine_new() -> *mut ObadhEngine {
    Box::into_raw(Box::new(ObadhEngine::new()))
}

/// Release an engine handle created by [`obadh_engine_new`].
#[no_mangle]
pub unsafe extern "C" fn obadh_engine_free(engine: *mut ObadhEngine) {
    if !engine.is_null() {
        drop(Box::from_raw(engine));
    }
}

/// Transliterate Roman input to Bengali (strict: unsupported input is returned
/// unchanged). snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_transliterate(
    engine: *const ObadhEngine,
    input: *const u8,
    input_len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(engine), Some(input)) = (engine.as_ref(), input_str(input, input_len)) else {
            return 0;
        };
        write_bytes(engine.transliterate(input).as_bytes(), out, cap)
    })
}

/// Transliterate Roman input to Bengali after dropping unsupported characters.
/// snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_transliterate_lenient(
    engine: *const ObadhEngine,
    input: *const u8,
    input_len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(engine), Some(input)) = (engine.as_ref(), input_str(input, input_len)) else {
            return 0;
        };
        write_bytes(engine.transliterate_lenient(input).as_bytes(), out, cap)
    })
}

// ------------------------------------------------------------------ model handle
//
// Design 10 and 10.1. Every function below accepts NULL handles and returns its documented
// empty result; `status` (optional, may be NULL) receives a `bundle::Status` code. Spans are
// `(ptr, len)`: NULL with length 0 is the empty string, NULL with a non-zero length is an invalid
// argument. Results are snprintf-style (the bytes needed, written only when they fit). The
// operations themselves are `crate::api`, shared with the web build.

/// Every artifact the engine reads, opened together; immutable and safe to share across threads.
pub struct ObadhModel {
    bundle: Arc<Bundle>,
}

/// The user's personal store.
pub struct ObadhPersonal {
    store: Personal,
}

/// Answers about the text before the cursor, for one thread at a time. Retains its model; borrows
/// its personal store, which must outlive it and must not be changed while a call on it runs.
pub struct ObadhSession {
    bundle: Arc<Bundle>,
    personal: *mut ObadhPersonal,
    session: Session,
}

unsafe fn set_status(status: *mut u32, s: Status) {
    if !status.is_null() {
        *status = s as u32;
    }
}

unsafe fn span<'a>(ptr: *const u8, len: usize) -> Result<&'a [u8], Status> {
    match (ptr.is_null(), len) {
        (_, 0) => Ok(&[]),
        (true, _) => Err(Status::InvalidArgument),
        (false, _) => Ok(slice::from_raw_parts(ptr, len)),
    }
}

unsafe fn text<'a>(ptr: *const u8, len: usize) -> Result<&'a str, Status> {
    std::str::from_utf8(span(ptr, len)?).map_err(|_| Status::InvalidUtf8)
}

/// Write a result, or the call's empty result on failure, and its status.
unsafe fn reply(
    result: Result<Vec<u8>, Status>,
    empty: &[u8],
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    match result {
        Ok(bytes) => {
            set_status(status, Status::Ok);
            write_bytes(&bytes, out, cap)
        }
        Err(s) => {
            set_status(status, s);
            write_bytes(empty, out, cap)
        }
    }
}

const EMPTY_LIST: [u8; 4] = [0; 4];

/// Open every artifact in `dir` (fixed names: `bn.fst` required; `en_bn_loanwords.fst`,
/// `translit.bin`, `obadh-lm.obnlm`, `ranker.obrank` optional). NULL when the lexicon is missing
/// or invalid (`status` says which). `parts` (optional) receives bit 0 loanwords, 1
/// transliteration, 2 obadh-lm, 3 ranker loaded, bits 8 to 15 the ranker's outcome. Free with
/// [`obadh_model_free`].
#[no_mangle]
pub unsafe extern "C" fn obadh_model_open(
    dir: *const u8,
    dir_len: usize,
    status: *mut u32,
    parts: *mut u32,
) -> *mut ObadhModel {
    guard(std::ptr::null_mut(), || {
        if !parts.is_null() {
            *parts = 0;
        }
        let dir = match text(dir, dir_len) {
            Ok(dir) if !dir.is_empty() => dir,
            Ok(_) => {
                set_status(status, Status::InvalidArgument);
                return std::ptr::null_mut();
            }
            Err(s) => {
                set_status(status, s);
                return std::ptr::null_mut();
            }
        };
        match Bundle::open_dir(Path::new(dir)) {
            Ok(bundle) => {
                set_status(status, Status::Ok);
                if !parts.is_null() {
                    *parts = bundle.parts().mask();
                }
                Box::into_raw(Box::new(ObadhModel {
                    bundle: Arc::new(bundle),
                }))
            }
            Err(s) => {
                set_status(status, s);
                std::ptr::null_mut()
            }
        }
    })
}

/// Release a model handle. Sessions opened on it keep their own reference.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_free(model: *mut ObadhModel) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

/// Identity of the whole opened set (every part's fingerprint and the parts mask); 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_fingerprint(model: *const ObadhModel) -> u64 {
    guard(0, || model.as_ref().map_or(0, |m| m.bundle.fingerprint()))
}

/// What happened to one optional part (0 loanwords, 1 transliteration, 2 obadh-lm, 3 ranker), as
/// a status: 0 loaded, 17 not supplied, 8 unreadable, 9 invalid, 10 (ranker) bound to other
/// files. 1 for a NULL handle, 2 for another part number.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_part_status(model: *const ObadhModel, part: u32) -> u32 {
    guard(Status::NullHandle as u32, || {
        let Some(m) = model.as_ref() else {
            return Status::NullHandle as u32;
        };
        let p = m.bundle.parts();
        (match part {
            0 => p.loanwords,
            1 => p.transliteration,
            2 => p.language_model,
            3 => p.ranker,
            _ => Status::InvalidArgument,
        }) as u32
    })
}

/// The generator's corrections for raw keys, in its own order, cut to `limit` (1 to 8) after
/// generation, as `[u32 count]` then `[str text][u8 source][u16 edit_cost][u16
/// roman_repair_cost][u64 frequency][u16 confidence]`: the list the apps' auto-insert gates read.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_detailed(
    model: *const ObadhModel,
    keys: *const u8,
    keys_len: usize,
    limit: u32,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = (|| {
            let m = model.as_ref().ok_or(Status::NullHandle)?;
            let list = api::detailed(&m.bundle, text(keys, keys_len)?, limit)?;
            Ok(api::pack_detailed(&list))
        })();
        reply(result, &EMPTY_LIST, out, cap, status)
    })
}

/// Other spellings for a committed Bangla word (the re-correction menu), lexicon only, as a
/// string list of at most `limit` (1 to 8).
#[no_mangle]
pub unsafe extern "C" fn obadh_model_alternatives(
    model: *const ObadhModel,
    word: *const u8,
    word_len: usize,
    limit: u32,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let result = (|| {
            let m = model.as_ref().ok_or(Status::NullHandle)?;
            let list = api::alternatives(&m.bundle, text(word, word_len)?, limit)?;
            Ok(api::pack_strings(&list))
        })();
        reply(result, &EMPTY_LIST, out, cap, std::ptr::null_mut())
    })
}

/// The lexicon frequency of a word in host spelling; 0 when it is not a lexicon word.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_frequency(
    model: *const ObadhModel,
    word: *const u8,
    word_len: usize,
) -> u64 {
    guard(0, || match (model.as_ref(), text(word, word_len)) {
        (Some(m), Ok(word)) => m.bundle.generator().frequency(word),
        _ => 0,
    })
}

/// The deterministic preview of raw keys: exactly the literal `rank` returns for them, as raw
/// UTF-8. Needs no model.
#[no_mangle]
pub unsafe extern "C" fn obadh_transliterate_keys(
    keys: *const u8,
    keys_len: usize,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = text(keys, keys_len)
            .and_then(api::transliterate_keys)
            .map(String::into_bytes);
        reply(result, &[], out, cap, status)
    })
}

/// A new, empty personal store with the design's settings. Free with [`obadh_personal_free`].
#[no_mangle]
pub extern "C" fn obadh_personal_new() -> *mut ObadhPersonal {
    guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(ObadhPersonal {
            store: Personal::default(),
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn obadh_personal_free(personal: *mut ObadhPersonal) {
    if !personal.is_null() {
        drop(Box::from_raw(personal));
    }
}

/// Replace the store with a snapshot from [`obadh_personal_export`], only when it parses. Returns
/// a status: 0, 11 newer engine, 12 corrupt, 13 newer than `clear_marker`, 14 too large.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_import(
    personal: *mut ObadhPersonal,
    bytes: *const u8,
    len: usize,
    clear_marker: u64,
    now_seconds: u64,
) -> u32 {
    guard(Status::NullHandle as u32, || {
        let Some(p) = personal.as_mut() else {
            return Status::NullHandle as u32;
        };
        match span(bytes, len) {
            Ok(bytes) => api::import(&mut p.store, bytes, clear_marker, now_seconds) as u32,
            Err(s) => s as u32,
        }
    })
}

/// The store as bytes for [`obadh_personal_import`].
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_export(
    personal: *const ObadhPersonal,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || match personal.as_ref() {
        Some(p) => write_bytes(&p.store.export(), out, cap),
        None => 0,
    })
}

/// The store's generation (advanced by every clear); 0 for NULL.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_generation(personal: *const ObadhPersonal) -> u64 {
    guard(0, || personal.as_ref().map_or(0, |p| p.store.generation()))
}

/// Forget everything and move to `generation` (the app's clear marker).
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_clear(personal: *mut ObadhPersonal, generation: u64) {
    guard((), || {
        if let Some(p) = personal.as_mut() {
            p.store.clear(generation);
        }
    })
}

/// Learn one committed word after `committed` (event codes: 0 typed literal, 1 automatic
/// substitution kept, 2 tapped suggestion, 3 explicit keep, 4 undo). Returns a receipt for
/// [`obadh_personal_unlearn`], or 0 when nothing was learned. `model` supplies lexicon membership;
/// with NULL it is unknown and the weak protection of non-lexicon typed words is skipped.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_learn(
    personal: *mut ObadhPersonal,
    model: *const ObadhModel,
    committed: *const u8,
    committed_len: usize,
    word: *const u8,
    word_len: usize,
    event: u32,
    now_seconds: u64,
    status: *mut u32,
) -> u64 {
    guard(0, || {
        let result = (|| {
            let p = personal.as_mut().ok_or(Status::NullHandle)?;
            api::learn(
                &mut p.store,
                model.as_ref().map(|m| &*m.bundle),
                text(committed, committed_len)?,
                text(word, word_len)?,
                event,
                now_seconds,
            )
        })();
        match result {
            Ok(receipt) => {
                set_status(status, Status::Ok);
                receipt
            }
            Err(s) => {
                set_status(status, s);
                0
            }
        }
    })
}

/// Undo what one learned event still contributes. 0, or 16 for an unknown receipt.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_unlearn(personal: *mut ObadhPersonal, receipt: u64) -> u32 {
    guard(Status::NullHandle as u32, || match personal.as_mut() {
        Some(p) => api::unlearn(&mut p.store, receipt) as u32,
        None => Status::NullHandle as u32,
    })
}

/// Restore a protected word from a stored record (its score as of `updated_seconds`).
/// 0, or 2 when the word or score is not accepted.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_restore_protection(
    personal: *mut ObadhPersonal,
    word: *const u8,
    word_len: usize,
    score: f64,
    updated_seconds: u64,
    now_seconds: u64,
) -> u32 {
    guard(Status::NullHandle as u32, || {
        let Some(p) = personal.as_mut() else {
            return Status::NullHandle as u32;
        };
        match text(word, word_len) {
            Ok(word)
                if p.store
                    .restore_protection(word, score, updated_seconds, now_seconds) =>
            {
                Status::Ok as u32
            }
            Ok(_) => Status::InvalidArgument as u32,
            Err(s) => s as u32,
        }
    })
}

/// 1 when `word` has earned protection from automatic replacement, else 0.
#[no_mangle]
pub unsafe extern "C" fn obadh_personal_is_protected(
    personal: *const ObadhPersonal,
    word: *const u8,
    word_len: usize,
    now_seconds: u64,
) -> u32 {
    guard(0, || match (personal.as_ref(), text(word, word_len)) {
        (Some(p), Ok(word)) => u32::from(p.store.is_protected(word, now_seconds)),
        _ => 0,
    })
}

/// A session on `model`, with an optional personal store (NULL for none). NULL for a NULL model.
/// Free with [`obadh_session_free`].
#[no_mangle]
pub unsafe extern "C" fn obadh_session_new(
    model: *const ObadhModel,
    personal: *mut ObadhPersonal,
) -> *mut ObadhSession {
    guard(std::ptr::null_mut(), || {
        let Some(m) = model.as_ref() else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(ObadhSession {
            session: Session::new(m.bundle.language_model().cloned()),
            bundle: Arc::clone(&m.bundle),
            personal,
        }))
    })
}

#[no_mangle]
pub unsafe extern "C" fn obadh_session_free(session: *mut ObadhSession) {
    if !session.is_null() {
        drop(Box::from_raw(session));
    }
}

/// Bring the model's view up to date with `committed` ahead of the next call (optional: every
/// call syncs itself). 0, or 7 without obadh-lm.
#[no_mangle]
pub unsafe extern "C" fn obadh_session_sync(
    session: *mut ObadhSession,
    committed: *const u8,
    committed_len: usize,
) -> u32 {
    guard(Status::NullHandle as u32, || {
        let Some(s) = session.as_mut() else {
            return Status::NullHandle as u32;
        };
        match text(committed, committed_len) {
            Ok(c) if s.session.sync(api::committed_window(c)) => Status::Ok as u32,
            Ok(_) => Status::NoModel as u32,
            Err(e) => e as u32,
        }
    })
}

/// Next words after `committed` (empty `keys`), best first, at most `limit` (clamped to 8), as
/// `[u32 count]` then `[str text][u8 flags][f32 score]` (flags bit 0 personal evidence, bit 1
/// offered by obadh-lm). Next words only: non-empty `keys` give status 6 and an empty list.
#[no_mangle]
pub unsafe extern "C" fn obadh_session_suggest(
    session: *mut ObadhSession,
    committed: *const u8,
    committed_len: usize,
    keys: *const u8,
    keys_len: usize,
    limit: u32,
    now_seconds: u64,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = (|| {
            let s = session.as_mut().ok_or(Status::NullHandle)?;
            let personal = s.personal.as_ref().map(|p| &p.store);
            let list = api::next_words(
                &mut s.session,
                personal,
                text(committed, committed_len)?,
                text(keys, keys_len)?,
                limit,
                now_seconds,
            )?;
            Ok(api::pack_suggestions(&list))
        })();
        reply(result, &EMPTY_LIST, out, cap, status)
    })
}

/// obadh-lm's log-probability of each word as the next word after `committed`. `words` is
/// `[u32 count]` then `[u32 len][utf8]` per word (at most 64 words of 256 bytes, 16 KiB in all),
/// consumed exactly. Result: `[u32 count]` then `[f32 log_probability][u8 flags]` per word in the
/// order given (bit 0 known to the model, bit 1 hidden by the safety list after the context).
/// Without obadh-lm: status 7 and an empty list.
#[no_mangle]
pub unsafe extern "C" fn obadh_session_score(
    session: *mut ObadhSession,
    committed: *const u8,
    committed_len: usize,
    words: *const u8,
    words_len: usize,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = (|| {
            let s = session.as_mut().ok_or(Status::NullHandle)?;
            let committed = text(committed, committed_len)?;
            let words = api::parse_words(span(words, words_len)?)?;
            Ok(api::pack_scores(&api::score(
                &mut s.session,
                committed,
                &words,
            )?))
        })();
        reply(result, &EMPTY_LIST, out, cap, status)
    })
}

/// Rank the candidates for the word being typed (raw `keys`) after `committed`. Result:
/// `[u32 count][u32 flags][f32 none]`, then per item best first `[str text][u8 item_flags][u32
/// generator_index][u8 source][u16 edit_cost][u16 roman_repair_cost][u64 frequency][u16
/// confidence][f32 probability]`; with `mode` bit 0 (gate), the generator's original list at
/// `gate_limit` follows in the `obadh_model_detailed` layout. See `crate::api` for every flag.
#[no_mangle]
pub unsafe extern "C" fn obadh_session_rank(
    session: *mut ObadhSession,
    committed: *const u8,
    committed_len: usize,
    keys: *const u8,
    keys_len: usize,
    now_seconds: u64,
    mode: u32,
    gate_limit: u32,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let _ = now_seconds; // correction ranking reads no personal evidence (design 5.2)
        let result = (|| {
            let s = session.as_mut().ok_or(Status::NullHandle)?;
            let response = api::rank(
                &s.bundle,
                &mut s.session,
                text(committed, committed_len)?,
                text(keys, keys_len)?,
                mode,
                gate_limit,
            )?;
            Ok(api::pack_rank(&response))
        })();
        reply(result, &api::EMPTY_RANK, out, cap, status)
    })
}

// ------------------------------------------------------------------ autocorrect

/// Active-word autocorrect over the memory-mapped FST lexicon: the shared
/// [`Generator`](crate::generator::Generator), so every build corrects identically.
pub struct ObadhAutocorrect {
    generator: Generator,
}

unsafe fn mmap_file(path: &str) -> Option<memmap2::Mmap> {
    let file = File::open(Path::new(path)).ok()?;
    memmap2::MmapOptions::new().map(&file).ok()
}

/// Open an autocorrect handle from a `bn.fst` path and an optional loanword FST
/// path (pass length 0 to omit). Returns null on failure. Free with
/// [`obadh_autocorrect_free`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_open(
    fst_path: *const u8,
    fst_path_len: usize,
    loanword_path: *const u8,
    loanword_path_len: usize,
) -> *mut ObadhAutocorrect {
    guard(std::ptr::null_mut(), || {
        let Some(fst_path) = input_str(fst_path, fst_path_len) else {
            return std::ptr::null_mut();
        };
        let Some(lexicon) = mmap_file(fst_path) else {
            return std::ptr::null_mut();
        };
        let loanwords = match input_str(loanword_path, loanword_path_len) {
            Some(path) if !path.is_empty() => match std::fs::read(path) {
                Ok(bytes) => Some(bytes),
                Err(_) => return std::ptr::null_mut(),
            },
            Some(_) => None,
            None => return std::ptr::null_mut(),
        };
        match Generator::new(Bytes::new(lexicon), loanwords, None) {
            Ok(generator) => Box::into_raw(Box::new(ObadhAutocorrect { generator })),
            Err(_) => std::ptr::null_mut(),
        }
    })
}

/// Load the learned transliteration channel (`translit.bin`) into an
/// autocorrect handle. Once loaded, the active-word calls rank its words first
/// and mark them with source `12` and a calibrated confidence. Returns false,
/// leaving the handle unchanged, when the file cannot be mapped or is not a
/// valid artifact. Loading again replaces the previous model.
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_load_transliteration(
    autocorrect: *mut ObadhAutocorrect,
    path: *const u8,
    path_len: usize,
) -> bool {
    guard(false, || {
        let (Some(autocorrect), Some(path)) = (autocorrect.as_mut(), input_str(path, path_len))
        else {
            return false;
        };
        let Some(mmap) = mmap_file(path) else {
            return false;
        };
        // A model that fails to load leaves the handle unchanged.
        match TranslitModel::from_data(Bytes::new(mmap)) {
            Ok(_) => {
                let Some(mmap) = mmap_file(path) else {
                    return false;
                };
                autocorrect
                    .generator
                    .set_transliteration(Some(Bytes::new(mmap)))
                    .is_ok()
            }
            Err(_) => false,
        }
    })
}

/// Content fingerprint of the loaded transliteration artifact, or 0 when none
/// is loaded. See [`crate::fingerprint`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_transliteration_fingerprint(
    autocorrect: *const ObadhAutocorrect,
) -> u64 {
    guard(0, || {
        autocorrect
            .as_ref()
            .map_or(0, |a| a.generator.transliteration_fingerprint())
    })
}

/// Release an autocorrect handle.
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_free(autocorrect: *mut ObadhAutocorrect) {
    if !autocorrect.is_null() {
        drop(Box::from_raw(autocorrect));
    }
}

/// Content fingerprint of the loaded lexicon FST, for the crate ↔ artifact
/// compatibility check. See [`crate::fingerprint`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_fingerprint(
    autocorrect: *const ObadhAutocorrect,
) -> u64 {
    guard(0, || match autocorrect.as_ref() {
        Some(autocorrect) => autocorrect.generator.lexicon_fingerprint(),
        None => 0,
    })
}

/// The lexicon frequency of `word`: the stored count, on the same scale as
/// `obadh_autocorrect_suggest_detailed`'s per-candidate `frequency` (both read
/// the one `exact_frequency` table). Returns 0 when `word` is not an exact
/// lexicon entry, or on invalid input; presence is therefore `> 0`.
///
/// This is the baseline-side signal a client auto-insert gate needs: a rare but
/// real baseline (`> 0`) is replaced only when the top correction's `frequency`
/// exceeds it by the client's ratio (`মানুস` 49 → `মানুষ` 95278); a non-word
/// baseline (`0`) takes the frequency-floor path instead. Subsumes the former
/// `is_lexicon_word`: presence is the `> 0` case, so no separate boolean is
/// kept. (No lexicon entry has frequency 0; see the `fst_lexicon` invariant
/// test, so the 0 return is unambiguous.)
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_word_frequency(
    autocorrect: *const ObadhAutocorrect,
    word: *const u8,
    word_len: usize,
) -> u64 {
    guard(0, || {
        let (Some(autocorrect), Some(word)) = (autocorrect.as_ref(), input_str(word, word_len))
        else {
            return 0;
        };
        autocorrect.generator.frequency(word)
    })
}

/// Ranked correction candidates for `roman` with full per-candidate provenance,
/// `{text, source, edit_cost, roman_repair_cost, frequency, confidence}`, as a packed
/// detailed record list (see the module docs). Corrections only; the baseline is
/// not included (use [`obadh_compose_suggestions`] for a baseline-first bar).
/// This is the surface a client builds its own auto-insert gate on. snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_suggest_detailed(
    autocorrect: *const ObadhAutocorrect,
    roman: *const u8,
    roman_len: usize,
    limit: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(autocorrect), Some(roman)) = (autocorrect.as_ref(), input_str(roman, roman_len))
        else {
            return 0;
        };
        let Some(result) = autocorrect.generator.suggest(roman) else {
            return 0;
        };
        let limit = limit.clamp(1, generator::DEPTH);
        let candidates: Vec<FstCandidate> = result.candidates.into_iter().take(limit).collect();
        write_detailed_list(&candidates, out, cap)
    })
}

/// Active-typing candidate bar for `roman`: the deterministic baseline first,
/// then corrections, as a packed string list. The baseline is always present so
/// the user can keep what they typed even when it is not a lexicon word.
/// snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_compose_suggestions(
    autocorrect: *const ObadhAutocorrect,
    roman: *const u8,
    roman_len: usize,
    limit: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(autocorrect), Some(roman)) = (autocorrect.as_ref(), input_str(roman, roman_len))
        else {
            return 0;
        };
        write_str_list(&autocorrect.generator.compose(roman, limit), out, cap)
    })
}

/// Alternative spellings for an already-composed Bengali `word`, as a packed
/// string list: a re-correction menu for a committed word. Input is Bengali.
/// snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_autocorrect_word_alternatives(
    autocorrect: *const ObadhAutocorrect,
    word: *const u8,
    word_len: usize,
    limit: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(autocorrect), Some(word)) = (autocorrect.as_ref(), input_str(word, word_len))
        else {
            return 0;
        };
        write_str_list(&autocorrect.generator.alternatives(word, limit), out, cap)
    })
}

// ------------------------------------------------------------------ autosuggest

/// Next-word autosuggest over committed Bengali, with the on-device personal
/// overlay.
///
/// The session borrows the LM, which this handle also owns. The LM lives in a
/// leaked heap allocation held as a raw pointer, so no `Box` claims unique
/// access while the session's shared borrow is alive. `Drop` ends the session
/// first and then frees the LM.
pub struct ObadhAutosuggest<D: AsRef<[u8]> + 'static = memmap2::Mmap> {
    session: std::mem::ManuallyDrop<AutosuggestSession<'static, D>>,
    lm: std::ptr::NonNull<AutosuggestLm<D>>,
}

impl<D: AsRef<[u8]> + 'static> ObadhAutosuggest<D> {
    fn new(lm: AutosuggestLm<D>) -> Self {
        let lm = std::ptr::NonNull::from(Box::leak(Box::new(lm)));
        // SAFETY: the allocation stays put and is freed only in `Drop`, after
        // the session that borrows it.
        let lm_ref: &'static AutosuggestLm<D> = unsafe { lm.as_ref() };
        let session = AutosuggestSession::with_personal_config(
            lm_ref,
            PersonalAutosuggestConfig::default(),
            AutosuggestOptions { max_candidates: 8 },
        );
        Self {
            session: std::mem::ManuallyDrop::new(session),
            lm,
        }
    }

    fn lm(&self) -> &AutosuggestLm<D> {
        // SAFETY: valid until `Drop`; only shared references are ever made.
        unsafe { self.lm.as_ref() }
    }
}

impl<D: AsRef<[u8]> + 'static> Drop for ObadhAutosuggest<D> {
    fn drop(&mut self) {
        // SAFETY: the session goes first, ending its borrow; the pointer came
        // from `Box::leak` in `new` and is freed exactly once.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.session);
            drop(Box::from_raw(self.lm.as_ptr()));
        }
    }
}

/// Open an autosuggest handle from an n-gram artifact path. Returns null on
/// failure. Free with [`obadh_autosuggest_free`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_open(
    path: *const u8,
    path_len: usize,
) -> *mut ObadhAutosuggest {
    guard(std::ptr::null_mut(), || {
        let Some(path) = input_str(path, path_len) else {
            return std::ptr::null_mut();
        };
        let Ok(lm) = AutosuggestLm::from_path(path) else {
            return std::ptr::null_mut();
        };
        Box::into_raw(Box::new(ObadhAutosuggest::new(lm)))
    })
}

/// Release an autosuggest handle.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_free(autosuggest: *mut ObadhAutosuggest) {
    if !autosuggest.is_null() {
        drop(Box::from_raw(autosuggest));
    }
}

/// Content fingerprint of the loaded n-gram artifact. See [`crate::fingerprint`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_fingerprint(
    autosuggest: *const ObadhAutosuggest,
) -> u64 {
    guard(0, || match autosuggest.as_ref() {
        Some(autosuggest) => autosuggest.lm().artifact_fingerprint(),
        None => 0,
    })
}

/// Commit a token into the session context, learning it into the personal
/// overlay. Returns 1 if the token was learned, 0 otherwise.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_commit(
    autosuggest: *mut ObadhAutosuggest,
    token: *const u8,
    token_len: usize,
) -> i32 {
    guard(0, || {
        let (Some(autosuggest), Some(token)) = (autosuggest.as_mut(), input_str(token, token_len))
        else {
            return 0;
        };
        let learned = autosuggest.session.commit_token(token).unwrap_or(false);
        i32::from(learned)
    })
}

impl<D: AsRef<[u8]> + 'static> ObadhAutosuggest<D> {
    /// Next-word suggestions for the current session context, merging the
    /// personal overlay's learned words with the model's: learned words matching
    /// the current context first, then model candidates, then learned words with
    /// no context, all deduplicated. Without this merge the user's learned
    /// out-of-vocabulary words would never surface.
    fn session_suggestions(&mut self, limit: usize) -> Vec<String> {
        self.session.set_options(AutosuggestOptions {
            max_candidates: limit,
        });
        if self.session.suggest().is_err() {
            return Vec::new();
        }
        self.session.suggest_personal_text();

        let personal = self.session.personal_text_suggestions().to_vec();
        let model: Vec<String> = self
            .session
            .candidates()
            .iter()
            .map(|candidate| candidate.text.to_string())
            .collect();

        let mut values = Vec::with_capacity(limit);
        self.push_personal(&personal, true, limit, &mut values);
        for candidate in model {
            if values.len() >= limit {
                break;
            }
            if !values.contains(&candidate) {
                values.push(candidate);
            }
        }
        self.push_personal(&personal, false, limit, &mut values);
        values
    }

    fn push_personal(
        &self,
        suggestions: &[PersonalAutosuggestTextSuggestion],
        contextual: bool,
        limit: usize,
        values: &mut Vec<String>,
    ) {
        for suggestion in suggestions {
            if values.len() >= limit {
                break;
            }
            if (suggestion.context_len > 0) != contextual {
                continue;
            }
            if let Some(text) = self.session.personal_text_suggestion_text(*suggestion) {
                let text = text.to_string();
                if !values.contains(&text) {
                    values.push(text);
                }
            }
        }
    }

    /// Stateless model suggestions for an explicit context string, without
    /// touching or requiring the session's learned state.
    fn context_suggestions(&self, context: &str, limit: usize) -> Vec<String> {
        match self.lm().suggest_for_text(
            context,
            AutosuggestOptions {
                max_candidates: limit,
            },
        ) {
            Ok(result) => result
                .candidates
                .into_iter()
                .map(|candidate| candidate.text.to_string())
                .take(limit)
                .collect(),
            Err(_) => Vec::new(),
        }
    }
}

/// Next-word suggestions for the current session context, as a packed string
/// list (see the module docs). Merges the personal overlay's learned words with
/// the model's. `limit` caps the count. snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_suggest(
    autosuggest: *mut ObadhAutosuggest,
    limit: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let Some(autosuggest) = autosuggest.as_mut() else {
            return 0;
        };
        write_str_list(
            &autosuggest.session_suggestions(limit.clamp(1, 16)),
            out,
            cap,
        )
    })
}

/// Stateless next-word suggestions for an explicit Bengali `context` string, as a
/// packed string list. Model-only: it does not use or update the session's
/// learned state. snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_suggest_for_context(
    autosuggest: *const ObadhAutosuggest,
    context: *const u8,
    context_len: usize,
    limit: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(autosuggest), Some(context)) =
            (autosuggest.as_ref(), input_str(context, context_len))
        else {
            return 0;
        };
        write_str_list(
            &autosuggest.context_suggestions(context, limit.clamp(1, 16)),
            out,
            cap,
        )
    })
}

/// Most candidates one [`obadh_autosuggest_score_candidates`] call scores.
const SCORE_CANDIDATE_LIMIT: usize = 256;

/// Read a packed string list (see the module docs) of at most `limit` items.
/// `None` when the framing is damaged or an item is not UTF-8.
fn parse_input_str_list(bytes: &[u8], limit: usize) -> Option<Vec<&str>> {
    let count = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    if count > limit {
        return None;
    }
    let mut items = Vec::with_capacity(count);
    let mut offset = 4_usize;
    for _ in 0..count {
        let len = u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?) as usize;
        let end = offset.checked_add(4)?.checked_add(len)?;
        items.push(std::str::from_utf8(bytes.get(offset + 4..end)?).ok()?);
        offset = end;
    }
    (offset == bytes.len()).then_some(items)
}

impl<D: AsRef<[u8]> + 'static> ObadhAutosuggest<D> {
    /// The packed answer of [`obadh_autosuggest_score_candidates`], or `None`
    /// when the model cannot score.
    fn candidate_scores(&self, context: &str, candidates: &[&str]) -> Option<Vec<u8>> {
        let lm = self.lm();
        if !lm.scores_candidates() {
            return None;
        }
        let mut state = AutosuggestContext::new();
        lm.push_context_text(&mut state, context).ok()?;
        let mut scores: Vec<AutosuggestContextScore> = Vec::with_capacity(candidates.len());
        lm.score_candidate_texts_for_context_into(state, candidates, &mut scores)
            .ok()?;
        if scores.len() != candidates.len() {
            return None;
        }
        let mut packed = Vec::with_capacity(4 + scores.len() * 10);
        packed.extend_from_slice(&(scores.len() as u32).to_le_bytes());
        for score in scores {
            packed.extend_from_slice(&score.cost.to_le_bytes());
            packed.extend_from_slice(&score.unigram_cost.unwrap_or(u32::MAX).to_le_bytes());
            packed.push(score.order);
            packed.push(u8::from(score.in_vocab) | u8::from(score.suppressed) << 1);
        }
        Some(packed)
    }
}

/// How likely each of the caller's own candidate words is after an explicit
/// Bengali `context` string, for a decoder that has candidates and wants them
/// ranked by context (swipe typing, handwriting). `candidates` is a packed
/// string list of at most 256 words; the answer is a packed score list with one
/// record per candidate, in order (see the module docs). Model-only and
/// stateless, like [`obadh_autosuggest_suggest_for_context`]. Returns 0 when
/// the input is malformed or the artifact predates V4 and so stores no scaled
/// costs, even for an empty list.
/// snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_score_candidates(
    autosuggest: *const ObadhAutosuggest,
    context: *const u8,
    context_len: usize,
    candidates: *const u8,
    candidates_len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let (Some(autosuggest), Some(context)) =
            (autosuggest.as_ref(), input_str(context, context_len))
        else {
            return 0;
        };
        if candidates.is_null() || candidates_len < 4 {
            return 0;
        }
        let candidates = slice::from_raw_parts(candidates, candidates_len);
        let Some(candidates) = parse_input_str_list(candidates, SCORE_CANDIDATE_LIMIT) else {
            return 0;
        };
        match autosuggest.candidate_scores(context, &candidates) {
            Some(packed) => write_bytes(&packed, out, cap),
            None => 0,
        }
    })
}

/// Clear the session's typing context (but keep learned personal words).
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_clear_session(autosuggest: *mut ObadhAutosuggest) {
    guard((), || {
        if let Some(autosuggest) = autosuggest.as_mut() {
            autosuggest.session.clear_context();
        }
    })
}

/// Clear the on-device personal overlay (learned words).
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_clear_personal(autosuggest: *mut ObadhAutosuggest) {
    guard((), || {
        if let Some(autosuggest) = autosuggest.as_mut() {
            autosuggest.session.personal_mut().clear();
        }
    })
}

/// Export the personal overlay as a compact snapshot, snprintf-style. Persist it
/// and restore with [`obadh_autosuggest_import_personal`].
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_export_personal(
    autosuggest: *const ObadhAutosuggest,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let Some(autosuggest) = autosuggest.as_ref() else {
            return 0;
        };
        let mut bytes = Vec::with_capacity(autosuggest.session.personal_snapshot_len());
        autosuggest.session.write_personal_snapshot_into(&mut bytes);
        write_bytes(&bytes, out, cap)
    })
}

/// Import a personal-overlay snapshot produced by
/// [`obadh_autosuggest_export_personal`]. Returns 1 on success, 0 on failure.
#[no_mangle]
pub unsafe extern "C" fn obadh_autosuggest_import_personal(
    autosuggest: *mut ObadhAutosuggest,
    input: *const u8,
    input_len: usize,
) -> i32 {
    guard(0, || {
        if input.is_null() || input_len == 0 {
            return 0;
        }
        let Some(autosuggest) = autosuggest.as_mut() else {
            return 0;
        };
        let bytes = slice::from_raw_parts(input, input_len);
        i32::from(autosuggest.session.import_personal_snapshot(bytes).is_ok())
    })
}

// ------------------------------------------------------------------- neural LM

/// The on-device neural word LM with its running sentence. Owns the memory map
/// the model borrows from: the map lives in a leaked allocation held as a raw
/// pointer, and `Drop` ends the model's borrow before freeing it.
pub struct ObadhNeural {
    lm: std::mem::ManuallyDrop<crate::neural::NeuralLm<'static>>,
    state: crate::neural::NeuralState,
    map: std::ptr::NonNull<memmap2::Mmap>,
}

impl Drop for ObadhNeural {
    fn drop(&mut self) {
        // SAFETY: the model goes first, ending its borrow of the map; the map
        // pointer came from `Box::leak` in `obadh_neural_open` and is freed once.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.lm);
            drop(Box::from_raw(self.map.as_ptr()));
        }
    }
}

/// Open a neural LM artifact (`OBNEURALLM_V1`) by path, memory-mapped. The
/// sentence starts empty (as after [`obadh_neural_reset`]). Returns null on
/// failure. Free with [`obadh_neural_free`].
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_open(path: *const u8, path_len: usize) -> *mut ObadhNeural {
    guard(std::ptr::null_mut(), || {
        let Some(path) = input_str(path, path_len) else {
            return std::ptr::null_mut();
        };
        let Ok(file) = File::open(Path::new(path)) else {
            return std::ptr::null_mut();
        };
        // The mapping is read-only, and the returned Mmap owns the OS mapping.
        let Ok(map) = memmap2::MmapOptions::new().map(&file) else {
            return std::ptr::null_mut();
        };
        let map = std::ptr::NonNull::from(Box::leak(Box::new(map)));
        // SAFETY: the allocation stays put and is freed only in `Drop`, after the model.
        let bytes: &'static [u8] = &map.as_ref()[..];
        match crate::neural::NeuralLm::from_bytes(bytes) {
            Ok(lm) => {
                let mut state = lm.new_state();
                lm.push(&mut state, lm.bos);
                Box::into_raw(Box::new(ObadhNeural {
                    lm: std::mem::ManuallyDrop::new(lm),
                    state,
                    map,
                }))
            }
            Err(_) => {
                drop(Box::from_raw(map.as_ptr()));
                std::ptr::null_mut()
            }
        }
    })
}

/// Release a neural LM handle.
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_free(neural: *mut ObadhNeural) {
    if !neural.is_null() {
        drop(Box::from_raw(neural));
    }
}

/// Start a new sentence (forget the words pushed so far).
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_reset(neural: *mut ObadhNeural) {
    guard((), || {
        if let Some(n) = neural.as_mut() {
            n.state.clear();
            n.lm.push(&mut n.state, n.lm.bos);
        }
    })
}

/// Append committed text to the sentence, split into model words exactly as
/// the model's training text was (`neural_text::words`: NFC, joiners removed,
/// anything outside the Bangla block separates words and is otherwise
/// dropped). Unknown words enter as `<unk>`. Returns 1 when the text held at
/// least one word and the model knows every one, 0 otherwise.
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_push(
    neural: *mut ObadhNeural,
    word: *const u8,
    word_len: usize,
) -> u32 {
    guard(0, || {
        let (Some(n), Some(word)) = (neural.as_mut(), input_str(word, word_len)) else {
            return 0;
        };
        let words = crate::neural_text::words(word);
        let mut known = !words.is_empty();
        for w in &words {
            let id = n.lm.id(w);
            known &= id != n.lm.unk;
            n.lm.push(&mut n.state, id);
        }
        u32::from(known)
    })
}

/// How likely each candidate is as the next word of the sentence. `candidates`
/// is a packed string list (module docs) of at most 256 words. The answer is
/// `[u32 count]` then one 5-byte record per candidate, in order, little-endian:
/// `[f32 ln P(word | sentence)][u8 known]`; `known` is 0 for words outside the
/// model's vocabulary, whose log-probability is that of `<unk>`.
/// snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_score(
    neural: *mut ObadhNeural,
    candidates: *const u8,
    candidates_len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let Some(n) = neural.as_mut() else {
            return 0;
        };
        if candidates.is_null() || candidates_len < 4 {
            return 0;
        }
        let bytes = slice::from_raw_parts(candidates, candidates_len);
        let Some(words) = parse_input_str_list(bytes, SCORE_CANDIDATE_LIMIT) else {
            return 0;
        };
        // A candidate is one model word in model form; anything else scores as `<unk>`.
        let ids: Vec<u32> = words
            .iter()
            .map(|w| crate::neural_text::model_word(w).map_or(n.lm.unk, |m| n.lm.id(&m)))
            .collect();
        let Some(lps) = n.lm.log_probs_of(&mut n.state, &ids) else {
            return 0;
        };
        let mut packed = Vec::with_capacity(4 + 5 * ids.len());
        packed.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        for (id, lp) in ids.iter().zip(lps) {
            packed.extend_from_slice(&lp.to_le_bytes());
            packed.push(u8::from(*id != n.lm.unk));
        }
        write_bytes(&packed, out, cap)
    })
}

/// The `k` (at most 32) most likely next words of the sentence, as a packed
/// string list, most likely first. snprintf-style.
#[no_mangle]
pub unsafe extern "C" fn obadh_neural_next(
    neural: *const ObadhNeural,
    k: u32,
    out: *mut u8,
    cap: usize,
) -> usize {
    guard(0, || {
        let Some(n) = neural.as_ref() else {
            return 0;
        };
        let top = n.lm.top_k(&n.state, (k as usize).min(32));
        let words: Vec<String> = top
            .iter()
            .filter_map(|(id, _)| n.lm.word(*id).map(str::to_string))
            .collect();
        write_str_list(&words, out, cap)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    /// Read a value back through the snprintf-style contract: call once with a
    /// null buffer to learn the length, allocate, call again to fill it.
    unsafe fn read_sized(mut writer: impl FnMut(*mut u8, usize) -> usize) -> Vec<u8> {
        let needed = writer(ptr::null_mut(), 0);
        let mut buffer = vec![0_u8; needed];
        let written = writer(buffer.as_mut_ptr(), buffer.len());
        assert_eq!(written, needed);
        buffer
    }

    struct DetailedRecord {
        text: String,
        source: u8,
        edit_cost: u16,
        roman_repair_cost: u16,
        frequency: u64,
        confidence: u16,
    }

    fn parse_detailed_list(bytes: &[u8]) -> Vec<DetailedRecord> {
        let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut offset = 4;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let text_len =
                u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            let text = String::from_utf8(bytes[offset..offset + text_len].to_vec()).unwrap();
            offset += text_len;
            let source = bytes[offset];
            offset += 1;
            let edit_cost = u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            offset += 2;
            let roman_repair_cost =
                u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            offset += 2;
            let frequency = u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap());
            offset += 8;
            let confidence = u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
            offset += 2;
            out.push(DetailedRecord {
                text,
                source,
                edit_cost,
                roman_repair_cost,
                frequency,
                confidence,
            });
        }
        out
    }

    fn parse_str_list(bytes: &[u8]) -> Vec<String> {
        let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut offset = 4;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            items.push(String::from_utf8(bytes[offset..offset + len].to_vec()).unwrap());
            offset += len;
        }
        items
    }

    #[test]
    fn a_panic_inside_an_entry_point_becomes_the_fallback() {
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let value = guard(7_usize, || panic!("boom"));
        std::panic::set_hook(hook);
        assert_eq!(value, 7);
        assert_eq!(guard(0_usize, || 3), 3);
    }

    #[test]
    fn every_fallible_entry_point_runs_inside_the_guard() {
        // Constructors of the plain engine, the version getters and the
        // `_free` functions cannot panic; everything else must be guarded.
        let unguarded = [
            "obadh_abi_version",
            "obadh_engine_version",
            "obadh_engine_new",
            "obadh_engine_free",
            "obadh_autocorrect_free",
            "obadh_autosuggest_free",
            "obadh_neural_free",
            "obadh_model_free",
            "obadh_personal_free",
            "obadh_session_free",
        ];
        let source = include_str!("cabi.rs");
        let source = &source[..source.find("#[cfg(test)]").unwrap()];
        let marker = "extern \"C\" fn ";
        let mut checked = 0;
        for (start, _) in source.match_indices(marker) {
            let rest = &source[start + marker.len()..];
            let name = &rest[..rest.find('(').unwrap()];
            if unguarded.contains(&name) {
                continue;
            }
            let body = &rest[rest.find("{\n").unwrap() + 2..];
            assert!(
                body.trim_start().starts_with("guard("),
                "{name} can unwind across the C boundary"
            );
            checked += 1;
        }
        assert!(checked >= 20, "only {checked} entry points were checked");
    }

    #[test]
    fn autosuggest_handle_owns_its_model_and_frees_it_after_the_session() {
        // The same construction the C entry point uses, over in-memory bytes so
        // it can run under Miri (`cargo +nightly miri test --features cabi
        // autosuggest_handle_owns`).
        use crate::autosuggest::artifact::test_support::build_fixture;
        let tokens = ["<pad>", "<bos>", "<unk>", "আমি", "ভাত", "খাই"];
        let lm = AutosuggestLm::from_bytes(build_fixture(&tokens, &[(4, 100, 100)], &[])).unwrap();
        let mut handle = Box::new(ObadhAutosuggest::new(lm));
        assert_ne!(handle.lm().artifact_fingerprint(), 0);
        for token in ["আমি", "ভাত", "খাই", "নতুনশব্দ"] {
            handle.session.commit_token(token).unwrap();
        }
        assert!(!handle.session_suggestions(4).is_empty());
        assert!(!handle.context_suggestions("আমি", 4).is_empty());
        let moved = handle;
        assert_ne!(moved.lm().artifact_fingerprint(), 0);
        drop(moved);
    }

    #[test]
    fn abi_version_is_pinned() {
        assert_eq!(obadh_abi_version(), OBADH_ABI_VERSION);
    }

    #[test]
    fn engine_transliterates_through_the_snprintf_contract() {
        let engine = obadh_engine_new();
        let input = b"ami";
        let output = unsafe {
            read_sized(|out, cap| {
                obadh_transliterate(engine, input.as_ptr(), input.len(), out, cap)
            })
        };
        assert_eq!(String::from_utf8(output).unwrap(), "আমি");
        unsafe { obadh_engine_free(engine) };
    }

    #[test]
    fn engine_version_matches_the_crate() {
        let bytes = unsafe { read_sized(|out, cap| obadh_engine_version(out, cap)) };
        assert_eq!(String::from_utf8(bytes).unwrap(), env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn str_list_round_trips_including_empty_and_newline() {
        // The count+length framing must survive an empty string and a candidate
        // that contains the newline a delimiter-join would have split on.
        let items = vec!["আমি".to_string(), String::new(), "ভাত\nখাই".to_string()];
        let bytes = unsafe { read_sized(|out, cap| write_str_list(&items, out, cap)) };
        assert_eq!(parse_str_list(&bytes), items);
    }

    #[test]
    fn input_str_handles_empty_null_and_invalid() {
        unsafe {
            assert_eq!(input_str(ptr::null(), 0), Some(""));
            assert_eq!(input_str(ptr::null(), 4), None);
            let valid = b"hi";
            assert_eq!(input_str(valid.as_ptr(), valid.len()), Some("hi"));
            let invalid = [0xff_u8, 0xfe];
            assert_eq!(input_str(invalid.as_ptr(), invalid.len()), None);
        }
    }

    #[test]
    fn opening_a_missing_artifact_returns_null_not_a_crash() {
        let path = b"/nonexistent/obadh/bn.fst";
        let autocorrect =
            unsafe { obadh_autocorrect_open(path.as_ptr(), path.len(), ptr::null(), 0) };
        assert!(autocorrect.is_null());
        let autosuggest = unsafe { obadh_autosuggest_open(path.as_ptr(), path.len()) };
        assert!(autosuggest.is_null());
        // Freeing null is a safe no-op.
        unsafe {
            obadh_autocorrect_free(ptr::null_mut());
            obadh_autosuggest_free(ptr::null_mut());
            obadh_engine_free(ptr::null_mut());
        }
    }

    #[test]
    fn null_handles_are_safe_no_ops() {
        let word = b"word";
        unsafe {
            assert_eq!(
                obadh_transliterate(ptr::null(), word.as_ptr(), word.len(), ptr::null_mut(), 0),
                0
            );
            assert_eq!(
                obadh_autocorrect_word_frequency(ptr::null(), word.as_ptr(), word.len()),
                0
            );
            assert_eq!(obadh_autocorrect_fingerprint(ptr::null()), 0);
            assert_eq!(obadh_autosuggest_fingerprint(ptr::null()), 0);
        }
    }

    fn write_temp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("obadh_cabi_{name}"));
        std::fs::write(&path, bytes).expect("temp write");
        path
    }

    fn temp_fst(name: &str, entries: &[(&str, u64)]) -> std::path::PathBuf {
        let mut sorted = entries.to_vec();
        sorted.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        let mut builder = fst::MapBuilder::memory();
        for (word, frequency) in sorted {
            builder.insert(word.as_bytes(), frequency).expect("insert");
        }
        write_temp(name, builder.into_map().as_fst().as_bytes())
    }

    #[test]
    fn autocorrect_compose_puts_the_baseline_first_and_word_alternatives_work() {
        let path = temp_fst("ac.fst", &[("বাংলা", 10_000), ("বাংলাদেশ", 8_000)]);
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
        };
        assert!(!autocorrect.is_null());

        unsafe {
            // Frequency lookup (subsumes membership) + fingerprint through the ABI.
            let word = "বাংলা".as_bytes();
            assert_eq!(
                obadh_autocorrect_word_frequency(autocorrect, word.as_ptr(), word.len()),
                10_000
            );
            // A non-entry is 0 (the presence bit the old is_lexicon_word gave).
            let absent = "নেই".as_bytes();
            assert_eq!(
                obadh_autocorrect_word_frequency(autocorrect, absent.as_ptr(), absent.len()),
                0
            );
            assert_ne!(obadh_autocorrect_fingerprint(autocorrect), 0);

            // Compose always leads with the deterministic baseline.
            let roman = b"bangla";
            let packed = read_sized(|out, cap| {
                obadh_compose_suggestions(autocorrect, roman.as_ptr(), roman.len(), 5, out, cap)
            });
            let composed = parse_str_list(&packed);
            let baseline = ObadhEngine::new().transliterate("bangla");
            assert_eq!(composed.first(), Some(&baseline));

            // Word alternatives for a real Bengali word return candidates.
            let alternatives = read_sized(|out, cap| {
                obadh_autocorrect_word_alternatives(
                    autocorrect,
                    word.as_ptr(),
                    word.len(),
                    5,
                    out,
                    cap,
                )
            });
            assert!(!parse_str_list(&alternatives).is_empty());

            obadh_autocorrect_free(autocorrect);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_listed_word_can_be_typed_and_is_treated_like_any_other_word() {
        // The safety list limits what is offered, never what can be typed.
        let listed = "খানকি";
        assert!(crate::safety::is_suppressed(listed));
        let path = temp_fst(
            "listed.fst",
            &[(listed, 13), ("খানকা", 40), ("খান", 900), ("খানকে", 4_516)],
        );
        let path_bytes = path.to_str().unwrap().as_bytes();
        let engine = obadh_engine_new();
        let autocorrect = unsafe {
            obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
        };
        assert!(!autocorrect.is_null());
        let roman = b"khanki";
        unsafe {
            // The deterministic output is the word, untouched.
            let typed = read_sized(|out, cap| {
                obadh_transliterate(engine, roman.as_ptr(), roman.len(), out, cap)
            });
            assert_eq!(String::from_utf8(typed).unwrap(), listed);

            // The strip leads with it, and it is a known word with its real
            // frequency, so a client's rare-word rule sees it like any other.
            let strip = parse_str_list(&read_sized(|out, cap| {
                obadh_compose_suggestions(autocorrect, roman.as_ptr(), roman.len(), 8, out, cap)
            }));
            assert_eq!(strip[0], listed);
            assert_eq!(
                obadh_autocorrect_word_frequency(autocorrect, listed.as_ptr(), listed.len()),
                13
            );
            let detailed = parse_detailed_list(&read_sized(|out, cap| {
                obadh_autocorrect_suggest_detailed(
                    autocorrect,
                    roman.as_ptr(),
                    roman.len(),
                    8,
                    out,
                    cap,
                )
            }));
            assert!(detailed.iter().any(|c| c.text == listed && c.source == 0));

            // Typed as a near miss, it is not offered.
            let near = b"khanka";
            let strip = parse_str_list(&read_sized(|out, cap| {
                obadh_compose_suggestions(autocorrect, near.as_ptr(), near.len(), 8, out, cap)
            }));
            assert_eq!(strip[0], "খানকা");
            assert!(!strip.iter().any(|text| text == listed));

            obadh_autocorrect_free(autocorrect);
            obadh_engine_free(engine);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn a_deliberately_typed_word_is_not_corrected_to_its_neighbour() {
        // দীন and দিন are both words; so are ছাঁদ and ছাদ, and পড়া and পরা.
        // A capital or a mark is the user's choice between them.
        let path = temp_fst(
            "deliberate.fst",
            &[
                ("দীন", 2_028),
                ("দিন", 178_949),
                ("দিনে", 30_000),
                ("দীনের", 300),
                ("ছাঁদ", 52),
                ("ছাদ", 3_800),
                ("পড়া", 9_000),
                ("পরা", 90_000),
            ],
        );
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
        };
        assert!(!autocorrect.is_null());
        let corrections = |roman: &str| -> Vec<String> {
            let bytes = unsafe {
                read_sized(|out, cap| {
                    obadh_autocorrect_suggest_detailed(
                        autocorrect,
                        roman.as_ptr(),
                        roman.len(),
                        8,
                        out,
                        cap,
                    )
                })
            };
            if bytes.is_empty() {
                return Vec::new();
            }
            parse_detailed_list(&bytes)
                .into_iter()
                .map(|record| record.text)
                .collect()
        };

        for (roman, typed, neighbour) in [
            ("dIn", "দীন", "দিন"),
            ("cha^d", "ছাঁদ", "ছাদ"),
            ("poRa", "পড়া", "পরা"),
        ] {
            let offered = corrections(roman);
            assert!(
                !offered.iter().any(|text| text == neighbour),
                "{roman} ({typed}) was offered {neighbour}: {offered:?}"
            );
        }
        // A completion of the deliberate word is still offered.
        assert!(corrections("dIn").iter().any(|text| text == "দীনের"));
        // Plain lowercase input keeps its corrections.
        assert!(corrections("din").iter().any(|text| text == "দীন"));
        // So does a deliberate input whose output is not a word.
        assert!(corrections("dInE").iter().any(|text| text == "দিনে"));

        unsafe { obadh_autocorrect_free(autocorrect) };
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn open_refuses_a_damaged_or_truncated_lexicon() {
        let mut builder = fst::MapBuilder::memory();
        for (index, word) in ["কর", "করা", "করি", "করে", "খান", "গান", "মানুষ"]
            .iter()
            .enumerate()
        {
            builder.insert(word.as_bytes(), 100 + index as u64).unwrap();
        }
        let bytes = builder.into_inner().unwrap();
        let open = |name: &str, bytes: &[u8]| {
            let path = write_temp(name, bytes);
            let path_bytes = path.to_str().unwrap().as_bytes();
            let handle = unsafe {
                obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
            };
            let _ = std::fs::remove_file(&path);
            handle
        };

        let intact = open("intact.fst", &bytes);
        assert!(!intact.is_null());
        unsafe { obadh_autocorrect_free(intact) };

        let mut damaged = bytes.clone();
        damaged[bytes.len() / 2] ^= 0x55;
        assert!(open("damaged.fst", &damaged).is_null());
        assert!(open("truncated.fst", &bytes[..bytes.len() - 7]).is_null());
        assert!(open("empty.fst", &[]).is_null());
    }

    #[test]
    fn word_frequency_reports_counts_presence_and_zero_for_absent_or_invalid() {
        let path = temp_fst(
            "wordfreq.fst",
            &[
                ("মানুস", 49),
                ("মানুষ", 95_278),
                ("হ\u{09AF}\u{09BC}", 1_252_975),
            ],
        );
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
        };
        assert!(!autocorrect.is_null());
        let freq =
            |w: &str| unsafe { obadh_autocorrect_word_frequency(autocorrect, w.as_ptr(), w.len()) };
        // Exact counts, on the same scale suggest_detailed reports (one table).
        assert_eq!(freq("মানুস"), 49);
        assert_eq!(freq("মানুষ"), 95_278);
        // The ratio a client gate keys on: rare real baseline vs common correction.
        assert!(freq("মানুষ") / freq("মানুস") >= 100);
        // A host may hand over the precomposed nukta letter; it is the same word.
        assert_eq!(freq("হ\u{09AF}\u{09BC}"), 1_252_975);
        assert_eq!(freq("হ\u{09DF}"), 1_252_975);
        // Absent word → 0 (the presence bit the removed is_lexicon_word gave).
        assert_eq!(freq("নেই"), 0);
        // Invalid UTF-8 input is a no-op → 0, never a panic.
        let bad = [0xFF, 0xFEu8];
        assert_eq!(
            unsafe { obadh_autocorrect_word_frequency(autocorrect, bad.as_ptr(), bad.len()) },
            0
        );
        unsafe { obadh_autocorrect_free(autocorrect) };
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn detailed_wire_format_is_exhaustive_and_exact() {
        use crate::autocorrect::FstCandidateSource::*;

        // Every source variant, with a mix of present / absent roman_repair_cost,
        // an empty text, and multi-byte text, all round-tripping the frozen
        // layout exactly.
        let sources = [
            (Exact, 0u8),
            (EditDistance, 1),
            (DiacriticEdit, 2),
            (OrthographicVowelLengthEdit, 3),
            (PrefixCompletion, 4),
            (StemSuffixCompletion, 5),
            (SkeletonVowelDrop, 6),
            (ConsonantConfusion, 7),
            (RomanRepairExact, 8),
            (EnglishLoanwordExact, 9),
            (EnglishLoanwordFuzzy, 10),
            (EmoticonExact, 11),
            (Transliteration, 12),
        ];
        let candidates: Vec<FstCandidate> = sources
            .iter()
            .enumerate()
            .map(|(i, (source, _))| FstCandidate {
                // the last record carries a confidence; the rest do not (-> 0xFFFF)
                confidence: (i + 1 == sources.len()).then_some(873),
                text: if i == 0 {
                    String::new()
                } else {
                    format!("শব্দ{i}")
                },
                source: *source,
                edit_cost: i as u16,
                frequency: (i as u64) * 1000,
                score: 0,
                roman_repair: None,
                roman_repair_kind: None,
                // odd indices carry a roman repair cost; even ones do not (→ 0xFFFF)
                roman_repair_cost: if i % 2 == 1 { Some(i as u16) } else { None },
            })
            .collect();

        let bytes = unsafe { read_sized(|out, cap| write_detailed_list(&candidates, out, cap)) };
        let records = parse_detailed_list(&bytes);
        assert_eq!(records.len(), candidates.len());
        for (i, (record, candidate)) in records.iter().zip(&candidates).enumerate() {
            assert_eq!(record.text, candidate.text, "text {i}");
            assert_eq!(record.source, sources[i].1, "stable code {i}");
            assert_eq!(record.edit_cost, candidate.edit_cost, "edit_cost {i}");
            assert_eq!(record.frequency, candidate.frequency, "frequency {i}");
            let expected_rrc = candidate.roman_repair_cost.unwrap_or(0xFFFF);
            assert_eq!(
                record.roman_repair_cost, expected_rrc,
                "roman_repair_cost {i}"
            );
            assert_eq!(
                record.confidence,
                candidate.confidence.unwrap_or(0xFFFF),
                "confidence {i}"
            );
        }

        // Empty list is a bare count of 0.
        let empty = unsafe { read_sized(|out, cap| write_detailed_list(&[], out, cap)) };
        assert_eq!(empty, 0u32.to_le_bytes());
        assert!(parse_detailed_list(&empty).is_empty());

        // snprintf contract: a too-small buffer writes nothing and still returns
        // the full needed length.
        let needed = unsafe { write_detailed_list(&candidates, ptr::null_mut(), 0) };
        let mut small = vec![0u8; needed - 1];
        let reported = unsafe { write_detailed_list(&candidates, small.as_mut_ptr(), small.len()) };
        assert_eq!(
            reported, needed,
            "too-small buffer still reports needed length"
        );
        assert!(
            small.iter().all(|&b| b == 0),
            "too-small buffer is not written"
        );
    }

    #[test]
    fn emoticon_compose_and_detailed_suggestions_preserve_literal_input() {
        let path = temp_fst("emoticons.fst", &[("বাংলা", 10)]);
        let path_bytes = path.to_str().unwrap().as_bytes();
        unsafe {
            let handle =
                obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0);
            assert!(!handle.is_null());
            for (input, emoji) in [(":)", "😃"), (":-)", "😃"), (":D", "😄"), (":-D", "😄")]
            {
                let packed = read_sized(|out, cap| {
                    obadh_compose_suggestions(handle, input.as_ptr(), input.len(), 2, out, cap)
                });
                assert_eq!(
                    parse_str_list(&packed),
                    vec![input.to_owned(), emoji.to_owned()]
                );
                let packed = read_sized(|out, cap| {
                    obadh_compose_suggestions(handle, input.as_ptr(), input.len(), 1, out, cap)
                });
                assert_eq!(parse_str_list(&packed), vec![input.to_owned()]);
                let packed = read_sized(|out, cap| {
                    obadh_autocorrect_suggest_detailed(
                        handle,
                        input.as_ptr(),
                        input.len(),
                        2,
                        out,
                        cap,
                    )
                });
                let records = parse_detailed_list(&packed);
                assert_eq!(records.len(), 1);
                assert_eq!(records[0].text, emoji);
                assert_eq!(records[0].source, 11);
                assert_eq!(records[0].frequency, 0);
            }
            obadh_autocorrect_free(handle);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn suggest_detailed_records_parse_with_sane_fields() {
        let path = temp_fst("detailed.fst", &[("বাংলা", 137381), ("বাংলাদেশ", 8000)]);
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(path_bytes.as_ptr(), path_bytes.len(), ptr::null(), 0)
        };
        assert!(!autocorrect.is_null());
        unsafe {
            // A near-miss of বাংলা yields at least one correction record; the
            // frozen fields must parse and be internally consistent.
            let roman = b"bangla";
            let packed = read_sized(|out, cap| {
                obadh_autocorrect_suggest_detailed(
                    autocorrect,
                    roman.as_ptr(),
                    roman.len(),
                    5,
                    out,
                    cap,
                )
            });
            let records = parse_detailed_list(&packed);
            assert!(!records.is_empty());
            for record in &records {
                assert!(!record.text.is_empty());
                assert!(record.source <= 10, "unknown source code {}", record.source);
                // 0xFFFF means "no roman repair"; any other value is a real cost.
                let _ = (record.edit_cost, record.roman_repair_cost, record.frequency);
            }
            obadh_autocorrect_free(autocorrect);
        }
        let _ = std::fs::remove_file(path);
    }

    /// Real-data guard: pins `suggest_detailed` against the shipped `bn.fst`.
    /// Skips when the submodule artifacts are not resolved (e.g. in CI), so it
    /// runs locally where the data is present. This is the exact case the 0.8.2
    /// gate fix missed: `banhla` → বাংলা is `roman_repair_exact` with roman cost
    /// **2** (not 1) and a very high frequency; a client gate needs all three.
    #[test]
    fn suggest_detailed_banhla_on_real_bn_fst() {
        let fst_path = "data/autocorrect/models/bn.fst";
        let loan_path = "data/autocorrect/models/en_bn_loanwords.fst";
        if !std::path::Path::new(fst_path).exists() {
            eprintln!("skip: {fst_path} not resolved");
            return;
        }
        let fst_bytes = fst_path.as_bytes();
        let loan_bytes = loan_path.as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(
                fst_bytes.as_ptr(),
                fst_bytes.len(),
                loan_bytes.as_ptr(),
                loan_bytes.len(),
            )
        };
        assert!(!autocorrect.is_null());
        unsafe {
            let roman = b"banhla";
            let packed = read_sized(|out, cap| {
                obadh_autocorrect_suggest_detailed(
                    autocorrect,
                    roman.as_ptr(),
                    roman.len(),
                    5,
                    out,
                    cap,
                )
            });
            let records = parse_detailed_list(&packed);
            let top = &records[0];
            assert_eq!(top.text, "বাংলা");
            assert_eq!(top.source, 8, "expected roman_repair_exact"); // stable code
            assert_eq!(
                top.roman_repair_cost, 2,
                "the real roman-side cost is 2, not 1"
            );
            assert!(top.frequency > 100_000, "বাংলা is a very common word");
            obadh_autocorrect_free(autocorrect);
        }
    }

    /// The transliteration channel on the shipped artifacts: casual spellings
    /// reach their words with confidence, deliberate Obadh input and non-letters
    /// are left alone, and a common word is never confidently overridden.
    /// Skips when the submodule artifacts are not resolved (e.g. in CI).
    #[test]
    fn transliteration_channel_on_real_artifacts() {
        let fst_path = "data/autocorrect/models/bn.fst";
        let loan_path = "data/autocorrect/models/en_bn_loanwords.fst";
        let model_path = "data/autocorrect/models/translit.bin";
        if !std::path::Path::new(model_path).exists() {
            eprintln!("skip: {model_path} not resolved");
            return;
        }
        unsafe {
            let autocorrect = obadh_autocorrect_open(
                fst_path.as_ptr(),
                fst_path.len(),
                loan_path.as_ptr(),
                loan_path.len(),
            );
            assert!(!autocorrect.is_null());
            assert_eq!(
                obadh_autocorrect_transliteration_fingerprint(autocorrect),
                0
            );
            assert!(obadh_autocorrect_load_transliteration(
                autocorrect,
                model_path.as_ptr(),
                model_path.len()
            ));
            assert_ne!(
                obadh_autocorrect_transliteration_fingerprint(autocorrect),
                0
            );
            let detailed = |roman: &str| {
                parse_detailed_list(&read_sized(|out, cap| {
                    obadh_autocorrect_suggest_detailed(
                        autocorrect,
                        roman.as_ptr(),
                        roman.len(),
                        8,
                        out,
                        cap,
                    )
                }))
            };
            for (roman, word) in [
                ("valo", "ভালো"),
                ("ato", "এত"),
                ("korchi", "করছি"),
                ("plz", "প্লিজ"),
                ("manus", "মানুষ"),
                ("bondu", "বন্ধু"),
            ] {
                let records = detailed(roman);
                let baseline = (*autocorrect).generator.transliterate(roman);
                if baseline == word {
                    // Already right: the channel may offer alternatives but must not
                    // be confident in any of them.
                    assert!(
                        records.iter().all(|r| r.source != 12 || r.confidence < 500),
                        "{roman}"
                    );
                } else {
                    let top = &records[0];
                    assert_eq!(top.text, word, "{roman}");
                    assert_eq!(top.source, 12, "{roman}");
                    assert!(
                        top.confidence > 500 && top.confidence <= 1000,
                        "{roman}: {}",
                        top.confidence
                    );
                }
            }
            // Deliberate signals and non-letters never reach the channel.
            for roman in ["TrYak", "kSh", "t``", ",", "12"] {
                assert!(
                    detailed(roman).iter().all(|r| r.source != 12),
                    "{roman} reached the channel"
                );
            }
            // A common word the user typed is not confidently replaced.
            for roman in ["amar", "tumi", "kemon", "bangla"] {
                let records = detailed(roman);
                assert!(
                    records.iter().all(|r| r.source != 12 || r.confidence < 900),
                    "{roman}: {:?}",
                    records
                        .iter()
                        .map(|r| (&r.text, r.confidence))
                        .collect::<Vec<_>>()
                );
            }
            obadh_autocorrect_free(autocorrect);
        }
    }

    /// Real-data robustness sweep: drive `suggest_detailed` over a large, diverse
    /// input set against the shipped 845k-word `bn.fst` and assert every packed
    /// buffer parses cleanly, every source code is in range, and nothing panics.
    /// Skips when the submodules are unresolved (CI), runs locally.
    #[test]
    fn suggest_detailed_is_robust_over_real_bn_fst() {
        let fst_path = "data/autocorrect/models/bn.fst";
        let loan_path = "data/autocorrect/models/en_bn_loanwords.fst";
        if !std::path::Path::new(fst_path).exists() {
            eprintln!("skip: {fst_path} not resolved");
            return;
        }
        let fst_bytes = fst_path.as_bytes();
        let loan_bytes = loan_path.as_bytes();
        let autocorrect = unsafe {
            obadh_autocorrect_open(
                fst_bytes.as_ptr(),
                fst_bytes.len(),
                loan_bytes.as_ptr(),
                loan_bytes.len(),
            )
        };
        assert!(!autocorrect.is_null());

        // Curated typos + edge cases + a fixed-seed pseudo-random roman soup.
        let mut inputs: Vec<String> = vec![
            "".into(),
            " ".into(),
            "   ".into(),
            "a".into(),
            "banhla".into(),
            "manus".into(),
            "bondu".into(),
            "sriti".into(),
            "computer".into(),
            "bigyan".into(),
            "123".into(),
            "!!!".into(),
            "a,b,c".into(),
            "কম্পিউটার".into(),
            "日本".into(),
            "aaaaaaaaaaaaaaaa".into(),
        ];
        let alphabet: &[u8] = b"aAiIuUeEoOkgcjtTdDnpbmyrlshHNzwxRSC.,-0123456789 ";
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..600 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = 1 + (state >> 40) as usize % 16;
            let word: String = (0..len)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    alphabet[(state >> 40) as usize % alphabet.len()] as char
                })
                .collect();
            inputs.push(word);
        }

        let mut total_records = 0usize;
        for input in &inputs {
            let bytes = input.as_bytes();
            let packed = unsafe {
                read_sized(|out, cap| {
                    obadh_autocorrect_suggest_detailed(
                        autocorrect,
                        bytes.as_ptr(),
                        bytes.len(),
                        5,
                        out,
                        cap,
                    )
                })
            };
            if packed.is_empty() {
                continue; // whitespace/empty inputs return 0 bytes
            }
            // parse_detailed_list panics on any framing overrun, so a clean parse
            // is itself the assertion that the packed layout is well-formed.
            let records = parse_detailed_list(&packed);
            for record in &records {
                assert!(
                    record.source <= 10,
                    "{input:?}: bad source {}",
                    record.source
                );
            }
            total_records += records.len();
        }
        assert!(
            total_records > 0,
            "the sweep should produce some corrections"
        );
        unsafe { obadh_autocorrect_free(autocorrect) };
    }

    #[test]
    fn autosuggest_learns_a_word_and_surfaces_it_through_the_abi() {
        use crate::autosuggest::artifact::test_support::{build_fixture, Row};

        let tokens = ["<pad>", "<bos>", "<unk>", "আমি", "আজ", "ভাত", "খাই"];
        let fixture = build_fixture(
            &tokens,
            &[(5, 100, 100), (6, 90, 90)],
            &[Row {
                context: vec![3],
                candidates: vec![(6, 20, 20), (5, 10, 10)],
            }],
        );
        let path = write_temp("as.bin", &fixture);
        let path_bytes = path.to_str().unwrap().as_bytes();

        let autosuggest = unsafe { obadh_autosuggest_open(path_bytes.as_ptr(), path_bytes.len()) };
        assert!(!autosuggest.is_null());

        unsafe {
            let name = "নাসির".as_bytes();
            // An out-of-vocabulary name is learned into the personal overlay.
            assert_eq!(
                obadh_autosuggest_commit(autosuggest, name.as_ptr(), name.len()),
                1
            );

            // Session suggest (with the personal merge) and stateless context
            // suggest both return without error.
            let _ = read_sized(|out, cap| obadh_autosuggest_suggest(autosuggest, 5, out, cap));
            let context = "আমি".as_bytes();
            let _ = read_sized(|out, cap| {
                obadh_autosuggest_suggest_for_context(
                    autosuggest,
                    context.as_ptr(),
                    context.len(),
                    5,
                    out,
                    cap,
                )
            });

            obadh_autosuggest_free(autosuggest);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn autosuggest_scores_caller_candidates_through_the_abi() {
        use crate::autosuggest::artifact::test_support::{build_cost_fixture, CostRow};

        let tokens = ["<pad>", "<bos>", "<unk>", "আমি", "ভাত", "খাই", "যাই"];
        let fixture = build_cost_fixture(
            &tokens,
            &[(4, 100, 400)],
            &[CostRow {
                context: vec![1, 3],
                backoff_cost: 900,
                candidates: vec![(5, 20, 300)],
            }],
        );
        let path = write_temp("score.bin", &fixture);
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autosuggest = unsafe { obadh_autosuggest_open(path_bytes.as_ptr(), path_bytes.len()) };
        assert!(!autosuggest.is_null());

        let pack = |items: &[&str]| {
            let items: Vec<String> = items.iter().map(|item| item.to_string()).collect();
            unsafe { read_sized(|out, cap| write_str_list(&items, out, cap)) }
        };
        let score = |context: &str, candidates: &[u8]| unsafe {
            read_sized(|out, cap| {
                obadh_autosuggest_score_candidates(
                    autosuggest,
                    context.as_ptr(),
                    context.len(),
                    candidates.as_ptr(),
                    candidates.len(),
                    out,
                    cap,
                )
            })
        };
        let record = |bytes: &[u8], index: usize| {
            let at = 4 + index * 10;
            (
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()),
                u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()),
                bytes[at + 8],
                bytes[at + 9],
            )
        };

        let bytes = score("আমি", &pack(&["খাই", "ভাত", "যাই", "অচেনা"]));
        assert_eq!(bytes.len(), 4 + 4 * 10);
        assert_eq!(u32::from_le_bytes(bytes[..4].try_into().unwrap()), 4);
        assert_eq!(record(&bytes, 0), (300, u32::MAX, 3, 1));
        assert_eq!(record(&bytes, 1), (1300, 400, 1, 1));
        assert_eq!(record(&bytes, 2), (900, u32::MAX, 0, 1));
        assert_eq!(record(&bytes, 3), (900, u32::MAX, 0, 0));

        // No context, an empty list, and input that is not a list.
        let bytes = score("", &pack(&["ভাত"]));
        assert_eq!(record(&bytes, 0), (400, 400, 1, 1));
        assert_eq!(score("আমি", &pack(&[])), 0_u32.to_le_bytes());
        assert!(score("আমি", &[1, 0, 0, 0, 9, 0, 0, 0, b'x']).is_empty());
        assert!(score("আমি", &[1, 0]).is_empty());
        let many = vec!["ভাত"; 257];
        assert!(score("আমি", &pack(&many)).is_empty());
        unsafe {
            assert_eq!(
                obadh_autosuggest_score_candidates(
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null_mut(),
                    0
                ),
                0
            );
            obadh_autosuggest_free(autosuggest);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn autosuggest_score_candidates_needs_a_cost_artifact() {
        use crate::autosuggest::artifact::test_support::build_fixture;

        // A V3 artifact with unscaled scores answers nothing, even for an
        // empty list, so a caller can tell it from a list of no candidates.
        let tokens = ["<pad>", "<bos>", "<unk>", "আমি", "ভাত"];
        let path = write_temp(
            "score_v3.bin",
            &build_fixture(&tokens, &[(4, 100, 75)], &[]),
        );
        let path_bytes = path.to_str().unwrap().as_bytes();
        let autosuggest = unsafe { obadh_autosuggest_open(path_bytes.as_ptr(), path_bytes.len()) };
        assert!(!autosuggest.is_null());
        for items in [vec![], vec!["ভাত".to_string()]] {
            let candidates = unsafe { read_sized(|out, cap| write_str_list(&items, out, cap)) };
            let needed = unsafe {
                obadh_autosuggest_score_candidates(
                    autosuggest,
                    std::ptr::null(),
                    0,
                    candidates.as_ptr(),
                    candidates.len(),
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(needed, 0);
        }
        unsafe { obadh_autosuggest_free(autosuggest) };
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn neural_handle_scores_and_predicts() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/neural/tiny.obnlm"
        );
        unsafe {
            assert!(obadh_neural_open(b"/nonexistent".as_ptr(), 12).is_null());
            let n = obadh_neural_open(path.as_ptr(), path.len());
            assert!(!n.is_null());
            assert_eq!(obadh_neural_push(n, "শব্দ৫".as_ptr(), "শব্দ৫".len()), 1);
            assert_eq!(obadh_neural_push(n, "অজানা".as_ptr(), "অজানা".len()), 0);
            // Latin text is not a model word: nothing is pushed and it is not "known".
            assert_eq!(obadh_neural_push(n, b"hello".as_ptr(), 5), 0);
            // Joiners and punctuation are removed exactly as in training: two known words.
            let two = "শব\u{200D}্দ৭, শব্দ৮।";
            assert_eq!(obadh_neural_push(n, two.as_ptr(), two.len()), 1);
            let mut list = 2u32.to_le_bytes().to_vec();
            for w in ["শব্দ৭", "nope"] {
                list.extend_from_slice(&(w.len() as u32).to_le_bytes());
                list.extend_from_slice(w.as_bytes());
            }
            let mut out = [0u8; 64];
            let need =
                obadh_neural_score(n, list.as_ptr(), list.len(), out.as_mut_ptr(), out.len());
            assert_eq!(need, 4 + 2 * 5);
            assert_eq!(u32::from_le_bytes(out[..4].try_into().unwrap()), 2);
            let lp = f32::from_le_bytes(out[4..8].try_into().unwrap());
            assert!(lp < 0.0 && lp.is_finite());
            assert_eq!((out[8], out[13]), (1, 0));
            let mut words = [0u8; 256];
            let need = obadh_neural_next(n, 3, words.as_mut_ptr(), words.len());
            assert!(need > 4 && need <= words.len());
            assert_eq!(u32::from_le_bytes(words[..4].try_into().unwrap()), 3);
            obadh_neural_reset(n);
            obadh_neural_free(n);
        }
    }

    /// Executable contract: the shipped C header must declare every exported
    /// symbol and pin the same ABI version, so the header cannot drift from the
    /// Rust surface.
    #[test]
    fn c_header_matches_the_exported_surface() {
        let source = include_str!("cabi.rs");
        let header = include_str!("../include/obadh.h");

        let marker = "extern \"C\" fn ";
        let mut missing = Vec::new();
        for line in source.lines() {
            let Some(index) = line.find(marker) else {
                continue;
            };
            let name: String = line[index + marker.len()..]
                .chars()
                .take_while(|character| character.is_alphanumeric() || *character == '_')
                .collect();
            if name.starts_with("obadh_") && !header.contains(&name) {
                missing.push(name);
            }
        }
        assert!(
            missing.is_empty(),
            "C header is missing declarations for: {missing:?}"
        );
        assert!(
            header.contains(&format!("#define OBADH_ABI_VERSION {OBADH_ABI_VERSION}")),
            "C header ABI version does not match OBADH_ABI_VERSION"
        );
    }
}
