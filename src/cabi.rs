//! The C ABI for the native apps (iOS, macOS, Android), behind the `cabi` feature.
//!
//! Design 10. Every entry point is `extern "C"`; the operations themselves are [`crate::api`],
//! shared with the web build.
//!
//! # Conventions
//!
//! **Handles.** `ObadhModel` holds every artifact, opened together; it is immutable and safe to
//! share across threads. `ObadhPersonal` is the user's store. `ObadhSession` answers about the
//! text before the cursor for one thread at a time; it retains its model and borrows its personal
//! store. Each is created by its `_open` or `_new` and released by its `_free`;
//! `obadh_engine_new` creates the deterministic transliteration engine. Every function accepts
//! NULL handles and returns its documented empty result.
//!
//! **Inputs.** Text is UTF-8 in `(ptr, len)` spans: NULL with length 0 is the empty string, NULL
//! with a non-zero length is an invalid argument, and invalid UTF-8 is an error. Roman keys are
//! passed as typed; the engine applies its escapes itself.
//!
//! **Results (snprintf-style).** A function that writes bytes takes an output pointer and a
//! capacity and returns the number of bytes its result needs, copying only when the buffer is
//! large enough; a sizing call with a short or NULL buffer writes nothing. A caller passes a small
//! scratch buffer and calls again only when the result is larger. Calls that can fail take an
//! optional `uint32_t *status` that receives a [`Status`] code; on an error they write the call's
//! empty result.
//!
//! **Records.** Little-endian; floats are IEEE 754 binary32; a string is `[u32 byte_len][utf8]`
//! with no delimiter, so any text (a newline, the empty string) survives; a list is `[u32 count]`
//! followed by its records. Each call documents its layout, as does `include/obadh.h`.
//!
//! **Panics.** Every entry point that could panic runs inside a guard that returns its empty
//! result instead of unwinding across the C boundary.

#![allow(clippy::missing_safety_doc)]

use std::path::Path;
use std::slice;
use std::sync::Arc;

use crate::api;
use crate::bundle::{Bundle, Status};
use crate::personal::Personal;
use crate::session::Session;
use crate::ObadhEngine;

/// Version of this C ABI contract; a compiled app checks it against the header it was built with.
pub const OBADH_ABI_VERSION: u32 = 4;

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

// -------------------------------------------------------------------- version

/// The C ABI contract version. See [`OBADH_ABI_VERSION`].
#[no_mangle]
pub extern "C" fn obadh_abi_version() -> u32 {
    OBADH_ABI_VERSION
}

/// The crate version string, snprintf-style.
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

/// What happened to one optional part (0 loanwords, 1 transliteration, 2 obadh-lm, 3 ranker, 4
/// word emoji), as a status: 0 loaded, 17 not supplied, 8 unreadable, 9 invalid, 10 (ranker) bound to other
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
            4 => p.word_emoji,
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

/// The emoji for the words that end `text`, best first: `[u8 words]` (the words the matched key
/// covers, 0 when none matched), `[u8 count]` (0 to 3), then per emoji `[u8 length]` and its
/// UTF-8; at most 770 bytes. `text` ends where its last word ends: the text before the caret when
/// the caret is not inside a word. Of the last three words the longest key wins. Horizontal white
/// space separates the words of a phrase and may follow the last one; a line break, punctuation, a
/// symbol or a run that is not a Bangla word ends it. Text of any length is taken; the lookup reads
/// its last 4,096 bytes and never a word the window cuts. No match, or a model without the word
/// emoji file, is the empty answer with status 0.
#[no_mangle]
pub unsafe extern "C" fn obadh_model_word_emoji(
    model: *const ObadhModel,
    text_ptr: *const u8,
    text_len: usize,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = (|| {
            let m = model.as_ref().ok_or(Status::NullHandle)?;
            let found = api::word_emoji(&m.bundle, text(text_ptr, text_len)?)?;
            Ok(api::pack_word_emoji(&found))
        })();
        reply(result, &api::EMPTY_WORD_EMOJI, out, cap, status)
    })
}

/// The smiley probe for a whole token as typed: `[u8 flags]` (bit 0 exact, bit 1 longer), `[u8
/// length]`, then the emoji in UTF-8 when exact; at most 8 bytes. `mode` 0 is strict; 1 lets a
/// Bangla digit match the ASCII digit in its place; any other mode is status 6. Needs no model.
#[no_mangle]
pub unsafe extern "C" fn obadh_smiley(
    keys: *const u8,
    keys_len: usize,
    mode: u32,
    out: *mut u8,
    cap: usize,
    status: *mut u32,
) -> usize {
    guard(0, || {
        let result = text(keys, keys_len)
            .and_then(|keys| api::smiley(keys, mode))
            .map(|s| api::pack_smiley(&s));
        reply(result, &api::EMPTY_SMILEY, out, cap, status)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle;
    use std::path::{Path, PathBuf};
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
        assert_eq!(offset, bytes.len(), "the list is consumed exactly");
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

    /// The ranked texts of a `rank` record, best first, with their item flags.
    fn parse_rank(bytes: &[u8]) -> Vec<(String, u8)> {
        let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut offset = 12;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            let text = String::from_utf8(bytes[offset..offset + len].to_vec()).unwrap();
            offset += len;
            items.push((text, bytes[offset]));
            // item flags, generator index, provenance, probability
            offset += 1 + 4 + 1 + 2 + 2 + 8 + 2 + 4;
        }
        assert_eq!(offset, bytes.len(), "the ranking is consumed exactly");
        items
    }

    fn fst_bytes(entries: &[(&str, u64)]) -> Vec<u8> {
        let mut sorted = entries.to_vec();
        sorted.sort_by(|left, right| left.0.as_bytes().cmp(right.0.as_bytes()));
        let mut builder = fst::MapBuilder::memory();
        for (word, frequency) in sorted {
            builder.insert(word.as_bytes(), frequency).expect("insert");
        }
        builder.into_inner().unwrap()
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("obadh_cabi_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    unsafe fn open_dir(dir: &Path) -> (*mut ObadhModel, u32) {
        let path = dir.to_str().unwrap();
        let mut status = u32::MAX;
        let model = obadh_model_open(path.as_ptr(), path.len(), &mut status, ptr::null_mut());
        (model, status)
    }

    /// An opened model directory, freed and removed on drop.
    struct TempModel {
        model: *mut ObadhModel,
        dir: PathBuf,
    }

    impl TempModel {
        /// A model whose only part is a lexicon of `entries`.
        fn lexicon(name: &str, entries: &[(&str, u64)]) -> Self {
            let dir = temp_dir(name);
            std::fs::write(dir.join(bundle::LEXICON), fst_bytes(entries)).unwrap();
            let (model, status) = unsafe { open_dir(&dir) };
            assert!(!model.is_null(), "status {status}");
            Self { model, dir }
        }

        /// A model of the release artifacts in models/ named by `parts`, or
        /// `None` (with a note) when they are not checked out.
        #[cfg(unix)]
        fn release(name: &str, parts: &[&str]) -> Option<Self> {
            let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
            if !parts
                .iter()
                .all(|p| std::fs::metadata(models.join(p)).is_ok_and(|m| m.len() > 4096))
            {
                eprintln!("skipped: release artifacts are not checked out");
                return None;
            }
            let dir = temp_dir(name);
            for part in parts {
                std::os::unix::fs::symlink(models.join(part), dir.join(part)).unwrap();
            }
            let (model, status) = unsafe { open_dir(&dir) };
            assert!(!model.is_null(), "status {status}");
            Some(Self { model, dir })
        }

        fn frequency(&self, word: &str) -> u64 {
            unsafe { obadh_model_frequency(self.model, word.as_ptr(), word.len()) }
        }

        fn detailed(&self, keys: &str, limit: u32) -> Vec<DetailedRecord> {
            let mut status = u32::MAX;
            let bytes = unsafe {
                read_sized(|out, cap| {
                    obadh_model_detailed(
                        self.model,
                        keys.as_ptr(),
                        keys.len(),
                        limit,
                        out,
                        cap,
                        &mut status,
                    )
                })
            };
            assert_eq!(status, 0, "{keys:?}");
            parse_detailed_list(&bytes)
        }

        /// `rank` with no committed text, on a fresh session.
        fn rank(&self, keys: &str) -> Vec<(String, u8)> {
            unsafe {
                let session = obadh_session_new(self.model, ptr::null_mut());
                let mut status = u32::MAX;
                let bytes = read_sized(|out, cap| {
                    obadh_session_rank(
                        session,
                        ptr::null(),
                        0,
                        keys.as_ptr(),
                        keys.len(),
                        0,
                        0,
                        0,
                        out,
                        cap,
                        &mut status,
                    )
                });
                obadh_session_free(session);
                assert_eq!(status, 0, "{keys:?}");
                parse_rank(&bytes)
            }
        }
    }

    impl Drop for TempModel {
        fn drop(&mut self) {
            unsafe { obadh_model_free(self.model) };
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn preview(keys: &str) -> String {
        let bytes = unsafe {
            read_sized(|out, cap| {
                obadh_transliterate_keys(keys.as_ptr(), keys.len(), out, cap, ptr::null_mut())
            })
        };
        String::from_utf8(bytes).unwrap()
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
    fn the_smiley_probe_through_the_c_abi() {
        let probe = |keys: *const u8, len: usize, mode: u32| {
            let mut status = u32::MAX;
            let out =
                unsafe { read_sized(|o, c| obadh_smiley(keys, len, mode, o, c, &mut status)) };
            (out, status)
        };
        let text = |t: &str, mode| probe(t.as_ptr(), t.len(), mode);
        let record =
            |flags: u8, emoji: &str| [&[flags, emoji.len() as u8][..], emoji.as_bytes()].concat();
        assert_eq!(text(":)", 0), (record(1, "😃"), 0));
        assert_eq!(text("<৩", 1), (record(1, "❤️"), 0));
        assert_eq!(text("<৩", 0), (record(0, ""), 0));
        assert_eq!(text(":-", 0).0[0], 3);
        assert_eq!(text(":", 0), (record(2, ""), 0));
        assert_eq!(text("", 1), (record(0, ""), 0));
        assert_eq!(probe(ptr::null(), 0, 0), (record(0, ""), 0));
        assert_eq!(text(":)", 2), (api::EMPTY_SMILEY.to_vec(), 6));
        assert_eq!(
            probe([0xFF].as_ptr(), 1, 0),
            (api::EMPTY_SMILEY.to_vec(), 3)
        );
        assert_eq!(probe(ptr::null(), 1, 0), (api::EMPTY_SMILEY.to_vec(), 2));
    }

    #[test]
    fn word_emoji_through_the_c_abi() {
        let lookup = |model: *const ObadhModel, word: &[u8]| {
            let mut status = u32::MAX;
            let out = unsafe {
                read_sized(|o, c| {
                    obadh_model_word_emoji(model, word.as_ptr(), word.len(), o, c, &mut status)
                })
            };
            (out, status)
        };
        let dir = temp_dir("word_emoji");
        std::fs::write(dir.join(bundle::LEXICON), fst_bytes(&[("রাগ", 10)])).unwrap();
        std::fs::write(
            dir.join(bundle::WORD_EMOJI),
            crate::emoji::layout(&[("রাগ", &["😠", "😡"]), ("শুভ", &["✨"]), ("শুভ কামনা", &["🍀"])]),
        )
        .unwrap();
        let path = dir.to_str().unwrap();
        let (mut status, mut parts) = (u32::MAX, u32::MAX);
        let model = unsafe { obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts) };
        assert!(!model.is_null());
        assert_eq!(parts & (1 << 4), 1 << 4);
        assert_eq!(unsafe { obadh_model_part_status(model, 4) }, 0);
        let both = [&[1u8, 2, 4][..], "😠".as_bytes(), &[4], "😡".as_bytes()].concat();
        let none = api::EMPTY_WORD_EMOJI.to_vec();
        assert_eq!(lookup(model, "রাগ".as_bytes()), (both.clone(), 0));
        assert_eq!(lookup(model, " রা\u{200D}গ ".as_bytes()), (both.clone(), 0));
        assert_eq!(lookup(model, "আমার রাগ".as_bytes()), (both, 0));
        let clover = [&[2u8, 1, 4][..], "🍀".as_bytes()].concat();
        assert_eq!(lookup(model, "আজ শুভ কামনা".as_bytes()), (clover.clone(), 0));
        let sparkle = [&[1u8, 1, 3][..], "✨".as_bytes()].concat();
        assert_eq!(lookup(model, "কামনা। শুভ".as_bytes()), (sparkle, 0));
        assert_eq!(lookup(model, "হাসি".as_bytes()), (none.clone(), 0));
        assert_eq!(lookup(model, &[0xFF]), (none.clone(), 3));
        assert_eq!(
            lookup(model, "a".repeat(4096).as_bytes()),
            (none.clone(), 0)
        );
        // Text of any length is read to its last 4,096 bytes; a word cut by the window is not.
        let long = format!("{}শুভ কামনা", "a ".repeat(4096));
        assert_eq!(lookup(model, long.as_bytes()), (clover.clone(), 0));
        let cut = format!("{}রাগ{}", "ক".repeat(10), " ".repeat(4096 - "রাগ".len()));
        assert_eq!(lookup(model, cut.as_bytes()), (none.clone(), 0));
        assert_eq!(lookup(model, "শুভ কামনা\n".as_bytes()), (none.clone(), 0));
        assert_eq!(lookup(ptr::null(), "রাগ".as_bytes()), (none.clone(), 1));
        unsafe { obadh_model_free(model) };

        // Without the file: a successful empty list, and the part reports why.
        std::fs::remove_file(dir.join(bundle::WORD_EMOJI)).unwrap();
        let model = unsafe { obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts) };
        assert_eq!(parts & (1 << 4), 0);
        assert_eq!(unsafe { obadh_model_part_status(model, 4) }, 17);
        assert_eq!(lookup(model, "রাগ".as_bytes()), (none, 0));
        unsafe { obadh_model_free(model) };
        std::fs::remove_dir_all(&dir).unwrap();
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
        assert_eq!(parse_str_list(&api::pack_strings(&items)), items);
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
    fn the_engine_handle_tolerates_null() {
        let word = b"word";
        unsafe {
            assert_eq!(
                obadh_transliterate(ptr::null(), word.as_ptr(), word.len(), ptr::null_mut(), 0),
                0
            );
            obadh_engine_free(ptr::null_mut());
        }
    }

    #[test]
    fn rank_leads_with_the_literal_without_a_ranker_and_alternatives_work() {
        let m = TempModel::lexicon("lead", &[("বাংলা", 10_000), ("বাংলাদেশ", 8_000)]);
        assert_eq!(m.frequency("বাংলা"), 10_000);
        assert_eq!(m.frequency("নেই"), 0);
        assert_ne!(unsafe { obadh_model_fingerprint(m.model) }, 0);

        // Without a ranker the literal comes first, flagged, then the generator's order.
        let ranked = m.rank("bangla");
        assert_eq!(ranked[0], (ObadhEngine::new().transliterate("bangla"), 1));

        // Other spellings for a committed word.
        let word = "বাংলা";
        let alternatives = unsafe {
            read_sized(|out, cap| {
                obadh_model_alternatives(m.model, word.as_ptr(), word.len(), 5, out, cap)
            })
        };
        assert!(!parse_str_list(&alternatives).is_empty());
    }

    #[test]
    fn a_listed_word_can_be_typed_and_is_treated_like_any_other_word() {
        // The safety list limits what is offered, never what can be typed.
        let listed = "খানকি";
        assert!(crate::safety::is_suppressed(listed));
        let m = TempModel::lexicon(
            "listed",
            &[(listed, 13), ("খানকা", 40), ("খান", 900), ("খানকে", 4_516)],
        );
        // The deterministic output is the word, untouched.
        assert_eq!(preview("khanki"), listed);

        // The ranking leads with it, and it is a known word with its real frequency, so an
        // app's rare-word rule sees it like any other.
        assert_eq!(m.rank("khanki")[0], (listed.to_string(), 1));
        assert_eq!(m.frequency(listed), 13);
        assert!(m
            .detailed("khanki", 8)
            .iter()
            .any(|c| c.text == listed && c.source == 0));

        // Typed as a near miss, it is not offered.
        let ranked = m.rank("khanka");
        assert_eq!(ranked[0], ("খানকা".to_string(), 1));
        assert!(!ranked.iter().any(|(text, _)| text == listed));
        assert!(!m.detailed("khanka", 8).iter().any(|c| c.text == listed));
    }

    #[test]
    fn a_deliberately_typed_word_is_not_corrected_to_its_neighbour() {
        // দীন and দিন are both words; so are ছাঁদ and ছাদ, and পড়া and পরা.
        // A capital or a mark is the user's choice between them.
        let m = TempModel::lexicon(
            "deliberate",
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
        let corrections = |roman: &str| -> Vec<String> {
            m.detailed(roman, 8).into_iter().map(|r| r.text).collect()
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
    }

    #[test]
    fn open_refuses_a_damaged_or_truncated_lexicon() {
        let bytes = fst_bytes(&[
            ("কর", 100),
            ("করা", 101),
            ("করি", 102),
            ("করে", 103),
            ("খান", 104),
            ("গান", 105),
            ("মানুষ", 106),
        ]);
        let open = |name: &str, bytes: &[u8]| {
            let dir = temp_dir(name);
            std::fs::write(dir.join(bundle::LEXICON), bytes).unwrap();
            let (model, status) = unsafe { open_dir(&dir) };
            unsafe { obadh_model_free(model) };
            let _ = std::fs::remove_dir_all(&dir);
            (model.is_null(), status)
        };
        assert_eq!(open("intact", &bytes), (false, 0));
        let invalid = Status::InvalidArtifact as u32;
        let mut damaged = bytes.clone();
        damaged[bytes.len() / 2] ^= 0x55;
        assert_eq!(open("damaged", &damaged), (true, invalid));
        assert_eq!(
            open("truncated", &bytes[..bytes.len() - 7]),
            (true, invalid)
        );
        assert!(open("empty", &[]).0);
    }

    #[test]
    fn word_frequency_reports_counts_presence_and_zero_for_absent_or_invalid() {
        let m = TempModel::lexicon(
            "wordfreq",
            &[
                ("মানুস", 49),
                ("মানুষ", 95_278),
                ("হ\u{09AF}\u{09BC}", 1_252_975),
            ],
        );
        // Exact counts, on the same scale the detailed list reports (one table).
        assert_eq!(m.frequency("মানুস"), 49);
        assert_eq!(m.frequency("মানুষ"), 95_278);
        // The ratio an app's gate keys on: rare real literal against a common correction.
        assert!(m.frequency("মানুষ") / m.frequency("মানুস") >= 100);
        // A host may hand over the precomposed nukta letter; it is the same word.
        assert_eq!(m.frequency("হ\u{09AF}\u{09BC}"), 1_252_975);
        assert_eq!(m.frequency("হ\u{09DF}"), 1_252_975);
        // An absent word is 0, which is also the membership answer.
        assert_eq!(m.frequency("নেই"), 0);
        // Invalid UTF-8 is 0, never a panic.
        let bad = [0xFF, 0xFEu8];
        assert_eq!(
            unsafe { obadh_model_frequency(m.model, bad.as_ptr(), bad.len()) },
            0
        );
    }

    #[test]
    fn detailed_wire_format_is_exhaustive_and_exact() {
        use crate::autocorrect::FstCandidate;
        use crate::autocorrect::FstCandidateSource::*;
        use crate::rank::Evidence;

        // Every source variant, with a mix of present / absent roman_repair_cost,
        // an empty text, and multi-byte text, all round-tripping the layout exactly.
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
                // odd indices carry a roman repair cost; even ones do not (-> 0xFFFF)
                roman_repair_cost: if i % 2 == 1 { Some(i as u16) } else { None },
            })
            .collect();
        let evidence: Vec<Evidence> = candidates.iter().map(Evidence::from).collect();

        let bytes = api::pack_detailed(&evidence);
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
        let empty = api::pack_detailed(&[]);
        assert_eq!(empty, 0u32.to_le_bytes());
        assert!(parse_detailed_list(&empty).is_empty());

        // snprintf contract: a too-small buffer writes nothing and still returns
        // the full needed length.
        let mut small = vec![0u8; bytes.len() - 1];
        let reported = unsafe { write_bytes(&bytes, small.as_mut_ptr(), small.len()) };
        assert_eq!(
            reported,
            bytes.len(),
            "too-small buffer still reports needed length"
        );
        assert!(
            small.iter().all(|&b| b == 0),
            "too-small buffer is not written"
        );
    }

    /// Smileys are the probe's (`obadh_smiley`). The generator offers spellings only: a smiley's
    /// literal is its transliteration, and no ranked item or detailed record is its emoji.
    #[test]
    fn smileys_stay_out_of_the_generator() {
        let m = TempModel::lexicon("emoticons", &[("বাংলা", 10)]);
        let engine = crate::ObadhEngine::new();
        for (input, emoji) in [(":)", "😃"), (":-)", "😃"), (":D", "😄"), (":-D", "😄")] {
            let ranked = m.rank(input);
            assert_eq!(ranked[0], (engine.transliterate(input), 1), "{input}");
            assert!(ranked.iter().all(|(text, _)| text != emoji), "{input}");
            let records = m.detailed(input, 8);
            assert!(
                records.iter().all(|r| r.text != emoji && r.source != 11),
                "{input}"
            );
        }
    }

    #[test]
    fn detailed_records_parse_with_sane_fields() {
        let m = TempModel::lexicon("detailed", &[("বাংলা", 137_381), ("বাংলাদেশ", 8_000)]);
        // A near miss of বাংলা yields at least one correction record whose fields parse.
        let records = m.detailed("bangla", 5);
        assert!(!records.is_empty());
        for record in &records {
            assert!(!record.text.is_empty());
            assert!(record.source <= 10, "unknown source code {}", record.source);
        }
    }

    /// Release-data guard: on the release `bn.fst`, `banhla` reaches বাংলা as
    /// `roman_repair_exact` with roman cost 2 and a very high frequency; an app's gate reads all
    /// three.
    #[cfg(unix)]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "the release files: data, not unsafe code; make test runs it"
    )]
    fn detailed_banhla_on_the_release_lexicon() {
        let Some(m) = TempModel::release("banhla", &[bundle::LEXICON, bundle::LOANWORDS]) else {
            return;
        };
        let top = &m.detailed("banhla", 5)[0];
        assert_eq!(top.text, "বাংলা");
        assert_eq!(top.source, 8, "expected roman_repair_exact");
        assert_eq!(top.roman_repair_cost, 2, "the roman-side cost is 2");
        assert!(top.frequency > 100_000, "বাংলা is a very common word");
    }

    /// The transliteration channel on the release artifacts: casual spellings reach their words
    /// with confidence, deliberate input and non-letters are left alone, and a common word is
    /// never confidently overridden.
    #[cfg(unix)]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "the release files: data, not unsafe code; make test runs it"
    )]
    fn transliteration_channel_on_the_release_artifacts() {
        let plain = [bundle::LEXICON, bundle::LOANWORDS];
        let Some(without) = TempModel::release("nochannel", &plain) else {
            return;
        };
        let Some(m) = TempModel::release(
            "channel",
            &[bundle::LEXICON, bundle::LOANWORDS, bundle::TRANSLITERATION],
        ) else {
            return;
        };
        unsafe {
            assert_eq!(
                obadh_model_part_status(without.model, 1),
                Status::NotSupplied as u32
            );
            assert_eq!(obadh_model_part_status(m.model, 1), 0);
            assert_ne!(
                obadh_model_fingerprint(m.model),
                obadh_model_fingerprint(without.model)
            );
        }
        for (roman, word) in [
            ("valo", "ভালো"),
            ("ato", "এত"),
            ("korchi", "করছি"),
            ("plz", "প্লিজ"),
            ("manus", "মানুষ"),
            ("bondu", "বন্ধু"),
        ] {
            let records = m.detailed(roman, 8);
            if preview(roman) == word {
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
                m.detailed(roman, 8).iter().all(|r| r.source != 12),
                "{roman} reached the channel"
            );
        }
        // A common word the user typed is not confidently replaced.
        for roman in ["amar", "tumi", "kemon", "bangla"] {
            let records = m.detailed(roman, 8);
            assert!(
                records.iter().all(|r| r.source != 12 || r.confidence < 900),
                "{roman}: {:?}",
                records
                    .iter()
                    .map(|r| (&r.text, r.confidence))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// Release-data robustness sweep: the detailed list over a large, diverse input set on the
    /// release `bn.fst`; every record parses, every source code is in range, nothing panics.
    #[cfg(unix)]
    #[test]
    #[cfg_attr(
        miri,
        ignore = "the release files: data, not unsafe code; make test runs it"
    )]
    fn detailed_is_robust_over_the_release_lexicon() {
        let Some(m) = TempModel::release("sweep", &[bundle::LEXICON, bundle::LOANWORDS]) else {
            return;
        };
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
            // parse_detailed_list panics on any framing overrun, so a clean parse is itself the
            // assertion that the layout is well-formed.
            let records = m.detailed(input, 5);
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
    }

    /// Executable contract: the C header declares exactly the exported functions and pins the
    /// same ABI version, so the header cannot drift from the Rust surface.
    #[test]
    fn c_header_matches_the_exported_surface() {
        let source = include_str!("cabi.rs");
        let source = &source[..source.find("#[cfg(test)]").unwrap()];
        let header = include_str!("../include/obadh.h");

        let marker = "extern \"C\" fn ";
        let mut exported = Vec::new();
        for line in source.lines() {
            let Some(index) = line.find(marker) else {
                continue;
            };
            let name: String = line[index + marker.len()..]
                .chars()
                .take_while(|character| character.is_alphanumeric() || *character == '_')
                .collect();
            exported.push(name);
        }
        let missing: Vec<_> = exported
            .iter()
            .filter(|name| !header.contains(&format!("{name}(")))
            .collect();
        assert!(
            missing.is_empty(),
            "C header is missing declarations for: {missing:?}"
        );
        // Every function the header declares is exported.
        let declared: Vec<String> = header
            .split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .filter(|word| word.starts_with("obadh_"))
            .filter(|word| header.contains(&format!("{word}(")))
            .map(str::to_string)
            .collect();
        let stale: Vec<_> = declared
            .iter()
            .filter(|name| !exported.contains(name))
            .collect();
        assert!(stale.is_empty(), "C header declares unexported: {stale:?}");
        assert!(
            header.contains(&format!("#define OBADH_ABI_VERSION {OBADH_ABI_VERSION}")),
            "C header ABI version does not match OBADH_ABI_VERSION"
        );
        for (name, value) in [
            ("OBADH_SMILEY_MAX_BYTES", api::MAX_SMILEY_BYTES),
            ("OBADH_WORD_EMOJI_MAX_BYTES", api::MAX_WORD_EMOJI_BYTES),
        ] {
            assert!(
                header.contains(&format!("#define {name} {value}")),
                "{name} in the C header is not {value}"
            );
        }
    }
}
