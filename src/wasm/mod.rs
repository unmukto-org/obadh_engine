//! The web build: the engine's operations for JavaScript, behind the `wasm` feature (web design
//! section 1).
//!
//! A transport over [`crate::api`], as the C ABI is, adding no behaviour of its own. Results are
//! plain JavaScript objects under one TypeScript schema ([`records`]); every 64-bit value is a
//! `bigint`; every optional field is `null` when absent. A failed call throws an `Error` whose
//! `name` is the status name and whose `status` is the code shared with the C ABI. Outcomes that
//! are not failures are values, listed with each call.

use js_sys::{Error, JsString, Reflect};
use wasm_bindgen::prelude::*;

use crate::api;
use crate::bundle::Status;

mod model;
mod personal;
mod records;
mod session;

pub use model::Model;
pub use personal::Personal;
pub use session::Session;

#[wasm_bindgen(start)]
fn start() {
    console_error_panic_hook::set_once();
}

/// The thrown error for a status: an `Error` with the status's name and code.
pub(crate) fn error(status: Status) -> JsValue {
    let e = Error::new(&format!("obadh: {}", status.describe()));
    e.set_name(status.name());
    let _ = Reflect::set(&e, &"status".into(), &(status as u32).into());
    e.into()
}

pub(crate) type Result<T> = std::result::Result<T, JsValue>;

pub(crate) fn fail<T>(status: Status) -> Result<T> {
    Err(error(status))
}

pub(crate) trait OrThrow<T> {
    fn or_throw(self) -> Result<T>;
}

impl<T> OrThrow<T> for std::result::Result<T, Status> {
    fn or_throw(self) -> Result<T> {
        self.map_err(error)
    }
}

/// A string argument, which must be well-formed UTF-16. The conversion to UTF-8 replaces an
/// unpaired surrogate with U+FFFD, so a result without U+FFFD needs no further check; otherwise
/// the original is scanned, since the text may hold U+FFFD itself.
pub(crate) fn text(value: &JsValue) -> Result<String> {
    let Some(s) = value.as_string() else {
        return fail(Status::InvalidArgument);
    };
    if s.contains('\u{FFFD}') && !value.unchecked_ref::<JsString>().is_valid_utf16() {
        return fail(Status::InvalidUtf8);
    }
    Ok(s)
}

/// A whole number of seconds: a safe, non-negative integer. Anything else is never read as a
/// time.
pub(crate) fn seconds(value: f64) -> Result<u64> {
    const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= MAX_SAFE_INTEGER {
        Ok(value as u64)
    } else {
        fail(Status::InvalidArgument)
    }
}

/// A count, limit, mode or code: an integer from 0 to 2^32 - 1, never wrapped.
pub(crate) fn uint(value: f64) -> Result<u32> {
    if value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= f64::from(u32::MAX) {
        Ok(value as u32)
    } else {
        fail(Status::InvalidArgument)
    }
}

/// A 64-bit value: a `bigint` from 0 to 2^64 - 1, never wrapped.
pub(crate) fn big(value: JsValue) -> Result<u64> {
    if !value.is_bigint() {
        return fail(Status::InvalidArgument);
    }
    u64::try_from(value).map_err(|_| error(Status::InvalidArgument))
}

/// Transliterate Roman text to Bengali; unsupported characters are kept as they are.
#[wasm_bindgen(unchecked_return_type = "string")]
pub fn transliterate(
    #[wasm_bindgen(unchecked_param_type = "string")] input: JsValue,
) -> Result<String> {
    Ok(api::default_engine().transliterate(&text(&input)?))
}

/// Transliterate Roman text to Bengali after dropping unsupported characters.
#[wasm_bindgen(js_name = transliterateLenient, unchecked_return_type = "string")]
pub fn transliterate_lenient(
    #[wasm_bindgen(unchecked_param_type = "string")] input: JsValue,
) -> Result<String> {
    Ok(api::default_engine().transliterate_lenient(&text(&input)?))
}

/// The deterministic preview of raw keys: exactly the literal `Session.rank` returns for them.
/// Needs no model.
#[wasm_bindgen(js_name = transliterateKeys, unchecked_return_type = "string")]
pub fn transliterate_keys(
    #[wasm_bindgen(unchecked_param_type = "string")] keys: JsValue,
) -> Result<String> {
    api::transliterate_keys(&text(&keys)?).or_throw()
}

/// Is this whole token, as typed, a smiley, and does a longer smiley start with it? `mode` 0 is
/// strict; 1 lets a Bangla digit match the ASCII digit in its place. Needs no model.
#[wasm_bindgen(unchecked_return_type = "Smiley")]
pub fn smiley(
    #[wasm_bindgen(unchecked_param_type = "string")] keys: JsValue,
    mode: f64,
) -> Result<JsValue> {
    let s = api::smiley(&text(&keys)?, uint(mode)?).or_throw()?;
    Ok(records::smiley(&s))
}

/// The engine's version.
#[wasm_bindgen(js_name = engineVersion)]
pub fn engine_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Every status name, indexed by its code.
#[wasm_bindgen(js_name = statusNames, unchecked_return_type = "StatusName[]")]
pub fn status_names() -> js_sys::Array {
    Status::ALL
        .iter()
        .map(|s| JsValue::from(s.name()))
        .collect()
}

/// The input bounds the engine enforces.
#[wasm_bindgen(unchecked_return_type = "Limits")]
pub fn limits() -> JsValue {
    records::object(&[
        ("preeditScalars", api::MAX_PREEDIT_SCALARS.into()),
        ("preeditBytes", api::MAX_PREEDIT_BYTES.into()),
        ("committedBytes", api::MAX_COMMITTED_BYTES.into()),
        ("scoreWords", api::MAX_SCORE_WORDS.into()),
        ("scoreWordBytes", api::MAX_SCORE_WORD_BYTES.into()),
        ("scoreTextBytes", api::MAX_SCORE_TEXT_BYTES.into()),
    ])
}
