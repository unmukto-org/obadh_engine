//! `Session`: answers about the text before the cursor.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::Array;
use wasm_bindgen::prelude::*;

use super::model::Model;
use super::personal::Personal;
use super::{fail, records, seconds, text, uint, OrThrow, Result};
use crate::api;
use crate::bundle::{Bundle, Status};
use crate::personal;
use crate::session;

/// Answers about the text before the cursor. It shares its model and its personal store, so
/// freeing either JavaScript object leaves the session working.
#[wasm_bindgen]
pub struct Session {
    bundle: Rc<Bundle>,
    personal: Option<Rc<RefCell<personal::Personal>>>,
    session: session::Session,
}

#[wasm_bindgen]
impl Session {
    /// A session on `model` without a personal store.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &Model) -> Session {
        Self::open(model, None)
    }

    /// A session on `model` that reads `personal`. (wasm-bindgen takes no optional borrowed
    /// handle, so the two cases are two calls.)
    #[wasm_bindgen(js_name = withPersonal)]
    pub fn with_personal(model: &Model, personal: &Personal) -> Session {
        Self::open(model, Some(Rc::clone(&personal.store)))
    }

    /// Bring obadh-lm's view up to date with `committed` ahead of the next call (optional: every
    /// call syncs itself). `false` when there is no obadh-lm to read it.
    pub fn sync(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
    ) -> Result<bool> {
        let committed = text(&committed)?;
        Ok(self.session.sync(api::committed_window(&committed)))
    }

    /// Next words after `committed`, best first, at most `limit` (clamped to 8). Next words only:
    /// non-empty `keys` throw `UnsupportedMode`.
    #[wasm_bindgen(unchecked_return_type = "NextWord[]")]
    pub fn suggest(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] keys: JsValue,
        limit: f64,
        now: f64,
    ) -> Result<Array> {
        let (committed, keys) = (text(&committed)?, text(&keys)?);
        let (limit, now) = (uint(limit)?, seconds(now)?);
        let personal = self.personal.as_ref().map(|p| p.borrow());
        let list = api::next_words(
            &mut self.session,
            personal.as_deref(),
            &committed,
            &keys,
            limit,
            now,
        )
        .or_throw()?;
        Ok(records::next_words(&list))
    }

    /// obadh-lm's log-probability of each word as the next word after `committed`, in the order
    /// given (at most 64 words of 256 UTF-8 bytes, 16 KiB in all). Throws `NoModel` without
    /// obadh-lm.
    #[wasm_bindgen(unchecked_return_type = "WordScore[]")]
    pub fn score(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string[]")] words: JsValue,
    ) -> Result<Array> {
        let committed = text(&committed)?;
        if !Array::is_array(&words) {
            return fail(Status::InvalidArgument);
        }
        let words: &Array = words.unchecked_ref();
        // More words than the bound are refused before any is converted.
        if words.length() as usize > api::MAX_SCORE_WORDS {
            return fail(Status::InputTooLong);
        }
        let words = words
            .iter()
            .map(|w| text(&w))
            .collect::<Result<Vec<String>>>()?;
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let scores = api::score(&mut self.session, &committed, &words).or_throw()?;
        Ok(records::word_scores(&scores))
    }

    /// Rank the candidates for the word being typed (raw `keys`) after `committed`. `mode` 1 (the
    /// gate) adds the generator's original list at `gateLimit` (1 to 8). Without a ranker the
    /// generator's order comes back with `probabilities: false` and the reason; any other mode
    /// throws `UnsupportedMode`.
    #[wasm_bindgen(unchecked_return_type = "Ranking")]
    pub fn rank(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] keys: JsValue,
        mode: f64,
        #[wasm_bindgen(js_name = gateLimit)] gate_limit: f64,
    ) -> Result<JsValue> {
        let (committed, keys) = (text(&committed)?, text(&keys)?);
        let (mode, gate_limit) = (uint(mode)?, uint(gate_limit)?);
        let response = api::rank(
            &self.bundle,
            &mut self.session,
            &committed,
            &keys,
            mode,
            gate_limit,
        )
        .or_throw()?;
        Ok(records::ranking(&response))
    }
}

impl Session {
    fn open(model: &Model, personal: Option<Rc<RefCell<personal::Personal>>>) -> Session {
        Session {
            session: session::Session::new(model.bundle.language_model().cloned()),
            bundle: Rc::clone(&model.bundle),
            personal,
        }
    }
}
