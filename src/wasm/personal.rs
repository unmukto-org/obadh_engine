//! `Personal`: the user's personal store.

use std::cell::RefCell;
use std::rc::Rc;

use js_sys::Uint8Array;
use wasm_bindgen::prelude::*;

use super::model::Model;
use super::{big, fail, seconds, text, uint, OrThrow, Result};
use crate::api;
use crate::bundle::{Bundle, Status};
use crate::personal;

/// The user's personal store. A session shares it, so learning shows in that session's next
/// words at once.
#[wasm_bindgen]
pub struct Personal {
    pub(crate) store: Rc<RefCell<personal::Personal>>,
}

impl Default for Personal {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Personal {
    /// A new, empty store with the design's settings.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Personal {
        Personal {
            store: Rc::new(RefCell::new(personal::Personal::default())),
        }
    }

    /// Replace the store with a snapshot from `export()`, only when it parses. `clearMarker` is
    /// the app's last clear (a snapshot from before it is refused). Throws
    /// `PersonalStoreNewer`, `PersonalStoreCorrupt`, `PersonalStoreBeforeClear` or
    /// `PersonalStoreTooLarge`, leaving the store as it was.
    #[wasm_bindgen(js_name = import)]
    pub fn import(
        &self,
        bytes: &Uint8Array,
        #[wasm_bindgen(js_name = clearMarker, unchecked_param_type = "bigint")]
        clear_marker: JsValue,
        now: f64,
    ) -> Result<()> {
        let (marker, now) = (big(clear_marker)?, seconds(now)?);
        match api::import(&mut self.store.borrow_mut(), &bytes.to_vec(), marker, now) {
            Status::Ok => Ok(()),
            s => fail(s),
        }
    }

    /// The store as bytes for `import()`.
    #[wasm_bindgen(js_name = export)]
    pub fn export(&self) -> Vec<u8> {
        self.store.borrow().export()
    }

    /// The store's generation, advanced by every clear.
    #[wasm_bindgen(getter)]
    pub fn generation(&self) -> u64 {
        self.store.borrow().generation()
    }

    /// Forget everything and move to `generation` (the app's clear marker).
    pub fn clear(
        &self,
        #[wasm_bindgen(unchecked_param_type = "bigint")] generation: JsValue,
    ) -> Result<()> {
        let generation = big(generation)?;
        self.store.borrow_mut().clear(generation);
        Ok(())
    }

    /// Learn one committed word after `committed` (events: 0 typed literal, 1 automatic
    /// substitution kept, 2 tapped suggestion, 3 explicit keep, 4 undo). Returns a receipt for
    /// `unlearn()`, or `0n` when nothing was learned. `model` supplies lexicon membership. Throws
    /// `UnknownEvent`.
    pub fn learn(
        &self,
        model: &Model,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
        event: f64,
        now: f64,
    ) -> Result<u64> {
        self.learn_in(Some(&model.bundle), committed, word, event, now)
    }

    /// `learn()` before a model is open: lexicon membership is unknown, so the weak protection
    /// of words outside the lexicon is skipped.
    #[wasm_bindgen(js_name = learnWithoutModel)]
    pub fn learn_without_model(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] committed: JsValue,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
        event: f64,
        now: f64,
    ) -> Result<u64> {
        self.learn_in(None, committed, word, event, now)
    }

    /// Undo what one learned event still contributes. `false` when the receipt no longer applies
    /// (already undone, or the store was cleared or replaced since).
    pub fn unlearn(
        &self,
        #[wasm_bindgen(unchecked_param_type = "bigint")] receipt: JsValue,
    ) -> Result<bool> {
        let receipt = big(receipt)?;
        Ok(api::unlearn(&mut self.store.borrow_mut(), receipt) == Status::Ok)
    }

    /// Restore a protected word from a stored record (its score as of `updated`). Throws
    /// `InvalidArgument` when the word or score is not accepted.
    #[wasm_bindgen(js_name = restoreProtection)]
    pub fn restore_protection(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
        score: f64,
        updated: f64,
        now: f64,
    ) -> Result<()> {
        let word = text(&word)?;
        let (updated, now) = (seconds(updated)?, seconds(now)?);
        if self
            .store
            .borrow_mut()
            .restore_protection(&word, score, updated, now)
        {
            Ok(())
        } else {
            fail(Status::InvalidArgument)
        }
    }

    /// Whether `word` has earned protection from automatic replacement.
    #[wasm_bindgen(js_name = isProtected)]
    pub fn is_protected(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
        now: f64,
    ) -> Result<bool> {
        let word = text(&word)?;
        Ok(self.store.borrow().is_protected(&word, seconds(now)?))
    }
}

impl Personal {
    fn learn_in(
        &self,
        bundle: Option<&Bundle>,
        committed: JsValue,
        word: JsValue,
        event: f64,
        now: f64,
    ) -> Result<u64> {
        let (committed, word) = (text(&committed)?, text(&word)?);
        let (event, now) = (uint(event)?, seconds(now)?);
        api::learn(
            &mut self.store.borrow_mut(),
            bundle,
            &committed,
            &word,
            event,
            now,
        )
        .or_throw()
    }
}
