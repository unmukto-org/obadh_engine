//! `Model`: every file the engine reads, opened together.

use std::rc::Rc;

use js_sys::{Object, Reflect, Uint8Array};
use wasm_bindgen::prelude::*;

use super::{fail, records, text, uint, OrThrow, Result};
use crate::api;
use crate::bundle::{self, Bundle, Input, Inputs, Status};
use crate::generator::Bytes;

/// Every file the engine reads, opened together as one immutable set. Sessions keep their own
/// reference, so freeing a model never invalidates them.
#[wasm_bindgen]
pub struct Model {
    pub(crate) bundle: Rc<Bundle>,
}

const NAMES: [&str; 6] = [
    bundle::LEXICON,
    bundle::LOANWORDS,
    bundle::TRANSLITERATION,
    bundle::LANGUAGE_MODEL,
    bundle::RANKER,
    bundle::WORD_EMOJI,
];

#[wasm_bindgen]
impl Model {
    /// Open a model from its files, keyed by their fixed names (`bn.fst` required). Each file is
    /// copied in, so the caller may drop its bytes afterwards. Throws `UnreadableFile` without a
    /// lexicon, `InvalidArtifact` for a bad one, and `InvalidArgument` for an unknown name or a
    /// value that is not a `Uint8Array`. A missing or bad optional file is never an error: see
    /// `parts()`.
    pub fn open(
        #[wasm_bindgen(unchecked_param_type = "ModelFiles")] files: JsValue,
    ) -> Result<Model> {
        if !files.is_object() {
            return fail(Status::InvalidArgument);
        }
        let object: &Object = files.unchecked_ref();
        for key in Object::keys(object).iter() {
            let known = key.as_string().is_some_and(|k| NAMES.contains(&k.as_str()));
            if !known {
                return fail(Status::InvalidArgument);
            }
        }
        let input = |name: &str| -> Result<Input> {
            let value = Reflect::get(object, &JsValue::from_str(name))?;
            if value.is_undefined() {
                return Ok(Input::Missing);
            }
            match value.dyn_into::<Uint8Array>() {
                Ok(array) => Ok(Input::Bytes(Bytes::new(array.to_vec()))),
                Err(_) => fail(Status::InvalidArgument),
            }
        };
        let inputs = Inputs {
            lexicon: input(bundle::LEXICON)?,
            loanwords: input(bundle::LOANWORDS)?,
            transliteration: input(bundle::TRANSLITERATION)?,
            language_model: input(bundle::LANGUAGE_MODEL)?,
            ranker: input(bundle::RANKER)?,
            word_emoji: input(bundle::WORD_EMOJI)?,
        };
        let bundle = Bundle::load(inputs).or_throw()?;
        Ok(Model {
            bundle: Rc::new(bundle),
        })
    }

    /// What happened to each optional part.
    #[wasm_bindgen(unchecked_return_type = "Parts")]
    pub fn parts(&self) -> JsValue {
        records::parts(&self.bundle.parts())
    }

    /// Identity of the whole opened set: equal fingerprints mean the same files with the same
    /// outcomes.
    pub fn fingerprint(&self) -> u64 {
        self.bundle.fingerprint()
    }

    /// The generator's corrections for raw keys in its own order, at most `limit` (1 to 8): the
    /// list the apps' auto-insert gates read.
    #[wasm_bindgen(unchecked_return_type = "Correction[]")]
    pub fn detailed(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] keys: JsValue,
        limit: f64,
    ) -> Result<js_sys::Array> {
        let list = api::detailed(&self.bundle, &text(&keys)?, uint(limit)?).or_throw()?;
        Ok(records::corrections(&list))
    }

    /// Other spellings for a committed Bangla word (a re-correction menu), lexicon only.
    #[wasm_bindgen(unchecked_return_type = "string[]")]
    pub fn alternatives(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
        limit: f64,
    ) -> Result<js_sys::Array> {
        let list = api::alternatives(&self.bundle, &text(&word)?, uint(limit)?).or_throw()?;
        Ok(records::strings(&list))
    }

    /// The emoji for the words that end `before`: of the last three words the longest key wins.
    /// `before` ends where its last word ends, the text before the caret when the caret is not
    /// inside a word; any length is taken and its last 4,096 bytes are read. `words` is 0 when
    /// nothing matched or the model has no word emoji file.
    #[wasm_bindgen(js_name = wordEmoji, unchecked_return_type = "WordEmoji")]
    pub fn word_emoji(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] before: JsValue,
    ) -> Result<JsValue> {
        let found = api::word_emoji(&self.bundle, &text(&before)?).or_throw()?;
        Ok(records::word_emoji(&found))
    }

    /// The lexicon frequency of a word in host spelling; `0n` when it is not a lexicon word.
    pub fn frequency(
        &self,
        #[wasm_bindgen(unchecked_param_type = "string")] word: JsValue,
    ) -> Result<u64> {
        Ok(self.bundle.generator().frequency(&text(&word)?))
    }
}
