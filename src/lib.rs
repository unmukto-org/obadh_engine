//! Obadh Engine: Roman keystrokes to Bangla, and the suggestions a keyboard shows around them.
//!
//! The core transliterator is rule-based: Roman input becomes Bangla because an Obadh rule says
//! so, not because a dictionary or model guessed a word. The layers above it are separate:
//!
//! - [`engine`]: the deterministic tokenizer and transliterator ([`ObadhEngine`]).
//! - [`autocorrect`] and [`generator`]: candidates for the word being typed, searched over
//!   memory-mapped FST artifacts, each with its provenance ([`FstCandidate`]).
//! - [`bundle`]: every artifact opened together as one immutable set.
//! - [`session`], [`neural`], [`rank`], [`suggest`]: obadh-lm, the context window, correction
//!   ranking and next words.
//! - [`personal`]: on-device personal learning, as bytes the app stores.
//! - [`api`]: the operations the C ABI ([`cabi`], feature `cabi`, `include/obadh.h`) and the
//!   browser bindings (feature `wasm`) transport.
//!
//! The engine ranks and never replaces text; the decision to apply a candidate is the app's. The
//! default feature set is empty. See the
//! [README](https://github.com/nsssayom/obadh_engine#readme) and `docs/design/engine-1.0.md`.

pub mod api;
pub mod autocorrect;
pub mod bundle;
#[cfg(all(feature = "cabi", not(target_arch = "wasm32")))]
pub mod cabi;
pub mod definitions;
pub mod engine;
pub mod fingerprint;
pub mod generator;
pub mod neural;
pub mod neural_text;
pub mod personal;
pub mod rank;
pub mod safety;
pub mod session;
pub mod suggest;
#[cfg(feature = "wasm")]
pub mod wasm;

// Re-export commonly used types for convenience
pub use autocorrect::{
    build_loanword_bytes, emoticon_emoji, emoticon_suggestions, is_loanword_key,
    key_slip_repaired_outputs, merge_transliteration, roman_repair_beam, roman_repaired_outputs,
    translit_channel_input, weighted_edit_distance, EditCost, FstCandidate, FstCandidateSource,
    FstLexicon, FstLoanwordMatch, FstRepairedBaseline, FstSuggestError, FstSuggestOptions,
    FstSuggestResult, LoanwordArtifactError, LoanwordEntry, LoanwordLexicon, LoanwordMatch,
    LoanwordSearchOptions, LoanwordSuggestion, LoanwordSuggestionKind, RomanRepair,
    RomanRepairKind, RomanRepairOptions, RomanRepairedOutput, TranslitArtifactError,
    TranslitCandidate, TranslitModel, DEFAULT_FST_MAX_DISTANCE, DEFAULT_FST_PREFIX_CANDIDATES,
    DEFAULT_LOANWORD_FUZZY_CANDIDATES, DEFAULT_ROMAN_REPAIR_BEAM_SIZE,
    FST_MAX_LEVENSHTEIN_DISTANCE, LOANWORD_FUZZY_MAX_DISTANCE, TRANSLIT_MAX_INPUT,
};
pub use engine::{PhoneticUnit, PhoneticUnitType, Token, TokenType, Tokenizer};
pub use engine::{SanitizeResult, Sanitizer};
pub use fingerprint::{artifact_fingerprint, verify_artifact_fingerprint, FingerprintMismatch};
#[cfg(feature = "wasm")]
pub use wasm::ObadhaWasm;

/// Main entry point for the Obadh transliteration engine
pub struct ObadhEngine {
    transliterator: engine::Transliterator,
}

impl ObadhEngine {
    /// Create a new engine with default settings
    pub fn new() -> Self {
        Self {
            transliterator: engine::Transliterator::new(),
        }
    }

    /// Transliterate Roman text to Bengali.
    ///
    /// Strict: if any character is unsupported, the whole input is returned
    /// unchanged.
    pub fn transliterate(&self, text: &str) -> String {
        self.transliterator.transliterate(text)
    }

    /// Transliterate Roman text after dropping unsupported characters.
    pub fn transliterate_lenient(&self, text: &str) -> String {
        self.transliterator.transliterate_lenient(text)
    }

    /// Sanitize input text to ensure it contains only valid characters
    pub fn sanitize(&self, text: &str) -> SanitizeResult {
        self.transliterator.sanitize(text)
    }

    /// Tokenize input text into words and other tokens
    pub fn tokenize(&self, text: &str) -> Vec<Token> {
        self.transliterator.tokenize(text)
    }

    /// Transliterate already-tokenized input to Bengali.
    ///
    /// Best effort, unlike [`Self::transliterate`]: supported tokens are rendered
    /// and unsupported characters pass through, so `"ké"` gives `"কé"`.
    /// Incremental keyboards rely on this to keep rendering the active word.
    pub fn transliterate_tokens(&self, tokens: &[Token]) -> String {
        self.transliterator.transliterate_tokens(tokens)
    }

    /// Transliterate one token using its surrounding tokenized context.
    pub fn transliterate_token_at(&self, tokens: &[Token], index: usize) -> Option<String> {
        self.transliterator.transliterate_token_at(tokens, index)
    }

    /// Tokenize a word into phonetic units for Bengali transliteration
    pub fn tokenize_phonetic(&self, word: &str) -> Vec<PhoneticUnit> {
        self.transliterator.tokenize_phonetic(word)
    }

    /// Tokenize a word into a caller-owned phonetic-unit buffer.
    ///
    /// The buffer is cleared before use and then reused. Prefer this method for
    /// high-frequency editor or typing integrations that repeatedly analyze the
    /// active word.
    pub fn tokenize_phonetic_into(&self, word: &str, units: &mut Vec<PhoneticUnit>) {
        self.transliterator.tokenize_phonetic_into(word, units);
    }

    /// Get a new tokenizer instance for custom tokenization
    pub fn get_tokenizer(&self) -> Tokenizer {
        Tokenizer::new()
    }
}

impl Default for ObadhEngine {
    fn default() -> Self {
        Self::new()
    }
}
