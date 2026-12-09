//! The candidate generator, wired once for every build (C ABI, web, tools): the deterministic
//! transliteration, Roman and key-slip repairs, loanwords, the lexicon's edit search and the
//! transliteration channel, folded into one list of corrections with their provenance.

use crate::autocorrect::{
    keep_deliberate_word, key_slip_repaired_outputs, merge_transliteration, roman_repaired_outputs,
    FstLexicon, FstLoanwordMatch, FstRepairedBaseline, FstSuggestOptions, FstSuggestResult,
    LoanwordLexicon, LoanwordSearchOptions, RomanRepairOptions, TranslitModel,
    FST_MAX_LEVENSHTEIN_DISTANCE,
};
use crate::ObadhEngine;

/// The edit search's candidate budget.
pub const POOL: usize = 24;
/// Corrections returned: the depth the ranker was trained and measured on.
pub const DEPTH: usize = 8;

/// Artifact bytes from any owner: a memory map, a heap buffer, a static slice.
pub struct Bytes(Box<dyn AsRef<[u8]> + Send + Sync>);

impl Bytes {
    pub fn new<B: AsRef<[u8]> + Send + Sync + 'static>(bytes: B) -> Self {
        Self(Box::new(bytes))
    }
}

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        (*self.0).as_ref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeneratorError {
    Lexicon,
    Loanwords,
    Transliteration,
}

impl std::fmt::Display for GeneratorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Lexicon => "lexicon artifact is invalid",
            Self::Loanwords => "loanword artifact is invalid",
            Self::Transliteration => "transliteration artifact is invalid",
        })
    }
}

impl std::error::Error for GeneratorError {}

pub struct Generator {
    engine: ObadhEngine,
    lexicon: FstLexicon<Bytes>,
    loanwords: Option<LoanwordLexicon<Vec<u8>>>,
    translit: Option<TranslitModel<Bytes>>,
}

impl Generator {
    /// A generator over a lexicon FST and, optionally, the loanword FST and the transliteration
    /// model. Every artifact is checked whole here: past this point a damaged FST body would
    /// panic on lookup.
    pub fn new(
        lexicon: Bytes,
        loanwords: Option<Vec<u8>>,
        translit: Option<Bytes>,
    ) -> Result<Self, GeneratorError> {
        let map = fst::Map::new(lexicon).map_err(|_| GeneratorError::Lexicon)?;
        let lexicon = FstLexicon::from_map(map);
        lexicon.verify().map_err(|_| GeneratorError::Lexicon)?;
        let loanwords = loanwords
            .map(LoanwordLexicon::from_bytes)
            .transpose()
            .map_err(|_| GeneratorError::Loanwords)?;
        let translit = translit
            .map(TranslitModel::from_data)
            .transpose()
            .map_err(|_| GeneratorError::Transliteration)?;
        Ok(Self {
            engine: ObadhEngine::new(),
            lexicon,
            loanwords,
            translit,
        })
    }

    /// Replace (or remove) the transliteration model.
    pub fn set_transliteration(&mut self, translit: Option<Bytes>) -> Result<(), GeneratorError> {
        self.translit = translit
            .map(TranslitModel::from_data)
            .transpose()
            .map_err(|_| GeneratorError::Transliteration)?;
        Ok(())
    }

    pub fn lexicon_fingerprint(&self) -> u64 {
        self.lexicon.artifact_fingerprint()
    }

    /// 0 when no loanword artifact is loaded.
    pub fn loanwords_fingerprint(&self) -> u64 {
        self.loanwords
            .as_ref()
            .map_or(0, LoanwordLexicon::artifact_fingerprint)
    }

    /// 0 when no transliteration model is loaded.
    pub fn transliteration_fingerprint(&self) -> u64 {
        self.translit
            .as_ref()
            .map_or(0, TranslitModel::artifact_fingerprint)
    }

    pub fn transliteration(&self) -> Option<&TranslitModel<Bytes>> {
        self.translit.as_ref()
    }

    pub fn lexicon(&self) -> &FstLexicon<Bytes> {
        &self.lexicon
    }

    /// The deterministic transliteration of an engine input.
    pub fn transliterate(&self, input: &str) -> String {
        self.engine.transliterate(input)
    }

    /// The lexicon frequency of a word in host spelling (0 when it is not a lexicon word).
    pub fn frequency(&self, word: &str) -> u64 {
        let word = crate::safety::canonical_word(word);
        self.lexicon.exact_frequency(&word).unwrap_or(0)
    }

    /// Every correction for an engine input, best first in the generator's own order, with the
    /// deterministic baseline and its lexicon frequency. `None` for blank input.
    pub fn suggest(&self, input: &str) -> Option<FstSuggestResult> {
        if let Some(result) = crate::emoticon_suggestions(input, DEPTH) {
            return Some(result);
        }
        if input.trim().is_empty() {
            return None;
        }
        let baseline = self.engine.transliterate(input);
        let mut repairs =
            roman_repaired_outputs(input, &baseline, RomanRepairOptions::default(), |text| {
                self.engine.transliterate(text)
            });
        repairs.extend(key_slip_repaired_outputs(
            input,
            &baseline,
            self.lexicon.exact_frequency(&baseline),
            |text| self.engine.transliterate(text),
            |word| self.lexicon.exact_frequency(word).is_some(),
        ));
        let repaired_baselines = repairs
            .iter()
            .map(|repair| FstRepairedBaseline {
                roman_input: repair.roman_input.as_str(),
                bangla_output: repair.bangla_output.as_str(),
                repair_kind: repair.repair_kind,
                repair_cost: repair.repair_cost,
            })
            .collect::<Vec<_>>();
        let loanword_suggestions = match &self.loanwords {
            Some(loanwords) => loanwords
                .suggestions(input, LoanwordSearchOptions::for_input(input))
                .unwrap_or_default(),
            None => Vec::new(),
        };
        let loanword_matches = loanword_suggestions
            .iter()
            .map(|entry| FstLoanwordMatch {
                roman_input: input,
                roman_repair: entry.english.as_str(),
                bangla_output: entry.bangla.as_str(),
                frequency: entry.frequency,
                repair_kind: entry.kind.as_str(),
                repair_cost: entry.edit_cost,
            })
            .collect::<Vec<_>>();
        let options = FstSuggestOptions {
            // With the transliteration channel loaded, the long-range rewrites are its job; the
            // edit search keeps only one-edit slips.
            max_distance: if self.translit.is_some() {
                1
            } else {
                FST_MAX_LEVENSHTEIN_DISTANCE
            },
            max_candidates: POOL,
            response_candidates: DEPTH,
            max_prefix_candidates: DEPTH,
            ..FstSuggestOptions::default()
        };
        let mut result = self
            .lexicon
            .suggest_with_repaired_baselines_and_loanwords(
                &baseline,
                &repaired_baselines,
                &loanword_matches,
                options,
            )
            .ok()?;
        keep_deliberate_word(
            input,
            &baseline,
            result.exact_frequency.is_some(),
            &mut result.candidates,
        );
        result.returned_candidates = result.candidates.len();
        if let Some(model) = &self.translit {
            let channel = model.candidates(self.lexicon.map(), input, &baseline, DEPTH);
            if !channel.is_empty() {
                let others = std::mem::take(&mut result.candidates);
                result.candidates = merge_transliteration(channel, others, DEPTH);
                result.returned_candidates = result.candidates.len();
            }
        }
        Some(result)
    }

    /// The literal first, then the corrections, without repeats, at most `limit` (1 to DEPTH).
    pub fn compose(&self, input: &str, limit: usize) -> Vec<String> {
        if input.trim().is_empty() {
            return Vec::new();
        }
        let limit = limit.clamp(1, DEPTH);
        let mut out = Vec::with_capacity(limit);
        if let Some(result) = crate::emoticon_suggestions(input, limit.saturating_sub(1)) {
            out.push(result.baseline);
            out.extend(result.candidates.into_iter().map(|c| c.text));
            return out;
        }
        out.push(self.engine.transliterate(input));
        let corrections = self
            .suggest(input)
            .map(|r| r.candidates)
            .unwrap_or_default();
        for c in corrections.into_iter().take(limit.saturating_sub(1)) {
            if out.len() >= limit {
                break;
            }
            if !out.contains(&c.text) {
                out.push(c.text);
            }
        }
        out
    }

    /// Other spellings for an already-composed Bangla word (a re-correction menu): the lexicon
    /// only, no Roman repairs or loanwords.
    pub fn alternatives(&self, word: &str, limit: usize) -> Vec<String> {
        if word.trim().is_empty() {
            return Vec::new();
        }
        // Host text may spell য় ড় ঢ় or ো differently from the lexicon.
        let word = crate::safety::canonical_word(word);
        let limit = limit.clamp(1, DEPTH);
        let options = FstSuggestOptions {
            max_distance: FST_MAX_LEVENSHTEIN_DISTANCE,
            max_candidates: POOL,
            response_candidates: limit,
            max_prefix_candidates: limit,
            ..FstSuggestOptions::default()
        };
        self.lexicon
            .suggest_with_repaired_baselines_and_loanwords(word.as_ref(), &[], &[], options)
            .map(|r| {
                r.candidates
                    .into_iter()
                    .map(|c| c.text)
                    .take(limit)
                    .collect()
            })
            .unwrap_or_default()
    }
}
