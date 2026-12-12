//! The candidate generator, wired once for every build (C ABI, web, tools): the deterministic
//! transliteration, Roman and key-slip repairs, loanwords, the lexicon's edit search and the
//! transliteration channel, folded into one list of corrections with their provenance.

use crate::autocorrect::{
    keep_deliberate_word, key_slip_repaired_outputs, merge_transliteration, roman_repaired_outputs,
    FstLexicon, FstLoanwordMatch, FstRepairedBaseline, FstSuggestOptions, FstSuggestResult,
    LoanwordLexicon, LoanwordSearchOptions, RomanRepairOptions, TranslitModel,
    FST_MAX_LEVENSHTEIN_DISTANCE,
};
use crate::autocorrect::{translit_channel_input, ChannelMemo, SkeletonMemo, TRANSLIT_BEAM};
use crate::rank::{Channel, Evidence, Proposals, Query};
use crate::ObadhEngine;
use std::borrow::Cow;
use std::cell::RefCell;

/// The edit search's candidate budget.
pub const POOL: usize = 24;
/// Corrections returned: the depth the ranker is trained and measured at.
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

/// Check a lexicon FST whole (its stored checksum), so lookups cannot meet a damaged body.
pub fn parse_lexicon(bytes: Bytes) -> Result<FstLexicon<Bytes>, GeneratorError> {
    let map = fst::Map::new(bytes).map_err(|_| GeneratorError::Lexicon)?;
    let lexicon = FstLexicon::from_map(map);
    lexicon.verify().map_err(|_| GeneratorError::Lexicon)?;
    Ok(lexicon)
}

pub fn parse_loanwords(bytes: Vec<u8>) -> Result<LoanwordLexicon<Vec<u8>>, GeneratorError> {
    LoanwordLexicon::from_bytes(bytes).map_err(|_| GeneratorError::Loanwords)
}

pub fn parse_transliteration(bytes: Bytes) -> Result<TranslitModel<Bytes>, GeneratorError> {
    TranslitModel::from_data(bytes).map_err(|_| GeneratorError::Transliteration)
}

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
        Ok(Self::from_parts(
            parse_lexicon(lexicon)?,
            loanwords.map(parse_loanwords).transpose()?,
            translit.map(parse_transliteration).transpose()?,
        ))
    }

    /// A generator over parts already checked by the `parse_*` functions.
    pub fn from_parts(
        lexicon: FstLexicon<Bytes>,
        loanwords: Option<LoanwordLexicon<Vec<u8>>>,
        translit: Option<TranslitModel<Bytes>>,
    ) -> Self {
        Self {
            engine: ObadhEngine::new(),
            lexicon,
            loanwords,
            translit,
        }
    }

    /// Replace (or remove) the transliteration model.
    pub fn set_transliteration(&mut self, translit: Option<Bytes>) -> Result<(), GeneratorError> {
        self.translit = translit.map(parse_transliteration).transpose()?;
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
        self.suggest_kept(input, None)
    }

    /// [`Generator::suggest`], resuming the searches `kept` holds from earlier inputs. The answer
    /// is the same.
    pub(crate) fn suggest_kept(
        &self,
        input: &str,
        kept: Option<&mut TypingMemo>,
    ) -> Option<FstSuggestResult> {
        let (channel, skeletons) = match kept {
            Some(k) => (Some(&mut k.channel), Some(&mut k.skeletons)),
            None => (None, None),
        };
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
            .suggest_kept(
                &baseline,
                &repaired_baselines,
                &loanword_matches,
                options,
                skeletons,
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
            let memo = channel.map(|m| (m, self.lexicon.instance()));
            let channel = model.candidates_in(self.lexicon.map(), input, &baseline, DEPTH, memo);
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

/// Raw keys as the engine reads them. The one key rewrite every client made before calling the
/// engine (iOS `KeyboardComposer.engineInput`): `t` or `T` followed by a single `q` becomes the
/// khanda-ta escape (the `q` turns into two backticks); `tqq` and a capital `Q` stay as typed.
pub fn engine_keys(raw: &str) -> Cow<'_, str> {
    let b = raw.as_bytes();
    let hit = |i: usize| {
        (b[i] == b't' || b[i] == b'T') && b.get(i + 1) == Some(&b'q') && b.get(i + 2) != Some(&b'q')
    };
    if !(0..b.len()).any(hit) {
        return Cow::Borrowed(raw);
    }
    let mut out = String::with_capacity(raw.len() + 2);
    let mut i = 0;
    while i < b.len() {
        if hit(i) {
            out.push(b[i] as char);
            out.push_str("``");
            i += 2;
        } else {
            // Copy up to the next ASCII byte; a multi-byte scalar never contains one.
            let next = (i + 1..b.len())
                .find(|&j| b[j].is_ascii())
                .unwrap_or(b.len());
            out.push_str(&raw[i..next]);
            i = next;
        }
    }
    Cow::Owned(out)
}

/// The transliteration channel for one input, as the ranker reads it.
pub struct TranslitChannel<'a, D: AsRef<[u8]>> {
    model: &'a TranslitModel<D>,
    roman: String,
}

impl<'a, D: AsRef<[u8]>> TranslitChannel<'a, D> {
    /// `None` for input the channel does not read.
    pub fn new(model: &'a TranslitModel<D>, raw: &str) -> Option<Self> {
        translit_channel_input(raw).map(|roman| Self { model, roman })
    }
}

impl<D: AsRef<[u8]>> Channel for TranslitChannel<'_, D> {
    fn score(&self, word: &str) -> Option<f32> {
        self.model.score_word(&self.roman, word)
    }
    fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)> {
        self.model.best_of(&self.roman, words, TRANSLIT_BEAM, limit)
    }
}

/// Work a session keeps from one keystroke to the next, so that typing a word key by key resumes
/// the generator's and the channel's searches instead of starting them over. It holds only
/// answers that are pure functions of what they were computed from (the input, the words asked
/// about, the loaded files, each checked by identity), so it never changes an answer.
#[derive(Default)]
pub(crate) struct TypingMemo {
    channel: ChannelMemo,
    skeletons: SkeletonMemo,
}

/// [`TranslitChannel`] over the work a [`TypingMemo`] keeps.
pub(crate) struct KeptChannel<'c, 'm> {
    channel: &'c TranslitChannel<'c, Bytes>,
    memo: RefCell<&'m mut ChannelMemo>,
}

impl Channel for KeptChannel<'_, '_> {
    fn score(&self, word: &str) -> Option<f32> {
        let mut memo = self.memo.borrow_mut();
        self.channel
            .model
            .score_word_memo(&self.channel.roman, word, &mut memo)
    }
    fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)> {
        let mut memo = self.memo.borrow_mut();
        self.channel
            .model
            .best_of_memo(&self.channel.roman, words, TRANSLIT_BEAM, limit, &mut memo)
    }
}

/// What the generator makes of one keystroke's raw keys: everything a ranking query needs
/// except the committed text. Every caller (C ABI, web, tools) builds queries through this, so
/// the literal, its frequency, the corrections and the channel cannot differ between them.
pub struct Typed<'g> {
    /// The keys as typed (the ranker's Roman features and the channel read these).
    pub roman: String,
    /// The deterministic transliteration of the engine keys.
    pub literal: String,
    /// The literal's lexicon frequency (0 when it is not a lexicon word).
    pub literal_frequency: u64,
    /// The generator's corrections, in its order, at most [`DEPTH`].
    pub candidates: Vec<Evidence>,
    channel: Option<TranslitChannel<'g, Bytes>>,
}

impl Generator {
    /// Build the generator's half of a ranking query from raw keys.
    pub fn typed(&self, raw: &str) -> Typed<'_> {
        self.typed_kept(raw, None)
    }

    /// [`Generator::typed`], resuming the searches `kept` holds.
    pub(crate) fn typed_kept(&self, raw: &str, kept: Option<&mut TypingMemo>) -> Typed<'_> {
        let keys = engine_keys(raw);
        let literal = self.transliterate(&keys);
        let literal_frequency = self.frequency(&literal);
        let candidates = self
            .suggest_kept(&keys, kept)
            .map(|r| {
                r.candidates
                    .iter()
                    .take(DEPTH)
                    .map(Evidence::from)
                    .collect()
            })
            .unwrap_or_default();
        Typed {
            roman: raw.to_string(),
            literal,
            literal_frequency,
            candidates,
            channel: self
                .translit
                .as_ref()
                .and_then(|m| TranslitChannel::new(m, raw)),
        }
    }
}

impl Typed<'_> {
    /// This input's channel over the work `kept` holds, for [`Typed::query`]'s place.
    pub(crate) fn kept_channel<'c, 'm>(
        &'c self,
        kept: &'m mut TypingMemo,
    ) -> Option<KeptChannel<'c, 'm>> {
        self.channel.as_ref().map(|channel| KeptChannel {
            channel,
            memo: RefCell::new(&mut kept.channel),
        })
    }

    /// The ranking query for this input after `committed` (the text before the word).
    pub fn query<'q>(&'q self, committed: &'q str, proposals: Proposals) -> Query<'q> {
        Query {
            roman: &self.roman,
            literal: &self.literal,
            literal_frequency: self.literal_frequency,
            candidates: &self.candidates,
            committed,
            channel: self.channel.as_ref().map(|c| c as &dyn Channel),
            proposals,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::engine_keys;

    #[test]
    fn engine_keys_escape_only_a_single_q_after_t() {
        for (raw, keys) in [
            ("", ""),
            ("utqpol", "ut``pol"),
            ("Tq", "T``"),
            ("tq", "t``"),
            ("tqq", "tqq"),
            ("tQ", "tQ"),
            ("qt", "qt"),
            ("tqtq", "t``t``"),
            ("tqqtq", "tqqt``"),
            ("আtqবা", "আt``বা"),
            ("kotha", "kotha"),
        ] {
            assert_eq!(engine_keys(raw), keys, "{raw}");
        }
    }
}
