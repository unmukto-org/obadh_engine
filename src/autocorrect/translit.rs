//! Learned transliteration channel: how people actually spell Bangla words in
//! Roman letters, searched against the lexicon.
//!
//! The model is a graphone trigram. A graphone pairs a Roman chunk (0 to 3
//! letters) with a Bangla chunk (0 to 3 code points), so `kor→কর`, `ta→টা` and
//! `o→∅` (an inherent vowel) are single units, and the trigram scores them in
//! context. It is trained offline from aligned word pairs
//! (`tools/autocorrect/translit/`).
//!
//! Decoding is a beam search over (Roman position, lexicon FST node, graphone
//! history). Every Bangla chunk must continue a path in the lexicon, so the
//! search only ever proposes real words, and a word's score is the joint
//! log-probability of the typed letters and that word. The caller adds the
//! word's frequency and decides how to rank and gate.
//!
//! This layer sits above the deterministic core and never changes it.
//!
//! # Artifact layout (`OBTRANS1`, version 1, little-endian)
//!
//! ```text
//! [8]  magic "OBTRANS1"
//! [u32 version][u32 graphones G][u32 bigrams][u32 trigrams][u32 trigram_bows]
//! [u32 roman_blob_len][u32 bangla_blob_len][u32 reserved]
//! G   x [u32 roman_off][u32 bangla_off][u8 roman_len][u8 bangla_len][u16 pad]
//! G   x [f32 logp][f32 bigram_context_backoff]        unigram
//! B2  x [u32 (h << 16 | g)][f32 logp]                  sorted by key
//! B3  x [u64 (h1 << 32 | h2 << 16 | g)][f32 logp]      sorted by key
//! BW  x [u32 (h1 << 16 | h2)][f32 backoff]             sorted by key
//! roman blob, bangla blob (UTF-8)
//! ```
//!
//! Graphone 0 is the word start and 1 the word end. Ids from 2 are sorted by
//! (Roman chunk, Bangla chunk), so every Roman chunk owns one contiguous id
//! range. Probabilities are natural logs.

use std::fmt;

use super::fst_lexicon::{FstCandidate, FstCandidateSource};

const MAGIC: &[u8; 8] = b"OBTRANS1";
const VERSION: u32 = 1;
const HEADER: usize = 40;
const BOS: u16 = 0;
const EOS: u16 = 1;
const MAX_ROMAN_CHUNK: usize = 3;
/// Longest Roman input the channel decodes; longer tokens are left to the
/// other channels.
pub const TRANSLIT_MAX_INPUT: usize = 24;
const MAX_WORD_BYTES: usize = 72;

/// Why a transliteration artifact was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranslitArtifactError {
    BadMagic,
    UnsupportedVersion(u32),
    Truncated,
    TooManyGraphones(u32),
    BadBlobRange,
}

impl fmt::Display for TranslitArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not a transliteration artifact"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported transliteration artifact version {v}")
            }
            Self::Truncated => write!(f, "transliteration artifact is truncated"),
            Self::TooManyGraphones(n) => write!(f, "{n} graphones exceed the 16-bit id space"),
            Self::BadBlobRange => write!(f, "graphone text points outside its blob"),
        }
    }
}

impl std::error::Error for TranslitArtifactError {}

/// A loaded transliteration channel. Holds the artifact bytes (owned or mapped)
/// and reads every table in place.
pub struct TranslitModel<D: AsRef<[u8]> = Vec<u8>> {
    data: D,
    graphones: usize,
    table: usize,
    unigrams: usize,
    bigrams: (usize, usize),
    trigrams: (usize, usize),
    bows: (usize, usize),
    roman_blob: usize,
    bangla_blob: usize,
}

/// One decoded word with its channel score.
#[derive(Debug, Clone, PartialEq)]
pub struct TranslitCandidate {
    pub text: String,
    /// Joint log-probability of the typed letters and this word, summed over
    /// the segmentations the beam kept.
    pub channel_logp: f32,
    /// Lexicon frequency of the word.
    pub frequency: u64,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Start of each table, then the total length, for the header's counts:
/// `[table, unigrams, bigrams, trigrams, bows, roman blob, bangla blob, end]`.
/// Computed in `u64` so a 32-bit target cannot wrap. `None` on overflow.
fn table_offsets(g: u32, nb: u32, nt: u32, nw: u32, rl: u32, bl: u32) -> Option<[u64; 8]> {
    let table = HEADER as u64;
    let unigrams = table.checked_add(12 * u64::from(g))?;
    let bigrams = unigrams.checked_add(8 * u64::from(g))?;
    let trigrams = bigrams.checked_add(8 * u64::from(nb))?;
    let bows = trigrams.checked_add(12 * u64::from(nt))?;
    let roman_blob = bows.checked_add(8 * u64::from(nw))?;
    let bangla_blob = roman_blob.checked_add(u64::from(rl))?;
    let end = bangla_blob.checked_add(u64::from(bl))?;
    Some([
        table,
        unigrams,
        bigrams,
        trigrams,
        bows,
        roman_blob,
        bangla_blob,
        end,
    ])
}

impl<D: AsRef<[u8]>> TranslitModel<D> {
    pub fn from_data(data: D) -> Result<Self, TranslitArtifactError> {
        let b = data.as_ref();
        if b.len() < HEADER {
            return Err(TranslitArtifactError::Truncated);
        }
        if &b[..8] != MAGIC {
            return Err(TranslitArtifactError::BadMagic);
        }
        let version = u32_at(b, 8);
        if version != VERSION {
            return Err(TranslitArtifactError::UnsupportedVersion(version));
        }
        let g = u32_at(b, 12);
        if g > u32::from(u16::MAX) {
            return Err(TranslitArtifactError::TooManyGraphones(g));
        }
        // Ids 0 and 1 are the word start and end; decoding reads their rows.
        if g < 2 {
            return Err(TranslitArtifactError::Truncated);
        }
        let (nb, nt, nw) = (u32_at(b, 16), u32_at(b, 20), u32_at(b, 24));
        let (rl, bl) = (u32_at(b, 28), u32_at(b, 32));
        let offsets = table_offsets(g, nb, nt, nw, rl, bl)
            .filter(|offsets| offsets[7] == b.len() as u64)
            .ok_or(TranslitArtifactError::Truncated)?;
        // Every offset is at most the file length, so it fits usize.
        let [table, unigrams, bigrams, trigrams, bows, roman_blob, bangla_blob, _] =
            offsets.map(|offset| offset as usize);
        let (g, nb, nt, nw) = (g as usize, nb as usize, nt as usize, nw as usize);
        let (rl, bl) = (rl as usize, bl as usize);
        let model = Self {
            data,
            graphones: g,
            table,
            unigrams,
            bigrams: (bigrams, nb),
            trigrams: (trigrams, nt),
            bows: (bows, nw),
            roman_blob,
            bangla_blob,
        };
        for id in 0..g {
            let (ro, bo, rn, bn) = model.entry(id);
            if ro + rn > rl || bo + bn > bl || rn > MAX_ROMAN_CHUNK {
                return Err(TranslitArtifactError::BadBlobRange);
            }
        }
        Ok(model)
    }

    /// Content fingerprint of the artifact bytes. See [`crate::fingerprint`].
    pub fn artifact_fingerprint(&self) -> u64 {
        crate::fingerprint::artifact_fingerprint(self.data.as_ref())
    }

    pub fn graphone_count(&self) -> usize {
        self.graphones
    }

    fn entry(&self, id: usize) -> (usize, usize, usize, usize) {
        let b = self.data.as_ref();
        let o = self.table + 12 * id;
        (
            u32_at(b, o) as usize,
            u32_at(b, o + 4) as usize,
            b[o + 8] as usize,
            b[o + 9] as usize,
        )
    }

    fn roman(&self, id: usize) -> &[u8] {
        let (ro, _, rn, _) = self.entry(id);
        &self.data.as_ref()[self.roman_blob + ro..self.roman_blob + ro + rn]
    }

    fn bangla(&self, id: usize) -> &[u8] {
        let (_, bo, _, bn) = self.entry(id);
        &self.data.as_ref()[self.bangla_blob + bo..self.bangla_blob + bo + bn]
    }

    /// The contiguous id range whose Roman chunk equals `chunk`.
    fn roman_range(&self, chunk: &[u8]) -> std::ops::Range<usize> {
        let (mut lo, mut hi) = (2, self.graphones);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.roman(mid) < chunk {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = lo;
        let mut hi = self.graphones;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.roman(mid) <= chunk {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        start..lo
    }

    fn search_u32(&self, (base, n): (usize, usize), stride: usize, key: u32) -> Option<f32> {
        let b = self.data.as_ref();
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let k = u32_at(b, base + stride * mid);
            match k.cmp(&key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(f32_at(b, base + stride * mid + 4)),
            }
        }
        None
    }

    fn trigram(&self, key: u64) -> Option<f32> {
        let b = self.data.as_ref();
        let (base, n) = self.trigrams;
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let k = u64_at(b, base + 12 * mid);
            match k.cmp(&key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(f32_at(b, base + 12 * mid + 8)),
            }
        }
        None
    }

    /// log P(g | h1 h2), backing off to the bigram and unigram.
    fn logp(&self, h1: u16, h2: u16, g: u16) -> f32 {
        let key3 = (u64::from(h1) << 32) | (u64::from(h2) << 16) | u64::from(g);
        if let Some(lp) = self.trigram(key3) {
            return lp;
        }
        let bow3 = self
            .search_u32(self.bows, 8, (u32::from(h1) << 16) | u32::from(h2))
            .unwrap_or(0.0);
        let b = self.data.as_ref();
        let bi = match self.search_u32(self.bigrams, 8, (u32::from(h2) << 16) | u32::from(g)) {
            Some(lp) => lp,
            None => {
                let bow2 = f32_at(b, self.unigrams + 8 * h2 as usize + 4);
                bow2 + f32_at(b, self.unigrams + 8 * g as usize)
            }
        };
        bow3 + bi
    }

    /// Decode `roman` (lowercase ASCII letters) against `lexicon`, returning up
    /// to `limit` words, best channel score first. Empty for unsupported input.
    pub fn decode<L: AsRef<[u8]>>(
        &self,
        lexicon: &fst::Map<L>,
        roman: &str,
        beam: usize,
        limit: usize,
    ) -> Vec<TranslitCandidate> {
        let input = roman.as_bytes();
        let n = input.len();
        if n == 0 || n > TRANSLIT_MAX_INPUT || !input.iter().all(u8::is_ascii_lowercase) {
            return Vec::new();
        }
        let fst = lexicon.as_fst();
        // Id ranges for every (position, chunk length) of this input.
        let mut ranges = [[(0usize, 0usize); MAX_ROMAN_CHUNK + 1]; TRANSLIT_MAX_INPUT + 1];
        for (p, row) in ranges.iter_mut().enumerate().take(n + 1) {
            for (k, range) in row.iter_mut().enumerate() {
                if p + k <= n {
                    let r = self.roman_range(&input[p..p + k]);
                    *range = (r.start, r.end);
                }
            }
        }

        let mut buckets: Vec<Vec<State>> = (0..=n).map(|_| Vec::new()).collect();
        buckets[0].push(State {
            node: fst.root().addr(),
            out: 0,
            h1: BOS,
            h2: BOS,
            score: 0.0,
            len: 0,
            bytes: [0; MAX_WORD_BYTES],
        });
        let mut finals: Vec<(Vec<u8>, f32, u64)> = Vec::new();
        let mut inserted = Vec::new();
        for p in 0..=n {
            let mut layer = std::mem::take(&mut buckets[p]);
            for pass in 0..2 {
                prune(&mut layer, beam);
                for s in &layer {
                    if p == n {
                        let node = fst.node(s.node);
                        if node.is_final() {
                            let score = s.score + self.logp(s.h1, s.h2, EOS);
                            finals.push((
                                s.bytes[..s.len as usize].to_vec(),
                                score,
                                s.out + node.final_output().value(),
                            ));
                        }
                    }
                    // A Roman-empty graphone (a Bangla insertion) may not follow
                    // another one, which bounds the search.
                    let first_k = if pass == 0 { 0 } else { 1 };
                    for (k, range) in ranges[p].iter().enumerate().skip(first_k) {
                        if p + k > n {
                            break;
                        }
                        for id in range.0..range.1 {
                            let chunk = self.bangla(id);
                            let mut node = fst.node(s.node);
                            let mut out = s.out;
                            let mut ok = (s.len as usize) + chunk.len() <= MAX_WORD_BYTES;
                            for &byte in chunk {
                                if !ok {
                                    break;
                                }
                                match node.find_input(byte) {
                                    Some(i) => {
                                        let t = node.transition(i);
                                        out += t.out.value();
                                        node = fst.node(t.addr);
                                    }
                                    None => ok = false,
                                }
                            }
                            if !ok {
                                continue;
                            }
                            let mut next = State {
                                node: node.addr(),
                                out,
                                h1: s.h2,
                                h2: id as u16,
                                score: s.score + self.logp(s.h1, s.h2, id as u16),
                                len: s.len + chunk.len() as u8,
                                bytes: s.bytes,
                            };
                            next.bytes[s.len as usize..next.len as usize].copy_from_slice(chunk);
                            if k == 0 {
                                inserted.push(next);
                            } else {
                                buckets[p + k].push(next);
                            }
                        }
                    }
                }
                layer = std::mem::take(&mut inserted);
                if layer.is_empty() {
                    break;
                }
            }
        }

        // Sum each word's surviving segmentations.
        finals.sort_by(|a, b| a.0.cmp(&b.0));
        let mut words: Vec<TranslitCandidate> = Vec::new();
        let mut i = 0;
        while i < finals.len() {
            let mut j = i;
            let mut best = f32::NEG_INFINITY;
            while j < finals.len() && finals[j].0 == finals[i].0 {
                best = best.max(finals[j].1);
                j += 1;
            }
            let sum: f32 = finals[i..j].iter().map(|f| (f.1 - best).exp()).sum();
            if let Ok(text) = String::from_utf8(finals[i].0.clone()) {
                words.push(TranslitCandidate {
                    text,
                    channel_logp: best + sum.ln(),
                    frequency: finals[i].2,
                });
            }
            i = j;
        }
        words.sort_by(|a, b| b.channel_logp.total_cmp(&a.channel_logp));
        words.truncate(limit);
        words
    }
}

/// Beam width per Roman position. 16 keeps dev-split accuracy within 0.1
/// points of 64 at about a third of the time.
pub const TRANSLIT_BEAM: usize = 16;
/// Weight on ln(lexicon frequency) added to the channel score.
pub const TRANSLIT_FREQUENCY_WEIGHT: f32 = 0.5;
/// Bonus for the word the deterministic core produced, so deliberate spelling
/// wins ties against the learned channel.
pub const TRANSLIT_BASELINE_BONUS: f32 = 1.0;
const TRANSLIT_DECODE_LIMIT: usize = 12;

/// The Roman input the channel reads: ASCII letters, lowercased. A capital
/// after the first letter is one of Obadh's deliberate signals (`TrYak`, `kSh`),
/// and digits or symbols are escapes; that input belongs to the deterministic
/// core alone, so it is not decoded. A leading capital (auto-capitalization)
/// is allowed.
pub fn translit_channel_input(roman: &str) -> Option<String> {
    let trimmed = roman.trim();
    let bytes = trimmed.as_bytes();
    let plain = !bytes.is_empty()
        && bytes.iter().all(u8::is_ascii_alphabetic)
        && bytes[1..].iter().all(u8::is_ascii_lowercase);
    plain.then(|| trimmed.to_ascii_lowercase())
}

/// Whether `roman` carries one of Obadh's deliberate signals: a capital after
/// the first letter, a digit, or a symbol such as `,,`, `^`, `:` or a backtick.
/// Plain lowercase letters, with or without a leading capital, are not.
pub fn is_deliberate_roman_input(roman: &str) -> bool {
    let trimmed = roman.trim();
    !trimmed.is_empty() && translit_channel_input(trimmed).is_none()
}

/// Leave a deliberately typed real word alone.
///
/// When the Roman input used a deliberate signal and its deterministic output
/// is a lexicon word, the user chose those letters: `dIn` is দীন, not a slip
/// for দিন, and `cha^d` is ছাঁদ, not ছাদ. The corrections that would swap a
/// letter, vowel length or mark are dropped, so no client rule can replace the
/// word with them. Completions that extend the word stay, as does everything
/// when the output is not a word (a deliberate signal can still be a typo).
pub fn keep_deliberate_word(
    roman: &str,
    baseline: &str,
    baseline_is_word: bool,
    candidates: &mut Vec<FstCandidate>,
) {
    if !baseline_is_word || !is_deliberate_roman_input(roman) {
        return;
    }
    candidates.retain(|candidate| {
        candidate.text == baseline
            || matches!(
                candidate.source,
                FstCandidateSource::Exact
                    | FstCandidateSource::PrefixCompletion
                    | FstCandidateSource::StemSuffixCompletion
                    | FstCandidateSource::EnglishLoanwordExact
                    | FstCandidateSource::EmoticonExact
            )
    });
}

impl<D: AsRef<[u8]>> TranslitModel<D> {
    /// Ranked transliteration candidates for `roman`, excluding `baseline`
    /// (the caller always shows it). Each carries a confidence: the posterior,
    /// in thousandths, of that word among everything the channel decoded,
    /// the baseline included.
    pub fn candidates<L: AsRef<[u8]>>(
        &self,
        lexicon: &fst::Map<L>,
        roman: &str,
        baseline: &str,
        limit: usize,
    ) -> Vec<FstCandidate> {
        let Some(input) = translit_channel_input(roman) else {
            return Vec::new();
        };
        // The channel reads the trimmed input, so compare like with like.
        let baseline = baseline.trim();
        let words = self.decode(lexicon, &input, TRANSLIT_BEAM, TRANSLIT_DECODE_LIMIT);
        let mut scored: Vec<(f32, TranslitCandidate)> = words
            .into_iter()
            .map(|w| {
                let bonus = if w.text == baseline {
                    TRANSLIT_BASELINE_BONUS
                } else {
                    0.0
                };
                (
                    w.channel_logp
                        + TRANSLIT_FREQUENCY_WEIGHT * ((w.frequency + 1) as f32).ln()
                        + bonus,
                    w,
                )
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let Some(top) = scored.first().map(|s| s.0) else {
            return Vec::new();
        };
        let z: f32 = scored.iter().map(|s| (s.0 - top).exp()).sum();
        scored
            .into_iter()
            // Suppressed words still count toward the posterior, so removing one
            // never inflates another candidate's confidence.
            .filter(|(_, w)| w.text != baseline && !crate::safety::is_suppressed(&w.text))
            .take(limit)
            .map(|(score, w)| FstCandidate {
                confidence: Some(((score - top).exp() / z * 1000.0).round() as u16),
                text: w.text,
                source: FstCandidateSource::Transliteration,
                edit_cost: 0,
                frequency: w.frequency,
                score: (score * 1000.0) as i64,
                roman_repair: None,
                roman_repair_kind: None,
                roman_repair_cost: None,
            })
            .collect()
    }
}

/// Order the active-word list: exact English loanwords first (clients commit
/// them as the reading of an English spelling), then the channel's words, then
/// the other channels' words it did not already propose, `limit` in all.
///
/// Measured on the romanization benchmark's dev splits: giving any other
/// channel's best word a slot ahead of the channel's second word lowers top-3
/// on every set, while dropping exact loanwords from the list lowers slot-0
/// accuracy by 2.6 to 8.8 points.
pub fn merge_transliteration(
    channel: Vec<FstCandidate>,
    others: Vec<FstCandidate>,
    limit: usize,
) -> Vec<FstCandidate> {
    let (loanwords, rest): (Vec<_>, Vec<_>) = others.into_iter().partition(|c| {
        c.source == FstCandidateSource::EnglishLoanwordExact && c.roman_repair_cost == Some(0)
    });
    let mut merged: Vec<FstCandidate> = Vec::with_capacity(limit);
    for candidate in loanwords.into_iter().chain(channel).chain(rest) {
        if merged.len() >= limit {
            break;
        }
        if !merged.iter().any(|c| c.text == candidate.text) {
            merged.push(candidate);
        }
    }
    merged
}

#[derive(Clone)]
struct State {
    node: fst::raw::CompiledAddr,
    out: u64,
    h1: u16,
    h2: u16,
    score: f32,
    len: u8,
    bytes: [u8; MAX_WORD_BYTES],
}

/// Keep the best `beam` states, merging states that spell the same prefix with
/// the same last graphone (they score every continuation alike to first order).
fn prune(states: &mut Vec<State>, beam: usize) {
    states.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<State> = Vec::with_capacity(beam.min(states.len()));
    for s in states.drain(..) {
        if kept.len() >= beam {
            break;
        }
        let dup = kept.iter().any(|k| {
            k.h2 == s.h2 && k.len == s.len && k.bytes[..k.len as usize] == s.bytes[..s.len as usize]
        });
        if !dup {
            kept.push(s);
        }
    }
    *states = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_reads_plain_letters_only() {
        assert_eq!(translit_channel_input("korte").as_deref(), Some("korte"));
        assert_eq!(translit_channel_input("Ami").as_deref(), Some("ami"));
        assert_eq!(translit_channel_input("TrYak"), None);
        assert_eq!(translit_channel_input("kSh"), None);
        assert_eq!(translit_channel_input("t``"), None);
        assert_eq!(translit_channel_input("12"), None);
        assert_eq!(translit_channel_input(""), None);
    }

    /// A unigram-only artifact over `(roman, bangla, logp)` graphones.
    fn artifact(graphones: &[(&str, &str, f32)]) -> Vec<u8> {
        let mut sorted = graphones.to_vec();
        sorted.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut entries = vec![("", "", -1.0_f32), ("", "", -1.0)];
        entries.extend(sorted);
        let (mut roman, mut bangla) = (Vec::new(), Vec::new());
        let mut table = Vec::new();
        let mut unigrams = Vec::new();
        for (r, b, logp) in &entries {
            table.extend_from_slice(&(roman.len() as u32).to_le_bytes());
            table.extend_from_slice(&(bangla.len() as u32).to_le_bytes());
            table.extend_from_slice(&[r.len() as u8, b.len() as u8, 0, 0]);
            roman.extend_from_slice(r.as_bytes());
            bangla.extend_from_slice(b.as_bytes());
            unigrams.extend_from_slice(&logp.to_le_bytes());
            unigrams.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        let mut bytes = MAGIC.to_vec();
        for value in [
            VERSION,
            entries.len() as u32,
            0,
            0,
            0,
            roman.len() as u32,
            bangla.len() as u32,
            0,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend(table);
        bytes.extend(unigrams);
        bytes.extend(roman);
        bytes.extend(bangla);
        bytes
    }

    fn lexicon(words: &[(&str, u64)]) -> fst::Map<Vec<u8>> {
        let mut sorted = words.to_vec();
        sorted.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let mut builder = fst::MapBuilder::memory();
        for (word, frequency) in sorted {
            builder.insert(word.as_bytes(), frequency).unwrap();
        }
        builder.into_map()
    }

    fn ami_model() -> TranslitModel {
        TranslitModel::from_data(artifact(&[
            ("a", "আ", -1.0),
            ("a", "া", -1.0),
            ("m", "ম", -1.0),
            ("i", "ি", -1.0),
            ("r", "র", -1.0),
        ]))
        .unwrap()
    }

    #[test]
    fn decodes_lexicon_words_and_excludes_the_baseline() {
        let model = ami_model();
        let words = lexicon(&[("আমি", 900), ("আমার", 500), ("আম", 40)]);
        let decoded = model.decode(&words, "ami", TRANSLIT_BEAM, 8);
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].text, "আমি");
        assert_eq!(decoded[0].frequency, 900);

        assert!(model.candidates(&words, "ami", "আমি", 8).is_empty());
        let other = model.candidates(&words, "amar", "আমর", 8);
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].text, "আমার");
        assert_eq!(other[0].source, FstCandidateSource::Transliteration);
        assert_eq!(other[0].confidence, Some(1000));
    }

    #[test]
    fn padded_input_still_recognises_its_baseline() {
        // The channel trims the Roman input, so the baseline it is compared
        // with has to be trimmed too. Otherwise the typed word comes back as
        // its own correction at full confidence.
        let model = ami_model();
        let words = lexicon(&[("আমি", 900), ("আমার", 500)]);
        for (roman, baseline) in [("ami ", "আমি "), (" ami", " আমি"), ("ami\n", "আমি\n")]
        {
            let candidates = model.candidates(&words, roman, baseline, 8);
            assert!(
                candidates.is_empty(),
                "{roman:?} offered {:?}",
                candidates.iter().map(|c| &c.text).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn listed_words_are_never_offered_but_keep_their_share() {
        let model = TranslitModel::from_data(artifact(&[
            ("kh", "খ", -1.0),
            ("a", "া", -1.0),
            ("n", "ন", -1.0),
            ("k", "ক", -1.0),
            ("i", "ি", -1.0),
            ("i", "া", -1.0),
        ]))
        .unwrap();
        let words = lexicon(&[("খানকি", 500), ("খানকা", 500)]);
        assert!(crate::safety::is_suppressed("খানকি"));
        assert!(!crate::safety::is_suppressed("খানকা"));
        let candidates = model.candidates(&words, "khanki", "খাঙ্কি", 8);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].text, "খানকা");
        // The listed twin still holds half of the posterior.
        assert_eq!(candidates[0].confidence, Some(500));
    }

    #[test]
    fn rejects_an_artifact_without_the_two_reserved_graphones() {
        // Ids 0 and 1 are the word start and end; decoding reads their rows.
        for graphones in [0_u32, 1] {
            let mut bytes = MAGIC.to_vec();
            for value in [VERSION, graphones, 0, 0, 0, 0, 0, 0] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            bytes.extend(std::iter::repeat_n(0_u8, 20 * graphones as usize));
            assert_eq!(
                TranslitModel::from_data(bytes).err(),
                Some(TranslitArtifactError::Truncated)
            );
        }
    }

    #[test]
    fn rejects_counts_whose_tables_cannot_fit() {
        // On a 32-bit target these products overflow usize; the sizes are
        // added up in u64 so the answer is the same everywhere.
        let mut bytes = MAGIC.to_vec();
        for value in [
            VERSION,
            3,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            u32::MAX,
            0,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(
            TranslitModel::from_data(bytes).err(),
            Some(TranslitArtifactError::Truncated)
        );
        assert!(
            table_offsets(3, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX)
                .is_some_and(|offsets| offsets[7] > u64::from(u32::MAX))
        );
    }

    #[test]
    fn mutated_artifacts_load_or_fail_but_never_panic() {
        let base = artifact(&[
            ("a", "আ", -1.0),
            ("a", "া", -1.5),
            ("", "্", -4.0),
            ("m", "ম", -1.0),
            ("i", "ি", -1.0),
            ("r", "র", -1.0),
            ("ar", "ার", -2.0),
        ]);
        let words = lexicon(&[("আমি", 900), ("আমার", 500), ("আম", 40), ("মা", 70)]);
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % bound as u64) as usize
        };
        for _ in 0..4000 {
            let mut bytes = base.clone();
            match next(4) {
                0 => bytes.truncate(next(bytes.len())),
                1 => {
                    let at = next(HEADER);
                    bytes[at] = next(256) as u8;
                }
                2 => {
                    for _ in 0..1 + next(6) {
                        let at = next(bytes.len());
                        bytes[at] ^= 1 << next(8);
                    }
                }
                _ => {
                    let at = HEADER + next(bytes.len() - HEADER);
                    bytes[at] = [0x00, 0x7f, 0x80, 0xff][next(4)];
                }
            }
            let Ok(model) = TranslitModel::from_data(bytes) else {
                continue;
            };
            for roman in ["ami", "amar", "ma", "a", "rrr"] {
                for candidate in model.candidates(&words, roman, "আমি", 8) {
                    assert!(candidate.confidence.is_some_and(|c| c <= 1000));
                }
            }
        }
    }

    #[test]
    fn rejects_foreign_bytes() {
        assert_eq!(
            TranslitModel::from_data(vec![0u8; 8]).err(),
            Some(TranslitArtifactError::Truncated)
        );
        let mut bytes = vec![0u8; HEADER];
        bytes[..8].copy_from_slice(b"NOTTRANS");
        assert_eq!(
            TranslitModel::from_data(bytes).err(),
            Some(TranslitArtifactError::BadMagic)
        );
    }
}
