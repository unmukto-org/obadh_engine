//! Personal learning (design section 5): what the user's own typing teaches the engine.
//!
//! Two separate things are kept per user:
//!
//! - **ranking evidence**: decayed counts of the words the user commits, alone and after the
//!   previous word, forming a cache model `Q(w | previous)` (a bigram cache backed off to a unigram
//!   cache with shrinkage) that is mixed with obadh-lm's probability:
//!   `P(w | c) = (1 - a) P_LM(w | c) + a Q(w | previous)`. A word obadh-lm does not know gets
//!   probability from `Q` alone, never the model's unknown-word mass.
//! - **protection**: a user-control contract, separate from ranking. An explicit keep or an undo
//!   protects a word at once; weak evidence accumulates only from typed-literal commits of words
//!   the built-in lexicon lacks (three close uses cross the threshold). Evidence halves every 30
//!   days, as in the shipped keyboard.
//!
//! The engine never reads a clock: every call that depends on time takes `now` in seconds. Time
//! going backwards decays nothing. Words are kept in the model's form ([`neural_text::model_word`]),
//! so only Bangla words are learned, and no word the safety list hides is learned.
//!
//! Storage (`OBPERSONAL_V4`, little-endian; see [`Personal::export`]) is bounded to
//! [`MAX_ENTRIES`] entries and [`MAX_BYTES`] bytes and checksummed with CRC-32.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use crate::neural_text;
use crate::safety;

/// What happened when a word was committed (stable codes for the C ABI).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// The user's own spelling, committed as typed.
    TypedLiteral = 0,
    /// An automatic substitution the user kept.
    AutoKept = 1,
    /// A suggestion the user tapped.
    Tapped = 2,
    /// The user chose the literal over an offered correction.
    ExplicitKeep = 3,
    /// The user undid an automatic correction; the word is the restored literal. (The app also
    /// unlearns the substitution's receipt.)
    Undo = 4,
}

impl Event {
    pub fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::TypedLiteral,
            1 => Self::AutoKept,
            2 => Self::Tapped,
            3 => Self::ExplicitKeep,
            4 => Self::Undo,
            _ => return None,
        })
    }

    /// How much one event counts toward ranking.
    fn ranking(self) -> f64 {
        match self {
            Self::Undo => 0.0,
            _ => 1.0,
        }
    }

    /// How much one event counts toward protection.
    fn protection(self, in_lexicon: bool) -> f64 {
        match self {
            Self::ExplicitKeep | Self::Undo => PROTECT_AT_ONCE,
            Self::TypedLiteral if !in_lexicon => PROTECT_WEAK,
            _ => 0.0,
        }
    }
}

/// Protection evidence at or above this (after decay) protects a word.
pub const PROTECT_THRESHOLD: f64 = 1.0;
/// An explicit keep or undo: protected at once, and for about two half-lives of disuse.
const PROTECT_AT_ONCE: f64 = 4.0 * PROTECT_THRESHOLD;
/// A typed-literal commit of a word the lexicon lacks: three close uses cross the threshold.
const PROTECT_WEAK: f64 = 0.4 * PROTECT_THRESHOLD;
const PROTECT_HALF_LIFE: f64 = 30.0 * 24.0 * 3600.0;

/// Bounds on the store.
pub const MAX_ENTRIES: usize = 20_000;
pub const MAX_BYTES: usize = 1 << 20;
/// How many recent events can still be unlearned.
pub const RECEIPT_WINDOW: usize = 64;
/// Longest word kept, in bytes.
const MAX_WORD_BYTES: usize = 96;
/// Evidence below this is none (event weights are of order 1).
const EMPTY: f64 = 1e-9;

/// Parameters of the cache model, fitted prequentially on held-out episodes (design 5.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheParams {
    /// Half-life of ranking counts, in seconds.
    pub half_life: f64,
    /// Weight `a` of the cache in the mixture.
    pub mix: f64,
    /// Shrinkage of the bigram cache toward the unigram cache, in counts.
    pub shrink: f64,
}

impl CacheParams {
    /// Placeholder values until the prequential fit replaces them.
    pub const DEFAULT: Self = Self {
        half_life: 14.0 * 24.0 * 3600.0,
        mix: 0.2,
        shrink: 2.0,
    };
}

impl Default for CacheParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A value that halves every `half_life` seconds, as of time `at`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Decayed {
    value: f64,
    at: u64,
}

fn decay(value: f64, from: u64, to: u64, half_life: f64) -> f64 {
    if to <= from {
        value
    } else {
        value * (-((to - from) as f64) / half_life).exp2()
    }
}

impl Decayed {
    fn at(&self, now: u64, half_life: f64) -> f64 {
        decay(self.value, self.at, now, half_life)
    }

    fn add(&mut self, amount: f64, now: u64, half_life: f64) {
        self.value = self.at(now, half_life) + amount;
        self.at = self.at.max(now);
    }

    /// Remove what an addition of `amount` at time `then` still contributes (a remainder within
    /// rounding of zero is zero).
    fn remove(&mut self, amount: f64, then: u64, half_life: f64) {
        let left = self.value - decay(amount, then, self.at, half_life);
        self.value = if left > EMPTY { left } else { 0.0 };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct WordEntry {
    count: Decayed,
    protection: Decayed,
}

#[derive(Debug, Clone, PartialEq)]
struct Receipt {
    id: u64,
    previous: Option<String>,
    word: String,
    count: f64,
    protection: f64,
    at: u64,
    event: Event,
}

/// Why unlearning did nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unlearn {
    Done,
    /// The receipt is unknown: too old, already unlearned, or from before a clear.
    Stale,
}

/// Why a stored snapshot was not loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportError {
    Corrupt,
    NewerVersion,
    TooLarge,
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Corrupt => "personal store is corrupt",
            Self::NewerVersion => "personal store was written by a newer engine",
            Self::TooLarge => "personal store is too large",
        })
    }
}

impl std::error::Error for ImportError {}

/// One user's personal store.
#[derive(Debug, Clone, PartialEq)]
pub struct Personal {
    params: CacheParams,
    generation: u64,
    words: HashMap<String, WordEntry>,
    pairs: HashMap<(String, String), Decayed>,
    /// Sum of all word counts, and of the counts after each previous word (both decay like the
    /// counts, so they stay exact sums).
    total: Decayed,
    after: HashMap<String, Decayed>,
    receipts: VecDeque<Receipt>,
    next_receipt: u64,
    /// An upper bound on the bytes the words and pairs take when exported.
    bytes: usize,
}

impl Default for Personal {
    fn default() -> Self {
        Self::new(CacheParams::DEFAULT)
    }
}

impl Personal {
    pub fn new(params: CacheParams) -> Self {
        Self {
            params,
            generation: 0,
            words: HashMap::new(),
            pairs: HashMap::new(),
            total: Decayed::default(),
            after: HashMap::new(),
            receipts: VecDeque::new(),
            next_receipt: 1,
            bytes: 0,
        }
    }

    pub fn params(&self) -> CacheParams {
        self.params
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Number of stored entries (words and word pairs).
    pub fn len(&self) -> usize {
        self.words.len() + self.pairs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Forget everything, if `generation` is newer than the store's; the store takes that
    /// generation, so snapshots and receipts from before the clear are refused.
    pub fn clear(&mut self, generation: u64) {
        if generation > self.generation {
            *self = Self {
                generation,
                next_receipt: self.next_receipt,
                ..Self::new(self.params)
            };
        }
    }

    /// Learn one committed word. `committed` is the text before it; `in_lexicon` says whether
    /// the built-in lexicon has the word (weak protection evidence is only for words it lacks).
    /// Returns a receipt for [`Personal::unlearn`], or `None` when nothing was learned (not a
    /// Bangla word, too long, or hidden by the safety list).
    pub fn learn(
        &mut self,
        committed: &str,
        word: &str,
        event: Event,
        in_lexicon: bool,
        now: u64,
    ) -> Option<u64> {
        let word = neural_text::model_word(word)?;
        if word.len() > MAX_WORD_BYTES || safety::is_suppressed(&word) {
            return None;
        }
        let previous = neural_text::sentence_context(committed)
            .pop()
            .filter(|p| p.len() <= MAX_WORD_BYTES && !safety::is_suppressed_after(p, &word));
        let count = event.ranking();
        let protection = event.protection(in_lexicon);
        let h = self.params.half_life;
        if !self.words.contains_key(&word) {
            self.bytes += word_bytes(&word);
        }
        let entry = self.words.entry(word.clone()).or_default();
        entry.count.add(count, now, h);
        entry.protection.add(protection, now, PROTECT_HALF_LIFE);
        self.total.add(count, now, h);
        if let (Some(p), true) = (&previous, count > 0.0) {
            let key = (p.clone(), word.clone());
            if !self.pairs.contains_key(&key) {
                self.bytes += pair_bytes(p);
            }
            self.pairs.entry(key).or_default().add(count, now, h);
            self.after.entry(p.clone()).or_default().add(count, now, h);
        }
        let id = self.next_receipt;
        self.next_receipt += 1;
        self.receipts.push_back(Receipt {
            id,
            previous,
            word,
            count,
            protection,
            at: now,
            event,
        });
        if self.receipts.len() > RECEIPT_WINDOW {
            self.receipts.pop_front();
        }
        self.enforce_bounds(now);
        Some(id)
    }

    /// Remove what one learned event still contributes.
    pub fn unlearn(&mut self, receipt: u64) -> Unlearn {
        let Some(i) = self.receipts.iter().position(|r| r.id == receipt) else {
            return Unlearn::Stale;
        };
        let r = self.receipts.remove(i).expect("position is in range");
        let h = self.params.half_life;
        if let Some(e) = self.words.get_mut(&r.word) {
            e.count.remove(r.count, r.at, h);
            e.protection.remove(r.protection, r.at, PROTECT_HALF_LIFE);
            if e.count.value <= 0.0 && e.protection.value <= 0.0 {
                self.words.remove(&r.word);
                self.bytes -= word_bytes(&r.word);
            }
        }
        self.total.remove(r.count, r.at, h);
        if let Some(p) = &r.previous {
            let key = (p.clone(), r.word.clone());
            if let Some(c) = self.pairs.get_mut(&key) {
                c.remove(r.count, r.at, h);
                if c.value <= 0.0 {
                    self.pairs.remove(&key);
                    self.bytes -= pair_bytes(p);
                }
            }
            if let Some(a) = self.after.get_mut(p) {
                a.remove(r.count, r.at, h);
            }
        }
        Unlearn::Done
    }

    /// Whether `word` has earned protection from automatic replacement.
    pub fn is_protected(&self, word: &str, now: u64) -> bool {
        neural_text::model_word(word)
            .and_then(|w| self.words.get(&w))
            .is_some_and(|e| e.protection.at(now, PROTECT_HALF_LIFE) >= PROTECT_THRESHOLD)
    }

    /// Carry over a protected word from the 0.x keyboard store (score and time as it kept them,
    /// time in seconds since the Unix epoch). Keeps the stronger of the two if the word is known.
    pub fn restore_protection(&mut self, word: &str, score: f64, updated: u64) -> bool {
        let Some(w) = neural_text::model_word(word) else {
            return false;
        };
        if w.len() > MAX_WORD_BYTES || !score.is_finite() || score <= 0.0 {
            return false;
        }
        if !self.words.contains_key(&w) {
            self.bytes += word_bytes(&w);
        }
        let e = self.words.entry(w).or_default();
        let now = e.protection.at.max(updated);
        if decay(score, updated, now, PROTECT_HALF_LIFE) > e.protection.at(now, PROTECT_HALF_LIFE) {
            e.protection = Decayed {
                value: score,
                at: updated,
            };
        }
        self.enforce_bounds(now);
        true
    }

    /// The cache probability `Q(word | previous)` at time `now`; 0 for an empty store.
    pub fn probability(&self, previous: Option<&str>, word: &str, now: u64) -> f64 {
        let h = self.params.half_life;
        let total = self.total.at(now, h);
        if total <= 0.0 {
            return 0.0;
        }
        let unigram = self.words.get(word).map_or(0.0, |e| e.count.at(now, h)) / total;
        let Some(p) = previous else {
            return unigram;
        };
        let pair = self
            .pairs
            .get(&(p.to_string(), word.to_string()))
            .map_or(0.0, |c| c.at(now, h));
        let after = self.after.get(p).map_or(0.0, |c| c.at(now, h));
        (pair + self.params.shrink * unigram) / (after + self.params.shrink)
    }

    /// The mixture with obadh-lm: `ln((1 - a) P_LM + a Q)`, where `lm` is the model's natural-log
    /// probability (`None` for a word it does not know). With an empty store this is `lm`.
    pub fn mix(&self, lm: Option<f32>, previous: Option<&str>, word: &str, now: u64) -> f32 {
        let a = if self.total.at(now, self.params.half_life) > 0.0 {
            self.params.mix
        } else {
            0.0
        };
        let p_lm = lm.map_or(0.0, |l| f64::from(l).exp());
        let p = (1.0 - a) * p_lm + a * self.probability(previous, word, now);
        if p > 0.0 {
            p.ln() as f32
        } else {
            f32::NEG_INFINITY
        }
    }

    /// The words the cache expects after `previous`, most likely first, with `Q`.
    pub fn candidates(&self, previous: Option<&str>, now: u64, limit: usize) -> Vec<(String, f64)> {
        let mut out: Vec<(String, f64)> = match previous {
            Some(p) => self
                .pairs
                .keys()
                .filter(|(q, _)| q == p)
                .map(|(_, w)| w)
                .chain(self.words.keys())
                .map(|w| (w.clone(), self.probability(previous, w, now)))
                .collect(),
            None => self
                .words
                .keys()
                .map(|w| (w.clone(), self.probability(None, w, now)))
                .collect(),
        };
        out.retain(|(_, q)| *q > 0.0);
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.dedup_by(|a, b| a.0 == b.0);
        out.truncate(limit);
        out
    }

    fn fits(&self, entries: usize, bytes: usize) -> bool {
        self.len() <= entries && HEADER + 4 + RECEIPT_RESERVE + self.bytes <= bytes
    }

    /// When the store is over a bound, evict the weakest entries until it is 5% under, so
    /// eviction runs rarely: pairs and words by their current count, protected words last.
    fn enforce_bounds(&mut self, now: u64) {
        if self.fits(MAX_ENTRIES, MAX_BYTES) {
            return;
        }
        let h = self.params.half_life;
        enum Key {
            Pair((String, String)),
            Word(String),
        }
        let mut order: Vec<(f64, Key)> = self
            .pairs
            .iter()
            .map(|(k, c)| (c.at(now, h), Key::Pair(k.clone())))
            .chain(self.words.iter().map(|(w, e)| {
                let protected = e.protection.at(now, PROTECT_HALF_LIFE) >= PROTECT_THRESHOLD;
                (
                    e.count.at(now, h) + if protected { 1e12 } else { 0.0 },
                    Key::Word(w.clone()),
                )
            }))
            .collect();
        order.sort_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| match (&a.1, &b.1) {
                (Key::Pair(x), Key::Pair(y)) => x.cmp(y),
                (Key::Word(x), Key::Word(y)) => x.cmp(y),
                (Key::Pair(_), Key::Word(_)) => std::cmp::Ordering::Less,
                (Key::Word(_), Key::Pair(_)) => std::cmp::Ordering::Greater,
            })
        });
        let (entries, bytes) = (MAX_ENTRIES * 19 / 20, MAX_BYTES * 19 / 20);
        let mut dropped = std::collections::HashSet::new();
        for (_, key) in order {
            if self.fits(entries, bytes) {
                break;
            }
            match key {
                Key::Pair(k) => self.drop_pair(&k, now),
                Key::Word(w) => {
                    if let Some(e) = self.words.remove(&w) {
                        self.bytes -= word_bytes(&w);
                        let left = (self.total.at(now, h) - e.count.at(now, h)).max(0.0);
                        self.total = Decayed {
                            value: left,
                            at: self.total.at.max(now),
                        };
                        dropped.insert(w);
                    }
                }
            }
        }
        // A dropped word takes its pairs with it.
        let orphans: Vec<(String, String)> = self
            .pairs
            .keys()
            .filter(|(_, w)| dropped.contains(w))
            .cloned()
            .collect();
        for k in orphans {
            self.drop_pair(&k, now);
        }
    }

    fn drop_pair(&mut self, key: &(String, String), now: u64) {
        let h = self.params.half_life;
        let Some(c) = self.pairs.remove(key) else {
            return;
        };
        self.bytes -= pair_bytes(&key.0);
        if let Some(a) = self.after.get_mut(&key.0) {
            let left = (a.at(now, h) - c.at(now, h)).max(0.0);
            if left > 0.0 {
                *a = Decayed {
                    value: left,
                    at: a.at.max(now),
                };
            } else {
                self.after.remove(&key.0);
            }
        }
    }
}

/// Export bytes of a word entry with its string, and an upper bound for a pair (its previous
/// word may be pooled once for many pairs; the word is pooled with its own entry).
fn word_bytes(w: &str) -> usize {
    WORD_REC + 4 + w.len()
}
fn pair_bytes(previous: &str) -> usize {
    PAIR_REC + 4 + previous.len()
}

// Storage.

const MAGIC: &[u8; 16] = b"OBPERSONAL_V4\0\0\0";
const VERSION: u32 = 4;
/// magic, version, length, generation, crc, then the counts.
const HEADER: usize = 16 + 4 + 4 + 8 + 4 + 4 * 5 + 8;
const WORD_REC: usize = 4 + 8 + 8 + 8 + 8;
const PAIR_REC: usize = 4 + 4 + 8 + 8;
const RECEIPT_REC: usize = 8 + 4 + 4 + 8 + 8 + 8 + 4;
const NONE: u32 = u32::MAX;
/// Room kept for the receipts and their strings.
const RECEIPT_RESERVE: usize = RECEIPT_WINDOW * (RECEIPT_REC + 2 * (4 + MAX_WORD_BYTES));

/// CRC-32 (IEEE 802.3, reflected).
pub fn crc32(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !bytes.iter().fold(!0u32, |c, &b| {
        TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8)
    })
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], ImportError> {
        let end = self.at.checked_add(n).ok_or(ImportError::Corrupt)?;
        let s = self.b.get(self.at..end).ok_or(ImportError::Corrupt)?;
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, ImportError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, ImportError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, ImportError> {
        let v = f64::from_bits(self.u64()?);
        if v.is_finite() && v >= 0.0 {
            Ok(v)
        } else {
            Err(ImportError::Corrupt)
        }
    }
}

impl Personal {
    fn strings(&self) -> Vec<&str> {
        let mut s: Vec<&str> = self
            .words
            .keys()
            .map(String::as_str)
            .chain(
                self.pairs
                    .keys()
                    .flat_map(|(p, w)| [p.as_str(), w.as_str()]),
            )
            .chain(self.receipts.iter().flat_map(|r| {
                r.previous
                    .iter()
                    .map(String::as_str)
                    .chain([r.word.as_str()])
            }))
            .collect();
        s.sort_unstable();
        s.dedup();
        s
    }

    fn encoded_len(&self) -> usize {
        let strings = self.strings();
        HEADER
            + 4 * (strings.len() + 1)
            + strings.iter().map(|s| s.len()).sum::<usize>()
            + WORD_REC * self.words.len()
            + PAIR_REC * self.pairs.len()
            + RECEIPT_REC * self.receipts.len()
    }

    /// The store as `OBPERSONAL_V4` bytes. Deterministic: equal stores give equal bytes.
    pub fn export(&self) -> Vec<u8> {
        let strings = self.strings();
        let id = |s: &str| strings.binary_search(&s).expect("every string is pooled") as u32;
        let mut out = Vec::with_capacity(self.encoded_len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // length, set below
        out.extend_from_slice(&self.generation.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // crc, set below
        let pool: usize = strings.iter().map(|s| s.len()).sum();
        for v in [
            strings.len(),
            pool,
            self.words.len(),
            self.pairs.len(),
            self.receipts.len(),
        ] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.next_receipt.to_le_bytes());
        let mut off = 0u32;
        out.extend_from_slice(&off.to_le_bytes());
        for s in &strings {
            off += s.len() as u32;
            out.extend_from_slice(&off.to_le_bytes());
        }
        for s in &strings {
            out.extend_from_slice(s.as_bytes());
        }
        let mut words: Vec<_> = self.words.iter().collect();
        words.sort_by(|a, b| a.0.cmp(b.0));
        for (w, e) in words {
            out.extend_from_slice(&id(w).to_le_bytes());
            for v in [
                e.count.value.to_bits(),
                e.count.at,
                e.protection.value.to_bits(),
                e.protection.at,
            ] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut pairs: Vec<_> = self.pairs.iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(b.0));
        for ((p, w), c) in pairs {
            out.extend_from_slice(&id(p).to_le_bytes());
            out.extend_from_slice(&id(w).to_le_bytes());
            out.extend_from_slice(&c.value.to_bits().to_le_bytes());
            out.extend_from_slice(&c.at.to_le_bytes());
        }
        for r in &self.receipts {
            out.extend_from_slice(&r.id.to_le_bytes());
            out.extend_from_slice(&r.previous.as_deref().map_or(NONE, id).to_le_bytes());
            out.extend_from_slice(&id(&r.word).to_le_bytes());
            out.extend_from_slice(&r.count.to_bits().to_le_bytes());
            out.extend_from_slice(&r.protection.to_bits().to_le_bytes());
            out.extend_from_slice(&r.at.to_le_bytes());
            out.extend_from_slice(&(r.event as u32).to_le_bytes());
        }
        let len = out.len() as u32;
        out[20..24].copy_from_slice(&len.to_le_bytes());
        let crc = crc32(&out[36..]);
        out[32..36].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Load a store written by [`Personal::export`]. On an error the caller keeps the file aside
    /// and starts empty (design 5.4).
    pub fn import(bytes: &[u8], params: CacheParams) -> Result<Self, ImportError> {
        if bytes.len() > MAX_BYTES {
            return Err(ImportError::TooLarge);
        }
        if bytes.len() < HEADER || &bytes[..16] != MAGIC {
            return Err(ImportError::Corrupt);
        }
        let mut r = Reader { b: bytes, at: 16 };
        let version = r.u32()?;
        if version > VERSION {
            return Err(ImportError::NewerVersion);
        }
        if version != VERSION || r.u32()? as usize != bytes.len() {
            return Err(ImportError::Corrupt);
        }
        let generation = r.u64()?;
        if r.u32()? != crc32(&bytes[36..]) {
            return Err(ImportError::Corrupt);
        }
        let (n_strings, pool, n_words, n_pairs, n_receipts) = (
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
        );
        let next_receipt = r.u64()?;
        // A receipt counter near the top of its range cannot come from learning.
        if n_words + n_pairs > MAX_ENTRIES || n_receipts > RECEIPT_WINDOW || next_receipt > 1 << 62
        {
            return Err(ImportError::Corrupt);
        }
        let need = (n_strings + 1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(pool))
            .and_then(|v| v.checked_add(WORD_REC * n_words + PAIR_REC * n_pairs))
            .and_then(|v| v.checked_add(RECEIPT_REC * n_receipts))
            .ok_or(ImportError::Corrupt)?;
        if HEADER + need != bytes.len() {
            return Err(ImportError::Corrupt);
        }
        let offsets: Vec<usize> = (0..=n_strings)
            .map(|_| r.u32().map(|v| v as usize))
            .collect::<Result<_, _>>()?;
        let text = r.take(pool)?;
        let mut strings = Vec::with_capacity(n_strings);
        for i in 0..n_strings {
            let (a, b) = (offsets[i], offsets[i + 1]);
            if a > b || b > pool {
                return Err(ImportError::Corrupt);
            }
            let s = std::str::from_utf8(&text[a..b]).map_err(|_| ImportError::Corrupt)?;
            // Only what learn() could have stored, in increasing order.
            if neural_text::model_word(s).as_deref() != Some(s)
                || s.len() > MAX_WORD_BYTES
                || strings.last().is_some_and(|p: &String| p.as_str() >= s)
            {
                return Err(ImportError::Corrupt);
            }
            strings.push(s.to_string());
        }
        if offsets[0] != 0 || offsets[n_strings] != pool {
            return Err(ImportError::Corrupt);
        }
        let string = |i: u32| strings.get(i as usize).cloned().ok_or(ImportError::Corrupt);
        let mut p = Self::new(params);
        p.generation = generation;
        p.next_receipt = next_receipt.max(1);
        for _ in 0..n_words {
            let w = string(r.u32()?)?;
            let e = WordEntry {
                count: Decayed {
                    value: r.f64()?,
                    at: r.u64()?,
                },
                protection: Decayed {
                    value: r.f64()?,
                    at: r.u64()?,
                },
            };
            if p.words.insert(w, e).is_some() {
                return Err(ImportError::Corrupt);
            }
        }
        for _ in 0..n_pairs {
            let key = (string(r.u32()?)?, string(r.u32()?)?);
            let c = Decayed {
                value: r.f64()?,
                at: r.u64()?,
            };
            if p.pairs.insert(key, c).is_some() {
                return Err(ImportError::Corrupt);
            }
        }
        for _ in 0..n_receipts {
            let id = r.u64()?;
            let previous = match r.u32()? {
                NONE => None,
                i => Some(string(i)?),
            };
            let receipt = Receipt {
                id,
                previous,
                word: string(r.u32()?)?,
                count: r.f64()?,
                protection: r.f64()?,
                at: r.u64()?,
                event: Event::from_code(r.u32()?).ok_or(ImportError::Corrupt)?,
            };
            if id >= p.next_receipt {
                return Err(ImportError::Corrupt);
            }
            p.receipts.push_back(receipt);
        }
        p.bytes = p.words.keys().map(|w| word_bytes(w)).sum::<usize>()
            + p.pairs.keys().map(|(q, _)| pair_bytes(q)).sum::<usize>();
        // The sums are derived, not stored.
        let h = p.params.half_life;
        let latest = p
            .words
            .values()
            .map(|e| e.count.at)
            .chain(p.pairs.values().map(|c| c.at))
            .max()
            .unwrap_or(0);
        p.total = Decayed {
            value: p.words.values().map(|e| e.count.at(latest, h)).sum(),
            at: latest,
        };
        for ((prev, _), c) in &p.pairs {
            p.after
                .entry(prev.clone())
                .or_insert(Decayed {
                    value: 0.0,
                    at: latest,
                })
                .value += c.at(latest, h);
        }
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY: u64 = 24 * 3600;
    const T0: u64 = 1_765_000_000;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn protection_follows_the_shipped_rules() {
        let mut p = Personal::default();
        // Weak evidence: three close typed commits of a word the lexicon lacks.
        for i in 0..2 {
            p.learn("", "মিতুল", Event::TypedLiteral, false, T0 + i);
        }
        assert!(!p.is_protected("মিতুল", T0 + 2));
        p.learn("", "মিতুল", Event::TypedLiteral, false, T0 + 2);
        assert!(p.is_protected("মিতুল", T0 + 3));
        // It fades after a long disuse.
        assert!(!p.is_protected("মিতুল", T0 + 30 * DAY));
        // A lexicon word never gains weak protection, but an explicit keep protects at once,
        // and for weeks.
        for i in 0..10 {
            p.learn("", "আমি", Event::TypedLiteral, true, T0 + i);
        }
        assert!(!p.is_protected("আমি", T0 + 10));
        p.learn("", "আমি", Event::ExplicitKeep, true, T0 + 11);
        assert!(p.is_protected("আমি", T0 + 11));
        assert!(p.is_protected("আমি", T0 + 55 * DAY));
        // Tapped suggestions and kept substitutions count for ranking, not protection.
        p.learn("", "কালকে", Event::Tapped, false, T0);
        p.learn("", "কালকে", Event::AutoKept, false, T0);
        assert!(!p.is_protected("কালকে", T0));
        assert!(p.probability(None, "কালকে", T0) > 0.0);
    }

    #[test]
    fn the_cache_backs_off_and_mixes_with_the_model() {
        let mut p = Personal::default();
        assert_eq!(p.mix(Some(-3.0), None, "আমি", T0), -3.0);
        assert_eq!(p.mix(None, None, "মিতুল", T0), f32::NEG_INFINITY);
        p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
        p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
        p.learn("আমি ", "ভাত", Event::TypedLiteral, true, T0);
        let after_aj = p.probability(Some("আজ"), "মিতুল", T0);
        let alone = p.probability(None, "মিতুল", T0);
        let elsewhere = p.probability(Some("তুমি"), "মিতুল", T0);
        assert!((alone - 2.0 / 3.0).abs() < 1e-12);
        assert!(after_aj > alone && (elsewhere - alone).abs() < 1e-12);
        // An unknown word gets probability from the cache alone.
        let m = p.mix(None, Some("আজ"), "মিতুল", T0);
        assert!((f64::from(m) - (0.2 * after_aj).ln()).abs() < 1e-5);
        let top = p.candidates(Some("আজ"), T0, 5);
        assert_eq!(top[0].0, "মিতুল");
        assert_eq!(top.len(), 2);
        // Counts decay.
        assert!(p.probability(None, "মিতুল", T0 + 365 * DAY) > 0.0);
        let mut q = p.clone();
        q.learn("", "ভাত", Event::TypedLiteral, true, T0 + 60 * DAY);
        assert!(q.probability(None, "ভাত", T0 + 60 * DAY) > 0.9);
    }

    #[test]
    fn only_bangla_and_allowed_words_are_learned() {
        let mut p = Personal::default();
        assert!(p
            .learn("", "hello", Event::TypedLiteral, false, T0)
            .is_none());
        assert!(p.learn("", "", Event::TypedLiteral, false, T0).is_none());
        let banned = crate::safety::suppressed_words()[0];
        assert!(p
            .learn("", banned, Event::TypedLiteral, false, T0)
            .is_none());
        assert!(p.is_empty());
        // Joiners do not make a different word.
        p.learn("", "র\u{200D}্যাব", Event::ExplicitKeep, false, T0)
            .unwrap();
        assert!(p.is_protected("র্যাব", T0));
    }

    #[test]
    fn unlearning_removes_what_the_event_still_contributes() {
        let mut p = Personal::default();
        let keep = p
            .learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0)
            .unwrap();
        let empty = p.clone();
        let r = p
            .learn("আজ ", "মিতুল", Event::AutoKept, false, T0 + DAY)
            .unwrap();
        assert_eq!(p.unlearn(r), Unlearn::Done);
        assert_eq!(p.unlearn(r), Unlearn::Stale);
        let (a, b) = (
            p.probability(Some("আজ"), "মিতুল", T0 + 2 * DAY),
            empty.probability(Some("আজ"), "মিতুল", T0 + 2 * DAY),
        );
        assert!((a - b).abs() < 1e-12);
        assert_eq!(p.unlearn(keep), Unlearn::Done);
        assert!(p.is_empty());
        // Undo protects the restored literal; its own unlearn takes that back.
        let u = p.learn("", "সাদিয়া", Event::Undo, true, T0).unwrap();
        assert!(p.is_protected("সাদিয়া", T0));
        assert_eq!(p.probability(None, "সাদিয়া", T0), 0.0);
        p.unlearn(u);
        assert!(!p.is_protected("সাদিয়া", T0));
        // Only a bounded window of receipts is kept.
        let first = p.learn("", "এক", Event::TypedLiteral, true, T0).unwrap();
        for i in 0..RECEIPT_WINDOW as u64 {
            p.learn("", "দুই", Event::TypedLiteral, true, T0 + i);
        }
        assert_eq!(p.unlearn(first), Unlearn::Stale);
    }

    #[test]
    fn clearing_is_by_generation() {
        let mut p = Personal::default();
        let r = p.learn("", "মিতুল", Event::ExplicitKeep, false, T0).unwrap();
        p.clear(0);
        assert!(!p.is_empty(), "not newer: ignored");
        p.clear(3);
        assert!(p.is_empty() && p.generation() == 3);
        assert_eq!(p.unlearn(r), Unlearn::Stale);
        let s = p.learn("", "মিতুল", Event::ExplicitKeep, false, T0).unwrap();
        assert!(s > r, "receipts are never reused");
    }

    #[test]
    fn export_and_import_round_trip_exactly() {
        let mut p = Personal::default();
        p.clear(7);
        let words = ["আমি", "তুমি", "মিতুল", "ভাত", "খাই"];
        for (i, w) in words.iter().cycle().take(40).enumerate() {
            let prev = words[(i * 3) % words.len()];
            let event = Event::from_code((i % 5) as u32).unwrap();
            p.learn(
                &format!("{prev} "),
                w,
                event,
                i % 2 == 0,
                T0 + i as u64 * 3600,
            );
        }
        p.restore_protection("রাফি", 2.5, T0 - DAY);
        let bytes = p.export();
        let q = Personal::import(&bytes, CacheParams::DEFAULT).unwrap();
        assert_eq!(q.export(), bytes);
        assert_eq!(q.generation(), 7);
        let now = T0 + 50 * 3600;
        for w in words {
            for prev in [None, Some("আমি"), Some("খাই")] {
                let (a, b) = (p.probability(prev, w, now), q.probability(prev, w, now));
                assert!((a - b).abs() < 1e-12, "{prev:?} {w}");
            }
        }
        assert!(q.is_protected("রাফি", T0));
        // Receipts survive a save and reload.
        let last = p.next_receipt - 1;
        let mut q = q;
        assert_eq!(q.unlearn(last), Unlearn::Done);
    }

    #[test]
    fn import_refuses_damaged_or_foreign_bytes() {
        let mut p = Personal::default();
        p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
        let good = p.export();
        let import = |b: &[u8]| Personal::import(b, CacheParams::DEFAULT).err();
        assert_eq!(import(&good), None);
        assert_eq!(import(&good[..good.len() - 1]), Some(ImportError::Corrupt));
        for i in [0, 20, 40, HEADER + 2, good.len() - 1] {
            let mut bad = good.clone();
            bad[i] ^= 0x10;
            assert!(import(&bad).is_some(), "byte {i}");
        }
        let mut newer = good.clone();
        newer[16..20].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(import(&newer), Some(ImportError::NewerVersion));
        assert_eq!(import(&vec![0; MAX_BYTES + 1]), Some(ImportError::TooLarge));
        assert_eq!(import(b"OBPERSUGLM_V1\0\0\0"), Some(ImportError::Corrupt));
        // A receipt counter that would overflow (found by fuzzing).
        let mut spent = good.clone();
        spent[56..64].copy_from_slice(&u64::MAX.to_le_bytes());
        let crc = crc32(&spent[36..]);
        spent[32..36].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(import(&spent), Some(ImportError::Corrupt));
    }

    #[test]
    fn the_store_stays_within_its_bounds() {
        let letters: Vec<char> = ('\u{0995}'..='\u{09A8}').collect();
        // The n-th word: `len` letters spelling n in base 20.
        let word = |mut n: usize, len: usize| -> String {
            (0..len)
                .map(|_| {
                    let c = letters[n % letters.len()];
                    n /= letters.len();
                    c
                })
                .collect()
        };
        for len in [4, 30] {
            // Short words hit the entry cap, long ones the byte cap.
            let mut p = Personal::default();
            p.learn("", "মিতুল", Event::ExplicitKeep, false, T0);
            let mut evicted = false;
            for n in 0..14_000 {
                let before = p.len();
                p.learn(
                    &format!("{} ", word(n + 1, len)),
                    &word(n, len),
                    Event::TypedLiteral,
                    true,
                    T0 + n as u64,
                );
                evicted |= p.len() < before;
                assert!(p.len() <= MAX_ENTRIES);
            }
            assert!(evicted, "length {len}: the bound was reached");
            let bytes = p.export();
            assert!(
                bytes.len() <= MAX_BYTES,
                "length {len}: {} bytes",
                bytes.len()
            );
            assert!(
                p.is_protected("মিতুল", T0 + 14_000),
                "protected words are evicted last"
            );
            // Recent words survive; the oldest were evicted.
            assert!(p.probability(None, &word(13_999, len), T0 + 14_000) > 0.0);
            assert_eq!(p.probability(None, &word(0, len), T0 + 14_000), 0.0);
            let q = Personal::import(&bytes, CacheParams::DEFAULT).unwrap();
            assert_eq!(q.export(), bytes);
        }
    }
}
