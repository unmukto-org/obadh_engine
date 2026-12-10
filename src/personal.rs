//! Personal learning (design section 5): what the user's own typing teaches the engine.
//!
//! Two separate things are kept per user:
//!
//! - **ranking evidence**: decayed counts of the words the user commits, alone and after the
//!   previous word, forming a cache model `Q(w | previous)` (a bigram cache backed off to a unigram
//!   cache with shrinkage) that is mixed with obadh-lm's probability:
//!   `P(w | c) = (1 - a) P_LM(w | c) + a Q(w | previous)`, where the weight `a` grows with the
//!   amount of recent evidence, so an empty or long-unused store leaves the model alone. A word
//!   obadh-lm does not know gets probability from `Q` alone, never the model's unknown-word mass.
//! - **protection**: a user-control contract, separate from ranking. An explicit keep or an undo
//!   protects a word at once; weak evidence accumulates only from typed-literal commits of words
//!   the built-in lexicon lacks (three close uses cross the threshold). Evidence halves every 30
//!   days.
//!
//! Time. The engine never reads a clock: calls take `now` in seconds. The store keeps one effective
//! time, the latest it has seen; every change happens at that time, so a clock set back neither
//! decays anything nor breaks an undo. Reads at an earlier `now` read at the effective time.
//!
//! Words. Stored words keep their canonical spelling ([`safety::canonical_word`], invariant I7),
//! joiners included, and must be Bangla words; the previous word of a pair is in the model's form
//! ([`neural_text`]), since it is context, never shown. No word the safety list hides is learned
//! or offered.
//!
//! Undo. Every word, protection and pair entry has an identity (an incarnation number); a receipt
//! removes what its event still contributes to the entries it changed, and nothing from an entry
//! that was evicted and created again since.
//!
//! Storage (`OBPERSONAL_V4`, see [`Personal::export`]) is bounded to [`MAX_ENTRIES`] entries and
//! [`MAX_BYTES`] bytes, ends with a CRC-32 of everything before it, and is loaded against the app's
//! durable clear marker ([`Personal::import`]).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use crate::math::Libm;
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

    /// Whether a stored receipt's amounts are ones this event can produce.
    fn produces(self, count: f64, protection: f64) -> bool {
        count == self.ranking()
            && (protection == self.protection(false) || protection == self.protection(true))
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
/// Largest stored evidence (each event adds at most 4, and evidence decays). Additions stop here,
/// and a receipt then gives up the part it could not add, so undo never takes another event's
/// evidence.
const MAX_COUNT: f64 = 1e7;
/// Counters stay far below overflow (and a receipt's counter within its 48 bits). A store whose
/// counters reach this, after some billions of years of typing, learns nothing more.
const MAX_COUNTER: u64 = 1 << 47;

/// Parameters of the cache model, fitted prequentially on held-out episodes (design 5.2). Valid
/// by construction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CacheParams {
    half_life: f64,
    mix: f64,
    warmup: f64,
    shrink: f64,
}

impl CacheParams {
    /// Starting values, not fitted: design 5.2 selects the values the apps use.
    pub const DEFAULT: Self = Self {
        half_life: 14.0 * 24.0 * 3600.0,
        mix: 0.2,
        warmup: 3.0,
        shrink: 2.0,
    };

    /// `half_life` of ranking counts in seconds (at least a minute); the cache's largest weight
    /// `mix` in [0, 1]; `warmup`, the decayed count at which the cache has half that weight
    /// (0: full weight from the first word); `shrink`, the counts by which a bigram is shrunk
    /// toward the unigram cache (positive).
    pub fn new(half_life: f64, mix: f64, warmup: f64, shrink: f64) -> Option<Self> {
        let ok = half_life.is_finite()
            && half_life >= 60.0
            && (0.0..=1.0).contains(&mix)
            && warmup.is_finite()
            && warmup >= 0.0
            && shrink.is_finite()
            && shrink > 0.0;
        ok.then_some(Self {
            half_life,
            mix,
            warmup,
            shrink,
        })
    }

    pub fn half_life(&self) -> f64 {
        self.half_life
    }
    pub fn mix(&self) -> f64 {
        self.mix
    }
    pub fn warmup(&self) -> f64 {
        self.warmup
    }
    pub fn shrink(&self) -> f64 {
        self.shrink
    }
}

impl Default for CacheParams {
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn decay(value: f64, from: u64, to: u64, half_life: f64) -> f64 {
    if to <= from {
        value
    } else {
        value * (-((to - from) as f64) / half_life).libm_exp2()
    }
}

/// A value that halves every half-life, as of time `at` (never after the store's clock).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Decayed {
    value: f64,
    at: u64,
}

impl Decayed {
    fn at(&self, t: u64, half_life: f64) -> f64 {
        decay(self.value, self.at, t, half_life)
    }

    /// Add `delta >= 0` to a stored entry at time `t`, up to the stored bound [`MAX_COUNT`];
    /// returns the actual change and whether all of `delta` was added.
    fn add_capped(&mut self, delta: f64, t: u64, half_life: f64) -> (f64, bool) {
        let old = self.at(t, half_life);
        let whole = old + delta <= MAX_COUNT;
        let new = (old + delta).min(MAX_COUNT);
        *self = Self { value: new, at: t };
        (new - old, whole)
    }

    /// Change the value by `delta` at time `t` (a result within rounding of zero is zero);
    /// returns the actual change.
    fn adjust(&mut self, delta: f64, t: u64, half_life: f64) -> f64 {
        let old = self.at(t, half_life);
        let new = old + delta;
        let new = if new > EMPTY { new } else { 0.0 };
        *self = Self { value: new, at: t };
        new - old
    }
}

#[derive(Debug, Clone, PartialEq)]
struct WordEntry {
    inc: u64,
    prot_inc: u64,
    count: Decayed,
    protection: Decayed,
    /// Pairs whose word this is.
    pairs: u32,
}

#[derive(Debug, Clone, PartialEq)]
struct PairEntry {
    inc: u64,
    count: Decayed,
}

/// The pairs after one previous word, with their summed count.
#[derive(Debug, Clone, PartialEq, Default)]
struct Context {
    mass: Decayed,
    next: HashMap<String, PairEntry>,
}

#[derive(Debug, Clone, PartialEq)]
struct Receipt {
    id: u64,
    at: u64,
    event: Event,
    word: String,
    word_inc: u64,
    prot_inc: u64,
    count: f64,
    protection: f64,
    /// The previous word and the pair's incarnation, if the event counted a pair.
    pair: Option<(String, u64)>,
}

/// What unlearning did.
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
    /// The snapshot is from a generation after the app's clear marker: the two disagree.
    FutureGeneration,
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Corrupt => "personal store is corrupt",
            Self::NewerVersion => "personal store was written by a newer engine",
            Self::TooLarge => "personal store is too large",
            Self::FutureGeneration => "personal store is newer than the clear marker",
        })
    }
}

impl std::error::Error for ImportError {}

/// One user's personal store.
#[derive(Debug, Clone, PartialEq)]
pub struct Personal {
    params: CacheParams,
    generation: u64,
    /// The effective time: the latest `now` seen.
    clock: u64,
    words: HashMap<String, WordEntry>,
    contexts: HashMap<String, Context>,
    n_pairs: usize,
    /// Sum of all word counts.
    total: Decayed,
    receipts: VecDeque<Receipt>,
    next_receipt: u64,
    next_inc: u64,
    /// An upper bound on the bytes the words and pairs take when exported.
    bytes: usize,
}

impl Default for Personal {
    fn default() -> Self {
        Self::new(CacheParams::DEFAULT)
    }
}

/// The canonical form of a Bangla word a store can hold (before the safety list).
fn word_form(word: &str) -> Option<String> {
    let w = safety::canonical_word(word.trim()).into_owned();
    let ok = !w.is_empty() && w.len() <= MAX_WORD_BYTES && neural_text::model_word(&w).is_some();
    ok.then_some(w)
}

/// Whether `s` is already in the form [`word_form`] gives.
fn is_word_form(s: &str) -> bool {
    word_form(s).as_deref() == Some(s)
}

/// The stored form of a word, or `None` if it may not be learned.
fn storage_word(word: &str) -> Option<String> {
    word_form(word).filter(|w| !safety::is_suppressed(w))
}

/// Whether `s` is a previous word as the context gives it.
fn is_context_word(s: &str) -> bool {
    s.len() <= MAX_WORD_BYTES && neural_text::model_word(s).as_deref() == Some(s)
}

/// Export bytes of a word entry with its string, and an upper bound for a pair (its previous word
/// may be pooled once for many pairs; the word is pooled with its own entry).
fn word_bytes(w: &str) -> usize {
    WORD_REC + 4 + w.len()
}
fn pair_bytes(previous: &str) -> usize {
    PAIR_REC + 4 + previous.len()
}

impl Personal {
    pub fn new(params: CacheParams) -> Self {
        Self {
            params,
            generation: 0,
            clock: 0,
            words: HashMap::new(),
            contexts: HashMap::new(),
            n_pairs: 0,
            total: Decayed::default(),
            receipts: VecDeque::new(),
            next_receipt: 1,
            next_inc: 1,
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
        self.words.len() + self.n_pairs
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn advance(&mut self, now: u64) -> u64 {
        self.clock = self.clock.max(now);
        self.clock
    }

    /// Whether the counters have room for one more event (up to three new entries).
    fn has_room(&self) -> bool {
        self.next_inc + 3 <= MAX_COUNTER && self.next_receipt < MAX_COUNTER
    }

    fn new_inc(&mut self) -> u64 {
        let i = self.next_inc;
        self.next_inc += 1;
        i
    }

    fn insert_word(&mut self, word: &str) {
        if !self.words.contains_key(word) {
            let (inc, prot_inc) = (self.new_inc(), self.new_inc());
            self.bytes += word_bytes(word);
            self.words.insert(
                word.to_string(),
                WordEntry {
                    inc,
                    prot_inc,
                    count: Decayed::default(),
                    protection: Decayed::default(),
                    pairs: 0,
                },
            );
        }
    }

    /// Forget everything, if `generation` is newer than the store's; the store takes that
    /// generation, so receipts from before the clear are stale.
    pub fn clear(&mut self, generation: u64) {
        if generation > self.generation {
            *self = Self {
                generation,
                clock: self.clock,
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
        let word = storage_word(word).filter(|_| self.has_room())?;
        let previous = neural_text::sentence_context(committed)
            .pop()
            .filter(|p| is_context_word(p) && !safety::is_suppressed_after(p, &word));
        let t = self.advance(now);
        let h = self.params.half_life;
        let (count, protection) = (event.ranking(), event.protection(in_lexicon));

        self.insert_word(&word);
        let e = self.words.get_mut(&word).expect("inserted above");
        let (added, whole_count) = e.count.add_capped(count, t, h);
        let (_, whole_protection) = e.protection.add_capped(protection, t, PROTECT_HALF_LIFE);
        // A receipt keeps only the parts that were added in full (0 matches no entry).
        let word_inc = if whole_count { e.inc } else { 0 };
        let prot_inc = if whole_protection { e.prot_inc } else { 0 };
        self.total.adjust(added, t, h);

        let pair = match previous {
            Some(p) if count > 0.0 => {
                let fresh = !self
                    .contexts
                    .get(&p)
                    .is_some_and(|c| c.next.contains_key(&word));
                let inc = if fresh { self.new_inc() } else { 0 };
                let ctx = self.contexts.entry(p.clone()).or_default();
                if fresh {
                    ctx.next.insert(
                        word.clone(),
                        PairEntry {
                            inc,
                            count: Decayed::default(),
                        },
                    );
                }
                let pe = ctx.next.get_mut(&word).expect("inserted above");
                let (added, whole) = pe.count.add_capped(count, t, h);
                let inc = pe.inc;
                ctx.mass.adjust(added, t, h);
                if fresh {
                    self.n_pairs += 1;
                    self.bytes += pair_bytes(&p);
                    self.words.get_mut(&word).expect("present").pairs += 1;
                }
                whole.then_some((p, inc))
            }
            _ => None,
        };

        let id = ((self.generation & 0xFFFF) << 48) | self.next_receipt;
        self.next_receipt += 1;
        self.receipts.push_back(Receipt {
            id,
            at: t,
            event,
            word,
            word_inc,
            prot_inc,
            count,
            protection,
            pair,
        });
        if self.receipts.len() > RECEIPT_WINDOW {
            self.receipts.pop_front();
        }
        self.enforce_bounds();
        Some(id)
    }

    /// Remove what one learned event still contributes, to the entries it changed that still
    /// exist.
    pub fn unlearn(&mut self, receipt: u64) -> Unlearn {
        let Some(i) = self.receipts.iter().position(|r| r.id == receipt) else {
            return Unlearn::Stale;
        };
        let r = self.receipts.remove(i).expect("position is in range");
        let (t, h) = (self.clock, self.params.half_life);
        if let Some((p, inc)) = &r.pair {
            let gone = self.contexts.get_mut(p).and_then(|ctx| {
                let pe = ctx.next.get_mut(&r.word).filter(|pe| pe.inc == *inc)?;
                let removed = pe.count.adjust(-decay(r.count, r.at, t, h), t, h);
                let empty = pe.count.value == 0.0;
                ctx.mass.adjust(removed, t, h);
                Some(empty)
            });
            if gone == Some(true) {
                self.drop_pair(p, &r.word);
            }
        }
        let mut removed = 0.0;
        let mut empty = false;
        if let Some(e) = self.words.get_mut(&r.word) {
            if e.inc == r.word_inc {
                removed = e.count.adjust(-decay(r.count, r.at, t, h), t, h);
            }
            if e.prot_inc == r.prot_inc {
                let pr = decay(r.protection, r.at, t, PROTECT_HALF_LIFE);
                e.protection.adjust(-pr, t, PROTECT_HALF_LIFE);
            }
            empty = e.count.value == 0.0 && e.protection.value == 0.0;
        }
        self.total.adjust(removed, t, h);
        if empty {
            self.drop_word(&r.word);
        }
        Unlearn::Done
    }

    /// Whether `word` has earned protection from automatic replacement.
    pub fn is_protected(&self, word: &str, now: u64) -> bool {
        let t = self.clock.max(now);
        storage_word(word)
            .and_then(|w| self.words.get(&w))
            .is_some_and(|e| e.protection.at(t, PROTECT_HALF_LIFE) >= PROTECT_THRESHOLD)
    }

    /// Restore a protected word from an app's own records: its score as of `updated` (seconds
    /// since the Unix epoch). Keeps the stronger of the two if the word is known; a
    /// replaced protection is a new entry, so no earlier receipt subtracts from it.
    pub fn restore_protection(&mut self, word: &str, score: f64, updated: u64, now: u64) -> bool {
        let Some(w) = storage_word(word) else {
            return false;
        };
        if !(score.is_finite() && score > 0.0 && score <= MAX_COUNT && self.has_room()) {
            return false;
        }
        let t = self.advance(now);
        let restored = decay(score, updated, t, PROTECT_HALF_LIFE);
        let current = self
            .words
            .get(&w)
            .map_or(0.0, |e| e.protection.at(t, PROTECT_HALF_LIFE));
        if restored <= current || restored <= EMPTY {
            return self.words.contains_key(&w);
        }
        self.insert_word(&w);
        let prot_inc = self.new_inc();
        let e = self.words.get_mut(&w).expect("inserted above");
        e.prot_inc = prot_inc;
        e.protection = Decayed {
            value: restored,
            at: t,
        };
        self.enforce_bounds();
        true
    }

    /// The weight of the cache in the mixture, `a = mix * C / (C + warmup)` for the decayed count
    /// `C`; 0 when the store holds no live ranking evidence (empty, cleared or long unused).
    pub fn weight(&self, now: u64) -> f64 {
        let t = self.clock.max(now);
        let c = self.total.at(t, self.params.half_life);
        if c <= EMPTY {
            0.0
        } else {
            self.params.mix * c / (c + self.params.warmup)
        }
    }

    /// The cache probability `Q(word | previous)`; 0 for an empty store. `word` in its stored
    /// (canonical) spelling, `previous` in the model's form.
    pub fn probability(&self, previous: Option<&str>, word: &str, now: u64) -> f64 {
        let (t, h) = (self.clock.max(now), self.params.half_life);
        let total = self.total.at(t, h);
        if total <= 0.0 {
            return 0.0;
        }
        let unigram = self.words.get(word).map_or(0.0, |e| e.count.at(t, h)) / total;
        let Some(ctx) = previous.and_then(|p| self.contexts.get(p)) else {
            return unigram;
        };
        let pair = ctx.next.get(word).map_or(0.0, |pe| pe.count.at(t, h));
        (pair + self.params.shrink * unigram) / (ctx.mass.at(t, h) + self.params.shrink)
    }

    /// The mixture with obadh-lm: `ln((1 - a) P_LM + a Q)`, where `lm` is the model's natural-log
    /// probability (`None` for a word it does not know). With an empty store this is `lm`.
    pub fn mix(&self, lm: Option<f32>, previous: Option<&str>, word: &str, now: u64) -> f32 {
        if self.weight(now) == 0.0 {
            return lm.unwrap_or(f32::NEG_INFINITY);
        }
        self.mix_with(lm, self.probability(previous, word, now), now)
    }

    /// [`Personal::mix`] with the cache probability `q` given, e.g. summed over the stored
    /// spellings of one word.
    pub fn mix_with(&self, lm: Option<f32>, q: f64, now: u64) -> f32 {
        let a = self.weight(now);
        if a == 0.0 {
            return lm.unwrap_or(f32::NEG_INFINITY);
        }
        let p_lm = lm.map_or(0.0, |l| f64::from(l).libm_exp());
        let p = (1.0 - a) * p_lm + a * q;
        if p > 0.0 {
            p.libm_ln() as f32
        } else {
            f32::NEG_INFINITY
        }
    }

    /// The words the cache expects after `previous`, most likely first, with `Q`; never a word
    /// the safety list hides there.
    pub fn candidates(&self, previous: Option<&str>, now: u64, limit: usize) -> Vec<(String, f64)> {
        self.candidates_looking(previous, now, limit, 8)
    }

    /// [`Personal::candidates`], first scoring `limit + extra` of the most counted words.
    fn candidates_looking(
        &self,
        previous: Option<&str>,
        now: u64,
        limit: usize,
        extra: usize,
    ) -> Vec<(String, f64)> {
        let (t, h) = (self.clock.max(now), self.params.half_life);
        if limit == 0 || self.total.at(t, h) <= 0.0 {
            return Vec::new();
        }
        let allowed = |w: &str| previous.is_none_or(|p| !safety::is_suppressed_after(p, w));
        let ctx = previous.and_then(|p| self.contexts.get(p));
        let in_ctx = |w: &str| ctx.is_some_and(|c| c.next.contains_key(w));
        let better = |a: &(f64, &str), b: &(f64, &str)| b.0.total_cmp(&a.0).then(a.1.cmp(b.1));
        // `Q` is a word's share of the counts, raised for the pairs seen after `previous`, so the
        // best words are among those pairs and the words with the most counts: only those are
        // scored. If the safety list hides too many of the latter, every word is.
        let mut by_count: Vec<(f64, &str)> = self
            .words
            .iter()
            .map(|(w, e)| (e.count.at(t, h), w.as_str()))
            .filter(|x| x.0 > 0.0)
            .collect();
        let mut m = limit.saturating_add(extra).min(by_count.len());
        loop {
            if m < by_count.len() {
                by_count.select_nth_unstable_by(m - 1, better);
            }
            let top = &by_count[..m];
            let mut scored: Vec<(f64, &str)> = top
                .iter()
                .map(|x| x.1)
                .chain(
                    ctx.into_iter()
                        .flat_map(|c| c.next.keys().map(String::as_str)),
                )
                .filter(|w| allowed(w))
                .map(|w| (self.probability(previous, w, t), w))
                .filter(|x| x.0 > 0.0)
                .collect();
            let outside = top.iter().filter(|x| !in_ctx(x.1) && allowed(x.1)).count();
            if outside >= limit || m == by_count.len() {
                scored.sort_by(better);
                scored.dedup_by(|a, b| a.1 == b.1);
                scored.truncate(limit);
                return scored
                    .into_iter()
                    .map(|(q, w)| (w.to_string(), q))
                    .collect();
            }
            m = by_count.len();
        }
    }

    fn fits(&self, entries: usize, bytes: usize) -> bool {
        self.len() <= entries && HEADER + 4 + 4 + RECEIPT_RESERVE + self.bytes <= bytes
    }

    /// When the store is over a bound, evict the weakest entries until it is 5% under, so
    /// eviction runs rarely: pairs and words by their current count, protected words last.
    fn enforce_bounds(&mut self) {
        if self.fits(MAX_ENTRIES, MAX_BYTES) {
            return;
        }
        let (t, h) = (self.clock, self.params.half_life);
        enum Key {
            Pair(String, String),
            Word(String),
        }
        let mut order: Vec<(f64, Key)> = Vec::with_capacity(self.len());
        for (p, ctx) in &self.contexts {
            for (w, pe) in &ctx.next {
                order.push((pe.count.at(t, h), Key::Pair(p.clone(), w.clone())));
            }
        }
        for (w, e) in &self.words {
            let protected = e.protection.at(t, PROTECT_HALF_LIFE) >= PROTECT_THRESHOLD;
            let strength = e.count.at(t, h) + if protected { 1e12 } else { 0.0 };
            order.push((strength, Key::Word(w.clone())));
        }
        order.sort_by(|a, b| {
            a.0.total_cmp(&b.0).then_with(|| match (&a.1, &b.1) {
                (Key::Pair(p, w), Key::Pair(q, v)) => (p, w).cmp(&(q, v)),
                (Key::Word(x), Key::Word(y)) => x.cmp(y),
                (Key::Pair(..), Key::Word(_)) => std::cmp::Ordering::Less,
                (Key::Word(_), Key::Pair(..)) => std::cmp::Ordering::Greater,
            })
        });
        let (entries, bytes) = (MAX_ENTRIES * 19 / 20, MAX_BYTES * 19 / 20);
        for (_, key) in order {
            if self.fits(entries, bytes) {
                break;
            }
            match key {
                Key::Pair(p, w) => self.drop_pair(&p, &w),
                Key::Word(w) => self.drop_word(&w),
            }
        }
    }

    /// Remove one pair entry and its count from its context.
    fn drop_pair(&mut self, previous: &str, word: &str) {
        let (t, h) = (self.clock, self.params.half_life);
        let Some(ctx) = self.contexts.get_mut(previous) else {
            return;
        };
        let Some(pe) = ctx.next.remove(word) else {
            return;
        };
        ctx.mass.adjust(-pe.count.at(t, h), t, h);
        if ctx.next.is_empty() {
            self.contexts.remove(previous);
        }
        self.n_pairs -= 1;
        self.bytes -= pair_bytes(previous);
        if let Some(e) = self.words.get_mut(word) {
            e.pairs -= 1;
        }
    }

    /// Remove one word entry, its count from the total, and the pairs whose word it is.
    fn drop_word(&mut self, word: &str) {
        let (t, h) = (self.clock, self.params.half_life);
        let Some(e) = self.words.remove(word) else {
            return;
        };
        self.bytes -= word_bytes(word);
        self.total.adjust(-e.count.at(t, h), t, h);
        if e.pairs > 0 {
            let previous: Vec<String> = self
                .contexts
                .iter()
                .filter(|(_, c)| c.next.contains_key(word))
                .map(|(p, _)| p.clone())
                .collect();
            for p in previous {
                let ctx = self.contexts.get_mut(&p).expect("listed above");
                let pe = ctx.next.remove(word).expect("listed above");
                ctx.mass.adjust(-pe.count.at(t, h), t, h);
                if ctx.next.is_empty() {
                    self.contexts.remove(&p);
                }
                self.n_pairs -= 1;
                self.bytes -= pair_bytes(&p);
            }
        }
    }

    /// Check every invariant the store keeps (also run on import, so linear in the store's
    /// size): derived sums match their parts, every pair's word exists, counters agree, nothing
    /// is after the clock, and `Q` sums to one (which the sums imply; checked directly for a
    /// sample of contexts).
    ///
    /// Two properties hold in normal use but are not invariants: a word's count is at least the
    /// sum of its pairs, and a receipt takes no more than its entry holds. Both are compared with
    /// a rounding tolerance that does not survive later subtractions, so requiring them would let
    /// a store's own operations make it unloadable; nothing depends on them (unlearning stops at
    /// zero, and `Q` is a distribution either way). The reference-ledger test checks exact values.
    #[doc(hidden)]
    pub fn check_invariants(&self) -> Result<(), &'static str> {
        let (t, h) = (self.clock, self.params.half_life);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-6 * (1.0 + a.abs().max(b.abs()));
        let words: f64 = self.words.values().map(|e| e.count.at(t, h)).sum();
        if !close(words, self.total.at(t, h)) {
            return Err("total differs from the word counts");
        }
        let mut into: HashMap<&str, u32> = HashMap::new();
        let mut n_pairs = 0;
        let mut bytes: usize = self.words.keys().map(|w| word_bytes(w)).sum();
        for (p, ctx) in &self.contexts {
            if ctx.next.is_empty() {
                return Err("empty context");
            }
            let mass: f64 = ctx.next.values().map(|pe| pe.count.at(t, h)).sum();
            if !close(mass, ctx.mass.at(t, h)) {
                return Err("context mass differs from its pairs");
            }
            for (w, pe) in &ctx.next {
                if pe.count.value <= 0.0 || pe.count.at > t {
                    return Err("empty or future pair");
                }
                *into.entry(w.as_str()).or_default() += 1;
                n_pairs += 1;
                bytes += pair_bytes(p);
            }
        }
        if n_pairs != self.n_pairs || bytes != self.bytes {
            return Err("counters differ");
        }
        for (w, e) in &self.words {
            if e.count.at > t || e.protection.at > t {
                return Err("entry after the clock");
            }
            if e.count.value <= 0.0 && e.protection.value <= 0.0 {
                return Err("empty word");
            }
            if into.remove(w.as_str()).unwrap_or_default() != e.pairs {
                return Err("pair count differs");
            }
        }
        if !into.is_empty() {
            return Err("pair without its word");
        }
        if self.total.at(t, h) > 0.0 {
            let sample = self.contexts.keys().take(4).map(|p| Some(p.as_str()));
            for p in std::iter::once(None).chain(sample) {
                let sum: f64 = self.words.keys().map(|w| self.probability(p, w, t)).sum();
                if !close(sum, 1.0) {
                    return Err("Q does not sum to one");
                }
            }
        }
        Ok(())
    }
}

// Storage.

const MAGIC: &[u8; 16] = b"OBPERSONAL_V4\0\0\0";
const VERSION: u32 = 4;
/// magic, version, length, generation, clock, next receipt, next incarnation, five counts.
const HEADER: usize = 16 + 4 + 4 + 8 + 8 + 8 + 8 + 4 * 5;
const WORD_REC: usize = 4 + 8 + 8 + 8 + 8;
const PAIR_REC: usize = 4 + 4 + 8 + 8;
const RECEIPT_REC: usize = 8 + 8 + 4 + 4 + 8 + 8 + 8 + 8 + 4 + 8;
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

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ImportError> {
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
    /// Stored evidence: finite, not negative, bounded.
    fn amount(&mut self) -> Result<f64, ImportError> {
        let v = f64::from_bits(self.u64()?);
        if v.is_finite() && (0.0..=MAX_COUNT).contains(&v) {
            Ok(v)
        } else {
            Err(ImportError::Corrupt)
        }
    }
}

impl Personal {
    /// What a save writes: the words and pairs with evidence left at the store's time (values
    /// at the floor are none, so they are written as zero, and an entry with none left is not
    /// written), sorted, and the strings they and the receipts use.
    #[allow(clippy::type_complexity)]
    fn saved(
        &self,
    ) -> (
        Vec<(&str, &WordEntry, f64, f64)>,
        Vec<(&str, &str, u64, f64)>,
        Vec<&str>,
    ) {
        let (t, h) = (self.clock, self.params.half_life);
        let live = |v: f64| if v > EMPTY { v } else { 0.0 };
        let mut words: Vec<(&str, &WordEntry, f64, f64)> = self
            .words
            .iter()
            .map(|(w, e)| {
                let c = live(e.count.at(t, h));
                (
                    w.as_str(),
                    e,
                    c,
                    live(e.protection.at(t, PROTECT_HALF_LIFE)),
                )
            })
            .filter(|&(_, _, c, p)| c > 0.0 || p > 0.0)
            .collect();
        words.sort_by(|a, b| a.0.cmp(b.0));
        let mut pairs: Vec<(&str, &str, u64, f64)> = self
            .contexts
            .iter()
            .flat_map(|(p, c)| {
                c.next
                    .iter()
                    .map(move |(w, pe)| (p.as_str(), w.as_str(), pe.inc, live(pe.count.at(t, h))))
            })
            .filter(|&(_, w, _, c)| {
                c > 0.0
                    && words
                        .binary_search_by(|x| x.0.cmp(w))
                        .is_ok_and(|i| words[i].2 > 0.0)
            })
            .collect();
        pairs.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
        let mut strings: Vec<&str> = words.iter().map(|x| x.0).collect();
        strings.extend(pairs.iter().map(|x| x.0));
        for r in &self.receipts {
            strings.push(&r.word);
            if let Some((p, _)) = &r.pair {
                strings.push(p);
            }
        }
        strings.sort_unstable();
        strings.dedup();
        (words, pairs, strings)
    }

    #[cfg(test)]
    fn strings(&self) -> Vec<&str> {
        self.saved().2
    }

    /// The store as `OBPERSONAL_V4` bytes, every value as of the store's effective time:
    ///
    /// ```text
    /// [16] "OBPERSONAL_V4\0\0\0"  [u32 version 4][u32 length]
    /// [u64 generation][u64 clock][u64 next receipt][u64 next incarnation]
    /// [u32 strings][u32 pool bytes][u32 words][u32 pairs][u32 receipts]
    /// (strings + 1) x [u32 offset], pool (UTF-8, sorted, distinct)
    /// words    x [u32 string][u64 incarnation][u64 protection incarnation][f64 count][f64 protection]
    /// pairs    x [u32 previous][u32 word][u64 incarnation][f64 count]
    /// receipts x [u64 id][u64 time][u32 event][u32 word][u64 word inc.][u64 protection inc.]
    ///            [f64 count][f64 protection][u32 previous or 0xFFFFFFFF][u64 pair inc.]
    /// [u32 CRC-32 of every byte before it]
    /// ```
    ///
    /// Evidence that has decayed to nothing is not written. Deterministic: equal stores give
    /// equal bytes.
    pub fn export(&self) -> Vec<u8> {
        let (words, pairs, strings) = self.saved();
        let id = |s: &str| strings.binary_search(&s).expect("every string is pooled") as u32;
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // length, set below
        for v in [
            self.generation,
            self.clock,
            self.next_receipt,
            self.next_inc,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let pool: usize = strings.iter().map(|s| s.len()).sum();
        for v in [
            strings.len(),
            pool,
            words.len(),
            pairs.len(),
            self.receipts.len(),
        ] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let mut off = 0u32;
        out.extend_from_slice(&off.to_le_bytes());
        for s in &strings {
            off += s.len() as u32;
            out.extend_from_slice(&off.to_le_bytes());
        }
        for s in &strings {
            out.extend_from_slice(s.as_bytes());
        }
        for (w, e, count, protection) in words {
            out.extend_from_slice(&id(w).to_le_bytes());
            out.extend_from_slice(&e.inc.to_le_bytes());
            out.extend_from_slice(&e.prot_inc.to_le_bytes());
            out.extend_from_slice(&count.to_bits().to_le_bytes());
            out.extend_from_slice(&protection.to_bits().to_le_bytes());
        }
        for (p, w, inc, count) in pairs {
            out.extend_from_slice(&id(p).to_le_bytes());
            out.extend_from_slice(&id(w).to_le_bytes());
            out.extend_from_slice(&inc.to_le_bytes());
            out.extend_from_slice(&count.to_bits().to_le_bytes());
        }
        for r in &self.receipts {
            out.extend_from_slice(&r.id.to_le_bytes());
            out.extend_from_slice(&r.at.to_le_bytes());
            out.extend_from_slice(&(r.event as u32).to_le_bytes());
            out.extend_from_slice(&id(&r.word).to_le_bytes());
            out.extend_from_slice(&r.word_inc.to_le_bytes());
            out.extend_from_slice(&r.prot_inc.to_le_bytes());
            out.extend_from_slice(&r.count.to_bits().to_le_bytes());
            out.extend_from_slice(&r.protection.to_bits().to_le_bytes());
            let (prev, inc) = r.pair.as_ref().map_or((NONE, 0), |(p, i)| (id(p), *i));
            out.extend_from_slice(&prev.to_le_bytes());
            out.extend_from_slice(&inc.to_le_bytes());
        }
        let len = (out.len() + 4) as u32;
        out[20..24].copy_from_slice(&len.to_le_bytes());
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Load a store written by [`Personal::export`], against `marker`, the app's durable clear
    /// generation: a snapshot from before the marker loads as an empty store of the marker's
    /// generation (the clear wins), one from after it is refused. A snapshot whose clock is ahead
    /// of `now` (a clock set back) is read as of `now`, so no stored time can hold evidence from
    /// decaying. On an error the caller keeps the file aside and starts empty (design 5.4).
    pub fn import(
        bytes: &[u8],
        params: CacheParams,
        marker: u64,
        now: u64,
    ) -> Result<Self, ImportError> {
        if bytes.len() > MAX_BYTES {
            return Err(ImportError::TooLarge);
        }
        if bytes.len() < HEADER + 8 || &bytes[..16] != MAGIC {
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
        let body = bytes.len() - 4;
        if crc32(&bytes[..body]) != u32::from_le_bytes(bytes[body..].try_into().unwrap()) {
            return Err(ImportError::Corrupt);
        }
        let generation = r.u64()?;
        if generation > marker {
            return Err(ImportError::FutureGeneration);
        }
        if generation < marker {
            let mut p = Self::new(params);
            p.generation = marker;
            return Ok(p);
        }
        let (stored_clock, next_receipt, next_inc) = (r.u64()?, r.u64()?, r.u64()?);
        let (n_strings, pool, n_words, n_pairs, n_receipts) = (
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
            r.u32()? as usize,
        );
        if n_words + n_pairs > MAX_ENTRIES
            || n_receipts > RECEIPT_WINDOW
            || !(1..=MAX_COUNTER).contains(&next_receipt)
            || !(1..=MAX_COUNTER).contains(&next_inc)
        {
            return Err(ImportError::Corrupt);
        }
        let need = (n_strings + 1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(pool))
            .and_then(|v| v.checked_add(WORD_REC * n_words + PAIR_REC * n_pairs))
            .and_then(|v| v.checked_add(RECEIPT_REC * n_receipts))
            .ok_or(ImportError::Corrupt)?;
        if HEADER + need + 4 != bytes.len() {
            return Err(ImportError::Corrupt);
        }
        let offsets: Vec<usize> = (0..=n_strings)
            .map(|_| r.u32().map(|v| v as usize))
            .collect::<Result<_, _>>()?;
        let text = r.take(pool)?;
        if offsets[0] != 0 || offsets[n_strings] != pool {
            return Err(ImportError::Corrupt);
        }
        // Each string is validated once, for both roles; records use the flags.
        struct Str<'a> {
            s: &'a str,
            word: bool,
            hidden: bool,
            context: bool,
        }
        let mut strings: Vec<Str> = Vec::with_capacity(n_strings);
        for i in 0..n_strings {
            let (a, b) = (offsets[i], offsets[i + 1]);
            if a > b || b > pool {
                return Err(ImportError::Corrupt);
            }
            let s = std::str::from_utf8(&text[a..b]).map_err(|_| ImportError::Corrupt)?;
            let (word, context) = (is_word_form(s), is_context_word(s));
            if !(word || context) || strings.last().is_some_and(|p| p.s >= s) {
                return Err(ImportError::Corrupt);
            }
            let hidden = word && safety::is_suppressed(s);
            strings.push(Str {
                s,
                word,
                hidden,
                context,
            });
        }
        let string = |i: u32| strings.get(i as usize).ok_or(ImportError::Corrupt);
        let word_string = |i: u32| match string(i)? {
            x if x.word => Ok((x.s, x.hidden)),
            _ => Err(ImportError::Corrupt),
        };
        let context_string = |i: u32| match string(i)? {
            x if x.context => Ok(x.s),
            _ => Err(ImportError::Corrupt),
        };

        // Values are as of the stored clock; a clock ahead of `now` is read as `now`, keeping
        // every receipt's age.
        let clock = stored_clock.min(now);
        let mut p = Self::new(params);
        p.generation = generation;
        p.clock = clock;
        p.next_receipt = next_receipt;
        p.next_inc = next_inc;
        let mut incs = HashSet::new();
        let mut inc_ok = |i: u64| i >= 1 && i < next_inc && incs.insert(i);
        for _ in 0..n_words {
            let (w, hidden) = word_string(r.u32()?)?;
            let (inc, prot_inc) = (r.u64()?, r.u64()?);
            let (count, protection) = (r.amount()?, r.amount()?);
            if !inc_ok(inc) || !inc_ok(prot_inc) || (count <= EMPTY && protection <= EMPTY) {
                return Err(ImportError::Corrupt);
            }
            if hidden {
                continue; // hidden since the store was saved
            }
            let at = |v: f64| Decayed {
                value: if v > EMPTY { v } else { 0.0 },
                at: clock,
            };
            let entry = WordEntry {
                inc,
                prot_inc,
                count: at(count),
                protection: at(protection),
                pairs: 0,
            };
            if p.words.insert(w.to_string(), entry).is_some() {
                return Err(ImportError::Corrupt);
            }
        }
        for _ in 0..n_pairs {
            let prev = context_string(r.u32()?)?;
            let (w, hidden) = word_string(r.u32()?)?;
            let inc = r.u64()?;
            let count = r.amount()?;
            if !inc_ok(inc) || count <= EMPTY {
                return Err(ImportError::Corrupt);
            }
            if hidden || safety::is_suppressed_after(prev, w) {
                continue; // hidden since the store was saved
            }
            // A save writes a pair only with its word's ranking count.
            let e = p.words.get_mut(w).ok_or(ImportError::Corrupt)?;
            if e.count.value == 0.0 {
                return Err(ImportError::Corrupt);
            }
            e.pairs += 1;
            let ctx = p.contexts.entry(prev.to_string()).or_default();
            let entry = PairEntry {
                inc,
                count: Decayed {
                    value: count,
                    at: clock,
                },
            };
            if ctx.next.insert(w.to_string(), entry).is_some() {
                return Err(ImportError::Corrupt);
            }
            ctx.mass.value += count;
            ctx.mass.at = clock;
            p.n_pairs += 1;
            p.bytes += pair_bytes(prev);
        }
        p.bytes += p.words.keys().map(|w| word_bytes(w)).sum::<usize>();
        p.total = Decayed {
            value: p.words.values().map(|e| e.count.value).sum(),
            at: clock,
        };
        let mut last = 0u64;
        for _ in 0..n_receipts {
            let id = r.u64()?;
            let at = r.u64()?;
            let event = Event::from_code(r.u32()?).ok_or(ImportError::Corrupt)?;
            let (word, _) = word_string(r.u32()?)?;
            let (word_inc, prot_inc) = (r.u64()?, r.u64()?);
            let (count, protection) = (r.amount()?, r.amount()?);
            let (prev, pair_inc) = (r.u32()?, r.u64()?);
            let counter = id & ((1 << 48) - 1);
            let ok = id > last
                && id >> 48 == generation & 0xFFFF
                && (1..next_receipt).contains(&counter)
                && at <= stored_clock
                && event.produces(count, protection)
                && word_inc < next_inc
                && prot_inc < next_inc;
            if !ok {
                return Err(ImportError::Corrupt);
            }
            last = id;
            let pair = match prev {
                NONE if pair_inc == 0 => None,
                NONE => return Err(ImportError::Corrupt),
                i if count > 0.0 && (1..next_inc).contains(&pair_inc) => {
                    Some((context_string(i)?.to_string(), pair_inc))
                }
                _ => return Err(ImportError::Corrupt),
            };
            // The same age at the store's time (a receipt older than the epoch allows is dropped).
            let Some(at) = clock.checked_sub(stored_clock - at) else {
                continue;
            };
            p.receipts.push_back(Receipt {
                id,
                at,
                event,
                word: word.to_string(),
                word_inc,
                prot_inc,
                count,
                protection,
                pair,
            });
        }
        p.check_invariants().map_err(|_| ImportError::Corrupt)?;
        Ok(p)
    }
}

#[cfg(test)]
mod tests;
