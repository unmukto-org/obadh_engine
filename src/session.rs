//! The context layer between the model and the features that rank words.
//!
//! A [`Model`] owns a loaded obadh-lm file and is shared, read-only, by any number of
//! [`Session`]s. A session answers questions about the text before the cursor. What the model sees
//! is a pure function of that text ([`Session::window`]): the words of the current sentence, with
//! `<s>` in front, cut to the model's window. The session caches the model state of the last
//! window it computed and, for the next request, reruns only the positions after the first
//! difference, so typing forward costs one position per word and any edit is exact.

use std::mem::ManuallyDrop;
use std::sync::{Arc, OnceLock};

use crate::generator::TypingMemo;
use crate::neural::{NeuralLm, NeuralLoadError, NeuralState};
use crate::neural_text;
use crate::safety;

/// A loaded model that owns its bytes (a memory map or a vector).
pub struct Model {
    // Declared (and dropped) before `bytes`, which it borrows.
    lm: ManuallyDrop<NeuralLm<'static>>,
    bytes: ManuallyDrop<Box<dyn AsRef<[u8]> + Send + Sync>>,
    fingerprint: OnceLock<u64>,
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: the model borrows from `bytes`; it is dropped first and neither is used again.
        unsafe {
            ManuallyDrop::drop(&mut self.lm);
            ManuallyDrop::drop(&mut self.bytes);
        }
    }
}

impl Model {
    /// Load a model from bytes it then owns. Fails cleanly on any malformed file.
    pub fn from_bytes<B: AsRef<[u8]> + Send + Sync + 'static>(
        bytes: B,
    ) -> Result<Self, NeuralLoadError> {
        let bytes: Box<dyn AsRef<[u8]> + Send + Sync> = Box::new(bytes);
        let slice: &[u8] = (*bytes).as_ref();
        // SAFETY: the slice points into the boxed value (a heap buffer, a memory map, or the box's
        // own allocation), which does not move when the box moves and lives until `Drop`, where
        // the model that borrows it is dropped first. `as_ref` is called once, so a type that
        // returned different slices on different calls could not invalidate it either.
        let slice: &'static [u8] =
            unsafe { std::slice::from_raw_parts(slice.as_ptr(), slice.len()) };
        let lm = NeuralLm::from_bytes(slice)?;
        Ok(Self {
            lm: ManuallyDrop::new(lm),
            bytes: ManuallyDrop::new(bytes),
            fingerprint: OnceLock::new(),
        })
    }

    /// Memory-map a model file (native targets).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open(path: &std::path::Path) -> Result<Self, ModelOpenError> {
        let file = std::fs::File::open(path).map_err(|_| ModelOpenError::Io)?;
        // SAFETY: the mapping is read-only. A file truncated or rewritten in place while mapped
        // can fault the process, so hosts must replace model files atomically (write, then rename).
        #[cfg(not(miri))]
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|_| ModelOpenError::Io)?;
        // Miri cannot interpret a file mapping: under it the file is read instead.
        #[cfg(miri)]
        let map = {
            use std::io::Read;
            let mut bytes = Vec::new();
            (&file)
                .read_to_end(&mut bytes)
                .map_err(|_| ModelOpenError::Io)?;
            bytes
        };
        Self::from_bytes(map).map_err(ModelOpenError::Invalid)
    }

    pub fn lm(&self) -> &NeuralLm<'_> {
        &self.lm
    }

    /// FNV-1a over the file bytes, computed on first use (about 30 ms for the 31 MB model).
    pub fn fingerprint(&self) -> u64 {
        *self
            .fingerprint
            .get_or_init(|| crate::fingerprint::artifact_fingerprint((**self.bytes).as_ref()))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelOpenError {
    Io,
    Invalid(NeuralLoadError),
}

/// What the model says about one word as the next word.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WordScore {
    /// Natural-log probability. For a word the model does not know, this is the probability of
    /// `<unk>` (all unknown words together), which consumers must not read as the word's own.
    pub log_prob: f32,
    /// Whether the word is in the model's vocabulary (in model form).
    pub known: bool,
}

/// Answers about the text before the cursor, for one thread at a time.
pub struct Session {
    model: Option<Arc<Model>>,
    state: Option<NeuralState>,
    /// The state after `<s>` alone, for scores without context (built on first use).
    start: Option<NeuralState>,
    /// The generator's and the channel's work from the keystrokes before this one.
    typing: TypingMemo,
}

/// Fewest next-word candidates one request may draw from the model before giving up on refilling
/// (a request may draw up to four times its limit).
const MAX_DRAW: usize = 256;

/// The fewest words the model's list is computed to in a context: what a ranking's proposals draw
/// ([`Session::next_words`] draws twice its limit). A prediction at a word boundary then leaves
/// the list the next keystroke's ranking reads, instead of that keystroke computing the band
/// logits over again. The `k` best words are always the start of a longer list, so a request
/// reads the same words from it.
const LIST_FLOOR: usize = 2 * crate::rank::Proposals::DEFAULT.draw;

impl Session {
    /// A session over `model`; `None` gives a session that answers nothing (every feature then
    /// works without context).
    pub fn new(model: Option<Arc<Model>>) -> Self {
        let state = model.as_ref().map(|m| m.lm().new_state());
        Self {
            model,
            state,
            start: None,
            typing: TypingMemo::default(),
        }
    }

    pub fn has_model(&self) -> bool {
        self.model.is_some()
    }

    /// The work kept from earlier keystrokes, taken out for one ranking ([`crate::api::rank`]),
    /// which hands it back with [`Session::keep_typing`].
    pub(crate) fn take_typing(&mut self) -> TypingMemo {
        std::mem::take(&mut self.typing)
    }

    pub(crate) fn keep_typing(&mut self, typing: TypingMemo) {
        self.typing = typing;
    }

    /// The model input for `committed` (the committed text before the cursor, without the
    /// composition): `<s>` and the current sentence's words, starting at a multiple of half the
    /// window once the sentence is longer than the window, so the start moves once per half
    /// window rather than on every word. Pieces of long sentences began with `<s>` in training too.
    pub fn window(lm: &NeuralLm<'_>, committed: &str) -> Vec<u32> {
        let words = neural_text::sentence_context(committed);
        let fit = lm.ctx - 1;
        let step = (lm.ctx / 2).max(1);
        let n = words.len();
        let start = if n > fit {
            step * (n - fit).div_ceil(step)
        } else {
            0
        };
        std::iter::once(lm.bos)
            .chain(words[start..].iter().map(|w| lm.id(w)))
            .collect()
    }

    /// Bring the cached state to the window of `committed`. Returns false without a model.
    pub fn sync(&mut self, committed: &str) -> bool {
        let (Some(model), Some(state)) = (self.model.as_ref(), self.state.as_mut()) else {
            return false;
        };
        let lm = model.lm();
        let want = Self::window(lm, committed);
        let common = state
            .tokens()
            .iter()
            .zip(&want)
            .take_while(|(a, b)| a == b)
            .count();
        state.truncate(common);
        for &id in &want[common..] {
            lm.push(state, id);
        }
        true
    }

    /// How likely each of `words` is as the next word after `committed`. `None` without a model.
    pub fn score(&mut self, committed: &str, words: &[&str]) -> Option<Vec<WordScore>> {
        if !self.sync(committed) {
            return None;
        }
        let model = self.model.as_ref()?;
        let lm = model.lm();
        let ids = Self::ids(lm, words);
        let lps = lm.log_probs_of(self.state.as_mut()?, &ids)?;
        Some(Self::scores(lm, &ids, lps))
    }

    /// How likely a word the model does not know is as the next word after `committed` (all
    /// unknown words together). `None` without a model.
    pub fn unknown_log_prob(&mut self, committed: &str) -> Option<f32> {
        if !self.sync(committed) {
            return None;
        }
        let model = self.model.as_ref()?;
        let lm = model.lm();
        lm.log_probs_of(self.state.as_mut()?, &[lm.unk])?
            .first()
            .copied()
    }

    /// How likely each of `words` is as the first word of a sentence (no context). Comparing
    /// with [`Session::score`] shows what the context changed. `None` without a model.
    pub fn score_at_start(&mut self, words: &[&str]) -> Option<Vec<WordScore>> {
        let model = self.model.as_ref()?;
        let lm = model.lm();
        let start = self.start.get_or_insert_with(|| {
            let mut st = lm.new_state();
            lm.push(&mut st, lm.bos);
            st
        });
        let ids = Self::ids(lm, words);
        let lps = lm.log_probs_of(start, &ids)?;
        Some(Self::scores(lm, &ids, lps))
    }

    fn ids(lm: &NeuralLm<'_>, words: &[&str]) -> Vec<u32> {
        words
            .iter()
            .map(|w| neural_text::model_word(w).map_or(lm.unk, |m| lm.id(&m)))
            .collect()
    }

    fn scores(lm: &NeuralLm<'_>, ids: &[u32], lps: Vec<f32>) -> Vec<WordScore> {
        ids.iter()
            .zip(lps)
            .map(|(&id, log_prob)| WordScore {
                log_prob,
                known: id != lm.unk,
            })
            .collect()
    }

    /// The model's `limit` most likely next words after `committed`, best first, with none the
    /// safety list forbids after the previous word. Draws more candidates when filtering leaves too
    /// few. Empty without a model.
    pub fn next_words(&mut self, committed: &str, limit: usize) -> Vec<(String, f32)> {
        if limit == 0 || !self.sync(committed) {
            return Vec::new();
        }
        let (Some(model), Some(state)) = (self.model.as_ref(), self.state.as_mut()) else {
            return Vec::new();
        };
        let lm = model.lm();
        let previous = neural_text::sentence_context(committed).pop();
        let allowed = |w: &str| match &previous {
            Some(p) => !safety::is_suppressed_after(p, w),
            None => !safety::is_suppressed(w),
        };
        let limit = limit.min(lm.vocab_size);
        let cap = MAX_DRAW.max(limit.saturating_mul(4));
        let mut draw = limit.saturating_mul(2).min(cap);
        loop {
            let out: Vec<(String, f32)> = lm
                .top_k_cached(state, draw.max(LIST_FLOOR))
                .into_iter()
                .take(draw)
                .filter_map(|(id, lp)| lm.word(id).map(|w| (w, lp)))
                .filter(|(w, _)| allowed(w))
                .take(limit)
                .map(|(w, lp)| (w.to_string(), lp))
                .collect();
            if out.len() >= limit || draw >= cap {
                return out;
            }
            draw = draw.saturating_mul(4).min(cap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/neural/tiny.obnlm");

    fn model() -> Arc<Model> {
        Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap())
    }

    /// Deterministic pseudo-random numbers for edit scripts (no dependency, no global state).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as usize) % n
        }
    }

    fn words(lm: &NeuralLm<'_>) -> Vec<String> {
        (2..lm.vocab_size as u32)
            .map(|i| lm.word(i).unwrap().to_string())
            .collect()
    }

    #[test]
    fn window_is_the_current_sentence_with_a_quantized_start() {
        let m = model();
        let lm = m.lm();
        let vocab = words(lm);
        let sentence = |n: usize| -> String {
            (0..n)
                .map(|i| vocab[i % vocab.len()].as_str())
                .collect::<Vec<_>>()
                .join(" ")
                + " "
        };
        let fit = lm.ctx - 1;
        for n in 0..(4 * lm.ctx) {
            let w = Session::window(lm, &format!("আগের বাক্য। {}", sentence(n)));
            assert_eq!(w[0], lm.bos);
            assert!(
                w.len() <= lm.ctx,
                "window of {} for a sentence of {n}",
                w.len()
            );
            if n <= fit {
                assert_eq!(w.len(), n + 1);
            } else {
                assert!(
                    w.len() - 1 > fit - lm.ctx / 2,
                    "kept at least half a window"
                );
            }
        }
    }

    /// I1: after any sequence of edits, a long-lived session and a fresh one give bit-identical
    /// scores and next words for the same text.
    #[test]
    fn incremental_equals_fresh_over_random_edit_scripts() {
        let m = model();
        let vocab = words(m.lm());
        let probe: Vec<&str> = vocab.iter().take(40).map(String::as_str).collect();
        let mut rng = Lcg(11);
        let mut long = Session::new(Some(m.clone()));
        let mut text = String::new();
        // Miri interprets every step; a shorter script still crosses every edit kind.
        for step in 0..if cfg!(miri) { 40 } else { 600 } {
            match rng.next(10) {
                0..=5 => {
                    text.push_str(&vocab[rng.next(vocab.len())]);
                    text.push(' ');
                }
                6 => {
                    // Delete the last word.
                    let t = text.trim_end();
                    text = t.rfind(' ').map_or(String::new(), |i| t[..=i].to_string());
                }
                7 => text.push_str(["। ", "? ", "\n", ", ", "hello "][rng.next(5)]),
                8 => {
                    // Move the cursor: keep a random prefix (on a char boundary).
                    let cut = rng.next(text.chars().count() + 1);
                    text = text.chars().take(cut).collect();
                }
                _ => text.clear(),
            }
            let mut fresh = Session::new(Some(m.clone()));
            let a = long.score(&text, &probe).unwrap();
            let b = fresh.score(&text, &probe).unwrap();
            assert!(
                a.iter().zip(&b).all(
                    |(x, y)| x.log_prob.to_bits() == y.log_prob.to_bits() && x.known == y.known
                ),
                "step {step}: scores differ for {text:?}"
            );
            assert_eq!(
                long.next_words(&text, 5),
                fresh.next_words(&text, 5),
                "step {step}"
            );
        }
    }

    #[test]
    fn long_sentences_stay_identical_across_the_window_moves() {
        let m = model();
        let vocab = words(m.lm());
        let probe: Vec<&str> = vocab.iter().take(10).map(String::as_str).collect();
        let mut long = Session::new(Some(m.clone()));
        let mut text = String::new();
        for i in 0..(3 * m.lm().ctx + 5) {
            text.push_str(&vocab[(i * 7) % vocab.len()]);
            text.push(' ');
            let a = long.score(&text, &probe).unwrap();
            let b = Session::new(Some(m.clone())).score(&text, &probe).unwrap();
            assert_eq!(a, b, "after {} words", i + 1);
        }
    }

    #[test]
    fn without_a_model_nothing_is_answered() {
        let mut s = Session::new(None);
        assert!(!s.has_model());
        assert!(s.score("আমি ", &["তুমি"]).is_none());
        assert!(s.next_words("আমি ", 3).is_empty());
    }

    #[test]
    fn scores_and_next_words_use_model_forms() {
        let m = model();
        let mut s = Session::new(Some(m.clone()));
        let known = m.lm().word(7).unwrap().to_string();
        // A joiner inside the word and Latin text are handled as in training.
        let with_joiner = format!("{}\u{200D}{}", &known[..3], &known[3..]);
        let sc = s
            .score("hello ", &[&known, &with_joiner, "abc", "অজানা"])
            .unwrap();
        assert!(sc[0].known && sc[1].known && !sc[2].known && !sc[3].known);
        assert_eq!(sc[0], sc[1]);
        let start = s.score_at_start(&[&known, "abc"]).unwrap();
        assert_eq!(start, s.score("", &[&known, "abc"]).unwrap());
        let next = s.next_words("", 5);
        assert_eq!(next.len(), 5);
        assert!(next.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(s.next_words("", 0).is_empty());
    }

    #[test]
    fn sessions_move_and_share_across_threads() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<Session>();
    }

    /// A list computed past a request (to the ranking's draw) answers every later request in
    /// that context, of any length, like a list computed for that request alone.
    #[test]
    fn next_words_read_a_longer_list_like_their_own() {
        let m = model();
        let words: Vec<String> = (4..40u32)
            .filter_map(|i| m.lm().word(i).map(str::to_string))
            .collect();
        let mut kept = Session::new(Some(m.clone()));
        for n in 0..6 {
            let committed: String = words[n * 3..n * 3 + n]
                .iter()
                .map(|w| format!("{w} "))
                .collect();
            let _ = kept.next_words(&committed, 3);
            for limit in [1, 3, 8, 50, 200, 500] {
                let mut fresh = Session::new(Some(m.clone()));
                assert_eq!(
                    kept.next_words(&committed, limit),
                    fresh.next_words(&committed, limit),
                    "{committed:?} {limit}"
                );
            }
        }
    }
}
