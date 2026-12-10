//! Next-word suggestions (design 6.1): obadh-lm's most likely next words and the personal store's,
//! ranked by the mixture of 5.2, `ln((1 - a) P_LM + a Q)`.
//!
//! A store with no live ranking evidence (none given, empty, cleared or long unused) takes the
//! cold path exactly: the model's list as [`Session::next_words`] returns it. Otherwise the model's
//! words and the store's are merged, one entry per word in the model's form. Its `Q` is the sum
//! over the stored spellings the store offers for it, and it is shown in the most likely of them.
//! Entries are ordered by the mixture; ties keep the model's order, then the store's.
//!
//! Every request draws the same depth from both sides and is cut to its limit, so a shorter list
//! is always the start of a longer one (a two-slot bar shows the first two of a five-slot one).
//! Only the two lists are scored, so a word low in both, or a spelling of a model word the store
//! does not offer, could be missed; the replay measures that against scoring every stored word.

use std::collections::HashMap;

use crate::neural_text;
use crate::personal::Personal;
use crate::session::Session;

/// The most suggestions one request returns; longer requests are cut to it.
pub const MAX_SLOTS: usize = 8;
/// How many words each side offers to every request.
const DEPTH: usize = 2 * MAX_SLOTS;

/// One suggested next word.
#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    /// The word, in the user's spelling when the personal store has it.
    pub text: String,
    /// The ranking score, a natural-log probability: obadh-lm's alone on the cold path, else the
    /// mixture.
    pub score: f32,
    /// Whether the personal store offered the word.
    pub personal: bool,
    /// Whether personal evidence contributed to the score (`Q > 0`).
    pub evidence: bool,
    /// Whether obadh-lm's list offered the word.
    pub model: bool,
}

/// The suggestions after `committed` (the committed text before the cursor), best first, at most
/// `limit`. Empty without a model and without a store's evidence.
pub fn next_words(
    session: &mut Session,
    personal: Option<&Personal>,
    committed: &str,
    now: u64,
    limit: usize,
) -> Vec<Suggestion> {
    match personal.filter(|p| p.weight(now) > 0.0) {
        None => cold(session, committed, limit),
        Some(p) => {
            let pool = model_pool(session, committed);
            merge(session, &pool, p, committed, now, limit)
        }
    }
}

/// The cold path: obadh-lm's list alone.
pub fn cold(session: &mut Session, committed: &str, limit: usize) -> Vec<Suggestion> {
    let mut list = session.next_words(committed, DEPTH); // the warm pool's draw, computed once
    list.truncate(limit.min(MAX_SLOTS));
    list.into_iter()
        .map(|(text, score)| Suggestion {
            text,
            score,
            personal: false,
            evidence: false,
            model: true,
        })
        .collect()
}

/// The model's side of a warm request, best first. Separate from [`merge`] so a replay can draw it
/// once and merge it with several stores.
pub fn model_pool(session: &mut Session, committed: &str) -> Vec<(String, f32)> {
    session.next_words(committed, DEPTH)
}

/// Merge the model's `pool` for `committed` with the store's words and rank them by the mixture.
pub fn merge(
    session: &mut Session,
    pool: &[(String, f32)],
    personal: &Personal,
    committed: &str,
    now: u64,
    limit: usize,
) -> Vec<Suggestion> {
    merge_offering(session, pool, personal, committed, now, limit, DEPTH)
}

/// [`merge`] with `offered` of the store's words; `usize::MAX` scores every stored word (the
/// replay's exact reference).
pub fn merge_offering(
    session: &mut Session,
    pool: &[(String, f32)],
    personal: &Personal,
    committed: &str,
    now: u64,
    limit: usize,
    offered: usize,
) -> Vec<Suggestion> {
    let limit = limit.min(MAX_SLOTS);
    if limit == 0 {
        return Vec::new();
    }
    let previous = neural_text::sentence_context(committed).pop();
    let previous = previous.as_deref();
    let ours = personal.candidates(previous, now, offered);

    struct Entry {
        text: String,
        lm: Option<f32>,
        q: f64,
        offered: bool,
        pooled: bool,
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(pool.len() + ours.len());
    let mut at: HashMap<String, usize> = HashMap::with_capacity(pool.len() + ours.len());
    for (w, lp) in pool {
        if !at.contains_key(w) {
            at.insert(w.clone(), entries.len());
            entries.push(Entry {
                text: w.clone(),
                lm: Some(*lp),
                q: 0.0,
                offered: false,
                pooled: true,
            });
        }
    }
    // The store's words come most likely first: the first spelling of a word is the one shown.
    let mut unscored = Vec::new();
    for (w, q) in &ours {
        let key = neural_text::model_word(w).unwrap_or_else(|| w.clone());
        let i = *at.entry(key).or_insert_with(|| {
            unscored.push(entries.len());
            entries.push(Entry {
                text: w.clone(),
                lm: None,
                q: 0.0,
                offered: false,
                pooled: false,
            });
            entries.len() - 1
        });
        let e = &mut entries[i];
        if !e.offered {
            e.text = w.clone();
            e.offered = true;
        }
        e.q += q;
    }
    if !unscored.is_empty() {
        let words: Vec<&str> = unscored.iter().map(|&i| entries[i].text.as_str()).collect();
        if let Some(scores) = session.score(committed, &words) {
            for (&i, s) in unscored.iter().zip(scores) {
                entries[i].lm = s.known.then_some(s.log_prob);
            }
        }
    }
    for e in entries.iter_mut().filter(|e| !e.offered) {
        e.q = personal.probability(previous, &e.text, now);
    }
    let mut out: Vec<Suggestion> = entries
        .into_iter()
        .map(|e| Suggestion {
            score: personal.mix_with(e.lm, e.q, now),
            text: e.text,
            personal: e.offered,
            evidence: e.q > 0.0,
            model: e.pooled,
        })
        .filter(|s| s.score > f32::NEG_INFINITY)
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score)); // stable: ties keep the model's order
    out.truncate(limit);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Libm;
    use crate::personal::{CacheParams, Event};
    use crate::session::Model;
    use std::sync::Arc;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/neural/tiny.obnlm");
    const T0: u64 = 1_765_000_000;
    const DAY: u64 = 86_400;

    fn model() -> Arc<Model> {
        Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap())
    }

    fn strong() -> CacheParams {
        CacheParams::new(14.0 * DAY as f64, 0.9, 0.0, 2.0).unwrap()
    }

    fn texts(v: &[Suggestion]) -> Vec<&str> {
        v.iter().map(|s| s.text.as_str()).collect()
    }

    #[test]
    fn without_ranking_evidence_the_list_is_the_models_own() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let cold: Vec<(String, f32)> = s.next_words(&committed, 5);
        assert_eq!(cold.len(), 5);
        let as_cold = |v: Vec<Suggestion>| {
            assert!(v.iter().all(|x| !x.personal));
            v.into_iter().map(|x| (x.text, x.score)).collect::<Vec<_>>()
        };
        let empty = Personal::new(CacheParams::DEFAULT);
        assert_eq!(as_cold(next_words(&mut s, None, &committed, T0, 5)), cold);
        assert_eq!(
            as_cold(next_words(&mut s, Some(&empty), &committed, T0, 5)),
            cold
        );
        // Evidence decayed to nothing gives the cold path, not a mixture with a vanishing weight.
        let mut old = Personal::new(strong());
        old.learn(&committed, &w(9), Event::TypedLiteral, true, T0);
        let late = T0 + 3650 * DAY;
        assert_eq!(old.weight(late), 0.0);
        assert_eq!(
            as_cold(next_words(&mut s, Some(&old), &committed, late, 5)),
            cold
        );
        assert!(next_words(&mut Session::new(None), None, &committed, T0, 5).is_empty());
    }

    #[test]
    fn a_learned_word_the_model_does_not_know_is_offered_after_its_context() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} {} ", w(4), w(3));
        let name = "মিতুলরানি";
        assert!(!s.score(&committed, &[name]).unwrap()[0].known);
        let mut p = Personal::new(strong());
        for k in 0..3 {
            p.learn(&committed, name, Event::TypedLiteral, false, T0 + k);
        }
        let now = T0 + 10;
        let got = next_words(&mut s, Some(&p), &committed, now, 3);
        assert_eq!(got[0].text, name, "{:?}", texts(&got));
        assert!(got[0].personal);
        // A word the model does not know scores by the cache alone: ln(a Q).
        let q = p.probability(Some(&w(3)), name, now);
        let expect = (p.weight(now) * q).libm_ln() as f32;
        assert!((got[0].score - expect).abs() < 1e-5);
        // After another word it is still offered, from its overall count.
        let elsewhere = format!("{} ", w(5));
        let got = next_words(&mut s, Some(&p), &elsewhere, now, 5);
        assert!(texts(&got).contains(&name));
    }

    #[test]
    fn a_word_both_sides_offer_appears_once_and_rises() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let cold = s.next_words(&committed, 12);
        let target = cold[10].0.clone();
        let mut p = Personal::new(strong());
        for k in 0..4 {
            p.learn(&committed, &target, Event::TypedLiteral, true, T0 + k);
        }
        let got = next_words(&mut s, Some(&p), &committed, T0 + 10, 5);
        assert_eq!(got[0].text, target, "{:?}", texts(&got));
        assert!(got[0].personal);
        assert_eq!(got.iter().filter(|x| x.text == target).count(), 1);
        // The other slots keep the model's order.
        let rest: Vec<&str> = texts(&got[1..]);
        let model_order: Vec<&str> = cold
            .iter()
            .map(|x| x.0.as_str())
            .filter(|x| *x != target)
            .take(4)
            .collect();
        assert_eq!(rest, model_order);
    }

    #[test]
    fn a_shorter_list_is_the_start_of_a_longer_one() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let mut p = Personal::new(strong());
        for (k, word) in [w(8), w(9), "মিতুলরানি".to_string(), w(8)].iter().enumerate()
        {
            p.learn(&committed, word, Event::TypedLiteral, true, T0 + k as u64);
        }
        for store in [None, Some(&p)] {
            let full = next_words(&mut s, store, &committed, T0 + 10, MAX_SLOTS);
            assert_eq!(full.len(), MAX_SLOTS);
            for k in 0..=MAX_SLOTS {
                let short = next_words(&mut s, store, &committed, T0 + 10, k);
                assert_eq!(short, full[..k], "{k} slots");
            }
            let huge = next_words(&mut s, store, &committed, T0 + 10, usize::MAX);
            assert_eq!(huge, full, "a longer request is cut to the most slots");
        }
    }

    /// Two stored spellings of one model word (with and without a joiner) are one entry: shown
    /// in the more likely spelling, with the cache probability of both.
    #[test]
    fn spellings_of_one_word_are_one_entry_in_the_likelier_spelling() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let (joined, plain) = ("র\u{200D}্যাবিনা", "র্যাবিনা");
        assert_eq!(neural_text::model_word(joined).as_deref(), Some(plain));
        let mut p = Personal::new(strong());
        let mut t = T0;
        for word in [plain, joined, joined, joined] {
            assert!(p
                .learn(&committed, word, Event::TypedLiteral, false, t)
                .is_some());
            t += 1;
        }
        let got = next_words(&mut s, Some(&p), &committed, t, 5);
        let hits: Vec<&Suggestion> = got
            .iter()
            .filter(|x| neural_text::model_word(&x.text).as_deref() == Some(plain))
            .collect();
        assert_eq!(hits.len(), 1, "{:?}", texts(&got));
        assert_eq!(hits[0].text, joined, "shown in the spelling typed most");
        let prev = Some(w(3));
        let q =
            p.probability(prev.as_deref(), joined, t) + p.probability(prev.as_deref(), plain, t);
        assert!((hits[0].score - (p.weight(t) * q).libm_ln() as f32).abs() < 1e-5);
        // Typed more the other way, the other spelling is shown.
        for _ in 0..5 {
            p.learn(&committed, plain, Event::TypedLiteral, false, t);
            t += 1;
        }
        let got = next_words(&mut s, Some(&p), &committed, t, 5);
        assert!(texts(&got).contains(&plain) && !texts(&got).contains(&joined));
    }
}
