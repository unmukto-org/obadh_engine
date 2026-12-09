//! Next-word suggestions (design 6.1): obadh-lm's most likely next words and the personal store's,
//! ranked by the mixture of 5.2, `ln((1 - a) P_LM + a Q)`.
//!
//! A store with no live ranking evidence (none given, empty, cleared or long unused) takes the
//! cold path exactly: the model's list as [`Session::next_words`] returns it. Otherwise the model's
//! words and the store's are merged, one entry per word in the model's form, shown in the user's
//! own spelling when the store has it, and ordered by the mixture (ties keep the model's order, then
//! the store's). Only those two lists are scored, so a word low in both could in principle be
//! missed; the replay harness measures that against scoring every stored word.

use std::collections::HashMap;

use crate::neural_text;
use crate::personal::Personal;
use crate::session::Session;

/// How many words each side offers per requested slot.
const POOL_PER_SLOT: usize = 2;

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
            let pool = model_pool(session, committed, limit);
            merge(session, &pool, p, committed, now, limit)
        }
    }
}

/// The cold path: obadh-lm's list alone.
pub fn cold(session: &mut Session, committed: &str, limit: usize) -> Vec<Suggestion> {
    session
        .next_words(committed, limit)
        .into_iter()
        .map(|(text, score)| Suggestion {
            text,
            score,
            personal: false,
        })
        .collect()
}

/// The model's side of a warm request for `limit` slots, best first. Separate from [`merge`] so
/// a replay can draw it once and merge it with several stores.
pub fn model_pool(session: &mut Session, committed: &str, limit: usize) -> Vec<(String, f32)> {
    session.next_words(committed, limit.saturating_mul(POOL_PER_SLOT))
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
    merge_offering(
        session,
        pool,
        personal,
        committed,
        now,
        limit,
        limit.saturating_mul(POOL_PER_SLOT),
    )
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
    if limit == 0 {
        return Vec::new();
    }
    let previous = neural_text::sentence_context(committed).pop();
    let previous = previous.as_deref();
    let ours = personal.candidates(previous, now, offered);

    // (text shown, obadh-lm's log-probability if it knows the word, offered by the store)
    let mut entries: Vec<(String, Option<f32>, bool)> = Vec::with_capacity(pool.len() + ours.len());
    let mut at: HashMap<String, usize> = HashMap::with_capacity(pool.len() + ours.len());
    for (w, lp) in pool {
        if !at.contains_key(w) {
            at.insert(w.clone(), entries.len());
            entries.push((w.clone(), Some(*lp), false));
        }
    }
    let mut unscored = Vec::new();
    for (w, _) in &ours {
        let key = neural_text::model_word(w).unwrap_or_else(|| w.clone());
        match at.get(&key) {
            Some(&i) => {
                entries[i].0 = w.clone();
                entries[i].2 = true;
            }
            None => {
                at.insert(key, entries.len());
                unscored.push(entries.len());
                entries.push((w.clone(), None, true));
            }
        }
    }
    if !unscored.is_empty() {
        let words: Vec<&str> = unscored.iter().map(|&i| entries[i].0.as_str()).collect();
        if let Some(scores) = session.score(committed, &words) {
            for (&i, s) in unscored.iter().zip(scores) {
                entries[i].1 = s.known.then_some(s.log_prob);
            }
        }
    }
    let mut out: Vec<Suggestion> = entries
        .into_iter()
        .map(|(text, lm, offered)| Suggestion {
            score: personal.mix(lm, previous, &text, now),
            text,
            personal: offered,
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
        let expect = (p.weight(now) * q).ln() as f32;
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
}
