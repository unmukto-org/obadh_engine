//! Next-word suggestions (design 6.1): obadh-lm's most likely next words, with the personal
//! store's counts after the same context merged in (design 5.2).
//!
//! The context is the previous word of the current sentence, or the sentence start
//! ([`personal::context_key`]). When the store holds no eligible evidence after it (none given,
//! never typed there, below the floor, decayed, or next words kept cold), the list is the cold
//! path exactly: the model's list as [`Session::next_words`] returns it. Otherwise every word is
//! scored by its count merged with obadh-lm's probability for the same sentence,
//!
//!   P(w) = (n(w) + tau P_LM(w)) / (N + tau),
//!
//! where `n(w)` is the word's count after the context (its spellings together), `N` the sum of
//! the context's eligible counts, `P_LM` the model's full distribution (never renormalized over a
//! list) and `tau` the model's prior mass. A word the model does not know has its count alone (it
//! takes nothing from the model's unknown-word share). One entry per word in the model's form, in
//! the spelling the user typed most there.
//!
//! The ranking is exact over every word: the model's side draws [`DEPTH`] words and every word
//! with evidence is scored, and a word with neither has a score below all of the model's draw.
//! Ties keep the model's order, then the store's. A shorter list is always the start of a longer
//! one (a two-slot bar shows the first two of a five-slot one). Without obadh-lm there are no next
//! words: the counts have no distribution to merge toward.

use std::collections::HashMap;

use crate::math::Libm;
use crate::personal::{self, ContextEvidence, Personal};
use crate::session::Session;

/// The most suggestions one request returns; longer requests are cut to it.
pub const MAX_SLOTS: usize = 8;
/// How many words the model's side offers to every request.
pub const DEPTH: usize = 2 * MAX_SLOTS;

/// One suggested next word.
#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    /// The word, in the user's spelling when the personal store has it after the context.
    pub text: String,
    /// The ranking score, a natural-log probability: obadh-lm's alone on the cold path, else the
    /// merged estimate.
    pub score: f32,
    /// Whether personal evidence after the context contributed to the score.
    pub evidence: bool,
    /// Whether obadh-lm's list offered the word.
    pub model: bool,
}

/// The suggestions after `committed` (all the committed text before the cursor), best first, at
/// most `limit`. Empty without a model.
pub fn next_words(
    session: &mut Session,
    personal: Option<&Personal>,
    committed: &str,
    now: u64,
    limit: usize,
) -> Vec<Suggestion> {
    let context = personal::context_key(committed, true);
    next_words_in(session, personal, committed, context.as_deref(), now, limit)
}

/// [`next_words`] for a `committed` that may be a window of the text, in a `context` from
/// [`personal::context_key`].
pub fn next_words_in(
    session: &mut Session,
    personal: Option<&Personal>,
    committed: &str,
    context: Option<&str>,
    now: u64,
    limit: usize,
) -> Vec<Suggestion> {
    match evidence(session, personal, context, now) {
        None => cold(session, committed, limit),
        Some(ev) => {
            let pool = model_pool(session, committed);
            merge(session, &pool, &ev, committed, limit)
        }
    }
}

/// The store's eligible evidence after `context`, or `None` for the cold path (no store, no
/// context, no evidence there, or no model).
pub fn evidence(
    session: &Session,
    personal: Option<&Personal>,
    context: Option<&str>,
    now: u64,
) -> Option<ContextEvidence> {
    if !session.has_model() {
        return None;
    }
    personal?.evidence(context?, now)
}

/// The cold path: obadh-lm's list alone.
pub fn cold(session: &mut Session, committed: &str, limit: usize) -> Vec<Suggestion> {
    let mut list = session.next_words(committed, DEPTH); // the warm pool's draw, computed once
    list.truncate(limit.min(MAX_SLOTS));
    list.into_iter()
        .map(|(text, score)| Suggestion {
            text,
            score,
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

/// Merge the model's `pool` for `committed` with the store's `evidence` and rank by the merged
/// estimate.
pub fn merge(
    session: &mut Session,
    pool: &[(String, f32)],
    evidence: &ContextEvidence,
    committed: &str,
    limit: usize,
) -> Vec<Suggestion> {
    let limit = limit.min(MAX_SLOTS);
    if limit == 0 {
        return Vec::new();
    }
    struct Entry<'a> {
        key: &'a str,
        text: &'a str,
        lm: Option<f64>,
        count: f64,
        pooled: bool,
    }
    let n = pool.len() + evidence.words.len();
    let mut entries: Vec<Entry> = Vec::with_capacity(n);
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(n);
    for (w, lp) in pool {
        at.entry(w.as_str()).or_insert_with(|| {
            entries.push(Entry {
                key: w,
                text: w,
                lm: Some(f64::from(*lp)),
                count: 0.0,
                pooled: true,
            });
            entries.len() - 1
        });
    }
    let mut unscored = Vec::new();
    for cw in &evidence.words {
        let i = *at.entry(cw.key.as_str()).or_insert_with(|| {
            unscored.push(entries.len());
            entries.push(Entry {
                key: &cw.key,
                text: &cw.key,
                lm: None,
                count: 0.0,
                pooled: false,
            });
            entries.len() - 1
        });
        entries[i].text = &cw.text;
        entries[i].count = cw.count;
    }
    if !unscored.is_empty() {
        let keys: Vec<&str> = unscored.iter().map(|&i| entries[i].key).collect();
        if let Some(scores) = session.score(committed, &keys) {
            for (&i, s) in unscored.iter().zip(scores) {
                entries[i].lm = s.known.then_some(f64::from(s.log_prob));
            }
        }
    }
    let ln_tau = evidence.tau.libm_ln();
    let ln_total = (evidence.mass + evidence.tau).libm_ln();
    // Ordered by ln(n + tau P_LM); the common denominator is taken out of the returned scores only.
    let mut scored: Vec<(f64, Entry)> = entries
        .into_iter()
        .map(|e| {
            let prior = e.lm.map(|lp| ln_tau + lp);
            let s = match (prior, e.count > 0.0) {
                (Some(a), true) => log_add(a, e.count.libm_ln()),
                (Some(a), false) => a,
                (None, true) => e.count.libm_ln(),
                (None, false) => f64::NEG_INFINITY,
            };
            (s, e)
        })
        .filter(|(s, _)| *s > f64::NEG_INFINITY)
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable: ties keep the model's order
    scored.truncate(limit);
    scored
        .into_iter()
        .map(|(s, e)| Suggestion {
            text: e.text.to_string(),
            score: (s - ln_total) as f32,
            evidence: e.count > 0.0,
            model: e.pooled,
        })
        .collect()
}

/// `ln(e^a + e^b)`.
fn log_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).libm_exp().libm_ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural_text;
    use crate::personal::{CacheParams, Event};
    use crate::session::Model;
    use std::sync::Arc;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/neural/tiny.obnlm");
    const T0: u64 = 1_765_000_000;
    const DAY: u64 = 86_400;

    fn model() -> Arc<Model> {
        Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap())
    }

    /// A small prior mass, so a few uses lead.
    fn strong() -> CacheParams {
        CacheParams::new(14.0 * DAY as f64, 1.0, 1.5, 1.0).unwrap()
    }

    fn texts(v: &[Suggestion]) -> Vec<&str> {
        v.iter().map(|s| s.text.as_str()).collect()
    }

    /// The merged estimate `ln((n + tau P_LM) / (N + tau))`.
    fn merged(n: f64, lm: Option<f32>, mass: f64, tau: f64) -> f32 {
        let lm = lm.map_or(0.0, |lp| tau * f64::from(lp).libm_exp());
        ((n + lm) / (mass + tau)).libm_ln() as f32
    }

    /// Every store that holds no eligible evidence after the context gives the cold list, byte
    /// for byte: order, spellings, scores and flags.
    #[test]
    fn without_eligible_evidence_the_list_is_the_cold_path() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let cold_list = cold(&mut s, &committed, 5);
        assert_eq!(cold_list.len(), 5);
        assert!(cold_list.iter().all(|x| !x.evidence && x.model));
        let mut stores = vec![Personal::new(CacheParams::DEFAULT), Personal::new(strong())];
        // Evidence after other contexts and at the sentence start only.
        let mut elsewhere = Personal::new(strong());
        for t in 0..5 {
            elsewhere.learn(
                &format!("{} ", w(5)),
                &w(9),
                Event::TypedLiteral,
                true,
                T0 + t,
            );
            elsewhere.learn("", &w(9), Event::TypedLiteral, true, T0 + t);
        }
        stores.push(elsewhere);
        // One use after this context: below the floor.
        let mut once = Personal::new(strong());
        once.learn(&committed, &w(9), Event::Tapped, true, T0);
        stores.push(once);
        // Evidence decayed below the floor.
        let mut old = Personal::new(strong());
        for t in 0..3 {
            old.learn(&committed, &w(9), Event::TypedLiteral, true, T0 + t);
        }
        stores.push(old.clone());
        let late = T0 + 365 * DAY;
        assert!(next_words(&mut s, Some(&old), &committed, T0 + 3, 5) != cold_list);
        for (i, store) in stores.iter().enumerate() {
            assert_eq!(
                next_words(&mut s, Some(store), &committed, late, 5),
                cold_list,
                "{i}"
            );
        }
        assert_eq!(next_words(&mut s, None, &committed, T0, 5), cold_list);
        // Without obadh-lm there are no next words, whatever the store holds.
        let none = next_words(&mut Session::new(None), Some(&old), &committed, T0 + 3, 5);
        assert!(none.is_empty());
    }

    #[test]
    fn a_learned_word_the_model_does_not_know_is_offered_only_after_its_context() {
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
        assert!(got[0].evidence && !got[0].model);
        // A word the model does not know has its count alone: ln(n / (N + tau)).
        let e = p.evidence(&w(3), now).unwrap();
        let expect = merged(e.mass, None, e.mass, e.tau);
        assert!((got[0].score - expect).abs() < 1e-5);
        // After another word it is not offered: there is no evidence there.
        let elsewhere = format!("{} ", w(5));
        let got = next_words(&mut s, Some(&p), &elsewhere, now, 5);
        assert_eq!(got, cold(&mut s, &elsewhere, 5));
    }

    #[test]
    fn a_word_both_sides_offer_appears_once_and_rises() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let cold_list = s.next_words(&committed, 12);
        let (target, lp) = cold_list[10].clone();
        let mut p = Personal::new(strong());
        for k in 0..4 {
            p.learn(&committed, &target, Event::TypedLiteral, true, T0 + k);
        }
        let now = T0 + 10;
        let got = next_words(&mut s, Some(&p), &committed, now, 5);
        assert_eq!(got[0].text, target, "{:?}", texts(&got));
        assert!(got[0].evidence && got[0].model);
        assert_eq!(got.iter().filter(|x| x.text == target).count(), 1);
        let e = p.evidence(&w(3), now).unwrap();
        assert!((got[0].score - merged(e.mass, Some(lp), e.mass, e.tau)).abs() < 1e-5);
        // The other slots keep the model's order, each scaled by the same prior share.
        let rest: Vec<(&str, f32)> = got[1..]
            .iter()
            .map(|x| (x.text.as_str(), x.score))
            .collect();
        let model_order: Vec<(&str, f32)> = cold_list
            .iter()
            .filter(|x| x.0 != target)
            .take(4)
            .map(|(t, lp)| (t.as_str(), merged(0.0, Some(*lp), e.mass, e.tau)))
            .collect();
        for ((a, x), (b, y)) in rest.iter().zip(&model_order) {
            assert_eq!(a, b);
            assert!((x - y).abs() < 1e-5);
        }
        assert!(rest
            .iter()
            .all(|r| got.iter().any(|g| g.text == r.0 && !g.evidence)));
    }

    #[test]
    fn a_shorter_list_is_the_start_of_a_longer_one() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let mut p = Personal::new(strong());
        for (k, word) in [
            w(8),
            w(9),
            "মিতুলরানি".to_string(),
            w(8),
            w(9),
            "মিতুলরানি".to_string(),
        ]
        .iter()
        .enumerate()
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

    /// Two stored spellings of one model word (with and without a joiner) are one entry: their
    /// counts together, shown in the spelling typed most.
    #[test]
    fn spellings_of_one_word_are_one_entry_in_the_likelier_spelling() {
        let m = model();
        let w = |i| m.lm().word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} ", w(3));
        let (joined, plain) = ("র\u{200D}্যাবিনা", "র্যাবিনা");
        assert_eq!(neural_text::model_word(joined).as_deref(), Some(plain));
        let mut p = Personal::new(strong());
        // One use of each: below the floor alone, above it together.
        let mut t = T0;
        for word in [plain, joined] {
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
        let e = p.evidence(&w(3), t).unwrap();
        assert_eq!(e.words.len(), 1);
        assert!((hits[0].score - merged(e.mass, None, e.mass, e.tau)).abs() < 1e-5);
        for word in [joined, joined] {
            p.learn(&committed, word, Event::TypedLiteral, false, t);
            t += 1;
        }
        let got = next_words(&mut s, Some(&p), &committed, t, 5);
        assert!(texts(&got).contains(&joined) && !texts(&got).contains(&plain));
        // Typed more the other way, the other spelling is shown.
        for _ in 0..5 {
            p.learn(&committed, plain, Event::TypedLiteral, false, t);
            t += 1;
        }
        let got = next_words(&mut s, Some(&p), &committed, t, 5);
        assert!(texts(&got).contains(&plain) && !texts(&got).contains(&joined));
    }

    /// The merged list agrees with scoring every word the model knows and every stored word.
    #[test]
    fn the_ranking_is_exact_over_every_word() {
        let m = model();
        let lm = m.lm();
        let w = |i| lm.word(i).unwrap().to_string();
        let mut s = Session::new(Some(m.clone()));
        let committed = format!("{} {} ", w(7), w(3));
        let everything = s.next_words(&committed, lm.vocab_size);
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rand = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for round in 0..20 {
            let tau = [0.5, 2.0, 8.0, 64.0][round % 4];
            let params = CacheParams::new(14.0 * DAY as f64, tau, 1.5, 1.0).unwrap();
            let mut p = Personal::new(params);
            let mut t = T0;
            for _ in 0..rand(200) {
                let word = match rand(4) {
                    0 => format!("মিতুল{}", "া".repeat(rand(3) as usize)),
                    _ => everything[rand(everything.len() as u64) as usize].0.clone(),
                };
                p.learn(&committed, &word, Event::TypedLiteral, true, t);
                t += rand(DAY);
            }
            let Some(e) = p.evidence(&w(3), t) else {
                continue;
            };
            let count = |k: &str| e.words.iter().find(|x| x.key == k).map_or(0.0, |x| x.count);
            let mut want: Vec<(f32, String)> = everything
                .iter()
                .map(|(word, lp)| (merged(count(word), Some(*lp), e.mass, e.tau), word.clone()))
                .chain(
                    e.words
                        .iter()
                        .filter(|x| !everything.iter().any(|y| y.0 == x.key))
                        .map(|x| (merged(x.count, None, e.mass, e.tau), x.key.clone())),
                )
                .collect();
            want.sort_by(|a, b| b.0.total_cmp(&a.0));
            let got = next_words(&mut s, Some(&p), &committed, t, MAX_SLOTS);
            assert_eq!(got.len(), MAX_SLOTS);
            for (g, (score, _)) in got.iter().zip(&want) {
                assert!((g.score - score).abs() < 1e-4, "round {round}: {got:?}");
            }
            // Without ties the words agree too.
            for (i, g) in got.iter().enumerate() {
                let alone = want
                    .iter()
                    .filter(|x| (x.0 - want[i].0).abs() < 1e-4)
                    .count()
                    == 1;
                if alone {
                    let key = neural_text::model_word(&g.text).unwrap();
                    assert_eq!(key, want[i].1, "round {round} slot {i}");
                }
            }
        }
    }
}
