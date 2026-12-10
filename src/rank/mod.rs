//! Correction ranking: what the learned ranker sees about each candidate.
//!
//! The engine computes these inputs at runtime, and the evaluation tools obtain them from the same
//! code, so training and use cannot drift apart. The inputs are the candidate generator's own
//! evidence (provenance, costs, frequencies), how well each candidate explains the typed letters
//! (the learned transliteration channel, scored for every candidate), and the model's view of each
//! candidate in the committed context. Beyond the generator's candidates, the model proposes the
//! words it expects in this context that the channel says match the typing. Nothing here is a
//! linguistic rule: how much each input matters is learned.
//!
//! The literal (the deterministic transliteration) is always one of the items, exactly once.

mod ranker;

pub use ranker::{
    floor_f32, pack, Binding, Calibration, PackNode, Ranked, Ranker, RankerError, MAX_NODES,
    MAX_TREES,
};

use crate::autocorrect::FstCandidate;
use crate::math::Libm;
use crate::neural_text;
use crate::safety;
use crate::session::Session;

/// Version of the input list below; a ranker artifact names the version it was trained on.
pub const FEATURE_VERSION: u32 = 3;

/// Candidate source codes (the C ABI's stable codes) that get their own input, in order.
const SOURCES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
/// The emoticon channel offers symbols, not spellings; it is never ranked.
const SOURCE_EMOTICON: u8 = 11;

pub const FEATURES: [&str; 43] = [
    "is_literal",
    "src_exact",
    "src_edit",
    "src_diacritic",
    "src_vowel_length",
    "src_prefix",
    "src_stem_suffix",
    "src_skeleton",
    "src_confusion",
    "src_roman_repair",
    "src_loan_exact",
    "src_loan_fuzzy",
    "src_translit",
    "in_generator",
    "generator_rank",
    "edit_cost",
    "has_repair",
    "repair_cost",
    "has_confidence",
    "confidence",
    "log_freq",
    "d_log_freq",
    "literal_log_freq",
    "literal_in_lexicon",
    "len_ratio",
    "roman_len",
    "n_items",
    "model",
    "known",
    "lp",
    "lift",
    "d_lp_literal",
    "d_lp_best",
    "lp_rank",
    "ctx_words",
    "src_context",
    "has_channel",
    "channel_lp",
    "channel_rel",
    "channel_rank",
    "nc",
    "nc_rel",
    "ctx_unk_lp",
];
pub const N_FEATURES: usize = FEATURES.len();

/// Inputs that describe the query rather than an item, the same for every item of a query: the
/// only inputs the score of "none of these" may read ([`Calibration`]).
pub const QUERY_FEATURES: [&str; 5] = [
    "literal_in_lexicon",
    "roman_len",
    "n_items",
    "ctx_words",
    "ctx_unk_lp",
];

/// Whether input `i` is one of [`QUERY_FEATURES`].
pub fn is_query_input(i: usize) -> bool {
    FEATURES
        .get(i)
        .is_some_and(|name| QUERY_FEATURES.contains(name))
}

/// Floor for log-probabilities, so every input is a finite number.
const LP_FLOOR: f32 = -50.0;
/// How the model proposes words: how many of its most likely next words are searched against the
/// typing, how many matches the search returns, and how many of those may be added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Proposals {
    pub draw: usize,
    pub matches: usize,
    pub keep: usize,
}

impl Proposals {
    /// Resource bounds, not tuned to any test.
    pub const DEFAULT: Self = Self {
        draw: 200,
        matches: 20,
        keep: 3,
    };
    /// No proposals: the generator's pool alone.
    pub const OFF: Self = Self {
        draw: 0,
        matches: 0,
        keep: 0,
    };
}

impl Default for Proposals {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The transliteration channel for one typed input.
pub trait Channel {
    /// Joint log-probability of the typed letters and `word`; `None` if it cannot produce it.
    fn score(&self, word: &str) -> Option<f32>;
    /// The words among `words` that best explain the typed letters, best first, as (index,
    /// score), at most `limit`.
    fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)>;
}

/// One candidate as the generator reports it (the fields of the C ABI's detailed record).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evidence {
    pub text: String,
    pub source: u8,
    pub edit_cost: u16,
    pub frequency: u64,
    pub roman_repair_cost: Option<u16>,
    pub confidence: Option<u16>,
}

impl From<&FstCandidate> for Evidence {
    fn from(c: &FstCandidate) -> Self {
        Self {
            text: c.text.clone(),
            source: c.source.stable_code(),
            edit_cost: c.edit_cost,
            frequency: c.frequency,
            roman_repair_cost: c.roman_repair_cost,
            confidence: c.confidence,
        }
    }
}

/// What is being ranked: the word being typed and the text committed before it.
#[derive(Clone, Copy)]
pub struct Query<'a> {
    pub roman: &'a str,
    pub literal: &'a str,
    /// Lexicon frequency of the literal (0 when it is not a lexicon word).
    pub literal_frequency: u64,
    /// The generator's candidates, in its order.
    pub candidates: &'a [Evidence],
    pub committed: &'a str,
    /// The transliteration channel for this input: the joint log-probability of the typed
    /// letters and a given word, `None` when it cannot produce the word. Absent for input the
    /// channel does not read.
    pub channel: Option<&'a dyn Channel>,
    pub proposals: Proposals,
}

/// Where each of the model's proposals came from, for measuring the proposal path.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProposalTrace {
    /// The model's likely next words searched against the typing: (word, log-probability in
    /// context, log-probability at a sentence start).
    pub drawn: Vec<(String, f32, f32)>,
    /// The channel's best matches among them: (index into `drawn`, channel score).
    pub found: Vec<(usize, f32)>,
    /// The words added to the items.
    pub kept: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub text: String,
    pub literal: bool,
    /// Position in the generator's order, if the generator offered this text.
    pub generator_index: Option<usize>,
    /// Proposed by the model from the context (not by the generator).
    pub proposed: bool,
    pub features: [f32; N_FEATURES],
}

fn log_freq(f: u64) -> f32 {
    (f as f64).libm_ln_1p() as f32
}

/// The candidates for the bar, best first.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranking {
    /// The items in their own order: the literal, the generator's candidates, the proposals.
    pub items: Vec<Item>,
    /// Indices into `items`, best first.
    pub order: Vec<usize>,
    /// Per item (in `items` order), the probability that it is the intended word; `None` without
    /// a ranker.
    pub probabilities: Option<Vec<f32>>,
    /// The probability that the intended word is none of the items; `None` without a ranker.
    pub none: Option<f32>,
}

/// Rank the candidates for the word being typed. `ranker` must have been trained with the loaded
/// artifacts ([`Ranker::binding`]); without one, the items stay in the generator's order (the
/// literal first), carry no probabilities, and the model proposes nothing, since only a ranker
/// can place a proposal.
pub fn rank<D: AsRef<[u8]>>(
    session: &mut Session,
    ranker: Option<&Ranker<D>>,
    q: &Query<'_>,
) -> Ranking {
    let Some(ranker) = ranker else {
        let items = items(
            session,
            &Query {
                proposals: Proposals::OFF,
                ..*q
            },
        );
        return Ranking {
            order: (0..items.len()).collect(),
            items,
            probabilities: None,
            none: None,
        };
    };
    let items = items(session, q);
    let inputs: Vec<[f32; N_FEATURES]> = items.iter().map(|i| i.features).collect();
    let (ranked, none) = ranker.rank(&inputs);
    let mut probabilities = vec![0.0; items.len()];
    for r in &ranked {
        probabilities[r.index] = r.probability;
    }
    Ranking {
        order: ranked.iter().map(|r| r.index).collect(),
        items,
        probabilities: Some(probabilities),
        none: Some(none),
    }
}

/// The items to rank and their inputs: the literal first, then each distinct candidate in the
/// generator's order, then the model's proposals. Emoticons are never ranked, and no item but the
/// literal may be a word the safety list hides, alone or after the previous word. `session`
/// supplies the model's view; without a model those inputs are zero and `model` is 0. Model
/// evidence about a word exists only for words the model knows; relative inputs compare known
/// words only.
pub fn items(session: &mut Session, q: &Query<'_>) -> Vec<Item> {
    items_traced(session, q, None)
}

/// [`items`], also recording the proposal path.
pub fn items_traced(
    session: &mut Session,
    q: &Query<'_>,
    trace: Option<&mut ProposalTrace>,
) -> Vec<Item> {
    let previous = neural_text::sentence_context(q.committed).pop();
    let allowed = |w: &str| match &previous {
        Some(p) => !safety::is_suppressed_after(p, w),
        None => !safety::is_suppressed(w),
    };
    // Distinct texts, the literal first, with the generator's evidence when it offered the text.
    let mut entries: Vec<(String, Option<(usize, &Evidence)>)> =
        vec![(q.literal.to_string(), None)];
    for (i, c) in q.candidates.iter().enumerate() {
        if c.source == SOURCE_EMOTICON || c.text.is_empty() {
            continue;
        }
        if let Some(e) = entries.iter_mut().find(|(t, _)| *t == c.text) {
            if e.1.is_none() {
                e.1 = Some((i, c));
            }
            continue;
        }
        if !allowed(&c.text) {
            continue;
        }
        entries.push((c.text.clone(), Some((i, c))));
    }
    let generated = entries.len();

    // The model's proposals: its likely next words (filtered for safety after the previous word)
    // that the channel can produce from the typed letters. The channel finds the best matches;
    // the model's score then chooses among them.
    let p = q.proposals;
    if let (true, Some(channel)) = (p.draw > 0 && p.keep > 0, q.channel) {
        let next: Vec<(String, f32)> = session
            .next_words(q.committed, p.draw)
            .into_iter()
            .filter(|(w, _)| !entries.iter().any(|(t, _)| t == w))
            .collect();
        let words: Vec<&str> = next.iter().map(|(w, _)| w.as_str()).collect();
        let found = channel.best(&words, p.matches.max(p.keep));
        let mut proposals: Vec<(usize, f32)> =
            found.iter().map(|&(i, c)| (i, c + next[i].1)).collect();
        proposals.sort_by(|a, b| b.1.total_cmp(&a.1));
        proposals.truncate(p.keep);
        if let Some(t) = trace {
            let start = session.score_at_start(&words).unwrap_or_default();
            t.drawn = next
                .iter()
                .enumerate()
                .map(|(i, (w, lp))| (w.clone(), *lp, start.get(i).map_or(0.0, |s| s.log_prob)))
                .collect();
            t.found = found.clone();
            t.kept = proposals.iter().map(|&(i, _)| next[i].0.clone()).collect();
        }
        for (i, _) in proposals {
            entries.push((next[i].0.clone(), None));
        }
    }

    let n = entries.len();
    let texts: Vec<&str> = entries.iter().map(|(t, _)| t.as_str()).collect();
    let ctx_words = neural_text::sentence_context(q.committed).len().min(64) as f32;
    let scores = session.score(q.committed, &texts);
    let start = scores.as_ref().and_then(|_| session.score_at_start(&texts));
    let unk = scores
        .as_ref()
        .and_then(|_| session.unknown_log_prob(q.committed));
    let model = scores.is_some() && start.is_some();
    // Word-level model evidence, only for words the model knows.
    let lm: Vec<Option<(f32, f32)>> = (0..n)
        .map(|i| match (&scores, &start) {
            (Some(s), Some(st)) if s[i].known => {
                Some((s[i].log_prob.max(LP_FLOOR), st[i].log_prob.max(LP_FLOOR)))
            }
            _ => None,
        })
        .collect();
    let best_lp = lm
        .iter()
        .flatten()
        .map(|v| v.0)
        .fold(f32::NEG_INFINITY, f32::max);
    let chan: Vec<Option<f32>> = texts
        .iter()
        .map(|t| {
            q.channel
                .and_then(|c| c.score(t))
                .map(|v| v.max(LP_FLOOR * 2.0))
        })
        .collect();
    let best_chan = chan
        .iter()
        .flatten()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let nc: Vec<Option<f32>> = (0..n).map(|i| Some(chan[i]? + lm[i]?.0)).collect();
    let best_nc = nc
        .iter()
        .flatten()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let literal_lf = log_freq(q.literal_frequency);
    let literal_chars = q.literal.chars().count().max(1) as f32;
    let roman_len = q.roman.chars().count() as f32;

    entries
        .iter()
        .enumerate()
        .map(|(i, (text, ev))| {
            let mut x = [0.0f32; N_FEATURES];
            let mut k = 0;
            let mut put = |v: f32| {
                x[k] = v;
                k += 1;
            };
            put((i == 0) as u8 as f32);
            for s in SOURCES {
                put(ev.is_some_and(|(_, e)| e.source == s) as u8 as f32);
            }
            put(ev.is_some() as u8 as f32);
            put(ev.map_or(n as f32, |(g, _)| g as f32));
            put(ev.map_or(0.0, |(_, e)| e.edit_cost as f32));
            let repair = ev.and_then(|(_, e)| e.roman_repair_cost);
            put(repair.is_some() as u8 as f32);
            put(repair.map_or(0.0, f32::from));
            let conf = ev.and_then(|(_, e)| e.confidence);
            put(conf.is_some() as u8 as f32);
            put(conf.map_or(0.0, |c| f32::from(c) / 1000.0));
            let lf = if i == 0 {
                literal_lf
            } else {
                ev.map_or(0.0, |(_, e)| log_freq(e.frequency))
            };
            put(lf);
            put(lf - literal_lf);
            put(literal_lf);
            put((q.literal_frequency > 0) as u8 as f32);
            put(text.chars().count() as f32 / literal_chars);
            put(roman_len);
            put(n as f32);
            put(model as u8 as f32);
            put(lm[i].is_some() as u8 as f32);
            put(lm[i].map_or(0.0, |v| v.0));
            put(lm[i].map_or(0.0, |v| v.0 - v.1));
            put(match (lm[i], lm[0]) {
                (Some(a), Some(l)) => a.0 - l.0,
                _ => 0.0,
            });
            put(lm[i].map_or(0.0, |v| v.0 - best_lp));
            put(lm[i].map_or(n as f32, |v| {
                lm.iter().flatten().filter(|o| o.0 > v.0).count() as f32
            }));
            put(ctx_words);
            put((i >= generated) as u8 as f32);
            put(chan[i].is_some() as u8 as f32);
            put(chan[i].unwrap_or(0.0));
            put(chan[i].map_or(0.0, |c| c - best_chan));
            put(chan[i].map_or(n as f32, |c| {
                chan.iter().flatten().filter(|&&o| o > c).count() as f32
            }));
            put(nc[i].unwrap_or(0.0));
            put(nc[i].map_or(0.0, |v| v - best_nc));
            put(unk.map_or(0.0, |u| u.max(LP_FLOOR)));
            debug_assert_eq!(k, N_FEATURES);
            Item {
                text: text.clone(),
                literal: i == 0,
                generator_index: ev.map(|(g, _)| g),
                proposed: i >= generated,
                features: x,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::Model;
    use std::sync::Arc;

    const FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/neural/tiny.obnlm");

    fn ev(text: &str, source: u8, frequency: u64) -> Evidence {
        Evidence {
            text: text.into(),
            source,
            edit_cost: 1,
            frequency,
            roman_repair_cost: None,
            confidence: None,
        }
    }

    fn col(name: &str) -> usize {
        FEATURES.iter().position(|f| *f == name).unwrap()
    }

    #[test]
    fn literal_once_first_and_merged_with_its_generator_entry() {
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let (a, b) = (w(5), w(6));
        let cands = [
            ev(&b, 1, 10),
            ev(":)", SOURCE_EMOTICON, 0),
            ev(&a, 0, 50),
            ev(&b, 2, 9),
        ];
        let mut s = Session::new(Some(model.clone()));
        let q = Query {
            roman: "abc",
            literal: &a,
            literal_frequency: 50,
            candidates: &cands,
            committed: "",
            channel: None,
            proposals: Proposals::DEFAULT,
        };
        let items = items(&mut s, &q);
        let texts: Vec<&str> = items.iter().map(|i| i.text.as_str()).collect();
        assert_eq!(texts, [a.as_str(), b.as_str()]);
        assert!(items[0].literal && !items[1].literal);
        assert_eq!(items[0].generator_index, Some(2));
        assert_eq!(items[1].generator_index, Some(0));
        assert_eq!(items[0].features[col("src_exact")], 1.0);
        assert_eq!(items[1].features[col("src_edit")], 1.0);
        assert_eq!(items[1].features[col("model")], 1.0);
        assert!(items
            .iter()
            .all(|i| i.features.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn ranking_follows_the_ranker_and_falls_back_to_the_generator_order() {
        struct Any;
        impl Channel for Any {
            fn score(&self, _: &str) -> Option<f32> {
                Some(-2.0)
            }
            fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)> {
                (0..words.len().min(limit)).map(|i| (i, -2.0)).collect()
            }
        }
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let (lit, a, b) = (w(5), w(6), w(7));
        let cands = [ev(&a, 1, 10), ev(&b, 1, 10)];
        let mut s = Session::new(Some(model.clone()));
        let q = Query {
            roman: "x",
            literal: &lit,
            literal_frequency: 5,
            candidates: &cands,
            committed: "",
            channel: Some(&Any),
            proposals: Proposals::DEFAULT,
        };
        let plain = rank(&mut s, None::<&Ranker>, &q);
        assert_eq!(plain.order, [0, 1, 2]);
        assert!(plain.items.iter().all(|i| !i.proposed));
        assert_eq!((plain.probabilities, plain.none), (None, None));

        // A ranker that prefers proposals, then the generator's later candidates.
        let stump = |feature: usize, high_right: f64| {
            vec![
                PackNode::Split {
                    feature,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                PackNode::Leaf(0.0),
                PackNode::Leaf(high_right),
            ]
        };
        let trees = [
            stump(col("src_context"), 5.0),
            stump(col("generator_rank"), 1.0),
        ];
        let ranker = Ranker::from_bytes(
            pack(&trees, Binding::default(), &Calibration::constant(1.0, 0.0)).unwrap(),
        )
        .unwrap();
        let r = rank(&mut s, Some(&ranker), &q);
        let proposed: Vec<usize> = (0..r.items.len())
            .filter(|&i| r.items[i].proposed)
            .collect();
        assert!(!proposed.is_empty());
        assert_eq!(r.order[..proposed.len()], proposed[..]);
        let p = r.probabilities.unwrap();
        assert!((p.iter().sum::<f32>() + r.none.unwrap() - 1.0).abs() < 1e-5);
        assert!(r.order.windows(2).all(|o| p[o[0]] >= p[o[1]]));
    }

    #[test]
    fn the_model_proposes_only_words_the_channel_can_produce() {
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let (lit, cand, target) = (w(5), w(6), w(9));
        let cands = [ev(&cand, 1, 10)];
        struct Only(String);
        impl Channel for Only {
            fn score(&self, word: &str) -> Option<f32> {
                (word == self.0).then_some(-3.0)
            }
            fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)> {
                words
                    .iter()
                    .position(|w| *w == self.0)
                    .map(|i| (i, -3.0))
                    .into_iter()
                    .take(limit)
                    .collect()
            }
        }
        let only_target = Only(target.clone());
        let mut s = Session::new(Some(model.clone()));
        let base = Query {
            roman: "x",
            literal: &lit,
            literal_frequency: 5,
            candidates: &cands,
            committed: "",
            channel: None,
            proposals: Proposals::DEFAULT,
        };
        assert!(items(&mut s, &base).iter().all(|i| !i.proposed));
        let with = items(
            &mut s,
            &Query {
                channel: Some(&only_target),
                ..base
            },
        );
        let proposed: Vec<&str> = with
            .iter()
            .filter(|i| i.proposed)
            .map(|i| i.text.as_str())
            .collect();
        assert_eq!(proposed, [target.as_str()]);
        let mut trace = ProposalTrace::default();
        let traced = items_traced(
            &mut s,
            &Query {
                channel: Some(&only_target),
                ..base
            },
            Some(&mut trace),
        );
        assert_eq!(traced, with);
        assert_eq!(trace.kept, std::slice::from_ref(&target));
        assert_eq!(trace.found.len(), 1);
        assert_eq!(trace.drawn[trace.found[0].0].0, target);
        let off = items(
            &mut s,
            &Query {
                channel: Some(&only_target),
                proposals: Proposals::OFF,
                ..base
            },
        );
        assert!(off.iter().all(|i| !i.proposed));
        let p = with.iter().find(|i| i.proposed).unwrap();
        assert_eq!(p.features[col("src_context")], 1.0);
        assert_eq!(p.features[col("has_channel")], 1.0);
        assert_eq!(p.features[col("channel_lp")], -3.0);
        assert_eq!(p.generator_index, None);
        // Items the channel cannot produce carry no channel score.
        assert_eq!(with[0].features[col("has_channel")], 0.0);
    }

    #[test]
    fn unknown_candidates_do_not_move_known_candidates_inputs() {
        fn query(c: &[Evidence]) -> Query<'_> {
            Query {
                roman: "x",
                literal: "",
                literal_frequency: 5,
                candidates: c,
                committed: "",
                channel: None,
                proposals: Proposals::OFF,
            }
        }
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let (a, b) = (w(6), w(7));
        let known_only = [ev(&a, 1, 10), ev(&b, 1, 10)];
        let with_unknown = [ev(&a, 1, 10), ev("অজানাশব্দ", 1, 10), ev(&b, 1, 10)];
        let mut s = Session::new(Some(model.clone()));
        let x = items(&mut s, &query(&known_only));
        let y = items(&mut s, &query(&with_unknown));
        let unknown = y.iter().find(|i| i.text == "অজানাশব্দ").unwrap();
        for name in ["known", "lp", "lift", "d_lp_best", "nc"] {
            assert_eq!(unknown.features[col(name)], 0.0, "{name}");
        }
        assert!(unknown.features[col("ctx_unk_lp")] < 0.0);
        for (text, name) in [
            (&a, "lp"),
            (&a, "d_lp_best"),
            (&a, "lp_rank"),
            (&b, "lp_rank"),
            (&b, "d_lp_best"),
        ] {
            let get =
                |v: &Vec<Item>| v.iter().find(|i| &i.text == text).unwrap().features[col(name)];
            assert_eq!(get(&x), get(&y), "{name} of {text}");
        }
    }

    #[test]
    fn candidates_banned_after_the_previous_word_are_not_ranked() {
        let (context, next) = crate::safety::suppressed_bigrams()
            .iter()
            .find(|(_, n)| !crate::safety::is_suppressed(n))
            .copied()
            .expect("a context-only pair");
        let cands = [ev(next, 1, 10), ev("আমি", 1, 10)];
        let mut s = Session::new(None);
        let committed = format!("{context} ");
        let q = Query {
            roman: "x",
            literal: "আমী",
            literal_frequency: 0,
            candidates: &cands,
            committed: &committed,
            channel: None,
            proposals: Proposals::DEFAULT,
        };
        let texts: Vec<String> = items(&mut s, &q).into_iter().map(|i| i.text).collect();
        assert_eq!(texts, ["আমী", "আমি"]);
        let fresh = items(&mut s, &Query { committed: "", ..q });
        assert_eq!(fresh.len(), 3, "allowed at a sentence start");
    }

    #[test]
    fn without_a_model_the_model_inputs_are_zero() {
        let cands = [ev("আমি", 1, 10)];
        let mut s = Session::new(None);
        let q = Query {
            roman: "ami",
            literal: "আমী",
            literal_frequency: 0,
            candidates: &cands,
            committed: "তুমি ",
            channel: None,
            proposals: Proposals::DEFAULT,
        };
        let items = items(&mut s, &q);
        assert_eq!(items.len(), 2);
        for i in &items {
            for name in ["model", "known", "lp", "lift", "d_lp_literal", "d_lp_best"] {
                assert_eq!(i.features[col(name)], 0.0, "{name}");
            }
            assert_eq!(i.features[col("ctx_words")], 1.0);
        }
    }

    #[test]
    fn context_moves_the_model_inputs_and_matches_a_fresh_session() {
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let cands = [ev(&w(7), 1, 5), ev(&w(8), 1, 5)];
        let committed = format!("{} {} ", w(3), w(4));
        let q = Query {
            roman: "x",
            literal: &w(6),
            literal_frequency: 5,
            candidates: &cands,
            committed: &committed,
            channel: None,
            proposals: Proposals::DEFAULT,
        };
        let mut long = Session::new(Some(model.clone()));
        let _ = items(&mut long, &Query { committed: "", ..q });
        let a = items(&mut long, &q);
        let b = items(&mut Session::new(Some(model.clone())), &q);
        assert_eq!(a, b);
        assert_eq!(a[0].features[col("ctx_words")], 2.0);
    }

    /// "None of these" is scored from the first item's query inputs, so they must not depend on
    /// which item comes first: every item of a query carries the same ones (from review).
    #[test]
    fn query_inputs_are_the_same_for_every_item() {
        let model = Arc::new(Model::from_bytes(FIXTURE.to_vec()).unwrap());
        let w = |i| model.lm().word(i).unwrap().to_string();
        let cands = [
            ev(&w(7), 1, 5),
            ev("অজানাশব্দ", 2, 50),
            ev(&w(8), 3, 0),
            ev(&w(6), 1, 9),
        ];
        let mut s = Session::new(Some(model.clone()));
        for (committed, literal) in [
            (String::new(), w(6)),
            (format!("{} ", w(3)), "অচেনা".to_string()),
            (format!("{} অচেনা {} ", w(3), w(4)), w(9)),
        ] {
            let q = Query {
                roman: "abcd",
                literal: &literal,
                literal_frequency: 0,
                candidates: &cands,
                committed: &committed,
                channel: None,
                proposals: Proposals::DEFAULT,
            };
            let items = items(&mut s, &q);
            assert!(items.len() > 2);
            for name in QUERY_FEATURES {
                let first = items[0].features[col(name)];
                assert!(
                    items.iter().all(|i| i.features[col(name)] == first),
                    "{name} after {committed:?}"
                );
            }
        }
        let query: Vec<usize> = (0..N_FEATURES).filter(|&i| is_query_input(i)).collect();
        assert_eq!(query.len(), QUERY_FEATURES.len());
    }
}
