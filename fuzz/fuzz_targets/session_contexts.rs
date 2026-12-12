//! Differential: the contexts a session keeps never change a result. After any sequence of
//! contexts (words added, replaced and dropped, contexts left and come back to), each score and
//! next-word list has the same bits as the same question asked of a session that has seen
//! nothing.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::session::{Model, Session};
use std::sync::{Arc, OnceLock};

const MODEL: &[u8] = include_bytes!("../../tests/fixtures/neural/tiny.obnlm");

fn model() -> Arc<Model> {
    static MODEL_ONCE: OnceLock<Arc<Model>> = OnceLock::new();
    MODEL_ONCE
        .get_or_init(|| Arc::new(Model::from_bytes(MODEL).unwrap()))
        .clone()
}

fuzz_target!(|data: &[u8]| {
    let model = model();
    let lm = model.lm();
    let words: Vec<&str> = (0..lm.vocab_size as u32)
        .filter_map(|i| lm.word(i))
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return;
    }
    let pick = |n: usize| words[n % words.len()];
    let text = |context: &[&str]| context.iter().map(|w| format!("{w} ")).collect::<String>();
    let mut session = Session::new(Some(model.clone()));
    let mut context: Vec<&str> = Vec::new();
    for op in data.chunks(2) {
        let arg = usize::from(op.get(1).copied().unwrap_or(0));
        match op[0] % 6 {
            0 => context.push(pick(arg)),
            1 => {
                context.pop();
            }
            // Another last word, as a swipe's look-back alternatives are.
            2 => {
                if let Some(last) = context.last_mut() {
                    *last = pick(arg);
                }
            }
            3 => context.truncate(arg % (context.len() + 1)),
            4 => {
                let committed = text(&context);
                let ask: Vec<&str> = (0..=arg % 8).map(|i| pick(arg * 31 + i * 7)).collect();
                let bits = |s: Option<Vec<obadh_engine::session::WordScore>>| {
                    s.map(|v| {
                        v.iter()
                            .map(|w| (w.log_prob.to_bits(), w.known))
                            .collect::<Vec<_>>()
                    })
                };
                let got = bits(session.score(&committed, &ask));
                let want = bits(Session::new(Some(model.clone())).score(&committed, &ask));
                assert_eq!(got, want, "scores after {committed:?}");
            }
            _ => {
                let committed = text(&context);
                let limit = arg % (lm.vocab_size + 2);
                let bits = |v: Vec<(String, f32)>| {
                    v.into_iter()
                        .map(|(w, p)| (w, p.to_bits()))
                        .collect::<Vec<_>>()
                };
                let got = bits(session.next_words(&committed, limit));
                let want = bits(Session::new(Some(model.clone())).next_words(&committed, limit));
                assert_eq!(got, want, "next {limit} after {committed:?}");
            }
        }
    }
});
