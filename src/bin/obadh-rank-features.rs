//! Ranking inputs for evaluation and training, computed by the engine's own code.
//!
//!   obadh-rank-features --model obadh-lm.obnlm [--translit translit.bin] [--threads N]
//!       < queries.jsonl > items.jsonl
//!
//! Each input line: {"id", "c" (committed text before the word), "roman", "literal",
//! "literal_frequency", "detailed" (the generator's candidates as the C ABI reports them)}.
//! Each output line, in input order: {"id", "items": [{"t", "lit", "g", "p"}], "x": [[inputs...]]},
//! with the inputs named by `rank::FEATURES` (printed by `--names`). Lines of one sentence should
//! be consecutive and in order, so each thread's session reuses its cached context.

use std::io::{BufRead, Write};
use std::sync::Arc;

use obadh_engine::autocorrect::{translit_channel_input, TranslitModel, TRANSLIT_BEAM};
use obadh_engine::rank::{self, Channel, Evidence, Query};
use obadh_engine::session::{Model, Session};
use serde_json::{json, Value};

fn evidence(v: &Value) -> Option<Evidence> {
    Some(Evidence {
        text: v.get("text")?.as_str()?.to_string(),
        source: u8::try_from(v.get("source")?.as_i64()?).ok()?,
        edit_cost: v.get("edit_cost").and_then(Value::as_u64).unwrap_or(0) as u16,
        frequency: v.get("frequency").and_then(Value::as_u64).unwrap_or(0),
        roman_repair_cost: v
            .get("roman_repair_cost")
            .and_then(Value::as_u64)
            .map(|c| c as u16),
        confidence: v
            .get("confidence")
            .and_then(Value::as_u64)
            .map(|c| c as u16),
    })
}

struct TranslitChannel<'a> {
    model: &'a TranslitModel,
    roman: String,
}

impl Channel for TranslitChannel<'_> {
    fn score(&self, word: &str) -> Option<f32> {
        self.model.score_word(&self.roman, word)
    }
    fn best(&self, words: &[&str], limit: usize) -> Vec<(usize, f32)> {
        self.model.best_of(&self.roman, words, TRANSLIT_BEAM, limit)
    }
}

fn process(session: &mut Session, translit: Option<&TranslitModel>, line: &str) -> String {
    let v: Value = serde_json::from_str(line).expect("input line is JSON");
    let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("");
    // Negative source codes are lab-only channels; the engine never produces them.
    let cands: Vec<Evidence> = v
        .get("detailed")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(evidence).collect())
        .unwrap_or_default();
    let channel = translit.and_then(|t| {
        translit_channel_input(s("roman")).map(|roman| TranslitChannel { model: t, roman })
    });
    let q = Query {
        channel: channel.as_ref().map(|c| c as &dyn Channel),
        roman: s("roman"),
        literal: s("literal"),
        literal_frequency: v
            .get("literal_frequency")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        candidates: &cands,
        committed: s("c"),
    };
    let items = rank::items(session, &q);
    json!({
        "id": v.get("id"),
        "items": items.iter().map(|i| json!({"t": i.text, "lit": i.literal, "g": i.generator_index, "p": i.proposed})).collect::<Vec<_>>(),
        "x": items.iter().map(|i| i.features.to_vec()).collect::<Vec<_>>(),
    })
    .to_string()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--names") {
        println!("{}", serde_json::to_string(&rank::FEATURES[..]).unwrap());
        return;
    }
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let model = arg("--model").map(|p| {
        Arc::new(
            Model::open(std::path::Path::new(p)).unwrap_or_else(|e| panic!("model {p}: {e:?}")),
        )
    });
    let translit = arg("--translit").map(|p| {
        TranslitModel::from_data(std::fs::read(p).unwrap_or_else(|e| panic!("translit {p}: {e}")))
            .unwrap_or_else(|e| panic!("translit {p}: {e}"))
    });
    let threads: usize = arg("--threads")
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let lines: Vec<String> = std::io::stdin()
        .lock()
        .lines()
        .map(|l| l.unwrap())
        .collect();
    let chunk = lines.len().div_ceil(threads.max(1)).max(1);
    let outputs: Vec<Vec<String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = lines
            .chunks(chunk)
            .map(|part| {
                let model = model.clone();
                let translit = translit.as_ref();
                scope.spawn(move || {
                    let mut session = Session::new(model);
                    part.iter()
                        .map(|l| process(&mut session, translit, l))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    for line in outputs.iter().flatten() {
        writeln!(out, "{line}").unwrap();
    }
}
