//! Timing of TranslitModel::score_word over the model's likely next words (dev probe).
//!   cargo run --release --example score_word_timing
use obadh_engine::autocorrect::TranslitModel;
use obadh_engine::session::{Model, Session};
use std::sync::Arc;
use std::time::Instant;

fn main() {
    let t =
        TranslitModel::from_data(std::fs::read("data/autocorrect/models/translit.bin").unwrap())
            .unwrap();
    let m = Arc::new(Model::open(std::path::Path::new("models/obadh-lm.obnlm")).unwrap());
    let mut s = Session::new(Some(m));
    let contexts = ["", "আমি ", "আমার ফোনে ", "তুমি কি আজকে ", "বাংলাদেশের মানুষ "];
    let romans = [
        "ami",
        "fone",
        "kotha",
        "jabo",
        "bangladesh",
        "korchi",
        "valo",
        "kintu",
        "shob",
        "ekhon",
    ];
    let mut words = Vec::new();
    for c in contexts {
        words.push(
            s.next_words(c, 200)
                .into_iter()
                .map(|(w, _)| w)
                .collect::<Vec<_>>(),
        );
    }
    let t0 = Instant::now();
    let mut calls = 0;
    let mut hits = 0;
    for _ in 0..5 {
        for ws in &words {
            for r in romans {
                for w in ws {
                    calls += 1;
                    hits += t.score_word(r, w).is_some() as usize;
                }
            }
        }
    }
    let dt = t0.elapsed();
    let t1 = Instant::now();
    let mut found = 0;
    let mut queries = 0;
    for _ in 0..5 {
        for ws in &words {
            let refs: Vec<&str> = ws.iter().map(String::as_str).collect();
            for r in romans {
                queries += 1;
                found += t.best_of(r, &refs, 16, 20).len();
            }
        }
    }
    let dt1 = t1.elapsed();
    // Pruned against exact: how often pruning loses a word, and the largest score difference.
    let (mut pairs, mut lost, mut gained, mut worst) = (0, 0, 0, 0.0f32);
    let t2 = Instant::now();
    for ws in &words {
        for r in romans {
            for w in ws {
                pairs += 1;
                match (
                    t.score_word(r, w),
                    t.score_word_with_margin(r, w, f32::INFINITY),
                ) {
                    (Some(a), Some(b)) => worst = worst.max((a - b).abs()),
                    (None, Some(_)) => lost += 1,
                    (Some(_), None) => gained += 1,
                    (None, None) => {}
                }
            }
        }
    }
    println!(
        "pruned vs exact over {pairs} pairs: {lost} words lost, {gained} gained, max |diff| {worst:.2e} ({:.0} ms)",
        t2.elapsed().as_secs_f64() * 1e3
    );
    println!(
        "best_of over 200 words: {:.2} ms per query, {:.1} found",
        dt1.as_secs_f64() * 1e3 / queries as f64,
        found as f64 / queries as f64
    );
    println!(
        "{calls} calls, {hits} produced, {:.1} us per call, {:.2} ms per 200",
        dt.as_secs_f64() * 1e6 / calls as f64,
        dt.as_secs_f64() * 1e3 / calls as f64 * 200.0
    );
}
