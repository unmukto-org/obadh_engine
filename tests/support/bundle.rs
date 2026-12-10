//! A complete test bundle built in memory: a lexicon of typeable words, loanwords, the tiny
//! obadh-lm, a ranker bound to exactly those files and a word emoji file. Shared by the web build's tests, the C ABI
//! fuzz target and the C-vs-web parity check (`examples/fixture_bundle.rs`), so all three read the
//! same files. Pure Rust, so it builds on every target, wasm32 included.

#![allow(dead_code)]

use obadh_engine::rank::{is_query_input, pack, Binding, Calibration, PackNode, N_FEATURES};
use obadh_engine::{artifact_fingerprint, build_loanword_bytes, LoanwordEntry, ObadhEngine};

/// The tiny obadh-lm fixture.
pub const LM: &[u8] = include_bytes!("../fixtures/neural/tiny.obnlm");

/// Words reachable by typing: every one- and two-syllable Roman string over a small set,
/// transliterated by the engine, with spread frequencies.
pub fn lexicon() -> Vec<u8> {
    let engine = ObadhEngine::new();
    let syllables = [
        "ba", "bha", "ma", "ka", "kha", "ga", "la", "ra", "sa", "sha", "da", "dha", "na", "pa",
        "ta", "ja", "bi", "mi", "ki", "li", "ri", "si", "ni", "ti", "bu", "mu", "ku", "lu", "ru",
        "ko", "lo", "mo", "no", "bo", "e", "a", "o", "i", "ng", "kSh", "rrk",
    ];
    let mut words = std::collections::BTreeMap::new();
    for (i, a) in syllables.iter().enumerate() {
        words.insert(engine.transliterate(a), 50 + i as u64);
        for (j, b) in syllables.iter().enumerate() {
            let w = engine.transliterate(&format!("{a}{b}"));
            words.insert(w, 1 + ((i * 37 + j * 11) % 5000) as u64);
        }
    }
    for (w, f) in [
        ("বাংলা", 137_381u64),
        ("বাংলাদেশ", 8_000),
        ("আমি", 90_000),
        ("ভালো", 40_000),
    ] {
        words.insert(w.to_owned(), f);
    }
    let mut builder = fst::MapBuilder::memory();
    for (w, f) in &words {
        if !w.is_empty() {
            builder.insert(w, *f).unwrap();
        }
    }
    builder.into_inner().unwrap()
}

pub fn loanwords() -> Vec<u8> {
    let entry = |english: &str, bangla: &str, frequency| LoanwordEntry {
        english: english.to_owned(),
        bangla: bangla.to_owned(),
        frequency,
    };
    build_loanword_bytes([
        entry("server", "সার্ভার", 90),
        entry("license", "লাইসেন্স", 100),
        entry("keyboard", "কিবোর্ড", 80),
    ])
    .unwrap()
}

/// Several small trees over different inputs, so ranking reads many of them.
pub fn ranker(binding: Binding) -> Vec<u8> {
    let trees: Vec<Vec<PackNode>> = (0..8)
        .map(|t| {
            let f = (t * 5) % N_FEATURES;
            vec![
                PackNode::Split {
                    feature: f,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                PackNode::Leaf(-0.25 * t as f64),
                PackNode::Split {
                    feature: (f + 3) % N_FEATURES,
                    threshold: -1.0,
                    left: 3,
                    right: 4,
                },
                PackNode::Leaf(0.75),
                PackNode::Leaf(1.5 - 0.1 * t as f64),
            ]
        })
        .collect();
    let calibration = Calibration {
        temperature: 0.9,
        none_bias: -0.5,
        none_terms: (0..N_FEATURES)
            .filter(|&f| is_query_input(f))
            .map(|f| (f, 0.25 - 0.1 * f as f32 / N_FEATURES as f32))
            .collect(),
    };
    pack(&trees, binding, &calibration).unwrap()
}

/// Emoji for a few typeable words and phrases: one, two and three emoji, a ZWJ sequence, a flag,
/// and two phrases beside the word they start with.
pub fn word_emoji() -> Vec<u8> {
    obadh_engine::emoji::layout(&[
        ("বাংলা", &["🇧🇩"]),
        ("ভালো", &["👍", "😊"]),
        ("আমি", &["🙋", "🙋‍♂️", "🙋‍♀️"]),
        ("বা", &["❤️"]),
        ("শুভ", &["✨"]),
        ("শুভ কামনা", &["🍀"]),
        ("শুভ জন্মদিন", &["🎂", "🎉"]),
    ])
}

/// The full bundle under its fixed file names (no transliteration channel).
pub fn files() -> Vec<(&'static str, Vec<u8>)> {
    let (lexicon, loanwords) = (lexicon(), loanwords());
    let binding = Binding {
        model: artifact_fingerprint(LM),
        translit: 0,
        lexicon: artifact_fingerprint(&lexicon),
        loanwords: artifact_fingerprint(&loanwords),
    };
    let ranker = ranker(binding);
    vec![
        ("bn.fst", lexicon),
        ("en_bn_loanwords.fst", loanwords),
        ("obadh-lm.obnlm", LM.to_vec()),
        ("ranker.obrank", ranker),
        ("bn_emoji.bin", word_emoji()),
    ]
}
