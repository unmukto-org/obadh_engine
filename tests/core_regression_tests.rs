//! Regressions found by the post-0.10 audit of the deterministic core.

use obadh_engine::ObadhEngine;
use std::time::{Duration, Instant};

fn check(cases: &[(&str, &str)]) {
    let engine = ObadhEngine::new();
    let mut failures = Vec::new();
    for (input, expected) in cases {
        let actual = engine.transliterate(input);
        if actual != *expected {
            failures.push(format!("{input:?}: got {actual:?}, want {expected:?}"));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

fn best_of_three(engine: &ObadhEngine, input: &str) -> Duration {
    (0..3)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(engine.transliterate(input));
            start.elapsed()
        })
        .min()
        .unwrap()
}

/// Quadrupling the input must not cost more than ~4x. A cubic pass costs 64x,
/// a quadratic one 16x; the 10x ceiling leaves room for timer noise.
fn assert_linear(unit: &str, small_repeats: usize) {
    let engine = ObadhEngine::new();
    let small = unit.repeat(small_repeats);
    let large = unit.repeat(small_repeats * 4);
    let _ = engine.transliterate(&small); // warm the lazy tables
    let t_small = best_of_three(&engine, &small).max(Duration::from_micros(20));
    let t_large = best_of_three(&engine, &large);
    let ratio = t_large.as_secs_f64() / t_small.as_secs_f64();
    assert!(
        ratio < 10.0,
        "{unit:?} x{small_repeats} took {t_small:?}, x{} took {t_large:?} ({ratio:.1}x for 4x input)",
        small_repeats * 4
    );
}

/// A run of reph-over-consonant units rescans to the end of the run for
/// every unit: quadratic. 100 kB of `rrk` takes ~17 s in release on 0.10.0.
#[test]
fn reph_unit_run_scan_is_linear_in_word_length() {
    assert_linear("rrk", 1500);
    assert_linear("rr,,k", 1000);
}

/// Roman must never leak. `rr,,` before a reph target is documented as
/// redundant (simplified_rules.md:52), so these equal `rrZ` / `rrNga`.
#[test]
fn redundant_reph_hasant_before_folded_targets_does_not_leak_roman() {
    check(&[
        ("rr,,Z", "র্য"),
        ("rr,,Za", "র্যা"),
        ("krr,,Z", "কর্য"),
        ("rr,,nga", "র্ঙা"),
    ]);
    let engine = ObadhEngine::new();
    assert_eq!(engine.transliterate("rr,,Z"), engine.transliterate("rrZ"));
    assert_eq!(
        engine.transliterate("rr,,nga"),
        engine.transliterate("rrNga")
    );
}

/// Productive ya-phola on a listed base must keep the base's listed
/// rendering (simplified_rules.md:181, :44; juktoborno_corpus_tests.rs:278).
#[test]
fn productive_ya_phola_keeps_the_listed_base_rendering() {
    check(&[
        ("ts", "ৎস"),
        ("tsy", "ৎস্য"),
        ("matsy", "মাৎস্য"),
        ("rrtsy", "র্ৎস্য"),
        ("jn", "জ্ঞ"),
        ("jny", "জ্ঞ্য"),
        ("ggy", "জ্ঞ্য"),
        ("nj", "ঞ্জ"),
        ("njy", "ঞ্জ্য"),
        ("kkhN", "ক্ষ্ণ"),
        ("kkhNy", "ক্ষ্ণ্য"),
        ("kshNy", "ক্ষ্ণ্য"),
    ]);
}
