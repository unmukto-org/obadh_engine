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
        ("gg", "জ্ঞ"),
        ("ggy", "জ্ঞ্য"),
        ("jNGy", "জ্ঞ্য"),
        ("nj", "ঞ্জ"),
        ("njy", "ঞ্জ্য"),
        ("kkhN", "ক্ষ্ণ"),
        ("kkhNy", "ক্ষ্ণ্য"),
        ("kshNy", "ক্ষ্ণ্য"),
    ]);
}

/// `(krY)*` re-segments the whole preceding consonant run for every reph-ya
/// marker: cubic. 1.9 kB takes ~3 s in release on 0.10.0.
#[test]
fn reph_ya_marker_scan_is_linear_in_word_length() {
    assert_linear("krY", 80);
    assert_linear("rY", 120);
    assert_linear("nrZ", 80);
}

/// A hasant that is dropped at render time (nothing to sit on) must not
/// change how the following reph-ya marker reads.
#[test]
fn dropped_hasant_does_not_disable_the_reph_ya_marker() {
    let engine = ObadhEngine::new();
    assert_eq!(engine.transliterate("ka,,k"), "কাক"); // documented drop
    assert_eq!(engine.transliterate("a,,rY"), engine.transliterate("arY"));
    assert_eq!(engine.transliterate("1,,rY"), engine.transliterate("1rY"));
}

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize
    }
}

/// Every rule key and signal, so the soup reaches the paths the letter-level
/// soup in property_tests.rs cannot (uppercase aliases, `Z`, `M`, `q`, `x`).
const SIGNALS: &[&str] = &[
    "k", "kh", "g", "gh", "Ng", "c", "ch", "C", "j", "J", "jh", "NG", "T", "Th", "D", "Dh", "N",
    "t", "th", "d", "dh", "n", "p", "ph", "f", "b", "bh", "v", "m", "z", "r", "l", "sh", "S", "Sh",
    "s", "h", "R", "Rh", "y", "Y", "w", "x", "q", "Z", "M", "B", "G", "K", "L", "H", "P", "a", "A",
    "i", "I", "u", "U", "e", "E", "o", "O", "OI", "OU", "aY", "AY", "rri", "rr", "ng", ",,", "t``",
    "^", ":", "qq", "1", ".", " ",
];

/// The signals that drive the tokenizer's normalization passes. Half the soup
/// is drawn from here so their interactions are actually reached.
const HOT_SIGNALS: &[&str] = &[
    "rr", ",,", "Z", "Y", "y", "w", "ng", "r", "k", "t", "h", "H", "x", "a", "o", "t``",
];

/// Reference-free invariants over a fixed-seed signal soup: no Roman letter in
/// the output, the output is a fixed point, no doubled hasant, and no vowel
/// sign without a consonant directly before it.
#[test]
fn signal_soup_never_leaks_roman_or_emits_a_malformed_sign() {
    let engine = ObadhEngine::new();
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let mut violations = Vec::new();

    for round in 0..300_000 {
        let pool = if round % 2 == 0 { SIGNALS } else { HOT_SIGNALS };
        let length = 1 + rng.next() % 8;
        let input: String = (0..length).map(|_| pool[rng.next() % pool.len()]).collect();
        let output = engine.transliterate(&input);

        if output.chars().any(|c| c.is_ascii_alphabetic()) {
            violations.push(format!("{input:?} -> {output:?}: roman leak"));
        }
        if engine.transliterate(&output) != output {
            violations.push(format!("{input:?} -> {output:?}: not a fixed point"));
        }
        let chars: Vec<char> = output.chars().collect();
        for pair in chars.windows(2) {
            let is_kar = matches!(
                pair[1],
                '\u{09BE}'..='\u{09C4}' | '\u{09C7}' | '\u{09C8}' | '\u{09CB}' | '\u{09CC}'
            );
            let is_consonant = matches!(pair[0], '\u{0995}'..='\u{09B9}' | '\u{09BC}');
            if pair == ['\u{09CD}', '\u{09CD}'] {
                violations.push(format!("{input:?} -> {output:?}: doubled hasant"));
            }
            if is_kar && !is_consonant {
                violations.push(format!("{input:?} -> {output:?}: kar without a consonant"));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "{} violations, first 10:\n{}",
        violations.len(),
        violations
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// An explicit hasant typed after an implicit cluster must extend that
/// cluster, not break it or strand the phola marker.
#[test]
fn explicit_hasant_extends_the_implicit_cluster_before_it() {
    check(&[
        // kry, k,,ry and k,,r,,y give ক্র্য, and so does kr,,y: not ক্র্য় (a ya-phola on য়).
        ("kr,,y", "ক্র্য"),
        ("x,,y", "ক্স্য"),
        // cchw and c,,chw give চ্ছ্ব, and so does cch,,w: not চ্ছ্ওয় (a hasant before an
        // independent vowel).
        ("cch,,w", "চ্ছ্ব"),
        // kk,, gives ক্ক্, so one more k must give ক্ক্ক, not কক্ক.
        ("kk,,k", "ক্ক্ক"),
        // k,,s,,m and x,,m give ক্স্ম.
        ("ks,,m", "ক্স্ম"),
    ]);
}

/// Conjunct lookup concatenates component bytes, so `k`+`s`+`h` is read as
/// the `ksh` rule and `x`+`h` (ক্স + হ) becomes ক্ষ.
#[test]
fn conjunct_lookup_respects_component_boundaries() {
    check(&[
        // x is ক্স (simplified_rules.md:198), h is হ.
        ("xh", "ক্সহ"),
        ("exhOsT", "এক্সহোস্ট"),
        // q is ক (simplified_rules.md:196).
        ("qhra", "কহ্রা"),
        // `H` falls back to the one-letter `h` rule (simplified_rules.md:33);
        // `sH` alone already renders সহ.
        ("ksH", "ক্সহ"),
        ("kkH", "ক্কহ"),
        ("ttH", "ত্তহ"),
        ("dHr", "দহ্র"),
        // Explicit hasant joins exactly the consonants typed (simplified_rules.md:84).
        ("k,,s,,h", "ক্স্হ"),
        ("t,,t,,h", "ত্ত্হ"),
        ("N,,g,,k", "ণ্গ্ক"),
    ]);
}

/// Lowercase `o` after a cluster is the inherent vowel, also when the cluster
/// ends in a ya-phola or ba-phola and the word ends there. Avro has the same
/// rule (`o` after a consonant writes nothing), and the old result, ো, spelled
/// no Bangla word: সত্য, বিশ্ব, মধ্য and ভাগ্য end in the bare phola.
#[test]
fn lowercase_o_after_a_phola_is_the_inherent_vowel() {
    check(&[
        ("bishwo", "বিশ্ব"),
        ("sotyo", "সত্য"),
        ("shotyo", "শত্য"),
        ("modhyo", "মধ্য"),
        ("bhagyo", "ভাগ্য"),
        ("sohyo", "সহ্য"),
        ("kabYo", "কাব্য"),
        // A capital O is still the way to write ো.
        ("bishwO", "বিশ্বো"),
        ("sohyO", "সহ্যো"),
        // Unchanged: no vowel typed, and a medial o.
        ("biSw", "বিশ্ব"),
        ("sohy", "সহ্য"),
        ("bishwobidyaloy", "বিশ্ববিদ্যালয়"),
    ]);
}

/// `nc` is ঞ্চ, as `nj` is ঞ্জ and as in Avro: ন and চ do not otherwise meet
/// (0 of 335 `nc` spellings in the romanization benchmark mean ন + চ). `nch`
/// stays ন + ছ, because verb forms such as শুনছে and জানছে are typed that way,
/// and `nk` stays ন + ক for forms such as জীবনকে.
#[test]
fn nc_is_the_palatal_nasal_conjunct() {
    check(&[
        ("oncol", "অঞ্চল"),
        ("poncash", "পঞ্চাশ"),
        ("soncoy", "সঞ্চয়"),
        ("monc", "মঞ্চ"),
        ("NGc", "ঞ্চ"),
        ("nocol", "নচল"),
        ("shunche", "শুনছে"),
        ("jibonke", "জিবনকে"),
        ("singho", "সিংহ"),
    ]);
}

/// জ্ঞ is typed `gg`, as in Avro, or by its components `jNG`. `jn` is জ + ন:
/// in the romanization benchmark 117 of 120 `jn` spellings mean that and none
/// means জ্ঞ, and reading it as জ্ঞ turned রাজনীতি (`rajniti`) into রাজ্ঞিতি.
#[test]
fn jn_is_ja_and_na_while_gg_is_the_jna_conjunct() {
    check(&[
        ("rajniti", "রাজনিতি"),
        ("rajnoitik", "রাজনইতিক"),
        ("sojni", "সজনি"),
        ("jn", "জন"),
        ("Jn", "জন"),
        ("jnan", "জনান"),
        ("gg", "জ্ঞ"),
        ("ggan", "জ্ঞান"),
        ("biggan", "বিজ্ঞান"),
        ("jNG", "জ্ঞ"),
        ("jNGan", "জ্ঞান"),
        ("rrgga", "র্জ্ঞা"),
        ("gog", "গগ"),
    ]);
}
