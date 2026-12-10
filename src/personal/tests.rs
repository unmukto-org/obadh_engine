use super::*;

const DAY: u64 = 24 * 3600;
const T0: u64 = 1_765_000_000;

fn import(bytes: &[u8], marker: u64) -> Result<Personal, ImportError> {
    Personal::import(bytes, CacheParams::DEFAULT, marker, T0 + 1000 * DAY)
}

/// Every word's count and protection and every pair's count, at time `t`.
fn values(p: &Personal, t: u64) -> Vec<(String, f64)> {
    let h = p.params.half_life;
    let mut v: Vec<(String, f64)> = p
        .words
        .iter()
        .flat_map(|(w, e)| {
            [
                (format!("count {w}"), e.count.at(t, h)),
                (
                    format!("protection {w}"),
                    e.protection.at(t, PROTECT_HALF_LIFE),
                ),
            ]
        })
        .chain(p.contexts.iter().flat_map(|(q, c)| {
            c.next
                .iter()
                .map(move |(w, pe)| (format!("pair {q} {w}"), pe.count.at(t, h)))
        }))
        .collect();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

/// The decayed count of `word` after `context` at `t` (read at the effective time), 0 when absent.
fn pair(p: &Personal, context: &str, word: &str, t: u64) -> f64 {
    p.contexts
        .get(context)
        .and_then(|c| c.next.get(word))
        .map_or(0.0, |e| e.count.at(p.clock.max(t), p.params.half_life))
}

/// The decayed count of `word` at `t`.
fn count(p: &Personal, word: &str, t: u64) -> f64 {
    p.words
        .get(word)
        .map_or(0.0, |e| e.count.at(p.clock.max(t), p.params.half_life))
}

fn assert_same_values(a: &Personal, b: &Personal) {
    let t = a.clock.max(b.clock);
    let (x, y) = (values(a, t), values(b, t));
    assert_eq!(
        x.iter().map(|v| &v.0).collect::<Vec<_>>(),
        y.iter().map(|v| &v.0).collect::<Vec<_>>()
    );
    for ((k, u), (_, v)) in x.iter().zip(&y) {
        assert!((u - v).abs() < 1e-9, "{k}: {u} vs {v}");
    }
}

#[test]
fn crc32_matches_the_standard_check_value() {
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
}

#[test]
fn parameters_are_valid_by_construction() {
    assert!(CacheParams::new(3600.0, 8.0, 1.5, 1.0).is_some());
    assert!(CacheParams::new(0.0, 8.0, 1.5, 1.0).is_none());
    assert!(CacheParams::new(f64::NAN, 8.0, 1.5, 1.0).is_none());
    assert!(CacheParams::new(3600.0, 0.0, 1.5, 1.0).is_none());
    assert!(CacheParams::new(3600.0, f64::INFINITY, 1.5, 1.0).is_none());
    assert!(CacheParams::new(3600.0, 8.0, 0.0, 1.0).is_none());
    assert!(CacheParams::new(3600.0, 8.0, -1.0, 0.0).is_none());
    assert!(CacheParams::new(3600.0, 8.0, 1.5, -1.0).is_none());
    assert!(CacheParams::new(3600.0, 8.0, 1.5, f64::NAN).is_none());
    assert!(CacheParams::new(3600.0, 8.0, 1.5, 0.0).is_some());
    assert!(CacheParams::new(3600.0, f64::MAX, 1.5, 2.0).is_none());
}

#[test]
fn protection_thresholds_and_half_life() {
    let mut p = Personal::default();
    // Weak evidence: three close typed commits of a word the lexicon lacks.
    for i in 0..2 {
        p.learn("", "মিতুল", Event::TypedLiteral, false, T0 + i);
    }
    assert!(!p.is_protected("মিতুল", T0 + 2));
    p.learn("", "মিতুল", Event::TypedLiteral, false, T0 + 2);
    assert!(p.is_protected("মিতুল", T0 + 3));
    // It fades after a long disuse.
    assert!(!p.is_protected("মিতুল", T0 + 30 * DAY));
    // A lexicon word never gains weak protection, but an explicit keep protects at once, and
    // for weeks.
    for i in 0..10 {
        p.learn("", "আমি", Event::TypedLiteral, true, T0 + i);
    }
    assert!(!p.is_protected("আমি", T0 + 10));
    p.learn("", "আমি", Event::ExplicitKeep, true, T0 + 11);
    assert!(p.is_protected("আমি", T0 + 11));
    assert!(p.is_protected("আমি", T0 + 55 * DAY));
    // Tapped suggestions and kept substitutions count for ranking, not protection.
    p.learn("", "কালকে", Event::Tapped, false, T0);
    p.learn("", "কালকে", Event::AutoKept, false, T0);
    assert!(!p.is_protected("কালকে", T0));
    assert!(count(&p, "কালকে", T0) > 0.0);
    p.check_invariants().unwrap();
}

#[test]
fn words_keep_their_canonical_spelling() {
    let mut p = Personal::default();
    // A joiner makes a different stored spelling (I7); two-part vowel signs are canonicalized.
    p.learn("", "র\u{200D}্যাব", Event::ExplicitKeep, false, T0)
        .unwrap();
    assert!(p.is_protected("র\u{200D}্যাব", T0));
    assert!(!p.is_protected("র্যাব", T0));
    p.learn("", "বে\u{09BE}ন", Event::ExplicitKeep, false, T0)
        .unwrap();
    assert!(p.is_protected("বোন", T0));
    assert!(p
        .learn("", "hello", Event::TypedLiteral, false, T0)
        .is_none());
    assert!(p.learn("", " ", Event::TypedLiteral, false, T0).is_none());
    let banned = crate::safety::suppressed_words()[0];
    assert!(p
        .learn("", banned, Event::TypedLiteral, false, T0)
        .is_none());
    assert_eq!(p.len(), 4, "two words, each after the sentence start");
}

/// Sentence starts read their evidence, and a small prior lets a few uses count.
fn on() -> CacheParams {
    CacheParams::new(60.0 * DAY as f64, 8.0, 1.5, 1.0).unwrap()
}

fn words_of(e: &ContextEvidence) -> Vec<(&str, f64)> {
    e.words.iter().map(|w| (w.text.as_str(), w.count)).collect()
}

#[test]
fn a_word_hidden_after_a_context_is_not_offered_there() {
    let (context, next) = crate::safety::suppressed_bigrams()
        .iter()
        .find(|(c, n)| {
            !crate::safety::is_suppressed(n)
                && is_context_word(c)
                && storage_word(n).as_deref() == Some(*n)
        })
        .copied()
        .expect("a context-only pair");
    let mut p = Personal::new(on());
    for t in 0..3 {
        p.learn(
            &format!("{context} "),
            next,
            Event::TypedLiteral,
            true,
            T0 + t,
        );
    }
    assert_eq!(
        p.n_pairs, 0,
        "the pair is not learned, nor one at the sentence start"
    );
    assert!(p.evidence(context, T0).is_none());
    assert!(p.evidence(START, T0).is_none());
    assert!(count(&p, next, T0) > 0.0, "the word itself is learned");
}

/// Evidence is per context: only what was typed after this exact context, only above the floor,
/// and nothing from the word's overall count.
#[test]
fn evidence_is_what_was_typed_after_the_context() {
    let mut p = Personal::new(on());
    for t in 0..2 {
        p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0 + t);
    }
    p.learn("আমি ", "ভাত", Event::TypedLiteral, true, T0 + 2);
    let e = p.evidence("আজ", T0 + 2).unwrap();
    assert_eq!(words_of(&e).len(), 1);
    assert_eq!(e.words[0].key, "মিতুল");
    assert!((e.mass - e.words[0].count).abs() < 1e-12 && e.mass > 1.99);
    assert_eq!(e.tau, 8.0);
    assert!(p.evidence("তুমি", T0 + 2).is_none(), "never typed there");
    assert!(p.evidence("আমি", T0 + 2).is_none(), "below the floor");
    assert!(
        p.evidence(START, T0 + 2).is_none(),
        "no sentence start typed"
    );
    // Below the floor a pair counts for nothing, also in the evidence of the words above it.
    p.learn("আজ ", "ভাত", Event::TypedLiteral, true, T0 + 3);
    let e = p.evidence("আজ", T0 + 3).unwrap();
    assert_eq!(words_of(&e).len(), 1);
    assert!((e.mass - e.words[0].count).abs() < 1e-12);
    // Counts decay: with a half-life of 60 days, two uses fall below the floor of 1.5 after
    // about 25 days.
    assert!(p.evidence("আজ", T0 + 20 * DAY).is_some());
    assert!(p.evidence("আজ", T0 + 30 * DAY).is_none());
    p.check_invariants().unwrap();
}

/// A sentence's first word is learned after the sentence start, which is a context like a word;
/// parameters may keep sentence starts cold.
#[test]
fn sentence_openers_are_learned_after_the_start() {
    let mut p = Personal::new(on());
    for (t, committed) in ["", "আমি ভাত খাই। ", "কেমন আছ?"].iter().enumerate()
    {
        p.learn(committed, "আমি", Event::TypedLiteral, true, T0 + t as u64);
    }
    let e = p.evidence(START, T0 + 3).unwrap();
    assert_eq!(e.words[0].key, "আমি");
    assert!(e.mass > 2.99);
    assert!(!p.words.contains_key(START), "the start is never a word");
    assert!(p.learn("", START, Event::TypedLiteral, false, T0).is_none());
    let mut no_start = p.clone();
    no_start.params.start = 0.0;
    assert!(no_start.evidence(START, T0 + 3).is_none());
    // A stronger prior at the sentence start is a multiple of tau there only.
    let mut strong_start = p.clone();
    strong_start.params.start = 10.0;
    assert_eq!(strong_start.evidence(START, T0 + 3).unwrap().tau, 80.0);
    assert_eq!(
        strong_start.evidence("আমি", T0 + 3),
        p.evidence("আমি", T0 + 3)
    );
    // Text with no Bangla word before the cursor is not a sentence start.
    let mut q = Personal::new(on());
    for t in 0..3 {
        q.learn("hello ", "আমি", Event::TypedLiteral, true, T0 + t);
    }
    assert!(q.evidence(START, T0 + 3).is_none() && q.n_pairs == 0);
    // Undo takes the opener's evidence back exactly.
    let before = p.clone();
    let r = p
        .learn("", "তুমি", Event::TypedLiteral, true, T0 + 4)
        .unwrap();
    assert!(pair(&p, START, "তুমি", T0 + 4) > 0.0);
    assert_eq!(p.unlearn(r), Unlearn::Done);
    assert_same_values(&p, &before);
    p.check_invariants().unwrap();
}

#[test]
fn context_keys_tell_a_sentence_start_from_no_context() {
    let key = |c: &str, whole: bool| context_key(c, whole);
    let start = Some(START.to_string());
    // A fresh field, a field of spaces, and text that ends a sentence.
    assert_eq!(key("", true), start);
    assert_eq!(key("  ", true), start);
    assert_eq!(key("আমি ভাত খাই।", true), start);
    assert_eq!(key("আমি ভাত খাই। ", false), start);
    assert_eq!(key("ঠিক আছে?\n", true), start);
    // The previous word, in the model's form, after any text that is not a Bangla word.
    assert_eq!(key("আমি ", true).as_deref(), Some("আমি"));
    assert_eq!(key("আমি, ", true).as_deref(), Some("আমি"));
    assert_eq!(key("আমি hello ", true).as_deref(), Some("আমি"));
    assert_eq!(key("র\u{200D}্যাব ", true).as_deref(), Some("র্যাব"));
    // No usable previous word is no context, not a sentence start.
    assert_eq!(key("hello ", true), None);
    assert_eq!(key("ভাত খাই। hello ", true), None);
    let long = "ক".repeat(MAX_WORD_BYTES);
    assert_eq!(key(&format!("{long} "), true), None);
    // A window cut from longer text shows no sentence start unless it holds a boundary.
    assert_eq!(key("", false), None);
    assert_eq!(key("  ", false), None);
    assert_eq!(key("আমি ", false).as_deref(), Some("আমি"));
}

#[test]
fn unlearning_removes_what_the_event_still_contributes() {
    let mut p = Personal::default();
    let keep = p
        .learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0)
        .unwrap();
    p.learn("আজ ", "ভাত", Event::TypedLiteral, true, T0);
    let before = p.clone();
    let r = p
        .learn("আজ ", "মিতুল", Event::AutoKept, false, T0 + DAY)
        .unwrap();
    assert_eq!(p.unlearn(r), Unlearn::Done);
    assert_eq!(p.unlearn(r), Unlearn::Stale);
    let t = T0 + 2 * DAY;
    for w in ["মিতুল", "ভাত"] {
        let (a, b) = (pair(&p, "আজ", w, t), pair(&before, "আজ", w, t));
        assert!((a - b).abs() < 1e-12, "{w}");
    }
    assert_eq!(p.unlearn(keep), Unlearn::Done);
    assert_eq!(p.len(), 2, "ভাত and its pair remain");
    p.check_invariants().unwrap();
    // Undo protects the restored literal; its own unlearn takes that back.
    let u = p.learn("", "সাদিয়া", Event::Undo, true, T0).unwrap();
    assert!(p.is_protected("সাদিয়া", T0));
    assert_eq!(count(&p, "সাদিয়া", T0), 0.0);
    p.unlearn(u);
    assert!(!p.is_protected("সাদিয়া", T0) && p.len() == 2);
    // Only a bounded window of receipts is kept.
    let first = p.learn("", "এক", Event::TypedLiteral, true, T0).unwrap();
    for i in 0..RECEIPT_WINDOW as u64 {
        p.learn("", "দুই", Event::TypedLiteral, true, T0 + i);
    }
    assert_eq!(p.unlearn(first), Unlearn::Stale);
}

#[test]
fn an_undo_never_takes_evidence_from_a_recreated_entry() {
    let mut p = Personal::default();
    let old = p
        .learn("আজ ", "মিতুল", Event::ExplicitKeep, false, T0)
        .unwrap();
    p.drop_word("মিতুল");
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0 + 1);
    let before = p.clone();
    assert_eq!(p.unlearn(old), Unlearn::Done);
    assert_same_values(&p, &before);
    // A pair evicted alone: the word's share is still undone, the context stays empty.
    let r = p
        .learn("কাল ", "মিতুল", Event::TypedLiteral, false, T0 + 2)
        .unwrap();
    p.drop_pair("কাল", "মিতুল");
    p.unlearn(r);
    assert!(!p.contexts.contains_key("কাল"));
    assert_same_values(&p, &before);
    p.check_invariants().unwrap();
}

#[test]
fn a_clock_set_back_neither_decays_nor_breaks_an_undo() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0 + 30 * DAY);
    let before = p.clone();
    let r = p
        .learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0)
        .unwrap();
    p.unlearn(r);
    assert_same_values(&p, &before);
    // Reads at an earlier time read at the effective time.
    assert_eq!(
        pair(&p, "আজ", "মিতুল", T0),
        pair(&p, "আজ", "মিতুল", T0 + 30 * DAY)
    );
}

#[test]
fn restored_protection_is_out_of_reach_of_earlier_receipts() {
    let mut p = Personal::default();
    let keep = p.learn("", "রাফি", Event::ExplicitKeep, false, T0).unwrap();
    assert!(p.restore_protection("রাফি", 40.0, T0 - DAY, T0));
    p.unlearn(keep);
    assert!(
        p.is_protected("রাফি", T0 + 90 * DAY),
        "the restored score holds"
    );
    // A weaker restored score leaves the live one alone.
    let mut q = Personal::default();
    q.learn("", "রাফি", Event::ExplicitKeep, false, T0);
    assert!(q.restore_protection("রাফি", 1.0, T0 - 60 * DAY, T0));
    assert!(q.is_protected("রাফি", T0 + 40 * DAY));
    assert!(!q.restore_protection("hello", 4.0, T0, T0));
    assert!(!q.restore_protection("রাফি", f64::NAN, T0, T0));
    assert!(
        !q.restore_protection("নতুন", 1e-12, T0, T0),
        "nothing to keep"
    );
    p.check_invariants().unwrap();
    q.check_invariants().unwrap();
}

#[test]
fn clearing_and_loading_follow_the_generation_marker() {
    let mut p = Personal::default();
    let r = p.learn("", "মিতুল", Event::ExplicitKeep, false, T0).unwrap();
    p.clear(0);
    assert!(!p.is_empty(), "not newer: ignored");
    let snapshot = p.export();
    p.clear(3);
    assert!(p.is_empty() && p.generation() == 3);
    assert_eq!(p.unlearn(r), Unlearn::Stale);
    let s = p.learn("", "মিতুল", Event::ExplicitKeep, false, T0).unwrap();
    assert_ne!(s, r, "receipts of another generation never match");
    // A snapshot from before the marker loads empty; one from after it is refused.
    let old = import(&snapshot, 3).unwrap();
    assert!(old.is_empty() && old.generation() == 3);
    assert_eq!(
        import(&p.export(), 2).err(),
        Some(ImportError::FutureGeneration)
    );
    assert_eq!(
        import(&p.export(), 3).unwrap().len(),
        2,
        "the word and its pair at the sentence start"
    );
}

#[test]
fn export_and_import_round_trip() {
    let mut p = Personal::default();
    p.clear(7);
    let words = ["আমি", "তুমি", "মিতুল", "ভাত", "খাই"];
    for (i, w) in words.iter().cycle().take(40).enumerate() {
        let prev = words[(i * 3) % words.len()];
        let event = Event::from_code((i % 5) as u32).unwrap();
        // Every fourth word opens a sentence.
        let committed = if i % 4 == 0 {
            String::new()
        } else {
            format!("{prev} ")
        };
        p.learn(&committed, w, event, i % 2 == 0, T0 + i as u64 * 3600);
    }
    p.restore_protection("রাফি", 2.5, T0 - DAY, T0 + 39 * 3600);
    let bytes = p.export();
    let mut q = import(&bytes, 7).unwrap();
    assert_eq!(q.export(), bytes);
    let now = T0 + 50 * 3600;
    for w in words {
        let (a, b) = (count(&p, w, now), count(&q, w, now));
        assert!((a - b).abs() < 1e-12, "{w}");
        for prev in [START, "আমি", "খাই"] {
            let (a, b) = (pair(&p, prev, w, now), pair(&q, prev, w, now));
            assert!((a - b).abs() < 1e-12, "{prev} {w}");
        }
    }
    assert!(q.is_protected("রাফি", T0));
    // Undo after a reload does what it does without one.
    for r in p.receipts.iter().map(|r| r.id).collect::<Vec<_>>() {
        assert_eq!(p.unlearn(r), q.unlearn(r));
        assert_eq!(p.export(), q.export());
    }
    q.check_invariants().unwrap();
    // A snapshot from a clock far ahead is read as of now.
    let mut f = Personal::default();
    f.learn("", "মিতুল", Event::TypedLiteral, false, u64::MAX / 2);
    let g = Personal::import(&f.export(), CacheParams::DEFAULT, 0, T0).unwrap();
    assert_eq!(g.clock, T0);
    assert_eq!(count(&g, "মিতুল", T0), 1.0);
    assert!(
        count(&g, "মিতুল", T0 + 4000 * DAY) < 1e-6,
        "evidence decays from now"
    );
}

#[test]
fn import_refuses_damaged_or_inconsistent_bytes() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    p.learn("আজ ", "ভাত", Event::TypedLiteral, true, T0);
    let good = p.export();
    let check = |b: &[u8]| import(b, 0).err();
    assert_eq!(check(&good), None);
    assert_eq!(check(&good[..good.len() - 1]), Some(ImportError::Corrupt));
    for i in [0, 20, 24, 40, HEADER + 2, good.len() - 1] {
        let mut bad = good.clone();
        bad[i] ^= 0x10;
        assert!(check(&bad).is_some(), "byte {i}");
    }
    // Edits with a repaired checksum reach the semantic checks.
    let edit = |at: usize, v: &[u8]| {
        let mut b = good.clone();
        b[at..at + v.len()].copy_from_slice(v);
        let n = b.len() - 4;
        let crc = crc32(&b[..n]);
        b[n..].copy_from_slice(&crc.to_le_bytes());
        check(&b)
    };
    assert_eq!(
        edit(16, &5u32.to_le_bytes()),
        Some(ImportError::NewerVersion)
    );
    assert_eq!(
        edit(24, &9u64.to_le_bytes()),
        Some(ImportError::FutureGeneration)
    );
    assert_eq!(
        edit(40, &u64::MAX.to_le_bytes()),
        Some(ImportError::Corrupt),
        "receipt counter"
    );
    assert_eq!(
        edit(48, &0u64.to_le_bytes()),
        Some(ImportError::Corrupt),
        "incarnations"
    );
    let strings = p.strings();
    let words_at =
        HEADER + 4 * (strings.len() + 1) + strings.iter().map(|s| s.len()).sum::<usize>();
    // The first word record is ভাত's, which has a pair after আজ.
    let count_at = words_at + 4 + 8 + 8;
    for (v, why) in [
        (1e9, "too large"),
        (-1.0, "negative"),
        (f64::NAN, "not a number"),
    ] {
        assert_eq!(
            edit(count_at, &v.to_bits().to_le_bytes()),
            Some(ImportError::Corrupt),
            "{why}"
        );
    }
    // A pair whose word has no ranking count (a save never writes one): মিতুল is the second word.
    assert_eq!(
        edit(count_at + WORD_REC, &0f64.to_bits().to_le_bytes()),
        Some(ImportError::Corrupt)
    );
    assert_eq!(check(&vec![0; MAX_BYTES + 1]), Some(ImportError::TooLarge));
    assert_eq!(check(b"OBPERSUGLM_V1\0\0\0"), Some(ImportError::Corrupt));
}

#[test]
fn the_store_stays_within_its_bounds() {
    let letters: Vec<char> = ('\u{0995}'..='\u{09A8}').collect();
    // The n-th word: `len` letters spelling n in base 20.
    let word = |mut n: usize, len: usize| -> String {
        (0..len)
            .map(|_| {
                let c = letters[n % letters.len()];
                n /= letters.len();
                c
            })
            .collect()
    };
    for len in [4, 30] {
        // Short words hit the entry cap, long ones the byte cap.
        let mut p = Personal::default();
        p.learn("", "মিতুল", Event::ExplicitKeep, false, T0);
        let mut evicted = false;
        for n in 0..14_000 {
            let before = p.len();
            p.learn(
                &format!("{} ", word(n + 1, len)),
                &word(n, len),
                Event::TypedLiteral,
                true,
                T0 + n as u64,
            );
            evicted |= p.len() < before;
            assert!(p.len() <= MAX_ENTRIES);
        }
        assert!(evicted, "length {len}: the bound was reached");
        p.check_invariants().unwrap();
        let bytes = p.export();
        assert!(
            bytes.len() <= MAX_BYTES,
            "length {len}: {} bytes",
            bytes.len()
        );
        assert!(
            p.is_protected("মিতুল", T0 + 14_000),
            "protected words are evicted last"
        );
        // Recent words survive; the oldest were evicted.
        assert!(count(&p, &word(13_999, len), T0 + 14_000) > 0.0);
        assert_eq!(count(&p, &word(0, len), T0 + 14_000), 0.0);
        let q = import(&bytes, 0).unwrap();
        assert_eq!(q.export(), bytes);
    }
}

/// A reference that keeps every event and sums what survives: random learn, undo, eviction,
/// relearning, clocks set back and reloads must agree with it.
#[test]
fn the_store_agrees_with_a_ledger_of_events() {
    struct Ev {
        at: u64,
        word: String,
        prev: Option<String>,
        count: f64,
        protection: f64,
        word_live: bool,
        pair_live: bool,
        receipt: u64,
        undone: bool,
    }
    let words = ["আমি", "তুমি", "মিতুল", "ভাত", "খাই", "র\u{200D}্যাব"];
    let contexts = ["আমি", "তুমি", "মিতুল", "ভাত", "খাই", START];
    let canon: Vec<String> = words
        .iter()
        .map(|w| safety::canonical_word(w).into_owned())
        .collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    for round in 0..20 {
        let mut p = Personal::default();
        let mut ledger: Vec<Ev> = Vec::new();
        let mut now = T0;
        for step in 0..300 {
            match rand(10) {
                0..=4 => {
                    now = if rand(8) == 0 {
                        now.saturating_sub(rand(20) * DAY)
                    } else {
                        now + rand(3 * DAY)
                    };
                    let i = rand(words.len() as u64) as usize;
                    let prev = (rand(3) > 0).then(|| words[rand(5) as usize]);
                    let event = Event::from_code(rand(5) as u32).unwrap();
                    let in_lex = rand(2) == 0;
                    let committed = prev.map_or(String::new(), |q| format!("{q} "));
                    let receipt = p.learn(&committed, words[i], event, in_lex, now).unwrap();
                    let count = event.ranking();
                    let prev = Some(prev.unwrap_or(START))
                        .filter(|_| count > 0.0)
                        .map(str::to_string);
                    ledger.push(Ev {
                        at: p.clock,
                        word: canon[i].clone(),
                        pair_live: prev.is_some(),
                        prev,
                        count,
                        protection: event.protection(in_lex),
                        word_live: true,
                        receipt,
                        undone: false,
                    });
                }
                5 | 6 => {
                    let k = rand(4) as usize;
                    if let Some(e) = ledger
                        .iter_mut()
                        .rev()
                        .take(RECEIPT_WINDOW)
                        .filter(|e| !e.undone)
                        .nth(k)
                    {
                        assert_eq!(p.unlearn(e.receipt), Unlearn::Done);
                        e.undone = true;
                    }
                }
                7 => {
                    let w = &canon[rand(words.len() as u64) as usize];
                    p.drop_word(w);
                    for e in ledger.iter_mut().filter(|e| &e.word == w) {
                        e.word_live = false;
                        e.pair_live = false;
                    }
                }
                8 => {
                    let q = contexts[rand(6) as usize];
                    let w = &canon[rand(words.len() as u64) as usize];
                    p.drop_pair(q, w);
                    for e in ledger
                        .iter_mut()
                        .filter(|e| &e.word == w && e.prev.as_deref() == Some(q))
                    {
                        e.pair_live = false;
                    }
                }
                _ => {
                    p = Personal::import(&p.export(), CacheParams::DEFAULT, 0, p.clock).unwrap();
                }
            }
            p.check_invariants()
                .unwrap_or_else(|e| panic!("round {round} step {step}: {e}"));
            let (t, h) = (p.clock, p.params.half_life);
            for w in &canon {
                let live = |e: &&Ev| &e.word == w && e.word_live && !e.undone;
                let count: f64 = ledger
                    .iter()
                    .filter(live)
                    .map(|e| decay(e.count, e.at, t, h))
                    .sum();
                let prot: f64 = ledger
                    .iter()
                    .filter(live)
                    .map(|e| decay(e.protection, e.at, t, PROTECT_HALF_LIFE))
                    .sum();
                let (c, pr) = p.words.get(w).map_or((0.0, 0.0), |e| {
                    (e.count.at(t, h), e.protection.at(t, PROTECT_HALF_LIFE))
                });
                assert!(
                    (c - count).abs() < 1e-6,
                    "round {round} step {step}: count of {w}: {c} vs {count}"
                );
                assert!(
                    (pr - prot).abs() < 1e-6,
                    "round {round} step {step}: protection of {w}: {pr} vs {prot}"
                );
                // Once an entry is gone, its old events never count again.
                if !p.words.contains_key(w) {
                    for e in ledger.iter_mut().filter(|e| &e.word == w) {
                        e.word_live = false;
                        e.pair_live = false;
                    }
                }
                for q in &contexts {
                    let want: f64 = ledger
                        .iter()
                        .filter(|e| {
                            &e.word == w
                                && e.prev.as_deref() == Some(*q)
                                && e.pair_live
                                && !e.undone
                        })
                        .map(|e| decay(e.count, e.at, t, h))
                        .sum();
                    let got = p
                        .contexts
                        .get(*q)
                        .and_then(|c| c.next.get(w))
                        .map_or(0.0, |pe| pe.count.at(t, h));
                    assert!(
                        (got - want).abs() < 1e-6,
                        "round {round} step {step}: pair {q} {w}: {got} vs {want}"
                    );
                    if got == 0.0 {
                        for e in ledger
                            .iter_mut()
                            .filter(|e| &e.word == w && e.prev.as_deref() == Some(*q))
                        {
                            e.pair_live = false;
                        }
                    }
                }
            }
        }
    }
}

/// Bytes laid out by hand from the format documented on [`Personal::export`] load, and give the
/// store that the same events give. The sentence start is a context only: in a word slot it is
/// refused.
#[test]
fn a_store_written_from_the_documented_layout_loads() {
    let (u32b, u64b, f64b) = (
        |v: u32| v.to_le_bytes().to_vec(),
        |v: u64| v.to_le_bytes().to_vec(),
        |v: f64| v.to_bits().to_le_bytes().to_vec(),
    );
    let strings = [START, "আজ", "ভাত", "মিতুল"];
    let pool: Vec<u8> = strings.concat().into_bytes();
    let layout = |receipt_word: u32| {
        let mut b = b"OBPERSONAL_V4\0\0\0".to_vec();
        b.extend(u32b(4));
        b.extend(u32b(0));
        for v in [0, T0, 3, 7] {
            b.extend(u64b(v));
        }
        for v in [4, pool.len() as u32, 2, 2, 2] {
            b.extend(u32b(v));
        }
        let mut off = 0;
        b.extend(u32b(0));
        for s in strings {
            off += s.len() as u32;
            b.extend(u32b(off));
        }
        b.extend(&pool);
        // Words: ভাত (kept explicitly), মিতুল (typed, not in the lexicon).
        for (id, inc, prot_inc, count, prot) in [(2, 4, 5, 1.0, 4.0), (3, 1, 2, 1.0, 0.4)] {
            b.extend(u32b(id));
            b.extend(u64b(inc));
            b.extend(u64b(prot_inc));
            b.extend(f64b(count));
            b.extend(f64b(prot));
        }
        // The pairs: ভাত at the sentence start, আজ মিতুল.
        for (prev, word, inc) in [(0, 2, 6), (1, 3, 3)] {
            b.extend(u32b(prev));
            b.extend(u32b(word));
            b.extend(u64b(inc));
            b.extend(f64b(1.0));
        }
        // Receipts.
        for (id, event, word, inc, prot_inc, prot, prev, pair_inc) in [
            (1, 0, 3, 1, 2, 0.4, 1, 3),
            (2, 3, receipt_word, 4, 5, 4.0, 0, 6),
        ] {
            b.extend(u64b(id));
            b.extend(u64b(T0));
            b.extend(u32b(event));
            b.extend(u32b(word));
            b.extend(u64b(inc));
            b.extend(u64b(prot_inc));
            b.extend(f64b(1.0));
            b.extend(f64b(prot));
            b.extend(u32b(prev));
            b.extend(u64b(pair_inc));
        }
        let len = (b.len() + 4) as u32;
        b[20..24].copy_from_slice(&len.to_le_bytes());
        let crc = crc32(&b);
        b.extend(crc.to_le_bytes());
        b
    };
    let b = layout(2);
    let mut want = Personal::default();
    want.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    want.learn("", "ভাত", Event::ExplicitKeep, true, T0);
    assert_eq!(want.export(), b);
    let got = Personal::import(&b, CacheParams::DEFAULT, 0, T0).unwrap();
    assert_eq!(got, want);
    assert_eq!(
        Personal::import(&layout(0), CacheParams::DEFAULT, 0, T0).err(),
        Some(ImportError::Corrupt)
    );
}

/// A store saved with no sentence-start evidence (as an engine without it wrote one) loads with
/// none: nothing is inferred from its words' counts.
#[test]
fn a_store_without_sentence_starts_gains_none_on_load() {
    let mut p = Personal::new(on());
    for t in 0..4 {
        p.learn_in(None, "আমি", Event::TypedLiteral, true, T0 + t);
        p.learn_in(Some("আমি"), "ভাত", Event::TypedLiteral, true, T0 + t);
    }
    assert!(!p.contexts.contains_key(START));
    let q = Personal::import(&p.export(), on(), 0, T0 + 4).unwrap();
    assert!(q.evidence(START, T0 + 4).is_none());
    assert!(q.evidence("আমি", T0 + 4).is_some());
    assert_eq!(q.export(), p.export());
}

/// A store left unused for years: what decayed to nothing is not saved, and the rest saves and
/// loads unchanged (found by fuzzing).
#[test]
fn evidence_that_decayed_away_is_not_saved() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    let r = p
        .learn("আমি ", "ভাত", Event::TypedLiteral, true, T0 + 10_000 * DAY)
        .unwrap();
    let bytes = p.export();
    let mut q = Personal::import(&bytes, CacheParams::DEFAULT, 0, u64::MAX).unwrap();
    assert_eq!(q.export(), bytes);
    assert_eq!(q.len(), 2, "ভাত and its pair");
    let t = T0 + 10_000 * DAY;
    assert_eq!(pair(&q, "আমি", "ভাত", t), pair(&p, "আমি", "ভাত", t));
    // A receipt for a word that was not saved removes nothing; one for a saved word still works.
    for x in p.receipts.iter().map(|x| x.id).collect::<Vec<_>>() {
        assert_eq!(q.unlearn(x), Unlearn::Done);
    }
    assert!(q.is_empty());
    assert_eq!(p.unlearn(r), Unlearn::Done);
    q.check_invariants().unwrap();
}

#[test]
fn a_word_the_safety_list_now_hides_is_dropped_on_load() {
    let banned = crate::safety::suppressed_words()
        .iter()
        .copied()
        .find(|w| is_word_form(w))
        .expect("a hidden Bangla word");
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    // As an engine with an older safety list would have stored it, with a pair.
    let h = p.params.half_life;
    p.insert_word(banned);
    p.words.get_mut(banned).unwrap().count.adjust(1.0, T0, h);
    let inc = p.new_inc();
    let ctx = p.contexts.get_mut("আজ").unwrap();
    let pc = Decayed { value: 1.0, at: T0 };
    ctx.next
        .insert(banned.to_string(), PairEntry { inc, count: pc });
    ctx.mass.adjust(1.0, T0, h);
    p.n_pairs += 1;
    p.bytes += pair_bytes("আজ");
    p.words.get_mut(banned).unwrap().pairs += 1;
    p.check_invariants().unwrap();
    let q = import(&p.export(), 0).unwrap();
    assert_eq!(q.len(), 2, "মিতুল and its pair");
    assert_eq!(count(&q, banned, T0), 0.0);
    q.check_invariants().unwrap();
}

/// Rounding-level inconsistencies a store can reach (a receipt taking a little more than its entry
/// holds, a pair outweighing its word after a receipt took from the word alone) load, and every
/// operation keeps such a store valid and loadable (found by fuzzing).
#[test]
fn slight_inconsistencies_never_make_a_store_unloadable() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    let r = p.learn("", "ভাত", Event::ExplicitKeep, true, T0).unwrap();
    // A receipt whose pair no longer matches takes from the word alone.
    p.receipts[0].pair = Some(("আজ".to_string(), p.receipts[0].word_inc));
    // Protection a hair above what one receipt holds, as rounding leaves it.
    p.words.get_mut("ভাত").unwrap().protection.value = 4.0 + 3e-9;
    p.receipts.push_back(Receipt {
        id: 3,
        at: T0 - 600 * DAY,
        ..p.receipts[1].clone()
    });
    p.next_receipt = 4;
    let mut q = import(&p.export(), 0).unwrap();
    let t = q.clock;
    for id in [1, r, 3] {
        assert_eq!(q.unlearn(id), Unlearn::Done);
        q.check_invariants().unwrap();
        let again = Personal::import(&q.export(), CacheParams::DEFAULT, 0, u64::MAX).unwrap();
        assert_eq!(again.export(), q.export());
    }
    assert_eq!(q.clock, t);
}

/// A store whose counters have no room left learns nothing more, and still saves (found by fuzzing).
#[test]
fn a_store_out_of_counters_stops_learning() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0)
        .unwrap();
    p.next_inc = MAX_COUNTER - 2;
    assert!(p
        .learn("আজ ", "ভাত", Event::TypedLiteral, false, T0)
        .is_none());
    assert!(!p.restore_protection("ভাত", 4.0, T0, T0));
    let q = Personal::import(&p.export(), CacheParams::DEFAULT, 0, u64::MAX).unwrap();
    assert_eq!(q.export(), p.export());
    p.next_inc = MAX_COUNTER - 3;
    assert!(p
        .learn("আজ ", "ভাত", Event::TypedLiteral, false, T0)
        .is_some());
    assert!(Personal::import(&p.export(), CacheParams::DEFAULT, 0, u64::MAX).is_ok());
}

/// Reloaded on a clock behind the saved one, receipts keep their age: undoing an older commit
/// takes exactly its share, not part of a newer one (from review).
#[test]
fn a_reload_behind_the_saved_clock_keeps_receipt_ages() {
    let mut p = Personal::default();
    let old = p
        .learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0)
        .unwrap();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0 + 14 * DAY);
    let mut q = Personal::import(&p.export(), CacheParams::DEFAULT, 0, T0 + 9 * DAY).unwrap();
    assert_eq!(q.clock, T0 + 9 * DAY);
    assert_eq!(q.unlearn(old), Unlearn::Done);
    let (t, h) = (q.clock, q.params.half_life);
    let e = &q.words["মিতুল"];
    assert!(
        (e.count.at(t, h) - 1.0).abs() < 1e-12,
        "{}",
        e.count.at(t, h)
    );
    assert!((e.protection.at(t, PROTECT_HALF_LIFE) - PROTECT_WEAK).abs() < 1e-12);
    let pair = q.contexts["আজ"].next["মিতুল"].count.at(t, h);
    assert!((pair - 1.0).abs() < 1e-12);
    q.check_invariants().unwrap();
}

/// Evidence stops at its stored bound; a receipt then keeps only what it added in full, so the
/// store still saves and loads, and undo never takes another event's evidence (from review).
#[test]
fn evidence_stops_at_its_bound_and_undo_takes_only_what_was_added() {
    let mut p = Personal::default();
    assert!(p.restore_protection("রাফি", MAX_COUNT, T0, T0));
    let keep = p
        .learn("আজ ", "রাফি", Event::ExplicitKeep, false, T0)
        .unwrap();
    let bytes = p.export();
    let mut q = Personal::import(&bytes, CacheParams::DEFAULT, 0, u64::MAX).unwrap();
    assert_eq!(q.export(), bytes);
    assert_eq!(q.unlearn(keep), Unlearn::Done);
    let e = &q.words["রাফি"];
    assert_eq!(
        e.protection.value, MAX_COUNT,
        "the restored protection is untouched"
    );
    assert_eq!(
        e.count.value, 0.0,
        "the keep's count was added in full and is undone"
    );
    assert_eq!(q.n_pairs, 0);
    // A count at its bound: the receipt gives up the count and the pair.
    let h = p.params.half_life;
    p.words.get_mut("রাফি").unwrap().count.value = MAX_COUNT - 0.5;
    p.contexts
        .get_mut("আজ")
        .unwrap()
        .next
        .get_mut("রাফি")
        .unwrap()
        .count
        .value = MAX_COUNT - 0.5;
    p.contexts.get_mut("আজ").unwrap().mass.value = MAX_COUNT - 0.5;
    let r = p
        .learn("আজ ", "রাফি", Event::TypedLiteral, false, T0)
        .unwrap();
    assert_eq!(p.words["রাফি"].count.at(T0, h), MAX_COUNT);
    p.check_invariants().unwrap();
    let mut q = Personal::import(&p.export(), CacheParams::DEFAULT, 0, u64::MAX).unwrap();
    q.unlearn(r);
    assert_eq!(q.words["রাফি"].count.value, MAX_COUNT);
    assert_eq!(q.contexts["আজ"].next["রাফি"].count.value, MAX_COUNT);
    q.check_invariants().unwrap();
}
