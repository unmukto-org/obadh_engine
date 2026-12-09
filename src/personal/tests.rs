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
    assert!(CacheParams::new(3600.0, 0.2, 3.0, 2.0).is_some());
    assert!(CacheParams::new(0.0, 0.2, 3.0, 2.0).is_none());
    assert!(CacheParams::new(f64::NAN, 0.2, 3.0, 2.0).is_none());
    assert!(CacheParams::new(3600.0, 1.5, 3.0, 2.0).is_none());
    assert!(CacheParams::new(3600.0, 0.2, -1.0, 2.0).is_none());
    assert!(CacheParams::new(3600.0, 0.2, 3.0, 0.0).is_none());
}

#[test]
fn protection_follows_the_shipped_rules() {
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
    assert!(p.probability(None, "কালকে", T0) > 0.0);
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
    assert_eq!(p.len(), 2);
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
    let mut p = Personal::default();
    p.learn(&format!("{context} "), next, Event::TypedLiteral, true, T0);
    assert_eq!(p.n_pairs, 0, "the pair is not learned");
    assert!(p.candidates(Some(context), T0, 5).is_empty());
    assert_eq!(p.candidates(None, T0, 5)[0].0, next);
}

#[test]
fn the_cache_backs_off_and_mixes_with_the_model() {
    let mut p = Personal::default();
    assert_eq!(p.mix(Some(-3.0), None, "আমি", T0), -3.0);
    assert_eq!(p.mix(None, None, "মিতুল", T0), f32::NEG_INFINITY);
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    p.learn("আমি ", "ভাত", Event::TypedLiteral, true, T0);
    let after_aj = p.probability(Some("আজ"), "মিতুল", T0);
    let alone = p.probability(None, "মিতুল", T0);
    let elsewhere = p.probability(Some("তুমি"), "মিতুল", T0);
    assert!((alone - 2.0 / 3.0).abs() < 1e-12);
    assert!(after_aj > alone && (elsewhere - alone).abs() < 1e-12);
    // The cache's weight grows with its evidence: 3 counts, warm-up 3, so half of 0.2.
    let m = p.mix(None, Some("আজ"), "মিতুল", T0);
    assert!((f64::from(m) - (0.1 * after_aj).ln()).abs() < 1e-5);
    // A long-unused store fades out of the mixture.
    let late = T0 + 365 * DAY;
    assert!(p.weight(late) < 1e-6);
    assert!((p.mix(Some(-3.0), None, "আমি", late) + 3.0).abs() < 1e-4);
    let top = p.candidates(Some("আজ"), T0, 5);
    assert_eq!(top[0].0, "মিতুল");
    assert_eq!(top.len(), 2);
    assert_eq!(p.candidates(Some("আজ"), T0, 1).len(), 1);
    p.check_invariants().unwrap();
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
        let (a, b) = (
            p.probability(Some("আজ"), w, t),
            before.probability(Some("আজ"), w, t),
        );
        assert!((a - b).abs() < 1e-12, "{w}");
    }
    assert_eq!(p.unlearn(keep), Unlearn::Done);
    assert_eq!(p.len(), 2, "ভাত and its pair remain");
    p.check_invariants().unwrap();
    // Undo protects the restored literal; its own unlearn takes that back.
    let u = p.learn("", "সাদিয়া", Event::Undo, true, T0).unwrap();
    assert!(p.is_protected("সাদিয়া", T0));
    assert_eq!(p.probability(None, "সাদিয়া", T0), 0.0);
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
        p.probability(Some("আজ"), "মিতুল", T0),
        p.probability(Some("আজ"), "মিতুল", T0 + 30 * DAY)
    );
}

#[test]
fn migration_replaces_protection_without_exposing_it_to_old_receipts() {
    let mut p = Personal::default();
    let keep = p.learn("", "রাফি", Event::ExplicitKeep, false, T0).unwrap();
    assert!(p.restore_protection("রাফি", 40.0, T0 - DAY, T0));
    p.unlearn(keep);
    assert!(
        p.is_protected("রাফি", T0 + 90 * DAY),
        "the migrated score stays"
    );
    // A weaker migrated score leaves the live one alone.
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
    assert_eq!(import(&p.export(), 3).unwrap().len(), 1);
}

#[test]
fn export_and_import_round_trip() {
    let mut p = Personal::default();
    p.clear(7);
    let words = ["আমি", "তুমি", "মিতুল", "ভাত", "খাই"];
    for (i, w) in words.iter().cycle().take(40).enumerate() {
        let prev = words[(i * 3) % words.len()];
        let event = Event::from_code((i % 5) as u32).unwrap();
        p.learn(
            &format!("{prev} "),
            w,
            event,
            i % 2 == 0,
            T0 + i as u64 * 3600,
        );
    }
    p.restore_protection("রাফি", 2.5, T0 - DAY, T0 + 39 * 3600);
    let bytes = p.export();
    let mut q = import(&bytes, 7).unwrap();
    assert_eq!(q.export(), bytes);
    let now = T0 + 50 * 3600;
    for w in words {
        for prev in [None, Some("আমি"), Some("খাই")] {
            let (a, b) = (p.probability(prev, w, now), q.probability(prev, w, now));
            assert!((a - b).abs() < 1e-12, "{prev:?} {w}");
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
    assert_eq!(g.probability(None, "মিতুল", T0 + 400 * DAY), 1.0);
    assert!(g.weight(T0 + 400 * DAY) < 1e-6, "evidence decays from now");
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
        assert!(p.probability(None, &word(13_999, len), T0 + 14_000) > 0.0);
        assert_eq!(p.probability(None, &word(0, len), T0 + 14_000), 0.0);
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
                    let prev = prev.filter(|_| count > 0.0).map(str::to_string);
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
                    let q = words[rand(5) as usize];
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
                for q in &words[..5] {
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
/// store that the same events give.
#[test]
fn a_store_written_from_the_documented_layout_loads() {
    let (u32b, u64b, f64b) = (
        |v: u32| v.to_le_bytes().to_vec(),
        |v: u64| v.to_le_bytes().to_vec(),
        |v: f64| v.to_bits().to_le_bytes().to_vec(),
    );
    let strings = ["আজ", "ভাত", "মিতুল"];
    let pool: Vec<u8> = strings.concat().into_bytes();
    let mut b = b"OBPERSONAL_V4\0\0\0".to_vec();
    b.extend(u32b(4));
    b.extend(u32b(0));
    for v in [0, T0, 3, 6] {
        b.extend(u64b(v));
    }
    for v in [3, pool.len() as u32, 2, 1, 2] {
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
    for (id, inc, prot_inc, count, prot) in [(1, 4, 5, 1.0, 4.0), (2, 1, 2, 1.0, 0.4)] {
        b.extend(u32b(id));
        b.extend(u64b(inc));
        b.extend(u64b(prot_inc));
        b.extend(f64b(count));
        b.extend(f64b(prot));
    }
    // The pair আজ মিতুল.
    b.extend(u32b(0));
    b.extend(u32b(2));
    b.extend(u64b(3));
    b.extend(f64b(1.0));
    // Receipts.
    for (id, event, word, inc, prot_inc, prot, prev, pair_inc) in [
        (1, 0, 2, 1, 2, 0.4, 0, 3),
        (2, 3, 1, 4, 5, 4.0, u32::MAX, 0),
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

    let mut want = Personal::default();
    want.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    want.learn("", "ভাত", Event::ExplicitKeep, true, T0);
    assert_eq!(want.export(), b);
    let got = Personal::import(&b, CacheParams::DEFAULT, 0, T0).unwrap();
    assert_eq!(got, want);
}

/// A store left unused for years: what decayed to nothing is not saved, and the rest saves and
/// loads unchanged (found by fuzzing).
#[test]
fn evidence_that_decayed_away_is_not_saved() {
    let mut p = Personal::default();
    p.learn("আজ ", "মিতুল", Event::TypedLiteral, false, T0);
    let r = p
        .learn("আমি ", "ভাত", Event::TypedLiteral, true, T0 + 3000 * DAY)
        .unwrap();
    let bytes = p.export();
    let mut q = Personal::import(&bytes, CacheParams::DEFAULT, 0, u64::MAX).unwrap();
    assert_eq!(q.export(), bytes);
    assert_eq!(q.len(), 2, "ভাত and its pair");
    let t = T0 + 3000 * DAY;
    assert_eq!(
        q.probability(Some("আমি"), "ভাত", t),
        p.probability(Some("আমি"), "ভাত", t)
    );
    // A receipt for a word that was not saved removes nothing; one for a saved word still works.
    for x in p.receipts.iter().map(|x| x.id).collect::<Vec<_>>() {
        assert_eq!(q.unlearn(x), Unlearn::Done);
    }
    assert!(q.is_empty());
    assert_eq!(p.unlearn(r), Unlearn::Done);
    q.check_invariants().unwrap();
}

/// The brute-force reference for [`Personal::candidates`]: every word scored.
fn all_candidates(
    p: &Personal,
    previous: Option<&str>,
    now: u64,
    limit: usize,
) -> Vec<(String, f64)> {
    let mut v: Vec<(f64, &str)> = p
        .words
        .keys()
        .map(|w| (p.probability(previous, w, now), w.as_str()))
        .filter(|&(q, w)| q > 0.0 && previous.is_none_or(|c| !safety::is_suppressed_after(c, w)))
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(b.1)));
    v.into_iter()
        .take(limit)
        .map(|(q, w)| (w.to_string(), q))
        .collect()
}

#[test]
fn candidates_agree_with_scoring_every_word() {
    let letters: Vec<char> = ('\u{0995}'..='\u{09A8}').collect();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for round in 0..30 {
        let mut p = Personal::default();
        let n_words = 2 + rand(60);
        let word = |i: u64| -> String {
            [
                letters[(i % 20) as usize],
                letters[(i / 20 % 20) as usize],
                'া',
            ]
            .iter()
            .collect()
        };
        for k in 0..rand(400) {
            let prev = format!("{} ", word(rand(6)));
            let event = Event::from_code(rand(5) as u32).unwrap();
            p.learn(
                &prev,
                &word(rand(n_words)),
                event,
                rand(2) == 0,
                T0 + k * rand(3 * DAY),
            );
        }
        let now = p.clock + rand(30 * DAY);
        for previous in [None, Some(word(0)), Some(word(3)), Some(word(99))] {
            for limit in [0, 1, 2, 5, 12, 100] {
                let got = p.candidates(previous.as_deref(), now, limit);
                let want = all_candidates(&p, previous.as_deref(), now, limit);
                assert_eq!(got, want, "round {round} {previous:?} {limit}");
            }
        }
    }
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
    p.total.adjust(1.0, T0, h);
    let inc = p.new_inc();
    let ctx = p.contexts.get_mut("আজ").unwrap();
    let count = Decayed { value: 1.0, at: T0 };
    ctx.next
        .insert(banned.to_string(), PairEntry { inc, count });
    ctx.mass.adjust(1.0, T0, h);
    p.n_pairs += 1;
    p.bytes += pair_bytes("আজ");
    p.words.get_mut(banned).unwrap().pairs += 1;
    p.check_invariants().unwrap();
    let q = import(&p.export(), 0).unwrap();
    assert_eq!(q.len(), 2, "মিতুল and its pair");
    assert_eq!(q.probability(None, banned, T0), 0.0);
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
        "the migrated protection is untouched"
    );
    assert_eq!(
        e.count.value, 0.0,
        "the keep's count was added in full and is undone"
    );
    assert_eq!(q.n_pairs, 0);
    // A count at its bound: the receipt gives up the count and the pair.
    let h = p.params.half_life;
    p.words.get_mut("রাফি").unwrap().count.value = MAX_COUNT - 0.5;
    p.total = Decayed {
        value: MAX_COUNT - 0.5,
        at: T0,
    };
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
