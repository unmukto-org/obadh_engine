//! Regression tests from the post-0.10 audit of the session and the personal
//! overlay.

use super::*;
use crate::autosuggest::artifact::test_support::{
    build_cost_fixture_with_legacy_prefixes, build_count_fixture, build_fixture, CostRow, Row,
};

fn session_for(
    lm: &AutosuggestLm<Vec<u8>>,
    max_entries: usize,
    min_count: u16,
) -> AutosuggestSession<'_, Vec<u8>> {
    AutosuggestSession::with_personal_config(
        lm,
        PersonalAutosuggestConfig {
            max_entries,
            min_count,
        },
        AutosuggestOptions { max_candidates: 4 },
    )
}

fn small_lm(tokens: &[&str]) -> AutosuggestLm<Vec<u8>> {
    AutosuggestLm::from_bytes(build_fixture(tokens, &[(3, 100, 100)], &[])).unwrap()
}

#[test]
fn set_options_grows_scratch_to_the_new_pool() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    let mut session = session_for(&lm, 64, 1);
    session.set_options(AutosuggestOptions { max_candidates: 16 });
    let pool = session_repetition_guard_pool_limit(16);
    assert_eq!(pool, 64);
    assert!(
        session.model_scratch.capacity() >= pool,
        "model scratch holds {} of {pool}",
        session.model_scratch.capacity()
    );
}

#[test]
fn huge_candidate_limit_does_not_panic() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    let result = std::panic::catch_unwind(|| {
        let mut session = session_for(&lm, 64, 1);
        session.set_options(AutosuggestOptions {
            max_candidates: usize::MAX,
        });
        session.suggest().map(|_| ()).ok();
    });
    assert!(result.is_ok(), "session panicked on a huge max_candidates");
}

#[test]
fn huge_candidate_limit_does_not_panic_in_suggest_for_text() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    let result = std::panic::catch_unwind(|| {
        lm.suggest_for_text(
            "আমি",
            AutosuggestOptions {
                max_candidates: usize::MAX,
            },
        )
        .map(|_| ())
        .ok();
    });
    assert!(
        result.is_ok(),
        "suggest_for_text panicked on a huge max_candidates"
    );
}

fn learned_texts_after_ami(lm: &AutosuggestLm<Vec<u8>>, word: &str) -> Vec<String> {
    let mut session = session_for(lm, 64, 1);
    for _ in 0..3 {
        session.clear_context();
        session.commit_token("আমি").unwrap();
        session.commit_token(word).unwrap();
    }
    session.clear_context();
    session.commit_token("আমি").unwrap();
    session.suggest_personal_text();
    session
        .personal_text_suggestions()
        .iter()
        .filter_map(|suggestion| session.personal_text_suggestion_text(*suggestion))
        .map(str::to_string)
        .collect()
}

#[test]
fn listed_word_with_precomposed_yya_is_not_offered() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    // The list stores this word in NFC (য + nukta); U+09DF is the precomposed letter.
    let listed = "কুত্তা\u{09AF}\u{09BC}";
    assert!(crate::safety::is_suppressed(listed));
    assert!(learned_texts_after_ami(&lm, listed).is_empty());
    let precomposed = "কুত্তা\u{09DF}";
    let learned = learned_texts_after_ami(&lm, precomposed);
    assert!(learned.is_empty(), "offered: {learned:?}");
}

#[test]
fn listed_word_with_split_o_kar_is_not_offered() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    assert!(crate::safety::is_suppressed("চোদনা"));
    // U+09CB written as U+09C7 U+09BE renders identically.
    let split = "চ\u{09C7}\u{09BE}দনা";
    let learned = learned_texts_after_ami(&lm, split);
    assert!(learned.is_empty(), "offered: {learned:?}");
}

#[test]
fn precomposed_spelling_of_a_vocab_word_is_not_learned_as_a_new_word() {
    let nfc = "হ\u{09AF}\u{09BC}";
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", nfc]);
    let mut session = session_for(&lm, 64, 1);
    for _ in 0..3 {
        session.clear_context();
        session.commit_token("আমি").unwrap();
        session.commit_token("হ\u{09DF}").unwrap();
    }
    assert_eq!(
        session.personal().text_len(),
        0,
        "the vocab word typed with U+09DF was learned as out-of-vocabulary text"
    );
}

/// The context word of most suppression bigrams is itself a listed word, so
/// it is not in the shipped vocab and reaches the session as personal text.
#[test]
fn bigram_suppression_holds_when_context_word_is_out_of_vocab() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "বাচ্চা", "ভাত"]);
    assert!(crate::safety::is_suppressed_after("কুত্তার", "বাচ্চা"));
    assert_eq!(lm.token_id("কুত্তার").unwrap(), None);
    let mut session = session_for(&lm, 64, 1);
    for _ in 0..3 {
        session.clear_context();
        session.commit_token("কুত্তার").unwrap();
        session.commit_token("বাচ্চা").unwrap();
    }
    session.clear_context();
    session.commit_token("কুত্তার").unwrap();
    session.suggest().unwrap();
    let texts = session
        .candidates()
        .iter()
        .map(|candidate| candidate.text)
        .collect::<Vec<_>>();
    assert!(!texts.contains(&"বাচ্চা"), "offered after কুত্তার: {texts:?}");
}

#[test]
fn bigram_suppression_holds_for_personal_text_after_out_of_vocab_context() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    let context = "শু\u{09AF}\u{09BC}োরের";
    assert!(crate::safety::is_suppressed_after(context, "বাচ্ছা"));
    let mut session = session_for(&lm, 64, 1);
    for _ in 0..3 {
        session.clear_context();
        session.commit_token(context).unwrap();
        session.commit_token("বাচ্ছা").unwrap();
    }
    session.clear_context();
    session.commit_token(context).unwrap();
    session.suggest_personal_text();
    let learned = session
        .personal_text_suggestions()
        .iter()
        .filter_map(|suggestion| session.personal_text_suggestion_text(*suggestion))
        .collect::<Vec<_>>();
    assert!(
        !learned.contains(&"বাচ্ছা"),
        "offered after শুয়োরের: {learned:?}"
    );
}

#[test]
fn full_overlay_still_learns_new_habits() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "আজ", "ভাত"]);
    let mut session = session_for(&lm, 4, 2);
    for word in ["আমি", "আজ"] {
        for _ in 0..2 {
            session.clear_context();
            session.commit_token(word).unwrap();
        }
    }
    assert_eq!(session.personal().len(), 4);
    for _ in 0..50 {
        session.clear_context();
        session.commit_token("ভাত").unwrap();
    }
    session.clear_context();
    session.suggest().unwrap();
    let personal = session
        .candidates()
        .iter()
        .filter(|candidate| candidate.source == AutosuggestSource::Personal)
        .map(|candidate| candidate.text)
        .collect::<Vec<_>>();
    assert!(
        personal.contains(&"ভাত"),
        "50 commits never learned: {personal:?}"
    );
}

#[test]
fn full_text_overlay_still_learns_new_words() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত"]);
    let mut session = session_for(&lm, 64, 2);
    let letters = [
        'ক', 'খ', 'গ', 'ঘ', 'চ', 'ছ', 'জ', 'ঝ', 'ট', 'ঠ', 'ড', 'ঢ', 'ত', 'থ', 'দ', 'ধ',
    ];
    // 256 out-of-vocabulary words seen twice each: 512 text entries, all count 2.
    for first in letters {
        for second in letters {
            let word = format!("{first}{second}ন");
            for _ in 0..2 {
                session.clear_context();
                session.commit_token(&word).unwrap();
            }
        }
    }
    assert_eq!(
        session.personal().text_len(),
        DEFAULT_PERSONAL_TEXT_AUTOSUGGEST_ENTRIES
    );
    for _ in 0..50 {
        session.clear_context();
        session.commit_token("ঝিলমিল").unwrap();
    }
    session.clear_context();
    session.set_options(AutosuggestOptions { max_candidates: 16 });
    session.suggest_personal_text();
    let learned = session
        .personal_text_suggestions()
        .iter()
        .filter_map(|suggestion| session.personal_text_suggestion_text(*suggestion))
        .collect::<Vec<_>>();
    assert!(
        learned.contains(&"ঝিলমিল"),
        "a word typed 50 times was never learned: {learned:?}"
    );
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn mutate(rng: &mut Rng, bytes: &mut Vec<u8>, header_bias: usize) {
    let edits = 1 + rng.below(3);
    for _ in 0..edits {
        if bytes.is_empty() {
            return;
        }
        let at = if rng.below(2) == 0 {
            rng.below(bytes.len().min(header_bias))
        } else {
            rng.below(bytes.len())
        };
        match rng.below(6) {
            0 => bytes[at] ^= 1 << rng.below(8),
            1 => bytes[at] = rng.next() as u8,
            2 => {
                let at = at & !3;
                let value: u32 = [
                    0,
                    1,
                    2,
                    3,
                    0xffff,
                    0x10000,
                    0x7fff_ffff,
                    0x8000_0000,
                    u32::MAX,
                ][rng.below(9)];
                if at + 4 <= bytes.len() {
                    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            3 => bytes.truncate(at),
            4 => {
                let extra = rng.below(40);
                for _ in 0..extra {
                    bytes.push(rng.next() as u8);
                }
            }
            _ => {
                let at = at & !3;
                if at + 4 <= bytes.len() {
                    let mut value = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                    value = value.wrapping_add((rng.below(9) as u32).wrapping_sub(4));
                    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
}

fn artifacts() -> Vec<Vec<u8>> {
    let tokens = [
        "<pad>",
        "<bos>",
        "<unk>",
        "আমি",
        "আজ",
        "ভাত",
        "খাই",
        "যাই",
        "বাল",
    ];
    let rows = [
        Row {
            context: vec![3],
            candidates: vec![(7, 20, 20), (5, 10, 10)],
        },
        Row {
            context: vec![3, 4],
            candidates: vec![(7, 8, 8), (5, 6, 6)],
        },
        Row {
            context: vec![3, 4, 5],
            candidates: vec![(6, 8, 8), (8, 6, 6)],
        },
    ];
    let unigrams = [(5, 100, 100), (6, 90, 90), (7, 80, 80), (8, 70, 70)];
    let legacy = AutosuggestLm::from_bytes(build_fixture(&tokens[..6], &[(5, 1, 1)], &[]))
        .unwrap()
        .vocab_fingerprint();
    vec![
        build_fixture(&tokens, &unigrams, &rows[..2]),
        build_fixture(&tokens, &unigrams, &rows),
        build_count_fixture(&tokens, &unigrams, &rows),
        build_cost_fixture_with_legacy_prefixes(
            &tokens,
            &[(5, 100, 2000), (6, 90, 2100), (8, 80, 2200)],
            &[
                CostRow {
                    context: vec![3],
                    backoff_cost: 500,
                    candidates: vec![(7, 20, 700), (5, 15, 900)],
                },
                CostRow {
                    context: vec![1, 3],
                    backoff_cost: 300,
                    candidates: vec![(4, 20, 100)],
                },
                CostRow {
                    context: vec![3, 4, 5],
                    backoff_cost: 300,
                    candidates: vec![(6, 20, 100), (8, 1, 200)],
                },
            ],
            &[(6, legacy)],
        ),
    ]
}

fn exercise_lm(bytes: Vec<u8>, snapshot: Option<&[u8]>) {
    let Ok(lm) = AutosuggestLm::from_bytes(bytes) else {
        return;
    };
    let _ = lm.model_info();
    let _ = lm.legacy_vocab_prefixes();
    for id in 0..(lm.vocab_size().min(64) as u32) {
        let _ = lm.token_text(id);
    }
    for text in ["", "আমি", "আমি আজ", "আমি আজ ভাত", "অজানা আমি।", "আজ ভাত খাই যাই"]
    {
        for limit in [1, 3, 64] {
            let _ = lm.suggest_for_text(
                text,
                AutosuggestOptions {
                    max_candidates: limit,
                },
            );
        }
    }
    let mut session = session_for(&lm, 16, 1);
    if let Some(snapshot) = snapshot {
        let _ = session.import_personal_snapshot(snapshot);
    }
    for token in ["আমি", "আজ", "নতুন", "ভাত।", "খাই", "আমি", "আজ", "নতুন"]
    {
        let _ = session.commit_token(token);
        let _ = session.suggest();
        let _ = session.suggest_ids();
        session.suggest_personal_text();
    }
    let mut out = Vec::new();
    session.write_personal_snapshot_into(&mut out);
}

#[test]
fn fuzz_mutated_artifacts_never_panic() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut failures = Vec::new();
    for (index, base) in artifacts().into_iter().enumerate() {
        for round in 0..1000 {
            let mut bytes = base.clone();
            mutate(&mut rng, &mut bytes, 64);
            let probe = bytes.clone();
            if std::panic::catch_unwind(move || exercise_lm(bytes, None)).is_err() {
                failures.push((index, round, probe));
                if failures.len() > 3 {
                    break;
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} panics, first: artifact {} round {} bytes {:?}",
        failures.len(),
        failures[0].0,
        failures[0].1,
        failures[0].2
    );
}

fn snapshots() -> Vec<Vec<u8>> {
    let lm = AutosuggestLm::from_bytes(artifacts().remove(1)).unwrap();
    let mut session = session_for(&lm, 64, 1);
    for token in [
        "আমি",
        "আজ",
        "নতুন",
        "ভাত।",
        "খাই",
        "আমি",
        "আজ",
        "নতুন",
        "শব্দ",
        "আমি",
        "আজ",
        "ভাত",
    ] {
        session.commit_token(token).unwrap();
    }
    let mut v3 = Vec::new();
    session.write_personal_snapshot_into(&mut v3);
    let mut v1 = Vec::new();
    v1.extend_from_slice(PERSONAL_MAGIC);
    for value in [1_u32, 5, 2, 0, 1, 3, 0, 4, 2, 3, 0, 0, 0, 5, 1, 5] {
        v1.extend_from_slice(&value.to_le_bytes());
    }
    let mut v2 = Vec::new();
    v2.extend_from_slice(PERSONAL_MAGIC);
    for value in [2_u32, 5, 2, 0, 2, 3, 4, 0, 5, 2, 3, 0, 0, 0, 0, 5, 1, 5] {
        v2.extend_from_slice(&value.to_le_bytes());
    }
    assert!(PersonalAutosuggest::from_compact_bytes(Default::default(), &v1).is_ok());
    assert!(PersonalAutosuggest::from_compact_bytes(Default::default(), &v2).is_ok());
    vec![v3, v1, v2]
}

#[test]
fn fuzz_mutated_snapshots_never_panic() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let artifact = artifacts().remove(1);
    let mut failures = Vec::new();
    for (index, base) in snapshots().into_iter().enumerate() {
        for round in 0..1500 {
            let mut bytes = base.clone();
            mutate(&mut rng, &mut bytes, 44);
            let probe = bytes.clone();
            let artifact = artifact.clone();
            if std::panic::catch_unwind(move || {
                for max_entries in [0, 1, 3, 64] {
                    if let Ok(mut personal) = PersonalAutosuggest::from_compact_bytes(
                        PersonalAutosuggestConfig {
                            max_entries,
                            min_count: 1,
                        },
                        &bytes,
                    ) {
                        let mut context = AutosuggestContext::new();
                        let mut out = Vec::new();
                        for id in [3, 4, 5, 3, 4, 6, 7] {
                            personal.observe_resolved_token_id(&mut context, Some(id), false);
                            personal.suggest_token_ids_into(context, 4, &mut out);
                        }
                        let mut text = Vec::new();
                        personal.observe_context_text_target(context, "নতুন");
                        personal.suggest_text_into(context, 4, &mut text);
                        personal.decay_counts();
                        let wrapped = personal
                            .entries
                            .iter()
                            .map(|entry| entry.last_seen)
                            .chain(personal.text_entries.iter().map(|entry| entry.last_seen))
                            .any(|last_seen| last_seen > personal.tick);
                        if wrapped {
                            continue;
                        }
                        let exported = personal.to_compact_bytes();
                        let again = PersonalAutosuggest::from_compact_bytes(
                            PersonalAutosuggestConfig {
                                max_entries: usize::MAX,
                                min_count: 1,
                            },
                            &exported,
                        )
                        .expect("own export must import");
                        assert_eq!(again.to_compact_bytes(), exported, "round trip");
                    }
                }
                exercise_lm(artifact, Some(&bytes));
            })
            .is_err()
            {
                failures.push((index, round, probe));
                if failures.len() > 3 {
                    break;
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} panics, first: snapshot {} round {} bytes {:?}",
        failures.len(),
        failures[0].0,
        failures[0].1,
        failures[0].2
    );
}

#[test]
fn real_artifact_never_offers_listed_words() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/data/autosuggest/models/ngram/autosuggest-ngram-c64.bin"
    );
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("skipped: {path} missing");
        return;
    };
    let lm = AutosuggestLm::from_bytes(bytes).unwrap();
    let mut offered = Vec::new();
    for id in 1..lm.vocab_size() as u32 {
        let mut context = AutosuggestContext::new();
        if id > 2 {
            context.push_token_id(Some(id));
        }
        let result = lm
            .suggest_for_context(context, AutosuggestOptions { max_candidates: 64 })
            .unwrap();
        let previous = if id > 2 {
            lm.token_text(id).unwrap()
        } else {
            ""
        };
        for candidate in result.candidates {
            if crate::safety::is_suppressed_after(previous, candidate.text) {
                offered.push((previous.to_string(), candidate.text.to_string()));
            }
        }
    }
    assert!(offered.is_empty(), "{offered:?}");
}

const LEGACY: [&str; 6] = ["<pad>", "<bos>", "<unk>", "আমি", "ভাত", "খাই"];

#[test]
fn legacy_prefix_import_keeps_habits_keyed_on_words_that_joined_the_vocab() {
    let legacy = AutosuggestLm::from_bytes(build_fixture(&LEGACY, &[(4, 100, 100)], &[])).unwrap();
    let mut tokens = LEGACY.to_vec();
    tokens.push("ব্রো");
    let extended = AutosuggestLm::from_bytes(build_cost_fixture_with_legacy_prefixes(
        &tokens,
        &[(4, 100, 2000)],
        &[],
        &[(LEGACY.len() as u32, legacy.vocab_fingerprint())],
    ))
    .unwrap();

    let mut old = session_for(&legacy, 64, 1);
    for _ in 0..3 {
        old.clear_context();
        old.commit_token("ব্রো").unwrap();
        old.commit_token("খাই").unwrap();
    }
    // A stronger habit elsewhere, so only the ব্রো context can put খাই first.
    for _ in 0..6 {
        old.clear_context();
        old.commit_token("আমি").unwrap();
        old.commit_token("ভাত").unwrap();
    }
    old.clear_context();
    old.commit_token("ব্রো").unwrap();
    old.suggest().unwrap();
    assert_eq!(old.candidates()[0].text, "খাই");
    let mut snapshot = Vec::new();
    old.write_personal_snapshot_into(&mut snapshot);

    let mut new = session_for(&extended, 64, 1);
    new.import_personal_snapshot(&snapshot).unwrap();
    new.clear_context();
    new.commit_token("ব্রো").unwrap();
    new.suggest().unwrap();
    let texts = new
        .candidates()
        .iter()
        .filter(|candidate| candidate.source == AutosuggestSource::Personal)
        .map(|candidate| candidate.text)
        .collect::<Vec<_>>();
    assert_eq!(
        texts.first(),
        Some(&"খাই"),
        "habit lost after migration: {texts:?}"
    );
}

/// The safety list limits what is offered, never what is typed: a listed word
/// the user commits is learned like any other word, keeps its place in the
/// context, and still leads to the next words learned after it.
#[test]
fn a_listed_word_the_user_types_is_learned_and_keeps_its_context() {
    let lm = small_lm(&["<pad>", "<bos>", "<unk>", "আমি", "ভাত", "খাই"]);
    let listed = "খানকি";
    assert!(crate::safety::is_suppressed(listed));
    let mut session = session_for(&lm, 64, 1);
    for _ in 0..3 {
        session.clear_context();
        assert!(session.commit_token(listed).unwrap(), "not learned");
        session.commit_token("ভাত").unwrap();
    }
    assert!(session.personal().text_len() > 0);

    session.clear_context();
    session.commit_token(listed).unwrap();
    session.suggest().unwrap();
    assert_eq!(session.candidates()[0].text, "ভাত");

    // It round-trips through a snapshot, and is still never offered.
    let mut snapshot = Vec::new();
    session.write_personal_snapshot_into(&mut snapshot);
    session.import_personal_snapshot(&snapshot).unwrap();
    session.clear_context();
    session.suggest_personal_text();
    let offered = session
        .personal_text_suggestions()
        .iter()
        .filter_map(|s| session.personal_text_suggestion_text(*s))
        .collect::<Vec<_>>();
    assert!(!offered.contains(&listed), "{offered:?}");
}
