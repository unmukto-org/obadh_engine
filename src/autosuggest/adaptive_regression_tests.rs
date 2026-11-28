//! Regression tests from the post-0.10 audit of the session and the personal
//! overlay.

use super::*;
use crate::autosuggest::artifact::test_support::build_fixture;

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
