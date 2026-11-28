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
