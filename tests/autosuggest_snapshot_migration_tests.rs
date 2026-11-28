//! Personal snapshots learned on the previous (V3) c64 artifact must import into
//! the V4 c64 artifact, whose vocabulary only appends words.
//!
//! Needs the real artifacts, so it is ignored by default:
//!
//! ```bash
//! OBADH_LEGACY_NGRAM=data/autosuggest/models/ngram/autosuggest-ngram.bin \
//! OBADH_NGRAM=data/autosuggest/models/ngram/autosuggest-ngram-c64.bin \
//!   cargo test --test autosuggest_snapshot_migration_tests -- --ignored
//! ```
#![cfg(not(target_arch = "wasm32"))]

use obadh_engine::{
    AutosuggestLm, AutosuggestOptions, AutosuggestSession, AutosuggestSource,
    PersonalAutosuggestConfig,
};

fn session<'lm>(lm: &'lm AutosuggestLm<memmap2::Mmap>) -> AutosuggestSession<'lm, memmap2::Mmap> {
    AutosuggestSession::with_personal_config(
        lm,
        PersonalAutosuggestConfig {
            max_entries: 64,
            min_count: 1,
        },
        AutosuggestOptions { max_candidates: 8 },
    )
}

#[test]
#[ignore = "needs OBADH_LEGACY_NGRAM and OBADH_NGRAM"]
fn snapshot_from_the_shipped_v3_artifact_keeps_its_learned_words_in_v4() {
    let legacy = AutosuggestLm::from_path(std::env::var("OBADH_LEGACY_NGRAM").unwrap()).unwrap();
    let current = AutosuggestLm::from_path(std::env::var("OBADH_NGRAM").unwrap()).unwrap();
    assert!(current
        .legacy_vocab_prefixes()
        .iter()
        .any(|prefix| prefix.vocab_fingerprint == legacy.vocab_fingerprint()));

    // An unusual in-vocab continuation, a word V4 added to its vocab (আছো) and
    // a word neither knows; the last two are personal text in the V3 snapshot.
    let mut learner = session(&legacy);
    for _ in 0..3 {
        for word in ["সমুদ্রে", "আছো", "ঝুমঝুমি"] {
            learner.clear_context();
            learner.commit_token("আমি").unwrap();
            learner.commit_token("গেলাম").unwrap();
            learner.commit_token(word).unwrap();
        }
    }
    let mut snapshot = Vec::new();
    learner.write_personal_snapshot_into(&mut snapshot);

    let mut session = session(&current);
    session.import_personal_snapshot(&snapshot).unwrap();
    session.clear_context();
    session.commit_token("আমি").unwrap();
    session.commit_token("গেলাম").unwrap();
    session.suggest().unwrap();
    // আছো was personal text in V3. V4 has it in the vocab, so the import
    // adopts it as an ordinary learned word.
    for word in ["সমুদ্রে", "আছো"] {
        assert!(
            session
                .candidates()
                .iter()
                .any(|c| c.text == word && c.source == AutosuggestSource::Personal),
            "{word} is not a learned candidate"
        );
    }
    session.suggest_personal_text();
    let learned_text = session
        .personal_text_suggestions()
        .iter()
        .filter_map(|s| session.personal_text_suggestion_text(*s))
        .collect::<Vec<_>>();
    assert_eq!(learned_text, ["ঝুমঝুমি"]);

    // Exports carry the V4 fingerprint and round-trip; V3 cannot read them.
    let mut exported = Vec::new();
    session.write_personal_snapshot_into(&mut exported);
    session.import_personal_snapshot(&exported).unwrap();
    assert!(self::session(&legacy)
        .import_personal_snapshot(&exported)
        .is_err());

    // A snapshot from neither vocabulary is still rejected.
    let mut foreign = snapshot.clone();
    foreign[28..32].copy_from_slice(&0x1234_5678_u32.to_le_bytes());
    assert!(session.import_personal_snapshot(&foreign).is_err());
}
