use super::*;

fn accepted(text: &str) -> bool {
    validate_open_vocab_text(text, 0.0, AutosuggestOpenVocabPolicy::default()).accepted
}

#[test]
fn open_vocab_rejects_listed_word_split_by_a_joiner() {
    assert!(crate::safety::is_suppressed("খানকি"));
    assert!(!accepted("খানকি"));
    // ZWNJ and ZWJ are invisible here; the word still reads as the listed one.
    assert!(!accepted("খান\u{200c}কি"), "ZWNJ variant accepted");
    assert!(!accepted("খান\u{200d}কি"), "ZWJ variant accepted");
}

#[test]
fn open_vocab_rejects_listed_word_in_non_nfc_spelling() {
    let listed = "কুত্তা\u{09AF}\u{09BC}";
    assert!(crate::safety::is_suppressed(listed));
    assert!(!accepted(listed));
    assert!(!accepted("কুত্তা\u{09DF}"), "precomposed U+09DF accepted");
    assert!(crate::safety::is_suppressed("চোদনা"));
    assert!(
        !accepted("চ\u{09C7}\u{09BE}দনা"),
        "split o-kar (U+09C7 U+09BE) accepted"
    );
}
