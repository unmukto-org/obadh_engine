//! Words the suggestion layers never offer on their own.
//!
//! A listed word can still be typed: callers keep it when it is exactly the
//! deterministic output. Matching is exact on whole NFC words, never by prefix,
//! because prefixes of slurs are ordinary words (চোদ্দ, গুদাম). The data and its
//! sources are in `data/safety/`.

mod table;

use std::borrow::Cow;

/// `word` in the spelling the engine, the lexicon and this list use: NFC.
///
/// Bengali needs five rules. ড় ঢ় য় as single code points decompose to the
/// letter plus nukta (they are excluded from composition), and a vowel sign
/// typed as two parts (ে + া, ে + ৗ) composes to ো or ৌ. Text the engine
/// produced is already in this form; text from another keyboard, a paste or
/// dictation may not be. Borrows when nothing changes.
pub fn canonical_word(word: &str) -> Cow<'_, str> {
    let needs_work = word
        .chars()
        .any(|ch| matches!(ch, '\u{09DC}' | '\u{09DD}' | '\u{09DF}' | '\u{09C7}'));
    if !needs_work {
        return Cow::Borrowed(word);
    }
    let mut out = String::with_capacity(word.len() + 3);
    let mut chars = word.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\u{09DC}' => out.push_str("\u{09A1}\u{09BC}"),
            '\u{09DD}' => out.push_str("\u{09A2}\u{09BC}"),
            '\u{09DF}' => out.push_str("\u{09AF}\u{09BC}"),
            '\u{09C7}' => match chars.peek() {
                Some('\u{09BE}') => {
                    chars.next();
                    out.push('\u{09CB}');
                }
                Some('\u{09D7}') => {
                    chars.next();
                    out.push('\u{09CC}');
                }
                _ => out.push(ch),
            },
            _ => out.push(ch),
        }
    }
    Cow::Owned(out)
}

/// The form list lookups compare: canonical, with ZWNJ and ZWJ removed, since
/// a joiner inside a listed word does not make it another word.
fn lookup_form(word: &str) -> Cow<'_, str> {
    let canonical = canonical_word(word);
    if !canonical.contains(['\u{200C}', '\u{200D}']) {
        return canonical;
    }
    Cow::Owned(
        canonical
            .chars()
            .filter(|ch| !matches!(ch, '\u{200C}' | '\u{200D}'))
            .collect(),
    )
}

/// Whether `word` must not be offered as a completion, correction or next word.
pub fn is_suppressed(word: &str) -> bool {
    is_listed(&lookup_form(word))
}

fn is_listed(word: &str) -> bool {
    table::WORDS
        .binary_search_by(|probe| probe.as_bytes().cmp(word.as_bytes()))
        .is_ok()
}

/// Every listed word, for layers that resolve the list to their own IDs once.
pub(crate) fn suppressed_words() -> &'static [&'static str] {
    &table::WORDS
}

/// Every `(context, next)` pair suppressed only after its context word.
pub(crate) fn suppressed_bigrams() -> &'static [(&'static str, &'static str)] {
    &table::BIGRAMS
}

/// Whether `next` must not be offered as the word after `context`.
pub fn is_suppressed_after(context: &str, next: &str) -> bool {
    let (context, next) = (lookup_form(context), lookup_form(next));
    let (context, next) = (context.as_ref(), next.as_ref());
    is_listed(next)
        || table::BIGRAMS
            .binary_search_by(|(c, n)| {
                c.as_bytes()
                    .cmp(context.as_bytes())
                    .then_with(|| n.as_bytes().cmp(next.as_bytes()))
            })
            .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_are_sorted_for_binary_search() {
        assert!(table::WORDS
            .windows(2)
            .all(|w| w[0].as_bytes() < w[1].as_bytes()));
        assert!(table::BIGRAMS.windows(2).all(
            |p| (p[0].0.as_bytes(), p[0].1.as_bytes()) < (p[1].0.as_bytes(), p[1].1.as_bytes())
        ));
    }

    #[test]
    fn listed_words_match_whole_words_only() {
        assert!(is_suppressed("খানকি"));
        assert!(!is_suppressed("চোদ্দ"), "fourteen shares a prefix");
        assert!(!is_suppressed("গুদাম"), "warehouse shares a prefix");
        assert!(!is_suppressed("মানুষ"));
    }

    #[test]
    fn other_spellings_of_a_listed_word_are_listed_too() {
        // The list stores NFC. Text from other keyboards, paste or dictation
        // may carry the precomposed nukta letters, a two-part o-kar, or a
        // joiner inside the word.
        assert!(is_suppressed("কুত্তা\u{09AF}\u{09BC}"));
        assert!(is_suppressed("কুত্তা\u{09DF}"));
        assert!(is_suppressed("চোদনা"));
        assert!(is_suppressed("চ\u{09C7}\u{09BE}দনা"));
        assert!(is_suppressed("খান\u{200C}কি"));
        assert!(is_suppressed("খান\u{200D}কি"));
        assert!(is_suppressed_after("কুত্তা\u{200C}র", "বাচ্চা"));
        assert!(!is_suppressed("গুদা\u{200C}ম"));
    }

    #[test]
    fn canonical_word_is_bengali_nfc() {
        assert_eq!(canonical_word("হ\u{09DF}"), "হ\u{09AF}\u{09BC}");
        assert_eq!(canonical_word("ব\u{09DC}"), "ব\u{09A1}\u{09BC}");
        assert_eq!(canonical_word("আষা\u{09DD}"), "আষা\u{09A2}\u{09BC}");
        assert_eq!(canonical_word("ক\u{09C7}\u{09BE}ন"), "ক\u{09CB}ন");
        assert_eq!(canonical_word("ব\u{09C7}\u{09D7}"), "ব\u{09CC}");
        assert_eq!(canonical_word("কে"), "কে");
        // Joiners are part of the spelling and stay.
        assert_eq!(canonical_word("র\u{200D}্য"), "র\u{200D}্য");
        assert!(matches!(
            canonical_word("আমি"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn bigrams_suppress_an_ordinary_word_only_after_its_context() {
        assert!(is_suppressed_after("কুত্তার", "বাচ্চা"));
        assert!(!is_suppressed_after("আমার", "বাচ্চা"));
    }
}
