//! Words the suggestion layers never offer on their own.
//!
//! A listed word can still be typed: callers keep it when it is exactly the
//! deterministic output. Matching is exact on whole NFC words, never by prefix,
//! because prefixes of slurs are ordinary words (চোদ্দ, গুদাম). The data and its
//! sources are in `data/safety/`.

mod table;

/// Whether `word` must not be offered as a completion, correction or next word.
pub fn is_suppressed(word: &str) -> bool {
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
    is_suppressed(next)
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
    fn bigrams_suppress_an_ordinary_word_only_after_its_context() {
        assert!(is_suppressed_after("কুত্তার", "বাচ্চা"));
        assert!(!is_suppressed_after("আমার", "বাচ্চা"));
    }
}
