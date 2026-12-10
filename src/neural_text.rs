//! Text to the words obadh-lm sees, exactly as its training corpus was made.
//!
//! Training text was split into sentences at `।`, `!`, `?`, line breaks and a full stop that is
//! not between two digits; each sentence was NFC-normalized, zero-width joiners were deleted, and
//! every character outside the Bangla block (U+0980 to U+09FF) separated words. Latin text,
//! punctuation, emoji and the danda therefore never reach the model; Bangla digits do.
//!
//! Anything that asks the model about text must go through this module, or the model sees words
//! in a form it never learned (the transliterator writes র + ZWJ + ্ + য for "rZ", for example,
//! while every vocabulary word is joiner-free) and treats them as unknown.

use unicode_normalization::UnicodeNormalization;

const ZWNJ: char = '\u{200C}';
const ZWJ: char = '\u{200D}';

fn is_bangla(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}

/// The model form of one word: NFC, joiners removed. `None` when anything other than Bangla is
/// left, because such a string is not one model word.
pub fn model_word(word: &str) -> Option<String> {
    let w: String = word.nfc().filter(|&c| c != ZWNJ && c != ZWJ).collect();
    (!w.is_empty() && w.chars().all(is_bangla)).then_some(w)
}

/// The words of one sentence in model form (training's `words()`).
pub fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.nfc() {
        if c == ZWNJ || c == ZWJ {
            continue;
        }
        if is_bangla(c) {
            cur.push(c);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Unicode decimal digits (category Nd), as Python's `\d` matches them in the training splitter.
/// Generated from Python 3.12.12 (Unicode 15.0.0).
const DECIMAL_DIGITS: &[(char, char)] = &[
    ('\u{30}', '\u{39}'),
    ('\u{660}', '\u{669}'),
    ('\u{6F0}', '\u{6F9}'),
    ('\u{7C0}', '\u{7C9}'),
    ('\u{966}', '\u{96F}'),
    ('\u{9E6}', '\u{9EF}'),
    ('\u{A66}', '\u{A6F}'),
    ('\u{AE6}', '\u{AEF}'),
    ('\u{B66}', '\u{B6F}'),
    ('\u{BE6}', '\u{BEF}'),
    ('\u{C66}', '\u{C6F}'),
    ('\u{CE6}', '\u{CEF}'),
    ('\u{D66}', '\u{D6F}'),
    ('\u{DE6}', '\u{DEF}'),
    ('\u{E50}', '\u{E59}'),
    ('\u{ED0}', '\u{ED9}'),
    ('\u{F20}', '\u{F29}'),
    ('\u{1040}', '\u{1049}'),
    ('\u{1090}', '\u{1099}'),
    ('\u{17E0}', '\u{17E9}'),
    ('\u{1810}', '\u{1819}'),
    ('\u{1946}', '\u{194F}'),
    ('\u{19D0}', '\u{19D9}'),
    ('\u{1A80}', '\u{1A89}'),
    ('\u{1A90}', '\u{1A99}'),
    ('\u{1B50}', '\u{1B59}'),
    ('\u{1BB0}', '\u{1BB9}'),
    ('\u{1C40}', '\u{1C49}'),
    ('\u{1C50}', '\u{1C59}'),
    ('\u{A620}', '\u{A629}'),
    ('\u{A8D0}', '\u{A8D9}'),
    ('\u{A900}', '\u{A909}'),
    ('\u{A9D0}', '\u{A9D9}'),
    ('\u{A9F0}', '\u{A9F9}'),
    ('\u{AA50}', '\u{AA59}'),
    ('\u{ABF0}', '\u{ABF9}'),
    ('\u{FF10}', '\u{FF19}'),
    ('\u{104A0}', '\u{104A9}'),
    ('\u{10D30}', '\u{10D39}'),
    ('\u{11066}', '\u{1106F}'),
    ('\u{110F0}', '\u{110F9}'),
    ('\u{11136}', '\u{1113F}'),
    ('\u{111D0}', '\u{111D9}'),
    ('\u{112F0}', '\u{112F9}'),
    ('\u{11450}', '\u{11459}'),
    ('\u{114D0}', '\u{114D9}'),
    ('\u{11650}', '\u{11659}'),
    ('\u{116C0}', '\u{116C9}'),
    ('\u{11730}', '\u{11739}'),
    ('\u{118E0}', '\u{118E9}'),
    ('\u{11950}', '\u{11959}'),
    ('\u{11C50}', '\u{11C59}'),
    ('\u{11D50}', '\u{11D59}'),
    ('\u{11DA0}', '\u{11DA9}'),
    ('\u{11F50}', '\u{11F59}'),
    ('\u{16A60}', '\u{16A69}'),
    ('\u{16AC0}', '\u{16AC9}'),
    ('\u{16B50}', '\u{16B59}'),
    ('\u{1D7CE}', '\u{1D7FF}'),
    ('\u{1E140}', '\u{1E149}'),
    ('\u{1E2F0}', '\u{1E2F9}'),
    ('\u{1E4F0}', '\u{1E4F9}'),
    ('\u{1E950}', '\u{1E959}'),
    ('\u{1FBF0}', '\u{1FBF9}'),
];

fn is_decimal_digit(c: char) -> bool {
    DECIMAL_DIGITS
        .binary_search_by(|&(lo, hi)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Whether `c` at index `i` of `chars` ends a sentence.
pub(crate) fn is_boundary(chars: &[char], i: usize) -> bool {
    match chars[i] {
        '।' | '!' | '?' | '\r' | '\n' => true,
        '.' => {
            let digit = |j: Option<usize>| {
                j.and_then(|j| chars.get(j))
                    .is_some_and(|c| is_decimal_digit(*c))
            };
            !digit(i.checked_sub(1)) && !digit(Some(i + 1))
        }
        _ => false,
    }
}

/// Sentences of `text` (split as training was), each as its model words. Sentences with no Bangla
/// word are dropped, as in training.
pub fn sentences(text: &str) -> Vec<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0;
    for i in 0..chars.len() {
        if is_boundary(&chars, i) {
            let w = words(&chars[start..i].iter().collect::<String>());
            if !w.is_empty() {
                out.push(w);
            }
            start = i + 1;
        }
    }
    let w = words(&chars[start..].iter().collect::<String>());
    if !w.is_empty() {
        out.push(w);
    }
    out
}

/// The words of the current sentence of `committed` (the committed text before the cursor, without
/// any composition in progress), oldest first, in model form. The sentence starts after the last
/// sentence boundary; text that ends at a boundary gives no words.
///
/// The host passes the composition (the Roman letters being typed) separately, so nothing here
/// guesses which trailing letters are still being typed.
pub fn sentence_context(committed: &str) -> Vec<String> {
    let chars: Vec<char> = committed.chars().collect();
    let start = (0..chars.len())
        .rev()
        .find(|&i| is_boundary(&chars, i))
        .map_or(0, |i| i + 1);
    words(&chars[start..].iter().collect::<String>())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random mixed strings split by the training code (Python) and by this module must agree.
    #[test]
    fn parity_with_training_code() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/neural/text-parity.json"))
                .unwrap();
        let mut bad = Vec::new();
        for case in fixture["cases"].as_array().unwrap() {
            let text = case["text"].as_str().unwrap();
            let want_w: Vec<String> = serde_json::from_value(case["words"].clone()).unwrap();
            let want_s: Vec<Vec<String>> =
                serde_json::from_value(case["sentences"].clone()).unwrap();
            if words(text) != want_w || sentences(text) != want_s {
                bad.push(format!(
                    "{text:?}: words {:?} vs {want_w:?}; sentences {:?} vs {want_s:?}",
                    words(text),
                    sentences(text)
                ));
            }
        }
        assert!(
            bad.is_empty(),
            "{} mismatches, first: {}",
            bad.len(),
            bad.first().map_or("", |s| s.as_str())
        );
    }

    #[test]
    fn context_is_the_current_sentence_of_the_committed_text() {
        let c = |t: &str| sentence_context(t);
        assert_eq!(c(""), Vec::<String>::new());
        assert_eq!(c("আমি"), vec!["আমি"]);
        assert_eq!(c("আমি "), vec!["আমি"]);
        assert_eq!(c("আগে। আমি "), vec!["আমি"]);
        assert_eq!(c("আগে। "), Vec::<String>::new());
        assert_eq!(c("আগে।"), Vec::<String>::new());
        assert_eq!(c("আমি,"), vec!["আমি"]);
        assert_eq!(c("ok আমি hello "), vec!["আমি"]);
        assert_eq!(c("দাম ১.৫ টাকা "), vec!["দাম", "১", "৫", "টাকা"]);
        assert_eq!(c("শেষ.\nনতুন "), vec!["নতুন"]);
        assert_eq!(c("এটা র\u{200D}্যাব "), vec!["এটা", "র্যাব"]);
    }

    #[test]
    fn joiners_and_composition_match_training() {
        // র + ZWJ + ্ + য, as the transliterator writes "rZ", is the joiner-free vocabulary form.
        assert_eq!(words("র\u{200D}্যাব"), vec!["র্যাব"]);
        // ো written as its two parts composes; য় (a composition exclusion) stays decomposed.
        assert_eq!(words("ক\u{09C7}\u{09BE}ন"), vec!["কোন"]);
        assert_eq!(words("\u{09DF}"), vec!["\u{09AF}\u{09BC}"]);
        assert_eq!(model_word("ড\u{09BC}"), model_word("\u{09DC}"));
    }

    #[test]
    fn non_bangla_separates() {
        assert_eq!(
            words("ঢাকা-চট্টগ্রাম hello আমি😀তুমি ১২৩ 45"),
            vec!["ঢাকা", "চট্টগ্রাম", "আমি", "তুমি", "১২৩"]
        );
        assert_eq!(model_word("hello"), None);
        assert_eq!(model_word("আমি😀"), None);
        assert_eq!(model_word("\u{200D}"), None);
    }

    #[test]
    fn sentence_boundaries_match_training() {
        assert_eq!(
            sentences("আমি যাব। তুমি? সে! ১.৫ কেজি. নতুন\nলাইন"),
            vec![
                vec!["আমি", "যাব"],
                vec!["তুমি"],
                vec!["সে"],
                vec!["১", "৫", "কেজি"],
                vec!["নতুন"],
                vec!["লাইন"]
            ]
        );
    }
}
