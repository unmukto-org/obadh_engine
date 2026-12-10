//! Exact ASCII emoticon alternatives, independent of the spelling lexicon.

use super::{FstCandidate, FstCandidateSource, FstSuggestResult};

mod table;
use table::{EMOTICON_RULES, MAX_EMOTICON_LEN};

/// Look up a complete, case-sensitive ASCII emoticon without allocating.
///
/// No trimming, substring matching, or fuzzy repair is performed. The caller
/// must supply the intact active input before splitting punctuation.
pub fn emoticon_emoji(input: &str) -> Option<&'static str> {
    // Every alias is short ASCII; reject ordinary words and larger input early.
    if input.len() > MAX_EMOTICON_LEN || !input.is_ascii() {
        return None;
    }
    EMOTICON_RULES
        .binary_search_by(|&(alias, _)| alias.cmp(input))
        .ok()
        .map(|index| EMOTICON_RULES[index].1)
}

/// What the smiley table says about a token typed whole: its emoji when it is a smiley, and
/// whether a longer smiley starts with it. A token can be both: `:-` is a smiley and starts `:-)`;
/// `:` alone is no smiley but starts many.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smiley {
    pub emoji: Option<&'static str>,
    pub longer: bool,
}

/// Every (alias, emoji) pair, sorted by alias.
pub fn emoticon_rules() -> &'static [(&'static str, &'static str)] {
    EMOTICON_RULES
}

/// Probe mode: a Bangla digit (০ to ৯) also matches the ASCII digit in its place.
pub const SMILEY_BANGLA_DIGITS: u32 = 1;

fn is_bangla_digit(c: char) -> bool {
    ('\u{09E6}'..='\u{09EF}').contains(&c)
}

/// The smiley probe (design emoji-1.0, section 2): exact and case-sensitive, with no trimming,
/// substring matching or repair. `mode` is 0 or [`SMILEY_BANGLA_DIGITS`]; empty keys are neither
/// a smiley nor the start of one.
pub fn smiley(keys: &str, mode: u32) -> Smiley {
    let neither = Smiley {
        emoji: None,
        longer: false,
    };
    // A Bangla digit is three bytes and stands for one ASCII byte: anything longer is no smiley,
    // and is refused before any folding.
    if keys.len() > 3 * MAX_EMOTICON_LEN {
        return neither;
    }
    let folded: String;
    let input = if mode & SMILEY_BANGLA_DIGITS != 0 && keys.chars().any(is_bangla_digit) {
        folded = keys
            .chars()
            .map(|c| {
                if is_bangla_digit(c) {
                    char::from(b'0' + (u32::from(c) - 0x09E6) as u8)
                } else {
                    c
                }
            })
            .collect();
        folded.as_str()
    } else {
        keys
    };
    if input.is_empty() || input.len() > MAX_EMOTICON_LEN || !input.is_ascii() {
        return neither;
    }
    // Every alias that starts with `input` sorts directly after it.
    let at = EMOTICON_RULES.partition_point(|&(alias, _)| alias < input);
    let emoji = EMOTICON_RULES
        .get(at)
        .filter(|&&(alias, _)| alias == input)
        .map(|&(_, emoji)| emoji);
    let next = at + usize::from(emoji.is_some());
    let longer = EMOTICON_RULES
        .get(next)
        .is_some_and(|&(alias, _)| alias.starts_with(input));
    Smiley { emoji, longer }
}

/// Return an emoji alternative with a literal baseline for recognized input.
///
/// This channel bypasses dictionary ranking. Its score and frequency are zero;
/// neither expresses spelling confidence. Compose callers must put `baseline`
/// first and never silently replace it unless the client opts into conversion.
/// Unrecognized input returns `None`, allowing normal word correction to run.
pub fn emoticon_suggestions(input: &str, limit: usize) -> Option<FstSuggestResult> {
    let emoji = emoticon_emoji(input)?;
    let candidates = if limit == 0 {
        Vec::new()
    } else {
        vec![FstCandidate {
            confidence: None,
            text: emoji.to_owned(),
            source: FstCandidateSource::EmoticonExact,
            edit_cost: 0,
            frequency: 0,
            score: 0,
            roman_repair: None,
            roman_repair_kind: None,
            roman_repair_cost: None,
        }]
    };
    Some(FstSuggestResult {
        baseline: input.to_owned(),
        exact_frequency: None,
        max_distance: 0,
        max_edit_cost: None,
        candidate_count: 1,
        returned_candidates: candidates.len(),
        truncated: candidates.is_empty(),
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_matches_the_pinned_source_and_is_sorted_unique() {
        let groups: serde_json::Value =
            serde_json::from_str(include_str!("../../data/emoticons/emoticons.json")).unwrap();
        let mut count = 0;
        for group in groups.as_array().unwrap() {
            for alias in group["emoticons"].as_array().unwrap() {
                assert_eq!(
                    emoticon_emoji(alias.as_str().unwrap()),
                    group["emoji"].as_str()
                );
                count += 1;
            }
        }
        assert_eq!(count, EMOTICON_RULES.len());
        assert!(EMOTICON_RULES.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }

    #[test]
    fn both_styles_and_literal_baselines_are_preserved() {
        for (input, emoji) in [(":)", "😃"), (":-)", "😃"), (":D", "😄"), (":-D", "😄")] {
            let result = emoticon_suggestions(input, 2).unwrap();
            assert_eq!(result.baseline, input);
            assert_eq!(result.candidates.len(), 1);
            let candidate = &result.candidates[0];
            assert_eq!(candidate.text, emoji);
            assert_eq!(candidate.source, FstCandidateSource::EmoticonExact);
            assert_eq!(candidate.frequency, 0);
            assert!(candidate.roman_repair.is_none());
        }
    }

    #[test]
    fn only_complete_exact_aliases_are_recognized() {
        for input in [
            "",
            ":",
            ":--",
            ":dd",
            "hi:)",
            " :) ",
            "http://a",
            "😃",
            "বাংলা",
            ":):)",
        ] {
            assert!(emoticon_suggestions(input, 2).is_none(), "{input}");
        }
        let result = emoticon_suggestions(":D", 0).unwrap();
        assert!(result.candidates.is_empty());
        assert_eq!(result.candidate_count, 1);
        assert!(result.truncated);
    }

    /// The probe's answer by brute force over the whole table.
    fn expected(input: &str) -> Smiley {
        Smiley {
            emoji: EMOTICON_RULES
                .iter()
                .find(|&&(alias, _)| alias == input)
                .map(|&(_, emoji)| emoji),
            longer: !input.is_empty()
                && EMOTICON_RULES
                    .iter()
                    .any(|&(alias, _)| alias.len() > input.len() && alias.starts_with(input)),
        }
    }

    fn to_bangla_digits(s: &str) -> String {
        s.chars()
            .map(|c| match c.to_digit(10) {
                Some(d) => char::from_u32(0x09E6 + d).unwrap(),
                None => c,
            })
            .collect()
    }

    #[test]
    fn the_probe_answers_every_alias_and_every_proper_prefix_in_both_modes() {
        let mut inputs: Vec<&str> = Vec::new();
        for &(alias, _) in EMOTICON_RULES {
            for end in 1..=alias.len() {
                inputs.push(&alias[..end]);
            }
        }
        for input in inputs {
            let want = expected(input);
            assert_eq!(smiley(input, 0), want, "{input}");
            assert_eq!(smiley(input, SMILEY_BANGLA_DIGITS), want, "{input}");
            let bangla = to_bangla_digits(input);
            if bangla != input {
                assert_eq!(smiley(&bangla, SMILEY_BANGLA_DIGITS), want, "{bangla}");
                assert_eq!(smiley(&bangla, 0), expected(""), "{bangla} strict");
            }
        }
    }

    #[test]
    fn a_token_can_be_a_smiley_and_start_a_longer_one() {
        assert_eq!(
            smiley(":-", 0),
            Smiley {
                emoji: Some(
                    EMOTICON_RULES[EMOTICON_RULES.binary_search_by(|r| r.0.cmp(":-")).unwrap()].1
                ),
                longer: true
            }
        );
        assert_eq!(
            smiley(":", 0),
            Smiley {
                emoji: None,
                longer: true
            }
        );
        assert_eq!(
            smiley(":)", 0),
            Smiley {
                emoji: Some("😃"),
                longer: false
            }
        );
    }

    #[test]
    fn a_completed_smiley_does_not_hold_a_continuation_open() {
        // `:)` is complete, and nothing continues it: the next key ends the smiley.
        for next in [":)a", ":))", ":)-", ":) "] {
            assert_eq!(smiley(next, 0), expected(""), "{next}");
        }
    }

    #[test]
    fn bangla_digits_need_the_mode() {
        assert_eq!(smiley("<৩", 0), expected(""));
        assert_eq!(smiley("<৩", SMILEY_BANGLA_DIGITS), smiley("<3", 0));
        assert_eq!(smiley("<৩", SMILEY_BANGLA_DIGITS).emoji, Some("❤️"));
        // A digit alone reports what the table says; the app keeps its numeral path.
        assert_eq!(smiley("৮", SMILEY_BANGLA_DIGITS), smiley("8", 0));
        assert!(smiley("8", 0).longer);
    }

    #[test]
    fn the_probe_rejects_everything_else() {
        for input in [
            "",
            " :)",
            ":) ",
            "hi:)",
            ":):)",
            "😃",
            "বাংলা",
            "http://a",
            ":-))))",
            "৩",
            "x:৩",
        ] {
            assert_eq!(smiley(input, SMILEY_BANGLA_DIGITS), expected(""), "{input}");
        }
        // Other Bangla characters are never folded.
        assert_eq!(smiley(":ক", SMILEY_BANGLA_DIGITS), expected(""));
    }
}
