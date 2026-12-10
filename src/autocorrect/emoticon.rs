//! ASCII smileys: the smiley probe over an exact table, independent of the spelling lexicon.

mod table;
use table::{EMOTICON_RULES, MAX_EMOTICON_LEN};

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
                    smiley(alias.as_str().unwrap(), 0).emoji,
                    group["emoji"].as_str()
                );
                count += 1;
            }
        }
        assert_eq!(count, EMOTICON_RULES.len());
        assert!(EMOTICON_RULES.windows(2).all(|pair| pair[0].0 < pair[1].0));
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
