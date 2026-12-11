//! Emoji for a typed Bangla word or phrase: the `bn_emoji.bin` file and its lookup (design
//! emoji-1.0, section 3).
//!
//! Layout (`OBEMOJIBN1`, little-endian): a 30-byte header (the magic `OBEMOJIBN1`, the layout
//! version 1 as u16, the Unicode emoji version times 100 as u16, then as u32 the record count, the
//! offset of the records, the offset of the string blob and its length); one 8-byte record per
//! key (the offsets of the key and its value in the blob), sorted by the key's UTF-8 bytes; then
//! the blob of NUL-terminated strings, which records may share. A key is a word, or a phrase of up
//! to [`MAX_PHRASE_WORDS`] words joined by single spaces, in [`normalize`]d form; a value is one to
//! three emoji joined by U+001F, best first.
//!
//! [`WordEmoji::parse`] checks the whole file once, so a lookup can trust every offset.

use std::borrow::Cow;

use unicode_normalization::char::is_combining_mark;
use unicode_normalization::{is_nfc, UnicodeNormalization};

use crate::generator::Bytes;

pub const MAGIC: &[u8; 10] = b"OBEMOJIBN1";
pub const LAYOUT_VERSION: u16 = 1;
pub const HEADER_LEN: usize = 30;
const RECORD_LEN: usize = 8;
/// The most emoji a key maps to.
pub const MAX_EMOJI: usize = 3;
/// The most words a key holds: a word, or a phrase of two or three.
pub const MAX_PHRASE_WORDS: usize = 3;
/// The longest emoji, in UTF-8 bytes: the C ABI writes each length as one byte.
pub const MAX_EMOJI_BYTES: usize = 255;
/// The most text a phrase lookup reads: the last 4,096 bytes, the bound of the committed text.
pub const MAX_TEXT_BYTES: usize = 4096;
const SEPARATOR: char = '\u{1F}';

/// Why a file is not a word emoji file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WordEmojiError {
    /// Too short, another magic or another layout version.
    Header,
    /// Records or blob outside the file, or the parts not laid out end to end.
    Bounds,
    /// A record pointing outside the blob or at a string with no terminator.
    Offset,
    /// A string that is not UTF-8.
    Utf8,
    /// A key that is empty, not normalized, not one to [`MAX_PHRASE_WORDS`] Bangla words joined
    /// by single spaces, or not after the key before it.
    Key,
    /// A value with no emoji, an empty one, a repeated one, more than [`MAX_EMOJI`] or one too
    /// long.
    Value,
}

impl std::fmt::Display for WordEmojiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Header => "not a word emoji file",
            Self::Bounds => "word emoji file sections out of bounds",
            Self::Offset => "word emoji record points outside its strings",
            Self::Utf8 => "word emoji string is not UTF-8",
            Self::Key => {
                "word emoji keys are not normalized Bangla words or phrases, sorted and unique"
            }
            Self::Value => "word emoji value is not one to three distinct emoji",
        })
    }
}

impl std::error::Error for WordEmojiError {}

fn is_joiner(c: char) -> bool {
    c == '\u{200C}' || c == '\u{200D}'
}

/// The variation selectors and the keycap mark: they belong to the emoji before them (❤️, 1️⃣),
/// so they delimit like it rather than start a run.
fn is_emoji_extender(c: char) -> bool {
    matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{20E3}' | '\u{E0100}'..='\u{E01EF}')
}

/// A character of a run: a letter, a digit, a combining mark or a joiner. White space separates
/// runs; every other character (punctuation, symbols, emoji with their extenders) is a delimiter.
fn is_run_char(c: char) -> bool {
    !is_emoji_extender(c) && (c.is_alphanumeric() || is_combining_mark(c) || is_joiner(c))
}

/// White space that ends a line: no phrase reaches back across one.
fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\u{0B}' | '\u{0C}' | '\r' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

fn is_bangla(c: char) -> bool {
    ('\u{0980}'..='\u{09FF}').contains(&c)
}

fn is_bangla_letter(c: char) -> bool {
    is_bangla(c) && c.is_alphabetic() && !is_combining_mark(c)
}

/// A normalized word the file can hold: a Bangla letter, then Bangla letters and combining marks.
/// Digits, other scripts and joiners make a run that is not a word.
fn is_bangla_word(word: &str) -> bool {
    let mut chars = word.chars();
    chars.next().is_some_and(is_bangla_letter)
        && chars.all(|c| is_bangla_letter(c) || (is_bangla(c) && is_combining_mark(c)))
}

/// One to [`MAX_PHRASE_WORDS`] Bangla words, each joined to the next by a single space.
fn is_key_shape(key: &str) -> bool {
    let mut words = 0;
    for word in key.split(' ') {
        words += 1;
        if words > MAX_PHRASE_WORDS || !is_bangla_word(word) {
            return false;
        }
    }
    true
}

/// The emoji of a value, best first.
fn emoji_of(value: &str) -> impl Iterator<Item = &str> {
    value.split(SEPARATOR).filter(|e| !e.is_empty())
}

/// A word as the file's keys spell it: ZWJ and ZWNJ removed, NFC, the ends trimmed of white
/// space. A word already in that form comes back borrowed, with nothing allocated.
pub fn normalize(word: &str) -> Cow<'_, str> {
    let trimmed = word.trim();
    if !trimmed.contains(is_joiner) && is_nfc(trimmed) {
        return Cow::Borrowed(trimmed);
    }
    let composed: String = trimmed.chars().filter(|&c| !is_joiner(c)).nfc().collect();
    Cow::Owned(composed.trim().to_owned())
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize
}

/// The NUL-terminated string at `at` in `blob`.
fn c_str(blob: &[u8], at: usize) -> Option<&[u8]> {
    let rest = blob.get(at..)?;
    rest.iter().position(|&b| b == 0).map(|end| &rest[..end])
}

/// An opened, checked word emoji file.
pub struct WordEmoji {
    bytes: Bytes,
    count: usize,
    emoji_version: u16,
}

impl WordEmoji {
    /// Check the whole file: header, bounds, every offset, UTF-8, keys normalized, one to three
    /// Bangla words joined by single spaces and strictly increasing, and every value one to three
    /// distinct emoji.
    pub fn parse(bytes: Bytes) -> Result<Self, WordEmojiError> {
        let b = bytes.as_ref();
        if b.len() < HEADER_LEN || &b[..10] != MAGIC || u16_at(b, 10) != LAYOUT_VERSION {
            return Err(WordEmojiError::Header);
        }
        let emoji_version = u16_at(b, 12);
        let count = u32_at(b, 14);
        let records = u32_at(b, 18);
        let blob_at = u32_at(b, 22);
        let blob_len = u32_at(b, 26);
        let records_end = count
            .checked_mul(RECORD_LEN)
            .and_then(|n| n.checked_add(HEADER_LEN));
        if records != HEADER_LEN
            || records_end != Some(blob_at)
            || blob_at.checked_add(blob_len) != Some(b.len())
        {
            return Err(WordEmojiError::Bounds);
        }
        let blob = &b[blob_at..];
        let mut previous: Option<&[u8]> = None;
        for i in 0..count {
            let at = HEADER_LEN + i * RECORD_LEN;
            let key = c_str(blob, u32_at(b, at)).ok_or(WordEmojiError::Offset)?;
            let value = c_str(blob, u32_at(b, at + 4)).ok_or(WordEmojiError::Offset)?;
            let key_text = std::str::from_utf8(key).map_err(|_| WordEmojiError::Utf8)?;
            let value_text = std::str::from_utf8(value).map_err(|_| WordEmojiError::Utf8)?;
            if key.is_empty()
                || normalize(key_text) != key_text
                || !is_key_shape(key_text)
                || previous.is_some_and(|p| p >= key)
            {
                return Err(WordEmojiError::Key);
            }
            previous = Some(key);
            let mut seen: [&str; MAX_EMOJI] = [""; MAX_EMOJI];
            for (n, emoji) in value_text.split(SEPARATOR).enumerate() {
                if emoji.is_empty()
                    || emoji.len() > MAX_EMOJI_BYTES
                    || n >= MAX_EMOJI
                    || seen[..n].contains(&emoji)
                {
                    return Err(WordEmojiError::Value);
                }
                seen[n] = emoji;
            }
        }
        Ok(Self {
            bytes,
            count,
            emoji_version,
        })
    }

    /// Keys in the file.
    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The Unicode emoji version the file was built for, times 100 (1700 for Emoji 17.0).
    pub fn emoji_version(&self) -> u16 {
        self.emoji_version
    }

    fn record(&self, i: usize) -> (&[u8], &[u8]) {
        let b = self.bytes.as_ref();
        let blob = &b[HEADER_LEN + self.count * RECORD_LEN..];
        let at = HEADER_LEN + i * RECORD_LEN;
        // `parse` checked every offset and terminator.
        let key = c_str(blob, u32_at(b, at)).unwrap_or_default();
        let value = c_str(blob, u32_at(b, at + 4)).unwrap_or_default();
        (key, value)
    }

    /// The value of a key as the file spells it, by binary search.
    fn value(&self, key: &str) -> Option<&str> {
        let needle = key.as_bytes();
        let (mut lo, mut hi) = (0, self.count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let (key, value) = self.record(mid);
            match key.cmp(needle) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                // `parse` checked the value is UTF-8.
                std::cmp::Ordering::Equal => return std::str::from_utf8(value).ok(),
            }
        }
        None
    }

    /// The emoji for a key after [`normalize`], best first; none when the key has no entry.
    pub fn lookup<'a>(&'a self, key: &str) -> impl Iterator<Item = &'a str> + 'a {
        emoji_of(self.value(&normalize(key)).unwrap_or_default())
    }

    /// The emoji for the words that end `text` (design emoji-1.0, section 3). `text` ends where
    /// its last word ends: the text before the caret when the caret is not inside a word.
    ///
    /// The phrase is read backward from the end, over at most the last [`MAX_TEXT_BYTES`]. A run
    /// is a maximal sequence of letters, digits, combining marks and joiners. Horizontal white
    /// space separates the runs of a phrase and may follow the last one; a line break, a
    /// delimiter (punctuation, a symbol, an emoji), or a run that is not a Bangla word after
    /// [`normalize`] ends the phrase. A run cut by the start of the window is not read. Of the last
    /// [`MAX_PHRASE_WORDS`] words the longest key wins: the last three, then the last two, then the
    /// last word. The answer is the number of words the key covers (0 when none matched) and its
    /// emoji, best first. A single normalized word is looked up without allocating.
    pub fn lookup_phrase<'a>(&'a self, text: &str) -> (usize, impl Iterator<Item = &'a str> + 'a) {
        let mut start = text.len().saturating_sub(MAX_TEXT_BYTES);
        while !text.is_char_boundary(start) {
            start += 1;
        }
        let window = &text[start..];
        let clipped = text[..start].chars().next_back().is_some_and(is_run_char)
            && window.chars().next().is_some_and(is_run_char);
        // The words before the caret, last first.
        let mut words: [Cow<'_, str>; MAX_PHRASE_WORDS] = Default::default();
        let mut n = 0;
        let mut chars = window.char_indices().rev().peekable();
        while n < MAX_PHRASE_WORDS {
            while chars
                .next_if(|&(_, c)| c.is_whitespace() && !is_line_break(c))
                .is_some()
            {}
            let Some((at, c)) = chars.next_if(|&(_, c)| is_run_char(c)) else {
                break;
            };
            let end = at + c.len_utf8();
            let mut begin = at;
            while let Some((at, _)) = chars.next_if(|&(_, c)| is_run_char(c)) {
                begin = at;
            }
            if begin == 0 && clipped {
                break;
            }
            let word = normalize(&window[begin..end]);
            if !is_bangla_word(&word) {
                break;
            }
            words[n] = word;
            n += 1;
        }
        let mut key = String::new();
        for len in (1..=n).rev() {
            let value = if len == 1 {
                self.value(&words[0])
            } else {
                key.clear();
                for (i, word) in words[..len].iter().rev().enumerate() {
                    if i > 0 {
                        key.push(' ');
                    }
                    key.push_str(word);
                }
                self.value(&key)
            };
            if let Some(value) = value {
                return (len, emoji_of(value));
            }
        }
        (0, emoji_of(""))
    }
}

/// Lay out (word, emoji) pairs, in any order, as a file: the records sorted by key, each string
/// stored once, for Emoji 17.0. Nothing is checked here; [`WordEmoji::parse`] checks the result.
pub fn layout(entries: &[(&str, &[&str])]) -> Vec<u8> {
    let mut entries = entries.to_vec();
    entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    let mut blob = Vec::new();
    let mut at = std::collections::HashMap::new();
    let mut intern = |text: String| -> u32 {
        *at.entry(text).or_insert_with_key(|text: &String| {
            let offset = blob.len() as u32;
            blob.extend_from_slice(text.as_bytes());
            blob.push(0);
            offset
        })
    };
    let mut records = Vec::with_capacity(entries.len() * RECORD_LEN);
    for (key, emoji) in &entries {
        let k = intern((*key).to_owned());
        let v = intern(emoji.join("\u{1F}"));
        records.extend_from_slice(&k.to_le_bytes());
        records.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = Vec::with_capacity(HEADER_LEN + records.len() + blob.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&LAYOUT_VERSION.to_le_bytes());
    out.extend_from_slice(&1700u16.to_le_bytes());
    for v in [
        entries.len(),
        HEADER_LEN,
        HEADER_LEN + records.len(),
        blob.len(),
    ] {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
    out.extend_from_slice(&records);
    out.extend_from_slice(&blob);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(bytes: Vec<u8>) -> Result<WordEmoji, WordEmojiError> {
        WordEmoji::parse(Bytes::new(bytes))
    }

    fn emoji<'a>(m: &'a WordEmoji, word: &str) -> Vec<&'a str> {
        m.lookup(word).collect()
    }

    #[test]
    fn words_are_found_after_normalization() {
        let m = open(layout(&[
            ("রাগ", &["😠"]),
            ("ভালোবাসা", &["❤️"]),
            ("হাসি", &["😄", "😊", "😁"]),
            ("চোখ", &["👀"]),
        ]))
        .unwrap();
        assert_eq!(m.len(), 4);
        assert_eq!(m.emoji_version(), 1700);
        assert_eq!(emoji(&m, "রাগ"), ["😠"]);
        assert_eq!(emoji(&m, "হাসি"), ["😄", "😊", "😁"]);
        assert_eq!(emoji(&m, " রাগ\n"), ["😠"]);
        assert_eq!(emoji(&m, "রা\u{200D}গ"), ["😠"]);
        // ো decomposed (ে + া) is the same word.
        assert_eq!(emoji(&m, "ভালে\u{9BE}বাসা"), ["❤️"]);
        for miss in ["", " ", "রা", "রাগে", "\u{200C}", "rag", "😠"] {
            assert!(emoji(&m, miss).is_empty(), "{miss}");
        }
        // Every key is found, first to last.
        for word in ["চোখ", "ভালোবাসা", "রাগ", "হাসি"] {
            assert!(!emoji(&m, word).is_empty(), "{word}");
        }
    }

    fn phrase<'a>(m: &'a WordEmoji, text: &str) -> (usize, Vec<&'a str>) {
        let (words, list) = m.lookup_phrase(text);
        (words, list.collect())
    }

    #[test]
    fn the_longest_phrase_before_the_caret_wins() {
        let m = open(layout(&[
            ("শুভ", &["✨"]),
            ("কামনা", &["🙏"]),
            ("শুভ কামনা", &["🍀"]),
            ("শুভ জন্মদিন", &["🎂", "🎉"]),
            ("ভালো", &["👍"]),
            ("তোমাকে অনেক ভালো", &["🥰"]),
        ]))
        .unwrap();
        // The phrase wins over its last word, with or without words before it.
        assert_eq!(phrase(&m, "শুভ কামনা"), (2, vec!["🍀"]));
        assert_eq!(phrase(&m, "আজ শুভ কামনা"), (2, vec!["🍀"]));
        assert_eq!(phrase(&m, "শুভ জন্মদিন"), (2, vec!["🎂", "🎉"]));
        // A three-word key, and the words before the last three are not read.
        assert_eq!(phrase(&m, "তোমাকে অনেক ভালো"), (3, vec!["🥰"]));
        assert_eq!(phrase(&m, "আমি তোমাকে অনেক ভালো"), (3, vec!["🥰"]));
        assert_eq!(phrase(&m, "তোমাকে আমি অনেক ভালো"), (1, vec!["👍"]));
        // No phrase: the last word alone.
        assert_eq!(phrase(&m, "কাল কামনা"), (1, vec!["🙏"]));
        assert_eq!(phrase(&m, "শুভ"), (1, vec!["✨"]));
        for (text, want) in [
            // Punctuation and symbols are delimiters: the phrase is what lies on the caret side.
            ("শুভ। কামনা", (1, vec!["🙏"])),
            ("শুভ, কামনা", (1, vec!["🙏"])),
            ("শুভ,কামনা", (1, vec!["🙏"])),
            ("হ্যাঁ,শুভ কামনা", (2, vec!["🍀"])),
            ("“শুভ কামনা", (2, vec!["🍀"])),
            ("😀শুভ কামনা", (2, vec!["🍀"])),
            // An emoji's variation selector or keycap mark delimits with it.
            ("❤️শুভ কামনা", (2, vec!["🍀"])),
            ("1️⃣শুভ কামনা", (2, vec!["🍀"])),
            ("#️⃣কামনা", (1, vec!["🙏"])),
            ("শুভ কামনা\u{FE0F}", (0, vec![])),
            ("শুভ\u{FE0F}কামনা", (1, vec!["🙏"])),
            // A delimiter after the last word leaves nothing to look up.
            ("শুভ কামনা।", (0, vec![])),
            ("শুভ কামনা!", (0, vec![])),
            ("শুভ কামনা। ", (0, vec![])),
            ("শুভ কামনা”", (0, vec![])),
            ("রাগ😠", (0, vec![])),
            ("শুভ কামনা ❤️", (0, vec![])),
            // A run that is not a Bangla word ends the phrase and is not looked up.
            ("৩ শুভ কামনা", (2, vec!["🍀"])),
            ("২০২৬ শুভ", (1, vec!["✨"])),
            ("শুভ ৩", (0, vec![])),
            ("শুভ১ কামনা", (1, vec!["🙏"])),
            ("শুভ কামনা১", (0, vec![])),
            ("শুভ abcকামনা", (0, vec![])),
            ("abc কামনা", (1, vec!["🙏"])),
            ("শুভ \u{200C} কামনা", (1, vec!["🙏"])),
            ("শুভ \u{9BE}কামনা", (0, vec![])),
            // Horizontal white space separates the words of a phrase and may follow the last.
            ("শুভ  কামনা ", (2, vec!["🍀"])),
            ("শুভ\tকামনা\t", (2, vec!["🍀"])),
            ("শুভ\u{A0}কামনা", (2, vec!["🍀"])),
            ("শুভ\u{3000}কামনা", (2, vec!["🍀"])),
            // A line break ends the phrase; after the last word it leaves nothing.
            ("শুভ\nকামনা", (1, vec!["🙏"])),
            ("শুভ\r\nকামনা", (1, vec!["🙏"])),
            ("শুভ\rকামনা", (1, vec!["🙏"])),
            ("শুভ\u{2028}কামনা", (1, vec!["🙏"])),
            ("শুভ\u{2029}কামনা", (1, vec!["🙏"])),
            ("শুভ কামনা\n", (0, vec![])),
            ("শুভ কামনা \n", (0, vec![])),
            ("শুভ কামনা\r\n", (0, vec![])),
            ("শুভ কামনা\u{2028}", (0, vec![])),
            ("শুভ\n কামনা ", (1, vec!["🙏"])),
            // Joiners inside a word are removed; decomposed input matches its NFC key.
            ("শু\u{200D}ভ কামনা", (2, vec!["🍀"])),
            ("আমি ভালে\u{9BE}", (1, vec!["👍"])),
        ] {
            assert_eq!(phrase(&m, text), want, "{text:?}");
        }
        // Nothing to match.
        for miss in ["", " ", "\n", "।", "হাসি", "শুভ হাসি", "lucky charm", "😠"]
        {
            assert_eq!(phrase(&m, miss), (0, vec![]), "{miss:?}");
        }
    }

    #[test]
    fn the_lookup_reads_the_last_4096_bytes() {
        let m = open(layout(&[
            ("শুভ", &["✨"]),
            ("কামনা", &["🙏"]),
            ("শুভ কামনা", &["🍀"]),
            ("না", &["🙅"]),
        ]))
        .unwrap();
        let tail = "শুভ কামনা"; // 25 bytes
        let pad = |n: usize| " ".repeat(n - tail.len());
        // Up to the bound and past it: the text is read, never refused.
        for len in [
            MAX_TEXT_BYTES - 1,
            MAX_TEXT_BYTES,
            MAX_TEXT_BYTES + 1,
            100_000,
        ] {
            let text = format!("{}{tail}", pad(len));
            assert_eq!(text.len(), len);
            assert_eq!(phrase(&m, &text), (2, vec!["🍀"]), "{len}");
        }
        // The window starts inside a scalar: it moves to the next one, and the cut run is not read.
        let text = format!("{}{}", "ক".repeat(MAX_TEXT_BYTES / 3 - 2), " কামনা ");
        assert!(!text.is_char_boundary(text.len() - MAX_TEXT_BYTES));
        assert_eq!(phrase(&m, &text), (1, vec!["🙏"]));
        // A long word cut by the window where its end spells a key: the fragment is not read.
        let text = format!(
            "{}না{}",
            "ক".repeat(10),
            " ".repeat(MAX_TEXT_BYTES - "না".len())
        );
        assert_eq!(&text[text.len() - MAX_TEXT_BYTES..][.."না".len()], "না");
        assert_eq!(phrase(&m, &text), (0, vec![]));
        // The same text from the word's start: the whole word is read.
        assert_eq!(phrase(&m, &text[30..]), (1, vec!["🙅"]));
        let text = format!("ক{}", "কামনা".repeat(MAX_TEXT_BYTES / 15 + 1));
        assert!(text.len() > MAX_TEXT_BYTES);
        assert_eq!(phrase(&m, &text), (0, vec![]));
        // A cut right after a separator: the first whole word is read.
        let text = format!("ক শুভ কামনা{}", " ".repeat(MAX_TEXT_BYTES - tail.len()));
        assert_eq!(text.len() - MAX_TEXT_BYTES, 4);
        assert_eq!(phrase(&m, &text), (2, vec!["🍀"]));
        let text = format!("কক শুভ{}", " ".repeat(MAX_TEXT_BYTES - "শুভ".len()));
        assert_eq!(&text[text.len() - MAX_TEXT_BYTES..][..3], "শ");
        assert_eq!(phrase(&m, &text), (1, vec!["✨"]));
        // A cut right before a separator: the run before it is whole but outside the window.
        let text = format!("কামনা {}", " ".repeat(MAX_TEXT_BYTES - 1));
        assert_eq!(phrase(&m, &text), (0, vec![]));
    }

    #[test]
    fn a_normalized_word_is_borrowed() {
        assert!(matches!(normalize("রাগ"), Cow::Borrowed("রাগ")));
        assert!(matches!(normalize(" রাগ "), Cow::Borrowed("রাগ")));
        assert_eq!(normalize("\u{200D} রাগ"), "রাগ");
        assert_eq!(normalize("ভালে\u{9BE}বাসা"), "ভালোবাসা");
    }

    #[test]
    fn an_empty_file_opens_and_answers_nothing() {
        let m = open(layout(&[])).unwrap();
        assert!(m.is_empty());
        assert!(emoji(&m, "রাগ").is_empty());
    }

    #[test]
    fn damaged_files_are_refused() {
        let good = layout(&[("রাগ", &["😠"]), ("হাসি", &["😄"])]);
        assert!(open(good.clone()).is_ok());
        assert!(open(layout(&[("এক দুই তিন", &["🔢"]), ("শুভ কামনা", &["🍀"])])).is_ok());
        let cases: Vec<(Vec<u8>, WordEmojiError)> = vec![
            (good[..20].to_vec(), WordEmojiError::Header),
            (
                [b"OBEMOJI1\0\0".as_slice(), &good[10..]].concat(),
                WordEmojiError::Header,
            ),
            (
                {
                    let mut b = good.clone();
                    b[10] = 2;
                    b
                },
                WordEmojiError::Header,
            ),
            ([good.as_slice(), &[0]].concat(), WordEmojiError::Bounds),
            (good[..good.len() - 1].to_vec(), WordEmojiError::Bounds),
            (
                {
                    let mut b = good.clone();
                    b[14] = 3;
                    b
                },
                WordEmojiError::Bounds,
            ),
            (
                {
                    let mut b = good.clone();
                    b[HEADER_LEN..HEADER_LEN + 4].copy_from_slice(&999u32.to_le_bytes());
                    b
                },
                WordEmojiError::Offset,
            ),
            (
                {
                    let mut b = good.clone();
                    let n = b.len();
                    b[n - 1] = b'x';
                    b
                },
                WordEmojiError::Offset,
            ),
            (layout(&[("রা\u{200D}গ", &["😠"])]), WordEmojiError::Key),
            (layout(&[(" রাগ", &["😠"])]), WordEmojiError::Key),
            (layout(&[("শুভ  কামনা", &["🍀"])]), WordEmojiError::Key),
            (layout(&[("শুভ\tকামনা", &["🍀"])]), WordEmojiError::Key),
            (layout(&[("এক দুই তিন চার", &["🔢"])]), WordEmojiError::Key),
            (layout(&[("রাগ!", &["😠"])]), WordEmojiError::Key),
            (layout(&[("রাগ, আর", &["😠"])]), WordEmojiError::Key),
            (layout(&[("রাগ১", &["😠"])]), WordEmojiError::Key),
            (layout(&[("১০", &["🔟"])]), WordEmojiError::Key),
            (layout(&[("rag", &["😠"])]), WordEmojiError::Key),
            (layout(&[("abcরাগ", &["😠"])]), WordEmojiError::Key),
            (layout(&[("\u{9BE}রাগ", &["😠"])]), WordEmojiError::Key),
            (layout(&[("শুভ ৩", &["🍀"])]), WordEmojiError::Key),
            (layout(&[("", &["😠"])]), WordEmojiError::Key),
            (
                layout(&[("রাগ", &["😠"]), ("রাগ", &["😡"])]),
                WordEmojiError::Key,
            ),
            (layout(&[("রাগ", &[""])]), WordEmojiError::Value),
            (
                layout(&[("রাগ", &["😠", "😡", "🤬", "👿"])]),
                WordEmojiError::Value,
            ),
            (layout(&[("রাগ", &["😠", ""])]), WordEmojiError::Value),
            (
                layout(&[("রাগ", &["😠", "😡", "😠"])]),
                WordEmojiError::Value,
            ),
            (layout(&[("রাগ", &["😠", "😠"])]), WordEmojiError::Value),
        ];
        for (i, (bytes, want)) in cases.into_iter().enumerate() {
            assert_eq!(open(bytes).err(), Some(want), "case {i}");
        }
        // Keys out of order.
        let mut swapped = good.clone();
        let (a, b) = (HEADER_LEN, HEADER_LEN + RECORD_LEN);
        let first: Vec<u8> = swapped[a..b].to_vec();
        swapped.copy_within(b..b + RECORD_LEN, a);
        swapped[b..b + RECORD_LEN].copy_from_slice(&first);
        assert_eq!(open(swapped).err(), Some(WordEmojiError::Key));
        // Invalid UTF-8 in a key.
        let mut bad = layout(&[("ab", &["😠"])]);
        let at = HEADER_LEN + RECORD_LEN;
        bad[at] = 0xFF;
        assert_eq!(open(bad).err(), Some(WordEmojiError::Utf8));
    }
}
