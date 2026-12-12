//! The engine's operations as plain Rust over a [`Bundle`] (design 10 and 10.1). The C ABI and
//! the web build are transports over these functions and the record packers below, so the two
//! cannot answer differently. Every input bound and record layout of the design lives here.

use std::sync::OnceLock;

use crate::autocorrect::{Smiley, SMILEY_BANGLA_DIGITS};
use crate::bundle::{Bundle, Status};
use crate::generator::{engine_keys, DEPTH};
use crate::neural_text;
use crate::personal::{self, Event, ImportError, Personal, Unlearn};
use crate::rank::{self, Evidence, Proposals};
use crate::safety;
use crate::session::Session;
use crate::suggest::{self, Suggestion, MAX_SLOTS};
use crate::ObadhEngine;

/// Preedit (the keys of the word being typed): at most this many Unicode scalar values...
pub const MAX_PREEDIT_SCALARS: usize = 64;
/// ...and this many bytes.
pub const MAX_PREEDIT_BYTES: usize = 256;
/// The engine reads at most the last this many bytes of the committed text.
pub const MAX_COMMITTED_BYTES: usize = 4096;
/// `score`: at most this many words...
pub const MAX_SCORE_WORDS: usize = 64;
/// ...of at most this many bytes each...
pub const MAX_SCORE_WORD_BYTES: usize = 256;
/// ...and this many word bytes in all.
pub const MAX_SCORE_TEXT_BYTES: usize = 16 * 1024;

/// `rank` mode bit: append the generator's original list for the apps' auto-insert gate.
pub const MODE_GATE: u32 = 1;

/// `rank` response flags.
pub const RANK_PROBABILITIES: u32 = 1;
pub const RANK_RANKER_BOUND_ELSEWHERE: u32 = 1 << 1;
pub const RANK_NO_RANKER: u32 = 1 << 2;
pub const RANK_NO_MODEL: u32 = 1 << 3;
/// `rank` item flags.
pub const ITEM_LITERAL: u8 = 1;
pub const ITEM_PROPOSED: u8 = 1 << 1;
/// `suggest` entry flags.
pub const SUGGEST_PERSONAL: u8 = 1;
pub const SUGGEST_MODEL: u8 = 1 << 1;
/// `score` word flags.
pub const SCORE_KNOWN: u8 = 1;
pub const SCORE_SUPPRESSED: u8 = 1 << 1;

pub const SMILEY_EXACT: u8 = 1;
pub const SMILEY_LONGER: u8 = 1 << 1;
/// The longest smiley record: flags, length and the longest emoji in the table (6 bytes).
pub const MAX_SMILEY_BYTES: usize = 8;
/// The longest word emoji record: the words matched, a count, and three emoji of at most 255
/// bytes, each after its length byte.
pub const MAX_WORD_EMOJI_BYTES: usize =
    2 + crate::emoji::MAX_EMOJI * (1 + crate::emoji::MAX_EMOJI_BYTES);

/// The committed text the engine reads: at most the last [`MAX_COMMITTED_BYTES`]. A start inside
/// a UTF-8 sequence moves to the next character; a start right after whitespace keeps the first
/// word (the cut fell on a real boundary); otherwise everything up to and including the first
/// whitespace goes, so no word is cut and no boundary is invented; a tail with no whitespace is
/// one partial word and gives no context at all.
pub fn committed_window(text: &str) -> &str {
    if text.len() <= MAX_COMMITTED_BYTES {
        return text;
    }
    let mut start = text.len() - MAX_COMMITTED_BYTES;
    while !text.is_char_boundary(start) {
        start += 1;
    }
    if text[..start]
        .chars()
        .next_back()
        .is_some_and(char::is_whitespace)
    {
        return &text[start..];
    }
    let tail = &text[start..];
    match tail.char_indices().find(|(_, c)| c.is_whitespace()) {
        Some((i, c)) => &tail[i + c.len_utf8()..],
        None => "",
    }
}

/// Check the preedit bounds.
pub fn preedit(keys: &str) -> Result<&str, Status> {
    if keys.len() > MAX_PREEDIT_BYTES || keys.chars().count() > MAX_PREEDIT_SCALARS {
        return Err(Status::InputTooLong);
    }
    Ok(keys)
}

/// The deterministic transliteration engine, built once.
pub fn default_engine() -> &'static ObadhEngine {
    static ENGINE: OnceLock<ObadhEngine> = OnceLock::new();
    ENGINE.get_or_init(ObadhEngine::new)
}

/// The deterministic preview of raw keys: exactly the literal `rank` returns for them. Needs no
/// model, so it works before one is open.
pub fn transliterate_keys(keys: &str) -> Result<String, Status> {
    Ok(default_engine().transliterate(&engine_keys(preedit(keys)?)))
}

/// The smiley probe for a whole token as typed (design emoji-1.0, section 2). `mode` is 0, or 1
/// for a Bangla digit to match the ASCII digit in its place.
pub fn smiley(keys: &str, mode: u32) -> Result<Smiley, Status> {
    if mode & !SMILEY_BANGLA_DIGITS != 0 {
        return Err(Status::UnsupportedMode);
    }
    Ok(crate::autocorrect::smiley(keys, mode))
}

/// The emoji for the words that end a text: how many words the matched key covers (0 when none
/// matched) and its emoji, best first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WordEmojiMatch<'b> {
    pub words: usize,
    pub emoji: Vec<&'b str>,
}

/// The emoji for the words that end `text` (design emoji-1.0, section 3): of the last three words
/// the longest key wins. `text` ends where its last word ends, so a caller passes the text before
/// the caret only when the caret is not inside a word. Text of any length is taken; the lookup
/// reads its last [`MAX_COMMITTED_BYTES`] and never a word the window cuts. No match, or a model
/// without the word emoji file, is the empty answer.
pub fn word_emoji<'b>(bundle: &'b Bundle, text: &str) -> Result<WordEmojiMatch<'b>, Status> {
    Ok(bundle
        .word_emoji()
        .map(|file| {
            let (words, emoji) = file.lookup_phrase(text);
            WordEmojiMatch {
                words,
                emoji: emoji.collect(),
            }
        })
        .unwrap_or_default())
}

/// The generator's corrections for raw keys in its own order, cut to `limit` (1 to 8) after
/// generation: the list the apps' auto-insert gates read.
pub fn detailed(bundle: &Bundle, keys: &str, limit: u32) -> Result<Vec<Evidence>, Status> {
    let keys = engine_keys(preedit(keys)?);
    let limit = (limit as usize).clamp(1, DEPTH);
    Ok(bundle
        .generator()
        .suggest(&keys)
        .map(|r| {
            r.candidates
                .iter()
                .take(limit)
                .map(Evidence::from)
                .collect()
        })
        .unwrap_or_default())
}

/// Other spellings for a committed Bangla word (a re-correction menu), lexicon only.
pub fn alternatives(bundle: &Bundle, word: &str, limit: u32) -> Result<Vec<String>, Status> {
    let word = preedit(word)?;
    Ok(bundle.generator().alternatives(word, limit as usize))
}

/// One item of a ranked list.
#[derive(Debug, Clone, PartialEq)]
pub struct RankItem {
    pub text: String,
    pub literal: bool,
    pub proposed: bool,
    /// Index in the generator's original order and its evidence, if the generator offered it.
    pub generator: Option<(u32, Evidence)>,
    /// 0 without probabilities.
    pub probability: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct RankResponse {
    pub flags: u32,
    /// "None of these"; 0 without probabilities.
    pub none: f32,
    /// Best first.
    pub items: Vec<RankItem>,
    /// With [`MODE_GATE`]: the generator's original list at the caller's limit.
    pub gate: Option<Vec<Evidence>>,
}

/// Rank the candidates for the word being typed after `committed`. Correction ranking reads no
/// personal evidence (design 5.2), so every store takes the cold path.
pub fn rank(
    bundle: &Bundle,
    session: &mut Session,
    committed: &str,
    keys: &str,
    mode: u32,
    gate_limit: u32,
) -> Result<RankResponse, Status> {
    if mode & !MODE_GATE != 0 {
        return Err(Status::UnsupportedMode);
    }
    let keys = preedit(keys)?;
    let committed = committed_window(committed);
    let mut flags = 0;
    if bundle.ranker().is_none() {
        flags |= if bundle.parts().ranker == Status::BoundToOtherFiles {
            RANK_RANKER_BOUND_ELSEWHERE
        } else {
            RANK_NO_RANKER
        };
    }
    if bundle.language_model().is_none() {
        flags |= RANK_NO_MODEL;
    }
    // The generator and the channel resume the work kept from the keystrokes before this one.
    let mut kept = session.take_typing();
    let typed = bundle.generator().typed_kept(keys, Some(&mut kept));
    let gate = (mode & MODE_GATE != 0).then(|| {
        let limit = (gate_limit as usize).clamp(1, DEPTH);
        typed.candidates.iter().take(limit).cloned().collect()
    });
    if keys.trim().is_empty() {
        session.keep_typing(kept);
        return Ok(RankResponse {
            flags,
            none: 0.0,
            items: Vec::new(),
            gate,
        });
    }
    let ranking = {
        let channel = typed.kept_channel(&mut kept);
        let query = rank::Query {
            channel: channel.as_ref().map(|c| c as &dyn rank::Channel),
            ..typed.query(committed, Proposals::DEFAULT)
        };
        rank::rank(session, bundle.ranker(), &query)
    };
    session.keep_typing(kept);
    let probabilities = ranking.probabilities.as_deref();
    if probabilities.is_some() {
        flags |= RANK_PROBABILITIES;
    }
    let items = ranking
        .order
        .iter()
        .map(|&i| {
            let item = &ranking.items[i];
            RankItem {
                text: item.text.clone(),
                literal: item.literal,
                proposed: item.proposed,
                generator: item
                    .generator_index
                    .map(|g| (g as u32, typed.candidates[g].clone())),
                probability: probabilities.map_or(0.0, |p| p[i]),
            }
        })
        .collect();
    Ok(RankResponse {
        flags,
        none: ranking.none.unwrap_or(0.0),
        items,
        gate,
    })
}

/// Next words after `committed` (design 6.1), best first, at most `limit` (clamped to 8). This
/// call serves next words only: a non-empty preedit gives [`Status::UnsupportedMode`].
pub fn next_words(
    session: &mut Session,
    personal: Option<&Personal>,
    committed: &str,
    keys: &str,
    limit: u32,
    now: u64,
) -> Result<Vec<Suggestion>, Status> {
    if !preedit(keys)?.is_empty() {
        return Err(Status::UnsupportedMode);
    }
    let limit = (limit as usize).min(MAX_SLOTS);
    let window = committed_window(committed);
    let context = personal::context_key(window, window.len() == committed.len());
    Ok(suggest::next_words_in(
        session,
        personal,
        window,
        context.as_deref(),
        now,
        limit,
    ))
}

/// Read the C ABI's packed word list for [`score`]: `[u32 count]` then `count` times
/// `[u32 len][utf8]`, consumed exactly. Only the layout is checked here; [`score`] checks the
/// bounds, so every transport shares them.
pub fn parse_words(bytes: &[u8]) -> Result<Vec<&str>, Status> {
    let u32_at = |at: usize| -> Option<usize> {
        let b = bytes.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes(b.try_into().ok()?) as usize)
    };
    let count = u32_at(0).ok_or(Status::MalformedInput)?;
    // Every word takes at least its 4-byte length, so a count the bytes cannot hold is malformed
    // before anything is allocated for it.
    if count > (bytes.len() - 4) / 4 {
        return Err(Status::MalformedInput);
    }
    let (mut at, mut words) = (4, Vec::with_capacity(count));
    for _ in 0..count {
        let len = u32_at(at).ok_or(Status::MalformedInput)?;
        at += 4;
        let raw = at
            .checked_add(len)
            .and_then(|end| bytes.get(at..end))
            .ok_or(Status::MalformedInput)?;
        words.push(std::str::from_utf8(raw).map_err(|_| Status::InvalidUtf8)?);
        at += len;
    }
    if at != bytes.len() {
        return Err(Status::MalformedInput);
    }
    Ok(words)
}

/// The bounds of [`score`]'s word list.
pub fn check_score_words(words: &[&str]) -> Result<(), Status> {
    if words.len() > MAX_SCORE_WORDS
        || words.iter().any(|w| w.len() > MAX_SCORE_WORD_BYTES)
        || words.iter().map(|w| w.len()).sum::<usize>() > MAX_SCORE_TEXT_BYTES
    {
        return Err(Status::InputTooLong);
    }
    Ok(())
}

/// obadh-lm's log-probability of each word as the next word after `committed`, with flags.
pub fn score(
    session: &mut Session,
    committed: &str,
    words: &[&str],
) -> Result<Vec<(f32, u8)>, Status> {
    check_score_words(words)?;
    if !session.has_model() {
        return Err(Status::NoModel);
    }
    let committed = committed_window(committed);
    let previous = neural_text::sentence_context(committed).pop();
    let scores = session.score(committed, words).ok_or(Status::NoModel)?;
    Ok(words
        .iter()
        .zip(scores)
        .map(|(w, s)| {
            let hidden = match &previous {
                Some(p) => safety::is_suppressed_after(p, w),
                None => safety::is_suppressed(w),
            };
            let flags = (u8::from(s.known) * SCORE_KNOWN) | (u8::from(hidden) * SCORE_SUPPRESSED);
            (s.log_prob, flags)
        })
        .collect())
}

/// Learn one committed word; returns its receipt, or 0 when nothing was learned. Without a
/// bundle, lexicon membership is unknown and the weak protection of non-lexicon typed literals is
/// skipped.
pub fn learn(
    personal: &mut Personal,
    bundle: Option<&Bundle>,
    committed: &str,
    word: &str,
    event: u32,
    now: u64,
) -> Result<u64, Status> {
    let event = Event::from_code(event).ok_or(Status::UnknownEvent)?;
    let in_lexicon = bundle.is_none_or(|b| b.generator().frequency(word) > 0);
    let window = committed_window(committed);
    let context = personal::context_key(window, window.len() == committed.len());
    Ok(personal
        .learn_in(context.as_deref(), word, event, in_lexicon, now)
        .unwrap_or(0))
}

pub fn unlearn(personal: &mut Personal, receipt: u64) -> Status {
    match personal.unlearn(receipt) {
        Unlearn::Done => Status::Ok,
        Unlearn::Stale => Status::UnknownReceipt,
    }
}

/// Replace `personal` with a stored snapshot, only when it parses.
pub fn import(personal: &mut Personal, bytes: &[u8], marker: u64, now: u64) -> Status {
    match Personal::import(bytes, personal.params(), marker, now) {
        Ok(store) => {
            *personal = store;
            Status::Ok
        }
        Err(ImportError::Corrupt) => Status::PersonalStoreCorrupt,
        Err(ImportError::NewerVersion) => Status::PersonalStoreNewer,
        Err(ImportError::TooLarge) => Status::PersonalStoreTooLarge,
        Err(ImportError::FutureGeneration) => Status::PersonalStoreBeforeClear,
    }
}

// ------------------------------------------------------------------------- records

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_evidence(out: &mut Vec<u8>, e: &Evidence) {
    out.push(e.source);
    out.extend_from_slice(&e.edit_cost.to_le_bytes());
    out.extend_from_slice(&e.roman_repair_cost.unwrap_or(0xFFFF).to_le_bytes());
    out.extend_from_slice(&e.frequency.to_le_bytes());
    out.extend_from_slice(&e.confidence.unwrap_or(0xFFFF).to_le_bytes());
}

/// `[u32 count]`, then per correction `[str text][u8 source][u16 edit_cost]
/// [u16 roman_repair_cost (0xFFFF none)][u64 frequency][u16 confidence (0xFFFF none)]`.
pub fn pack_detailed(list: &[Evidence]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + list.len() * 40);
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for e in list {
        put_str(&mut out, &e.text);
        put_evidence(&mut out, e);
    }
    out
}

/// `[u32 count]`, then `[str]` per entry.
pub fn pack_strings(list: &[String]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + list.iter().map(|s| 4 + s.len()).sum::<usize>());
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for s in list {
        put_str(&mut out, s);
    }
    out
}

/// `[u8 flags]` (bit 0 exact, bit 1 longer), `[u8 length]`, then the emoji in UTF-8 when exact.
pub fn pack_smiley(s: &Smiley) -> Vec<u8> {
    let emoji = s.emoji.unwrap_or("");
    let flags =
        if s.emoji.is_some() { SMILEY_EXACT } else { 0 } | if s.longer { SMILEY_LONGER } else { 0 };
    let mut out = Vec::with_capacity(2 + emoji.len());
    out.push(flags);
    out.push(emoji.len() as u8);
    out.extend_from_slice(emoji.as_bytes());
    out
}

/// Neither a smiley nor the start of one.
pub const EMPTY_SMILEY: [u8; 2] = [0; 2];

/// `[u8 words]` (the words the matched key covers, 0 when none matched), `[u8 count]` (0 to 3),
/// then per emoji `[u8 length]` and its UTF-8.
pub fn pack_word_emoji(m: &WordEmojiMatch) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + m.emoji.iter().map(|e| 1 + e.len()).sum::<usize>());
    out.push(m.words as u8);
    out.push(m.emoji.len() as u8);
    for e in &m.emoji {
        out.push(e.len() as u8);
        out.extend_from_slice(e.as_bytes());
    }
    out
}

/// No match.
pub const EMPTY_WORD_EMOJI: [u8; 2] = [0; 2];

/// The empty `rank` result: the header with no items.
pub const EMPTY_RANK: [u8; 12] = [0; 12];

/// `[u32 count][u32 flags][f32 none]`, then per item best first `[str text][u8 item_flags]
/// [u32 generator_index][u8 source][u16 edit_cost][u16 roman_repair_cost][u64 frequency]
/// [u16 confidence][f32 probability]` (sentinels 0xFFFFFFFF, 0xFF, 0, 0xFFFF, 0, 0xFFFF for an item
/// the generator did not offer); with the gate, the [`pack_detailed`] list after it.
pub fn pack_rank(r: &RankResponse) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + r.items.len() * 64);
    out.extend_from_slice(&(r.items.len() as u32).to_le_bytes());
    out.extend_from_slice(&r.flags.to_le_bytes());
    out.extend_from_slice(&r.none.to_le_bytes());
    for item in &r.items {
        put_str(&mut out, &item.text);
        out.push(
            (u8::from(item.literal) * ITEM_LITERAL) | (u8::from(item.proposed) * ITEM_PROPOSED),
        );
        match &item.generator {
            Some((i, e)) => {
                out.extend_from_slice(&i.to_le_bytes());
                put_evidence(&mut out, e);
            }
            None => {
                out.extend_from_slice(&u32::MAX.to_le_bytes());
                out.push(0xFF);
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&0xFFFFu16.to_le_bytes());
                out.extend_from_slice(&0u64.to_le_bytes());
                out.extend_from_slice(&0xFFFFu16.to_le_bytes());
            }
        }
        out.extend_from_slice(&item.probability.to_le_bytes());
    }
    if let Some(gate) = &r.gate {
        out.extend_from_slice(&pack_detailed(gate));
    }
    out
}

/// `[u32 count]`, then per entry `[str text][u8 flags][f32 score]`.
pub fn pack_suggestions(list: &[Suggestion]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + list.len() * 48);
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for s in list {
        put_str(&mut out, &s.text);
        out.push((u8::from(s.evidence) * SUGGEST_PERSONAL) | (u8::from(s.model) * SUGGEST_MODEL));
        out.extend_from_slice(&s.score.to_le_bytes());
    }
    out
}

/// `[u32 count]`, then per word in the order given `[f32 log_probability][u8 flags]`.
pub fn pack_scores(list: &[(f32, u8)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + list.len() * 5);
    out.extend_from_slice(&(list.len() as u32).to_le_bytes());
    for (lp, flags) in list {
        out.extend_from_slice(&lp.to_le_bytes());
        out.push(*flags);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn committed_text_is_cut_without_cutting_a_word() {
        let short = "আমি ভাত খাই";
        assert_eq!(committed_window(short), short);

        let word = "ক".repeat(10); // 30 bytes
        let mut long = String::new();
        while long.len() < MAX_COMMITTED_BYTES + 100 {
            long.push_str(&word);
            long.push(' ');
        }
        let w = committed_window(&long);
        assert!(w.len() <= MAX_COMMITTED_BYTES);
        assert!(w.starts_with(&word) && long.ends_with(w));

        // A cut that falls right after whitespace keeps the word that starts there.
        let mut exact = "x".repeat(10);
        exact.push(' ');
        exact.push_str(&"ab ".repeat(MAX_COMMITTED_BYTES / 3));
        exact.push('a');
        assert_eq!(exact.len() - MAX_COMMITTED_BYTES, 11);
        assert_eq!(committed_window(&exact), &exact[11..]);

        // A cut inside a character moves forward, then drops the partial word.
        let mut mid = "আ".to_string();
        mid.push_str(&"খ".repeat(MAX_COMMITTED_BYTES / 3));
        mid.push_str(" শেষ।");
        assert_eq!(committed_window(&mid), "শেষ।");

        // No whitespace in the tail: one partial word, no context.
        assert_eq!(committed_window(&"ক".repeat(2000)), "");
    }

    #[test]
    fn preedit_bounds() {
        assert!(preedit(&"a".repeat(64)).is_ok());
        assert_eq!(preedit(&"a".repeat(65)), Err(Status::InputTooLong));
        assert_eq!(preedit(&"আ".repeat(86)), Err(Status::InputTooLong)); // 258 bytes
        assert!(preedit(&"আ".repeat(64)).is_ok()); // 192 bytes
    }

    fn words(list: &[&[u8]]) -> Vec<u8> {
        let mut out = (list.len() as u32).to_le_bytes().to_vec();
        for w in list {
            out.extend_from_slice(&(w.len() as u32).to_le_bytes());
            out.extend_from_slice(w);
        }
        out
    }

    #[test]
    fn score_words_are_parsed_exactly() {
        assert_eq!(parse_words(&words(&[])), Ok(vec![]));
        assert_eq!(
            parse_words(&words(&["আমি".as_bytes(), b"x"])),
            Ok(vec!["আমি", "x"])
        );
        let mut trailing = words(&[b"a"]);
        trailing.push(0);
        assert_eq!(parse_words(&trailing), Err(Status::MalformedInput));
        let mut short = words(&[b"abc"]);
        short.pop();
        assert_eq!(parse_words(&short), Err(Status::MalformedInput));
        assert_eq!(parse_words(&[1, 0]), Err(Status::MalformedInput));
        assert_eq!(parse_words(&words(&[&[0xff]])), Err(Status::InvalidUtf8));
        // A count the bytes cannot hold, and lengths that overflow, are malformed.
        assert_eq!(
            parse_words(&u32::MAX.to_le_bytes()),
            Err(Status::MalformedInput)
        );
        let mut huge = 1u32.to_le_bytes().to_vec();
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(parse_words(&huge), Err(Status::MalformedInput));
    }

    #[test]
    fn score_word_bounds() {
        let many = vec!["a"; MAX_SCORE_WORDS + 1];
        assert_eq!(check_score_words(&many), Err(Status::InputTooLong));
        let long = "a".repeat(MAX_SCORE_WORD_BYTES + 1);
        assert_eq!(check_score_words(&[&long]), Err(Status::InputTooLong));
        // 64 words of 256 bytes is exactly 16 KiB: the largest accepted list.
        let full = "a".repeat(MAX_SCORE_WORD_BYTES);
        let max = vec![full.as_str(); MAX_SCORE_WORDS];
        assert_eq!(check_score_words(&max), Ok(()));
        let packed = words(&max.iter().map(|w| w.as_bytes()).collect::<Vec<_>>());
        assert_eq!(packed.len(), 16_644);
        assert_eq!(parse_words(&packed).map(|w| w.len()), Ok(64));
    }

    #[test]
    fn the_preview_is_the_literal_of_the_escaped_keys() {
        assert_eq!(
            transliterate_keys("utqpol").unwrap(),
            ObadhEngine::new().transliterate("ut``pol")
        );
        assert_eq!(transliterate_keys("").unwrap(), "");
        assert_eq!(
            transliterate_keys(&"a".repeat(65)),
            Err(Status::InputTooLong)
        );
    }

    #[test]
    fn smiley_records() {
        assert_eq!(smiley(":)", 2), Err(Status::UnsupportedMode));
        assert_eq!(pack_smiley(&smiley("", 1).unwrap()), EMPTY_SMILEY);
        assert_eq!(pack_smiley(&smiley(":", 0).unwrap()), [SMILEY_LONGER, 0]);
        let heart = pack_smiley(&smiley("<৩", 1).unwrap());
        assert_eq!(heart[..2], [SMILEY_EXACT, 6]);
        assert_eq!(&heart[2..], "❤️".as_bytes());
        assert_eq!(
            pack_smiley(&smiley(":-", 0).unwrap())[0],
            SMILEY_EXACT | SMILEY_LONGER
        );
        // The documented bound holds for every smiley, and is reached.
        let longest = crate::autocorrect::emoticon_rules()
            .iter()
            .map(|&(alias, _)| pack_smiley(&smiley(alias, 0).unwrap()).len())
            .max();
        assert_eq!(longest, Some(MAX_SMILEY_BYTES));
    }

    #[test]
    fn word_emoji_records() {
        assert_eq!(
            pack_word_emoji(&WordEmojiMatch::default()),
            EMPTY_WORD_EMOJI
        );
        let m = WordEmojiMatch {
            words: 2,
            emoji: vec!["😠", "❤️"],
        };
        assert_eq!(
            pack_word_emoji(&m),
            [&[2u8, 2, 4][..], "😠".as_bytes(), &[6], "❤️".as_bytes()].concat()
        );
        assert_eq!(MAX_WORD_EMOJI_BYTES, 770);
    }

    /// The release files, with a lexicon of `words` in place of bn.fst when given (a bundle a
    /// session's kept work does not belong to). `None` when models/ is not resolved.
    fn release_bundle(words: Option<&[&str]>) -> Option<Bundle> {
        use crate::bundle::{Input, Inputs};
        use crate::generator::Bytes;
        let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/models"));
        let read = |name: &str| std::fs::read(dir.join(name)).ok();
        let input = |b: Option<Vec<u8>>| b.map_or(Input::Missing, |b| Input::Bytes(Bytes::new(b)));
        let lexicon = match words {
            None => read(crate::bundle::LEXICON)?,
            Some(words) => {
                let mut sorted = words.to_vec();
                sorted.sort_unstable();
                let mut builder = fst::MapBuilder::memory();
                for (i, w) in sorted.iter().enumerate() {
                    builder.insert(w, 100 + i as u64).unwrap();
                }
                builder.into_inner().unwrap()
            }
        };
        let bundle = Bundle::load(Inputs {
            lexicon: input(Some(lexicon)),
            loanwords: input(read(crate::bundle::LOANWORDS)),
            transliteration: input(Some(read(crate::bundle::TRANSLITERATION)?)),
            language_model: input(Some(read(crate::bundle::LANGUAGE_MODEL)?)),
            ranker: input(read(crate::bundle::RANKER)),
            word_emoji: Input::Missing,
        })
        .ok()?;
        (bundle.parts().transliteration == Status::Ok).then_some(bundle)
    }

    /// Every way a session's kept typing work could go stale, each followed by rankings that
    /// must have the same bytes as rankings made without it: keystrokes and deletes, a cursor
    /// moved to other text, resets, other modes, the personal store changing, and other loads
    /// of the files used with the same session.
    #[test]
    fn kept_typing_work_never_changes_a_ranking() {
        let Some(bundle) = release_bundle(None) else {
            eprintln!("skip: models/ not resolved");
            return;
        };
        let reloaded = release_bundle(None).unwrap();
        let other = release_bundle(Some(&["আমি", "ভালো", "ভালোবাসি", "বাংলা", "পরীক্ষা"])).unwrap();
        let model = bundle.language_model().cloned();
        let mut kept = Session::new(model.clone());
        let mut reference = Session::new(model);
        let mut checked = 0;
        let mut check = |bundle: &Bundle, kept: &mut Session, before: &str, keys: &str, mode| {
            let got = rank(bundle, kept, before, keys, mode, 8).map(|r| pack_rank(&r));
            drop(reference.take_typing());
            let want = rank(bundle, &mut reference, before, keys, mode, 8).map(|r| pack_rank(&r));
            assert_eq!(got, want, "{before:?} {keys:?} mode {mode}");
            // Every correction the generator finds, past the ones a ranking reads.
            let mut typing = kept.take_typing();
            let generator = bundle.generator();
            let got = generator.suggest_kept(&engine_keys(keys), Some(&mut typing));
            kept.keep_typing(typing);
            let want = generator.suggest(&engine_keys(keys));
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{keys:?}");
            checked += 1;
        };
        let typed = |word: &str| -> Vec<String> {
            (1..=word.len()).map(|n| word[..n].to_string()).collect()
        };
        let context = "আমি তোমাকে ";
        // Keystrokes, then deletes back into the word and another ending.
        for keys in typed("bhalobashi") {
            check(&bundle, &mut kept, context, &keys, MODE_GATE);
        }
        for keys in [
            "bhalobas",
            "bhalob",
            "bhalo",
            "bhalok",
            "bhaloko",
            "bhalobashi",
        ] {
            check(&bundle, &mut kept, context, keys, MODE_GATE);
        }
        // The cursor moved to other text, the same keys again, and text deleted before them.
        for before in ["", "সে ", "আমি তোমাকে খুব ", "আমি "] {
            check(&bundle, &mut kept, before, "bhalobas", MODE_GATE);
        }
        // The word committed and the next begun; keys the channel does not read; no keys.
        let next = "আমি তোমাকে ভালোবাসি ";
        for keys in [
            "k", "kh", "khu", "khub", "Khub", "khub1", "khub", "", " ", "p",
        ] {
            check(&bundle, &mut kept, next, keys, MODE_GATE);
        }
        // A reset to an empty field, and the other mode.
        assert!(kept.sync(""));
        for keys in typed("porikkha") {
            check(&bundle, &mut kept, "", &keys, 0);
        }
        // The personal store changes: rankings never read it, the next words read it as given.
        let mut personal = Personal::new(crate::personal::CacheParams::DEFAULT);
        let receipt = personal.learn(next, "খুবই", Event::Tapped, true, 10);
        for keys in typed("khub") {
            check(&bundle, &mut kept, next, &keys, MODE_GATE);
        }
        let mut fresh = Session::new(bundle.language_model().cloned());
        let words = |s: &mut Session, p: &Personal| next_words(s, Some(p), next, "", 8, 20);
        assert_eq!(words(&mut kept, &personal), words(&mut fresh, &personal));
        if let Some(receipt) = receipt {
            personal.unlearn(receipt);
        }
        check(&bundle, &mut kept, next, "khu", MODE_GATE);
        assert_eq!(words(&mut kept, &personal), words(&mut fresh, &personal));
        personal.clear(1);
        check(&bundle, &mut kept, next, "khub", MODE_GATE);
        assert_eq!(words(&mut kept, &personal), words(&mut fresh, &personal));
        // Other loads used with the same session, back and forth: another lexicon, and the same
        // files loaded again.
        for keys in typed("bangladeshe") {
            check(&other, &mut kept, context, &keys, MODE_GATE);
            check(&bundle, &mut kept, context, &keys, MODE_GATE);
            check(&reloaded, &mut kept, context, &keys, MODE_GATE);
        }
        assert_eq!(checked, 77);
    }

    fn emoji_bundle(file: Option<Vec<u8>>) -> Bundle {
        use crate::bundle::{Input, Inputs};
        use crate::generator::Bytes;
        let mut lexicon = fst::MapBuilder::memory();
        lexicon.insert("শুভ", 10).unwrap();
        let input = |b: Option<Vec<u8>>| b.map_or(Input::Missing, |b| Input::Bytes(Bytes::new(b)));
        Bundle::load(Inputs {
            lexicon: input(Some(lexicon.into_inner().unwrap())),
            loanwords: Input::Missing,
            transliteration: Input::Missing,
            language_model: Input::Missing,
            ranker: Input::Missing,
            word_emoji: input(file),
        })
        .unwrap()
    }

    #[test]
    fn word_emoji_answers_for_the_words_before_the_caret() {
        let file = crate::emoji::layout(&[("শুভ", &["✨"]), ("শুভ কামনা", &["🍀"])]);
        let bundle = emoji_bundle(Some(file));
        let found = |text: &str| word_emoji(&bundle, text).map(|m| (m.words, m.emoji));
        assert_eq!(found("আজ শুভ কামনা"), Ok((2, vec!["🍀"])));
        assert_eq!(found("কামনা। শুভ"), Ok((1, vec!["✨"])));
        assert_eq!(found("শুভ কামনা।"), Ok((0, vec![])));
        assert_eq!(found("হ্যাঁ,শুভ কামনা"), Ok((2, vec!["🍀"])));
        assert_eq!(found("শুভ\nকামনা"), Ok((0, vec![])));
        assert_eq!(found("কামনা\nশুভ "), Ok((1, vec!["✨"])));
        assert_eq!(found("শুভ কামনা\n"), Ok((0, vec![])));
        assert_eq!(found("শুভ১ কামনা"), Ok((0, vec![])));
        // The window is the committed text's: the last 4,096 bytes of text of any length.
        assert_eq!(crate::emoji::MAX_TEXT_BYTES, MAX_COMMITTED_BYTES);
        for pad in [MAX_COMMITTED_BYTES - 26, MAX_COMMITTED_BYTES, 50_000] {
            let long = format!("{}শুভ কামনা", "ক ".repeat(pad / 4));
            assert_eq!(found(&long), Ok((2, vec!["🍀"])), "{}", long.len());
        }
        assert_eq!(
            found(&"ক".repeat(MAX_COMMITTED_BYTES / 3 + 1)),
            Ok((0, vec![]))
        );
        assert_eq!(found(&format!("{}শুভ", "ক".repeat(2000))), Ok((0, vec![])));
        // A model without the file answers nothing.
        let bare = emoji_bundle(None);
        assert_eq!(word_emoji(&bare, "শুভ"), Ok(WordEmojiMatch::default()));
    }
}
