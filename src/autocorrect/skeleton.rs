//! Consonant-skeleton matching for the missing-vowel autocorrect channel.
//!
//! A skeleton is the ordered sequence of a word's base consonants with all vowels,
//! vowel-signs, hasant and marks removed. Two words with the same skeleton are candidates
//! for one another when vowels have been dropped (baseline `ক্রল্ম` and its intended
//! spelling `করলাম` both fold to the same key). The corpus is the sole validator.
//!
//! ## No second index — we query the lexicon fst directly
//!
//! `bn.fst` already stores every word and its frequency. Rather than duplicate that into a
//! separate `skeleton → word` index (megabytes of redundant word/frequency bytes), we read
//! skeleton-mates straight out of `bn.fst` with a custom [`fst::Automaton`]
//! ([`SkeletonAutomaton`]) — the same mechanism the Levenshtein corrector already uses. Zero
//! extra storage, full lexicon coverage, and it can never drift out of sync with `bn.fst`.
//!
//! ## What is folded, and why it is NOT the varga grid
//!
//! The traditional varga grid is *Sanskrit* phonology and does not describe *modern
//! Bengali* sound similarity, so we do NOT derive folding from it. Instead the fold set is
//! grounded in the documented grapheme→IPA mapping (Wikipedia *Help:IPA/Bengali* and
//! *Bengali phonology*): we fold only letters that share an IDENTICAL phoneme:
//!   - শ/ষ  → [ʃ]
//!   - জ/য  → [dʒ]
//!   - ণ/ন  → [n]
//!   - ড়/ঢ় → [ɽ]
//!
//! Everything else is kept DISTINCT — including pairs that are merely *nearby*:
//!   - স [s] ≠ শ/ষ [ʃ]   (adjacent fricatives — a graded phonetic confusion, not identical)
//!   - র [ɾ] ≠ ড়/ঢ় [ɽ]   (tap vs retroflex flap)
//!   - ট [ʈ] ≠ ত [t], ক [k] ≠ খ [kʰ]  (place / aspiration are phonemic)
//!
//! Those nearby-phoneme confusions (স↔শ, র↔ড়) and the `t↔T`/`k↔kh` *typing* confusions
//! belong to graded phonetic and keyboard channels — with costs from feature distance —
//! not to a hard skeleton fold.

use fst::automaton::Automaton;

const PHOTA: char = '\u{09BC}';

/// Class for a base consonant. `phota` is true when the following combining phota
/// (U+09BC) was seen, forming ড়/ঢ়/য় in NFC-decomposed text; the precomposed forms
/// (U+09DC/U+09DD/U+09DF) are matched directly.
fn consonant_class(ch: char, phota: bool) -> Option<u8> {
    if phota {
        return Some(match ch {
            'ড' => b'R', // ড় [ɽ]
            'ঢ' => b'R', // ঢ় [ɽ]
            'য' => b'y', // য়
            _ => return consonant_class(ch, false),
        });
    }
    Some(match ch {
        // velar
        'ক' => b'k',
        'খ' => b'K',
        'গ' => b'g',
        'ঘ' => b'G',
        'ঙ' => b'Y',
        // palatal
        'চ' => b'c',
        'ছ' => b'C',
        'জ' | 'য' => b'j', // homophone fold: জ/য both [dʒ]
        'ঝ' => b'J',
        'ঞ' => b'V',
        // retroflex (place kept distinct from dental)
        'ট' => b'T',
        'ঠ' => b'U',
        'ড' => b'D',
        'ঢ' => b'E',
        // dental
        'ত' | 'ৎ' => b't', // ৎ (khanda-ta) is [t̪] = ত
        'থ' => b'W',
        'দ' => b'd',
        'ধ' => b'F',
        // dental/retroflex nasal merged in modern Bengali
        'ণ' | 'ন' => b'n',
        // labial
        'প' => b'p',
        'ফ' => b'P',
        'ব' => b'b',
        'ভ' => b'B',
        'ম' => b'm',
        // liquids: র [ɾ] and ড়/ঢ় [ɽ] are DISTINCT phonemes (nearby, not identical —
        // the র↔ড় confusion is handled by the graded phonetic channel, not folded here).
        'র' => b'r',
        '\u{09DC}' | '\u{09DD}' => b'R', // precomposed ড়/ঢ়
        'ল' => b'l',
        // sibilants: শ/ষ are both [ʃ] (fold); স is [s], a distinct phoneme.
        'শ' | 'ষ' => b's',
        'স' => b'S',
        'হ' => b'h',
        '\u{09DF}' => b'y', // precomposed য়
        _ => return None,
    })
}

/// Skeletons of one consonant collide with too much of the lexicon; overlong ones are
/// words where a dropped vowel is not the dominant error.
pub const MIN_SKELETON_LEN: usize = 2;
pub const MAX_SKELETON_LEN: usize = 12;

/// Compute the consonant skeleton of a Bengali word. Empty for pure-vowel words.
pub fn consonant_skeleton(word: &str) -> String {
    let mut skeleton = Vec::with_capacity(word.len() / 3 + 1);
    let mut chars = word.chars().peekable();
    while let Some(ch) = chars.next() {
        let phota = chars.peek() == Some(&PHOTA);
        if phota {
            chars.next(); // consume the combining phota
        }
        if let Some(class) = consonant_class(ch, phota) {
            skeleton.push(class);
        }
    }
    String::from_utf8(skeleton).unwrap_or_default()
}

/// Whether a skeleton is in the indexable/lookup length band.
pub fn is_indexable_skeleton(skeleton: &str) -> bool {
    (MIN_SKELETON_LEN..=MAX_SKELETON_LEN).contains(&skeleton.len())
}

/// A lexicon word that shares the query's consonant skeleton.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkeletonMatch {
    pub word: String,
    pub frequency: u64,
}

/// An [`fst::Automaton`] accepting exactly the lexicon words whose consonant skeleton equals
/// `target`. It reads skeleton-mates straight from the main lexicon fst — no separate index.
/// Vowels, vowel-signs, hasant and other marks are skipped; a combining phota folds into the
/// consonant it follows, mirroring [`consonant_skeleton`] byte-for-byte.
///
/// Matching is *exact*: the word's full consonant sequence must equal `target` (a word with
/// an extra trailing consonant, e.g. skeleton `krn` for query `kr`, is rejected).
pub struct SkeletonAutomaton {
    /// Consonant class bytes — the alphabet emitted by `consonant_class`.
    target: Vec<u8>,
}

impl SkeletonAutomaton {
    /// Build from a baseline word. Returns `None` when the baseline's skeleton is not in the
    /// indexable length band, so the caller can skip the channel entirely.
    pub fn for_baseline(baseline: &str) -> Option<Self> {
        let skeleton = consonant_skeleton(baseline);
        if !is_indexable_skeleton(&skeleton) {
            return None;
        }
        Some(Self {
            target: skeleton.into_bytes(),
        })
    }

    /// The skeleton this automaton matches: the whole of what decides its matches.
    pub fn skeleton(&self) -> &[u8] {
        &self.target
    }

    /// Commit a held consonant `ch` (optionally folded with a following phota): advance if it
    /// matches the next expected class, otherwise kill the branch.
    fn commit(&self, mut state: SkeletonState, ch: char, phota: bool) -> SkeletonState {
        match consonant_class(ch, phota) {
            Some(class) => {
                if state.matched < self.target.len() && class == self.target[state.matched] {
                    state.matched += 1;
                    state.held = None;
                } else {
                    state.dead = true;
                }
            }
            // Defensive: a held char that is not a consonant class (should not happen, since
            // we only hold consonants) is treated as a no-op skip.
            None => state.held = None,
        }
        state
    }

    /// Advance the match on a fully decoded character.
    fn on_char(&self, mut state: SkeletonState, ch: char) -> SkeletonState {
        if ch == PHOTA {
            // Fold into the held consonant, if any; a floating phota is ignored.
            if let Some(held) = state.held.take() {
                return self.commit(state, held, true);
            }
            return state;
        }
        // A non-phota char first commits any held consonant (no phota followed it)...
        if let Some(held) = state.held.take() {
            state = self.commit(state, held, false);
            if state.dead {
                return state;
            }
        }
        // ...then either holds this consonant (a phota may still follow) or skips a
        // vowel / vowel-sign / hasant / other mark.
        if consonant_class(ch, false).is_some() {
            state.held = Some(ch);
            // A consonant that cannot be the next one wanted, with or without a phota after
            // it, ends the branch here rather than at the next character: no word through it
            // matches.
            if let Some(&wanted) = self.target.get(state.matched) {
                if consonant_class(ch, false) != Some(wanted)
                    && consonant_class(ch, true) != Some(wanted)
                {
                    state.dead = true;
                }
            }
        }
        state
    }

    /// The class the held consonant would commit to at word end (no trailing phota), if any.
    fn trailing_matched(&self, state: &SkeletonState) -> Option<usize> {
        match state.held {
            None => Some(state.matched),
            Some(held) => match consonant_class(held, false) {
                Some(class)
                    if state.matched < self.target.len() && class == self.target[state.matched] =>
                {
                    Some(state.matched + 1)
                }
                Some(_) => None, // held trailing consonant does not match → not a word match
                None => Some(state.matched),
            },
        }
    }
}

/// Incremental UTF-8 + skeleton-match state for one path through the lexicon fst.
#[derive(Clone)]
pub struct SkeletonState {
    /// Consonant classes committed so far (index into `target`).
    matched: usize,
    /// A consonant awaiting a possible following phota before it is committed.
    held: Option<char>,
    /// Partial UTF-8 bytes of the character currently being decoded.
    pending: [u8; 4],
    pending_len: u8,
    expected_len: u8,
    dead: bool,
}

impl SkeletonState {
    fn dead(&self) -> Self {
        let mut next = self.clone();
        next.dead = true;
        next
    }
}

impl Automaton for SkeletonAutomaton {
    type State = SkeletonState;

    fn start(&self) -> Self::State {
        SkeletonState {
            matched: 0,
            held: None,
            pending: [0; 4],
            pending_len: 0,
            expected_len: 0,
            dead: false,
        }
    }

    fn is_match(&self, state: &Self::State) -> bool {
        if state.dead || state.pending_len != 0 {
            return false;
        }
        self.trailing_matched(state) == Some(self.target.len())
    }

    fn can_match(&self, state: &Self::State) -> bool {
        !state.dead
    }

    fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
        if state.dead {
            return state.clone();
        }

        if state.pending_len == 0 {
            if byte <= 0x7f {
                // A stray ASCII byte is not part of a Bangla grapheme: treat as a skip
                // (after committing any held consonant).
                return self.on_char(state.clone(), byte as char);
            }
            let Some(expected_len) = utf8_expected_len(byte) else {
                return state.dead();
            };
            let mut next = state.clone();
            next.pending = [0; 4];
            next.pending[0] = byte;
            next.pending_len = 1;
            next.expected_len = expected_len;
            return next;
        }

        if !is_utf8_continuation(byte) {
            return state.dead();
        }

        let mut next = state.clone();
        next.pending[next.pending_len as usize] = byte;
        next.pending_len += 1;
        if next.pending_len < next.expected_len {
            return next;
        }

        let bytes = &next.pending[..next.pending_len as usize];
        let Ok(decoded) = std::str::from_utf8(bytes) else {
            return state.dead();
        };
        let Some(ch) = decoded.chars().next() else {
            return state.dead();
        };
        next.pending = [0; 4];
        next.pending_len = 0;
        next.expected_len = 0;
        self.on_char(next, ch)
    }
}

/// Where a walk for a skeleton stops on a path: right after the path's first consonant past the
/// whole skeleton (held, a phota may still follow). No word at or below such a place has the
/// skeleton, and every word whose skeleton is longer and starts with this one is at or below one
/// of them, so the walk for a longer skeleton goes on from these places alone ([`walk`]).
#[derive(Clone)]
struct Exit {
    addr: fst::raw::CompiledAddr,
    out: u64,
    held: char,
    /// The path's bytes, in [`Exits::keys`].
    key: (u32, u32),
}

/// The places a complete walk for `skeleton` stopped at, in the lexicon's key order.
pub(crate) struct Exits {
    skeleton: Vec<u8>,
    exits: Vec<Exit>,
    keys: Vec<u8>,
}

impl Exits {
    /// Whether a walk for `skeleton` can go on from these: theirs is a proper prefix of it.
    pub(crate) fn lead_to(&self, skeleton: &[u8]) -> bool {
        skeleton.len() > self.skeleton.len() && skeleton.starts_with(&self.skeleton)
    }

    pub(crate) fn skeleton_len(&self) -> usize {
        self.skeleton.len()
    }

    /// The heap bytes these hold: the exits and their paths.
    #[cfg(test)]
    pub(crate) fn held_bytes(&self) -> usize {
        self.exits.capacity() * std::mem::size_of::<Exit>() + self.keys.capacity()
    }
}

/// The most exits a walk keeps; past this it keeps none (and the next walk starts from the root).
/// A two-consonant skeleton, the shortest walked, has about 500 over the release lexicon and
/// at most about 1,600.
pub(crate) const MAX_EXITS: usize = 4096;

/// The most bytes of paths a walk's exits keep; past this it keeps none, as past [`MAX_EXITS`].
/// Over the release lexicon a walk's exits hold at most about 24 KiB of paths; a lexicon whose
/// words run long past a skeleton could make them hold any amount.
pub(crate) const MAX_EXIT_KEY_BYTES: usize = 64 * 1024;

/// The most heap bytes one walk's [`Exits`] hold.
#[cfg(test)]
pub(crate) const MAX_EXITS_HELD: usize =
    MAX_EXITS * std::mem::size_of::<Exit>() + MAX_EXIT_KEY_BYTES;

/// The lexicon words whose skeleton is `automaton`'s, in key order, at most `cap` of them (the
/// first ones), with their outputs: what `fst::Map::search(automaton)` streams, read with the
/// fst's raw nodes so the walk can stop at each [`Exit`] and keep it. With `from` (made for a
/// proper prefix of this skeleton), the walk starts at those exits instead of the root. Returns
/// the words and, when the walk went through the whole lexicon and its exits stayed within
/// [`MAX_EXITS`] and [`MAX_EXIT_KEY_BYTES`], its own exits.
pub(crate) fn walk<D: AsRef<[u8]>>(
    fst: &fst::raw::Fst<D>,
    automaton: &SkeletonAutomaton,
    from: Option<&Exits>,
    cap: usize,
) -> (Vec<SkeletonMatch>, Option<Exits>) {
    struct Frame<'f> {
        node: fst::raw::Node<'f>,
        trans: usize,
        out: u64,
        state: SkeletonState,
        key_len: usize,
    }

    let target = automaton.target.len();
    let mut found = Vec::new();
    let mut exits = Exits {
        skeleton: automaton.target.clone(),
        exits: Vec::new(),
        keys: Vec::new(),
    };
    let mut complete = true;
    let mut key: Vec<u8> = Vec::new();
    let mut stack: Vec<Frame<'_>> = Vec::new();
    let roots: Vec<(fst::raw::CompiledAddr, u64, SkeletonState, &[u8])> = match from {
        None => vec![(fst.root().addr(), 0, automaton.start(), &[][..])],
        Some(from) => from
            .exits
            .iter()
            .map(|e| {
                let state = SkeletonState {
                    matched: from.skeleton.len(),
                    held: Some(e.held),
                    ..automaton.start()
                };
                let key = &from.keys[e.key.0 as usize..e.key.1 as usize];
                (e.addr, e.out, state, key)
            })
            .collect(),
    };
    'walk: for (addr, out, state, root_key) in roots {
        key.clear();
        key.extend_from_slice(root_key);
        let node = fst.node(addr);
        // An exit's own word has the longer skeleton when the held consonant ends it.
        if from.is_some() && node.is_final() && automaton.is_match(&state) {
            if let Ok(word) = std::str::from_utf8(&key) {
                found.push(SkeletonMatch {
                    word: word.to_string(),
                    frequency: out + node.final_output().value(),
                });
                if found.len() >= cap {
                    complete = false;
                    break 'walk;
                }
            }
        }
        stack.push(Frame {
            node,
            trans: 0,
            out,
            state,
            key_len: key.len(),
        });
        while let Some(frame) = stack.last_mut() {
            if frame.trans == frame.node.len() {
                stack.pop();
                continue;
            }
            let t = frame.node.transition(frame.trans);
            frame.trans += 1;
            let state = automaton.accept(&frame.state, t.inp);
            let matched = automaton.is_match(&state);
            if state.dead && !matched {
                continue;
            }
            let out = frame.out + t.out.value();
            key.truncate(frame.key_len);
            key.push(t.inp);
            let node = fst.node(t.addr);
            if matched && node.is_final() {
                if let Ok(word) = std::str::from_utf8(&key) {
                    found.push(SkeletonMatch {
                        word: word.to_string(),
                        frequency: out + node.final_output().value(),
                    });
                    if found.len() >= cap {
                        complete = false;
                        break 'walk;
                    }
                }
            }
            if state.dead {
                continue;
            }
            if state.matched == target && state.pending_len == 0 {
                if let Some(held) = state.held {
                    if !complete {
                        // Past a bound: no exits are kept.
                    } else if exits.exits.len() < MAX_EXITS
                        && exits.keys.len() + key.len() <= MAX_EXIT_KEY_BYTES
                    {
                        let start = exits.keys.len() as u32;
                        exits.keys.extend_from_slice(&key);
                        exits.exits.push(Exit {
                            addr: t.addr,
                            out,
                            held,
                            key: (start, exits.keys.len() as u32),
                        });
                    } else {
                        complete = false;
                        exits.exits = Vec::new();
                        exits.keys = Vec::new();
                    }
                    continue;
                }
            }
            stack.push(Frame {
                node,
                trans: 0,
                out,
                state,
                key_len: key.len(),
            });
        }
    }
    exits.exits.shrink_to_fit();
    exits.keys.shrink_to_fit();
    (found, complete.then_some(exits))
}

fn utf8_expected_len(byte: u8) -> Option<u8> {
    match byte {
        0xc2..=0xdf => Some(2),
        0xe0..=0xef => Some(3),
        0xf0..=0xf4 => Some(4),
        _ => None,
    }
}

fn is_utf8_continuation(byte: u8) -> bool {
    matches!(byte, 0x80..=0xbf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn baseline_and_target_share_a_skeleton() {
        // A vowel-dropped baseline folds to the intended word's skeleton.
        assert_eq!(consonant_skeleton("ক্রল্ম"), consonant_skeleton("করলাম"));
        assert_eq!(consonant_skeleton("দখলাম"), consonant_skeleton("দেখলাম"));
        assert_eq!(consonant_skeleton("ত্মক"), consonant_skeleton("তোমাকে"));
    }

    #[test]
    fn folds_only_identical_phonemes() {
        // Identical-phoneme folds (so মানুষ/মানুশ share a skeleton):
        assert_eq!(consonant_skeleton("শ"), consonant_skeleton("ষ")); // both [ʃ]
        assert_eq!(consonant_skeleton("জ"), consonant_skeleton("য")); // both [dʒ]
        assert_eq!(consonant_skeleton("ণ"), consonant_skeleton("ন")); // both [n]
        assert_eq!(consonant_skeleton("ড়"), consonant_skeleton("ঢ়")); // both [ɽ]
        assert_eq!(consonant_skeleton("মানুষ"), consonant_skeleton("মানুশ"));
    }

    #[test]
    fn nearby_and_distinct_phonemes_stay_distinct() {
        // Nearby but NOT identical — a graded phonetic/keyboard channel handles these:
        assert_ne!(consonant_skeleton("স"), consonant_skeleton("শ")); // [s] vs [ʃ]
        assert_ne!(consonant_skeleton("র"), consonant_skeleton("ড়")); // [ɾ] vs [ɽ]
        assert_ne!(consonant_skeleton("ট"), consonant_skeleton("ত")); // retroflex vs dental
        assert_ne!(consonant_skeleton("ড"), consonant_skeleton("দ"));
        assert_ne!(consonant_skeleton("ক"), consonant_skeleton("খ")); // aspiration is phonemic
        assert_ne!(consonant_skeleton("প"), consonant_skeleton("ফ"));
        assert_ne!(consonant_skeleton("জ"), consonant_skeleton("ঝ")); // জ folds with য, not ঝ
    }

    #[test]
    fn vowels_signs_hasant_and_marks_are_transparent() {
        assert_eq!(consonant_skeleton("আওই"), "");
        assert_eq!(consonant_skeleton("কাজ"), consonant_skeleton("কজ"));
    }

    #[test]
    fn length_band_excludes_singletons_and_overlong() {
        assert!(!is_indexable_skeleton("k"));
        assert!(is_indexable_skeleton("kj"));
    }

    // ---- automaton: it must accept exactly the words with the query skeleton ----

    /// Reference: does `word` have exactly `baseline`'s skeleton (what the automaton must do)?
    fn shares_skeleton(baseline: &str, word: &str) -> bool {
        consonant_skeleton(baseline) == consonant_skeleton(word)
            && is_indexable_skeleton(&consonant_skeleton(baseline))
    }

    /// Drive the automaton over a word's UTF-8 bytes exactly as the fst walk would.
    fn automaton_accepts(baseline: &str, word: &str) -> bool {
        let Some(automaton) = SkeletonAutomaton::for_baseline(baseline) else {
            return false;
        };
        let mut state = automaton.start();
        for &byte in word.as_bytes() {
            if !automaton.can_match(&state) {
                return false;
            }
            state = automaton.accept(&state, byte);
        }
        automaton.is_match(&state)
    }

    #[test]
    fn automaton_matches_skeleton_mates_and_rejects_others() {
        // Cross-check the automaton against the reference skeleton equality on real words.
        let cases = [
            ("ক্রল্ম", "করলাম", true), // vowel-dropped baseline → intended word
            ("করলাম", "করলাম", true), // itself
            ("দখলাম", "দেখলাম", true),
            ("মানুশ", "মানুষ", true), // শ/ষ homophone fold
            ("কর", "করা", true),   // trailing vowel is transparent
            ("কর", "করান", false), // extra consonant ন → longer skeleton, rejected
            ("কর", "কম", false),  // second consonant differs
            ("কর", "আকর", true),  // leading vowel is transparent
        ];
        for (baseline, word, expected) in cases {
            assert_eq!(
                automaton_accepts(baseline, word),
                expected,
                "automaton({baseline}, {word}) should be {expected}"
            );
            // The automaton must agree with the reference definition it implements.
            if is_indexable_skeleton(&consonant_skeleton(baseline)) {
                assert_eq!(
                    automaton_accepts(baseline, word),
                    shares_skeleton(baseline, word),
                    "automaton disagrees with skeleton equality for ({baseline}, {word})"
                );
            }
        }
    }

    #[test]
    fn automaton_folds_phota_like_the_skeleton() {
        // বড় (ব + ড + phota) and its vowelled forms share skeleton bR.
        assert!(automaton_accepts("বড়", "বড়"));
        assert!(automaton_accepts("বড়", "বড়ি"));
        // র (rhotic) must NOT match ড় (flap): distinct phonemes.
        assert!(!automaton_accepts("বর", "বড়"));
    }

    /// A search with the automaton finds exactly the words whose skeleton is the baseline's,
    /// for words made of every consonant (with and without a phota) between vowel signs.
    #[test]
    fn search_finds_every_word_with_the_skeleton() {
        use fst::{IntoStreamer, Streamer};
        let consonants = [
            "ক",
            "র",
            "ড",
            "ড\u{09BC}",
            "ঢ\u{09BC}",
            "য",
            "য\u{09BC}",
            "জ",
            "ম",
            "\u{09DC}",
        ];
        let signs = ["", "া", "ি", "্", "ং"];
        let mut words: Vec<String> = Vec::new();
        for a in consonants {
            for x in signs {
                for b in consonants {
                    for y in signs {
                        words.push(format!("{a}{x}{b}{y}"));
                        words.push(format!("আ{a}{x}{b}{y}ম"));
                    }
                }
            }
        }
        words.sort();
        words.dedup();
        let map = fst::Map::from_iter(words.iter().map(|w| (w.as_bytes(), 1u64))).unwrap();
        for baseline in ["কর", "কড়", "বড়", "যয়", "জয", "করম", "ড়ড", "আকম", "মম্", "ক্র"]
        {
            let Some(automaton) = SkeletonAutomaton::for_baseline(baseline) else {
                continue;
            };
            let mut found = Vec::new();
            let mut stream = map.search(automaton).into_stream();
            while let Some((key, _)) = stream.next() {
                found.push(String::from_utf8(key.to_vec()).unwrap());
            }
            let want: Vec<String> = words
                .iter()
                .filter(|w| shares_skeleton(baseline, w))
                .cloned()
                .collect();
            assert_eq!(found, want, "{baseline}");
        }
    }
}
