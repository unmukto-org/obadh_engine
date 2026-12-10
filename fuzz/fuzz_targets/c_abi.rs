//! Every C ABI entry point, in any order with any argument bytes, against a full bundle: a
//! lexicon, loanwords, the tiny obadh-lm and a ranker bound to exactly those files. Every call
//! returns; a writer obeys the sizing contract (a short buffer is left untouched, a large one is
//! written only up to the size returned, and the size is the same each time); every record list
//! parses to its exact end with valid UTF-8 text; NULL handles and NULL spans give their empty
//! results. A panic inside the engine aborts, so the fuzzer reports it.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::cabi::*;
use obadh_engine::ObadhEngine;
use std::path::PathBuf;
use std::ptr;
use std::sync::OnceLock;

#[path = "../../tests/support/bundle.rs"]
mod bundle;

const CANARY: u8 = 0xA5;

struct Fixture {
    dir: PathBuf,
    lexicon: Vec<u8>,
    word_emoji: Vec<u8>,
}

fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("obadh-fuzz-c-abi-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let files = bundle::files();
        for (name, bytes) in &files {
            std::fs::write(dir.join(name), bytes).unwrap();
        }
        let lexicon = files[0].1.clone();
        Fixture {
            dir,
            lexicon,
            word_emoji: bundle::word_emoji(),
        }
    })
}

/// Reads the fuzz input as a sequence of small values.
struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn byte(&mut self) -> u8 {
        let (&b, rest) = self.0.split_first().unwrap_or((&0, &[]));
        self.0 = rest;
        b
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes([self.byte(), self.byte(), self.byte(), self.byte()])
    }
    fn u64(&mut self) -> u64 {
        u64::from(self.u32()) | u64::from(self.u32()) << 32
    }
    /// A length byte and that many bytes.
    fn bytes(&mut self) -> &'a [u8] {
        let len = (self.byte() as usize).min(self.0.len());
        let (head, rest) = self.0.split_at(len);
        self.0 = rest;
        head
    }
    /// Raw bytes, or text made from Roman keys or words of the lexicon.
    fn text(&mut self) -> Vec<u8> {
        let raw = self.bytes();
        match raw.first().map_or(0, |b| b % 4) {
            0 => raw.to_vec(),
            1 => ObadhEngine::new()
                .transliterate(&String::from_utf8_lossy(&raw[1..]))
                .into_bytes(),
            _ => String::from_utf8_lossy(&raw[1.min(raw.len())..])
                .into_owned()
                .into_bytes(),
        }
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// A (pointer, length) span: the bytes, or NULL with length 0, or NULL with a non-zero length
/// (an invalid argument the engine must refuse without reading).
fn span(bytes: &[u8], choice: u8) -> (*const u8, usize) {
    match choice % 16 {
        0 => (ptr::null(), 0),
        1 => (ptr::null(), bytes.len().max(1)),
        _ => (bytes.as_ptr(), bytes.len()),
    }
}

/// Runs a writer three ways (sizing, short buffer, large buffer) and returns its bytes and the
/// status of the full call. The size must agree each time; a short buffer stays untouched; a large
/// one is written only up to the size.
fn write(mut f: impl FnMut(*mut u8, usize, *mut u32) -> usize) -> (Vec<u8>, u32) {
    let mut status = u32::MAX;
    let need = f(ptr::null_mut(), 0, &mut status);
    if need > 0 {
        let mut short = vec![CANARY; need - 1];
        assert_eq!(
            f(short.as_mut_ptr(), short.len(), ptr::null_mut()),
            need,
            "short buffer size"
        );
        assert!(short.iter().all(|&b| b == CANARY), "short buffer written");
    }
    let mut out = vec![CANARY; need + 16];
    let mut full_status = u32::MAX;
    assert_eq!(
        f(out.as_mut_ptr(), out.len(), &mut full_status),
        need,
        "size changed"
    );
    assert!(
        out[need..].iter().all(|&b| b == CANARY),
        "wrote past the size"
    );
    // u32::MAX: the call has no status output.
    assert!(
        full_status <= 17 || full_status == u32::MAX,
        "status {full_status}"
    );
    out.truncate(need);
    (out, full_status)
}

const EMPTY_LIST: [u8; 4] = [0; 4];
const EMPTY_RANK: [u8; 12] = [0; 12];

/// On an error status the result is exactly the call's empty value; true when it succeeded.
fn ok_or_empty(out: &[u8], status: u32, empty: &[u8]) -> bool {
    if status == 0 {
        return true;
    }
    assert_eq!(out, empty, "status {status} with a non-empty result");
    false
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        assert!(self.0.len() >= n, "record list ends early");
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn str(&mut self) -> &'a str {
        let len = self.u32() as usize;
        std::str::from_utf8(self.take(len)).expect("record text is UTF-8")
    }
    fn end(&self) {
        assert!(self.0.is_empty(), "record list has trailing bytes");
    }
}

/// `[str][u8 source][u16 edit][u16 roman][u64 frequency][u16 confidence]` records.
fn detailed_records(r: &mut Reader, limit: u32) {
    let count = r.u32();
    assert!(count <= limit.clamp(1, 8), "detailed count {count}");
    for _ in 0..count {
        assert!(!r.str().is_empty());
        assert!(r.u8() <= 12, "unknown source");
        r.take(2 + 2 + 8);
        let confidence = r.u16();
        assert!(confidence <= 1000 || confidence == u16::MAX);
    }
}

/// `[u8 flags][u8 len][emoji]`: the emoji only when exact, within the documented bound.
fn smiley_record(bytes: &[u8]) {
    assert!(bytes.len() >= 2 && bytes.len() <= OBADH_SMILEY_MAX_BYTES);
    let mut r = Reader(bytes);
    let flags = r.u8();
    assert!(flags <= 3, "smiley flags {flags}");
    let len = usize::from(r.u8());
    let emoji = std::str::from_utf8(r.take(len)).expect("smiley emoji is UTF-8");
    assert_eq!(flags & 1 == 1, !emoji.is_empty());
    r.end();
}

/// `[u8 words]`, `[u8 count]`, then `[u8 len][emoji]` per emoji, at most three, within the
/// documented bound; a match covers one to three words and has emoji.
fn word_emoji_record(bytes: &[u8]) {
    assert!(bytes.len() >= 2 && bytes.len() <= OBADH_WORD_EMOJI_MAX_BYTES);
    let mut r = Reader(bytes);
    let words = r.u8();
    let count = r.u8();
    assert!(words <= 3, "word emoji words {words}");
    assert!(count <= 3, "word emoji count {count}");
    assert_eq!(words == 0, count == 0);
    for _ in 0..count {
        let len = usize::from(r.u8());
        assert!(len > 0);
        std::str::from_utf8(r.take(len)).expect("emoji is UTF-8");
    }
    r.end();
}

const OBADH_SMILEY_MAX_BYTES: usize = 8;
const OBADH_WORD_EMOJI_MAX_BYTES: usize = 770;

fn empty_or(bytes: &[u8], parse: impl FnOnce(&mut Reader)) {
    if bytes.is_empty() {
        return;
    }
    let mut r = Reader(bytes);
    parse(&mut r);
    r.end();
}

fn strings(bytes: &[u8], limit: u32) {
    empty_or(bytes, |r| {
        let count = r.u32();
        assert!(count <= limit.clamp(1, 8));
        for _ in 0..count {
            r.str();
        }
    });
}

fn suggestions(bytes: &[u8]) {
    empty_or(bytes, |r| {
        let count = r.u32();
        assert!(count <= 8);
        for _ in 0..count {
            assert!(!r.str().is_empty());
            assert!(r.u8() <= 3);
            assert!(r.f32().is_finite());
        }
    });
}

fn scores(bytes: &[u8]) {
    empty_or(bytes, |r| {
        let count = r.u32();
        assert!(count <= 64);
        for _ in 0..count {
            let lp = r.f32();
            assert!(
                lp.is_finite() || lp == f32::NEG_INFINITY,
                "log-probability {lp}"
            );
            assert!(r.u8() <= 3);
        }
    });
}

fn ranked(bytes: &[u8], mode: u32, gate_limit: u32) {
    empty_or(bytes, |r| {
        let count = r.u32();
        let flags = r.u32();
        let none = r.f32();
        assert!(flags < 16, "rank flags {flags}");
        assert!((0.0..=1.0).contains(&none), "none {none}");
        let mut literals = 0;
        let mut total = 0.0f64;
        for _ in 0..count {
            assert!(!r.str().is_empty());
            let item_flags = r.u8();
            assert!(item_flags <= 3);
            literals += usize::from(item_flags & 1);
            r.take(4);
            let source = r.u8();
            assert!(source <= 12 || source == u8::MAX);
            assert_ne!(source, 11, "rank offered an emoticon");
            r.take(2 + 2 + 8 + 2);
            let p = r.f32();
            assert!((0.0..=1.0).contains(&p), "probability {p}");
            total += f64::from(p);
        }
        if count > 0 {
            assert_eq!(literals, 1, "exactly one literal");
        }
        if flags & 1 != 0 {
            let sum = total + f64::from(none);
            assert!((sum - 1.0).abs() < 1e-3, "probabilities sum to {sum}");
        }
        if mode & 1 != 0 {
            detailed_records(r, gate_limit);
        }
    });
}

fuzz_target!(|data: &[u8]| {
    static HOOK: OnceLock<()> = OnceLock::new();
    HOOK.get_or_init(|| {
        std::panic::set_hook(Box::new(|info| {
            eprintln!("{info}");
            std::process::abort()
        }))
    });
    let fixture = fixture();
    let dir = fixture.dir.to_str().unwrap();
    let mut input = Input(data);
    unsafe {
        let engine = obadh_engine_new();
        let (mut status, mut parts) = (u32::MAX, u32::MAX);
        let model = obadh_model_open(dir.as_ptr(), dir.len(), &mut status, &mut parts);
        assert!(!model.is_null());
        assert_eq!((status, parts & 0xFF), (0, 0b1_1101), "bundle parts");
        let mut personal = obadh_personal_new();
        let mut session = obadh_session_new(model, personal);
        let bare = obadh_session_new(model, ptr::null_mut());
        let mut receipts = Vec::new();
        let mut steps = 0;
        // The latest time any call has passed: the store's clock is never past it.
        let mut latest = 0u64;
        while !input.is_empty() && steps < 64 {
            steps += 1;
            let op = input.byte();
            let choice = input.byte();
            let now = u64::from(input.u32());
            latest = latest.max(now);
            match op % 25 {
                0 | 1 => {
                    let text = input.text();
                    let (p, n) = span(&text, choice);
                    let (out, _) = write(|o, c, _| {
                        if op % 2 == 0 {
                            obadh_transliterate(engine, p, n, o, c)
                        } else {
                            obadh_transliterate_lenient(engine, p, n, o, c)
                        }
                    });
                    assert!(std::str::from_utf8(&out).is_ok());
                }
                2 => {
                    let keys = input.text();
                    let (p, n) = span(&keys, choice);
                    let (out, status) = write(|o, c, s| obadh_transliterate_keys(p, n, o, c, s));
                    ok_or_empty(&out, status, &[]);
                    assert!(std::str::from_utf8(&out).is_ok());
                }
                3 => {
                    let keys = input.text();
                    let limit = input.u32() % 12;
                    let (p, n) = span(&keys, choice);
                    let (out, status) =
                        write(|o, c, s| obadh_model_detailed(model, p, n, limit, o, c, s));
                    if ok_or_empty(&out, status, &EMPTY_LIST) {
                        empty_or(&out, |r| detailed_records(r, limit));
                    }
                }
                4 => {
                    let word = input.text();
                    let limit = input.u32() % 12;
                    let (p, n) = span(&word, choice);
                    let (out, _) =
                        write(|o, c, _| obadh_model_alternatives(model, p, n, limit, o, c));
                    strings(&out, limit);
                }
                5 => {
                    let word = input.text();
                    let (p, n) = span(&word, choice);
                    let _ = obadh_model_frequency(model, p, n);
                    assert!(obadh_model_part_status(model, input.u32()) <= 17);
                    assert_ne!(obadh_model_fingerprint(model), 0);
                }
                6 => {
                    let bytes = input.bytes();
                    let (p, n) = span(bytes, choice);
                    assert!(obadh_personal_import(personal, p, n, input.u64(), now) <= 17);
                }
                7 => {
                    // Export, then import into a fresh store at the store's own clear generation:
                    // what one writes the other reads, and writes again unchanged.
                    let (out, _) = write(|o, c, _| obadh_personal_export(personal, o, c));
                    let fresh = obadh_personal_new();
                    if !out.is_empty() {
                        let marker = obadh_personal_generation(personal);
                        assert_eq!(
                            obadh_personal_import(fresh, out.as_ptr(), out.len(), marker, latest),
                            0,
                            "export does not import"
                        );
                        let (again, _) = write(|o, c, _| obadh_personal_export(fresh, o, c));
                        assert_eq!(again, out, "export round trip");
                    }
                    obadh_personal_free(fresh);
                }
                8 => {
                    let committed = input.text();
                    let word = input.text();
                    let (cp, cn) = span(&committed, choice);
                    let (wp, wn) = span(&word, input.byte());
                    let event = input.u32() % 8;
                    let mut status = u32::MAX;
                    let receipt = obadh_personal_learn(
                        personal,
                        model,
                        cp,
                        cn,
                        wp,
                        wn,
                        event,
                        now,
                        &mut status,
                    );
                    assert!(status <= 17);
                    if receipt != 0 {
                        receipts.push(receipt);
                    }
                }
                9 => {
                    let receipt = if choice % 4 != 0 && !receipts.is_empty() {
                        receipts[choice as usize % receipts.len()]
                    } else {
                        input.u64()
                    };
                    assert!(obadh_personal_unlearn(personal, receipt) <= 17);
                }
                10 => {
                    let generation = if choice % 2 == 0 {
                        obadh_personal_generation(personal)
                    } else {
                        input.u64()
                    };
                    obadh_personal_clear(personal, generation);
                }
                11 => {
                    let word = input.text();
                    let (p, n) = span(&word, choice);
                    let score = f64::from_bits(input.u64());
                    assert!(
                        obadh_personal_restore_protection(personal, p, n, score, input.u64(), now)
                            <= 17
                    );
                    assert!(obadh_personal_is_protected(personal, p, n, now) <= 1);
                }
                12 => {
                    let committed = input.text();
                    let (p, n) = span(&committed, choice);
                    assert!(obadh_session_sync(session, p, n) <= 17);
                }
                13 | 14 => {
                    let committed = input.text();
                    let keys = if choice & 0x80 != 0 {
                        input.text()
                    } else {
                        Vec::new()
                    };
                    let limit = input.u32() % 12;
                    let s = if op % 2 == 0 { session } else { bare };
                    let (cp, cn) = span(&committed, choice);
                    let (out, status) = write(|o, c, st| {
                        obadh_session_suggest(
                            s,
                            cp,
                            cn,
                            keys.as_ptr(),
                            keys.len(),
                            limit,
                            now,
                            o,
                            c,
                            st,
                        )
                    });
                    if ok_or_empty(&out, status, &EMPTY_LIST) {
                        suggestions(&out);
                    }
                }
                15 => {
                    let committed = input.text();
                    let mut list = Vec::new();
                    if choice & 1 == 0 {
                        let words: Vec<Vec<u8>> =
                            (0..input.byte() % 70).map(|_| input.text()).collect();
                        list.extend_from_slice(&(words.len() as u32).to_le_bytes());
                        for w in &words {
                            list.extend_from_slice(&(w.len() as u32).to_le_bytes());
                            list.extend_from_slice(w);
                        }
                    } else {
                        list.extend_from_slice(input.bytes());
                    }
                    let (cp, cn) = span(&committed, choice >> 1);
                    let (out, status) = write(|o, c, s| {
                        obadh_session_score(session, cp, cn, list.as_ptr(), list.len(), o, c, s)
                    });
                    if ok_or_empty(&out, status, &EMPTY_LIST) {
                        scores(&out);
                    }
                }
                16 | 17 => {
                    let committed = input.text();
                    let keys = input.text();
                    let mode = if choice & 0x40 != 0 {
                        input.u32()
                    } else {
                        u32::from(choice & 1)
                    };
                    let gate_limit = input.u32() % 12;
                    let s = if op % 2 == 0 { session } else { bare };
                    let (cp, cn) = span(&committed, choice >> 1);
                    let (kp, kn) = span(&keys, input.byte());
                    let (out, status) = write(|o, c, st| {
                        obadh_session_rank(s, cp, cn, kp, kn, now, mode, gate_limit, o, c, st)
                    });
                    if ok_or_empty(&out, status, &EMPTY_RANK) {
                        ranked(&out, mode, gate_limit);
                    }
                }
                18 => {
                    // A session over a fresh store, dropped and remade mid-sequence.
                    obadh_session_free(session);
                    obadh_personal_free(personal);
                    personal = obadh_personal_new();
                    session = obadh_session_new(model, personal);
                    receipts.clear();
                }
                19 => {
                    // NULL handles: every call returns its empty result and status 1.
                    let a = b"a".as_ptr();
                    let empty = |f: &mut dyn FnMut(*mut u8, usize, *mut u32) -> usize,
                                 want: &[u8],
                                 has_status: bool| {
                        let (out, status) = write(f);
                        assert_eq!(out, want);
                        if has_status {
                            assert_eq!(status, 1);
                        }
                    };
                    empty(
                        &mut |o, c, _| obadh_transliterate(ptr::null(), a, 1, o, c),
                        &[],
                        false,
                    );
                    empty(
                        &mut |o, c, s| obadh_model_detailed(ptr::null(), a, 1, 4, o, c, s),
                        &EMPTY_LIST,
                        true,
                    );
                    empty(
                        &mut |o, c, _| obadh_model_alternatives(ptr::null(), a, 1, 4, o, c),
                        &EMPTY_LIST,
                        false,
                    );
                    empty(
                        &mut |o, c, _| obadh_personal_export(ptr::null(), o, c),
                        &[],
                        false,
                    );
                    empty(
                        &mut |o, c, s| {
                            obadh_session_rank(
                                ptr::null_mut(),
                                ptr::null(),
                                0,
                                a,
                                1,
                                now,
                                0,
                                1,
                                o,
                                c,
                                s,
                            )
                        },
                        &EMPTY_RANK,
                        true,
                    );
                    empty(
                        &mut |o, c, s| {
                            obadh_session_suggest(
                                ptr::null_mut(),
                                ptr::null(),
                                0,
                                ptr::null(),
                                0,
                                4,
                                now,
                                o,
                                c,
                                s,
                            )
                        },
                        &EMPTY_LIST,
                        true,
                    );
                    empty(
                        &mut |o, c, s| {
                            obadh_session_score(
                                ptr::null_mut(),
                                ptr::null(),
                                0,
                                ptr::null(),
                                0,
                                o,
                                c,
                                s,
                            )
                        },
                        &EMPTY_LIST,
                        true,
                    );
                    empty(
                        &mut |o, c, s| obadh_model_word_emoji(ptr::null(), a, 1, o, c, s),
                        &[0, 0],
                        true,
                    );
                    assert_eq!(obadh_model_frequency(ptr::null(), a, 1), 0);
                    assert_eq!(obadh_model_fingerprint(ptr::null()), 0);
                    let mut status = u32::MAX;
                    assert_eq!(
                        obadh_personal_learn(
                            ptr::null_mut(),
                            model,
                            ptr::null(),
                            0,
                            a,
                            1,
                            0,
                            now,
                            &mut status
                        ),
                        0
                    );
                    assert_eq!(status, 1);
                    assert_eq!(obadh_session_sync(ptr::null_mut(), ptr::null(), 0), 1);
                    assert_eq!(obadh_personal_unlearn(ptr::null_mut(), 1), 1);
                    assert_eq!(obadh_personal_is_protected(ptr::null(), a, 1, now), 0);
                    assert!(obadh_session_new(ptr::null(), personal).is_null());
                    obadh_model_free(ptr::null_mut());
                    obadh_personal_free(ptr::null_mut());
                    obadh_session_free(ptr::null_mut());
                    obadh_engine_free(ptr::null_mut());
                }
                20 => {
                    // A damaged lexicon in a bundle of its own: refused, never trusted.
                    let bytes = input.bytes();
                    let damaged = fixture.dir.with_extension("damaged");
                    let _ = std::fs::create_dir_all(&damaged);
                    let mut lexicon = fixture.lexicon.clone();
                    for (i, &b) in bytes.iter().enumerate() {
                        let at = (i * 7919 + usize::from(choice)) % lexicon.len();
                        lexicon[at] ^= b;
                    }
                    std::fs::write(damaged.join("bn.fst"), &lexicon).unwrap();
                    let path = damaged.to_str().unwrap();
                    let (mut status, mut parts) = (u32::MAX, u32::MAX);
                    let m = obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts);
                    if m.is_null() {
                        assert!(status == 8 || status == 9, "open status {status}");
                    } else {
                        let keys = b"bangla";
                        let _ = write(|o, c, s| {
                            obadh_model_detailed(m, keys.as_ptr(), keys.len(), 8, o, c, s)
                        });
                        obadh_model_free(m);
                    }
                }
                21 => {
                    let keys = input.text();
                    let mode = input.u32() % 3;
                    let (p, n) = span(&keys, choice);
                    let (out, status) = write(|o, c, s| obadh_smiley(p, n, mode, o, c, s));
                    if ok_or_empty(&out, status, &[0, 0]) {
                        smiley_record(&out);
                    }
                }
                22 => {
                    let word = input.text();
                    let (p, n) = span(&word, choice);
                    let (out, status) =
                        write(|o, c, s| obadh_model_word_emoji(model, p, n, o, c, s));
                    if ok_or_empty(&out, status, &[0, 0]) {
                        word_emoji_record(&out);
                    }
                }
                23 => {
                    // A damaged word emoji file beside the good lexicon: refused, or every answer
                    // stays within its record.
                    let bytes = input.bytes();
                    let damaged = fixture.dir.with_extension("emoji");
                    let _ = std::fs::create_dir_all(&damaged);
                    std::fs::write(damaged.join("bn.fst"), &fixture.lexicon).unwrap();
                    let mut file = fixture.word_emoji.clone();
                    for (i, &b) in bytes.iter().enumerate() {
                        let at = (i * 7919 + usize::from(choice)) % file.len();
                        file[at] ^= b;
                    }
                    std::fs::write(damaged.join("bn_emoji.bin"), &file).unwrap();
                    let path = damaged.to_str().unwrap();
                    let (mut status, mut parts) = (u32::MAX, u32::MAX);
                    let m = obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts);
                    assert!(!m.is_null(), "open status {status}");
                    let part = obadh_model_part_status(m, 4);
                    assert!(part == 0 || part == 9, "word emoji part {part}");
                    assert_eq!(parts >> 4 & 1 == 1, part == 0);
                    for word in ["বাংলা", "ভালো", "আমি", "বা", "x", "আজ শুভ কামনা", "শুভ জন্মদিন।"] {
                        let (out, status) = write(|o, c, s| {
                            obadh_model_word_emoji(m, word.as_ptr(), word.len(), o, c, s)
                        });
                        assert_eq!(status, 0);
                        word_emoji_record(&out);
                    }
                    obadh_model_free(m);
                }
                _ => {
                    let (out, _) = write(|o, c, _| obadh_engine_version(o, c));
                    assert!(std::str::from_utf8(&out).is_ok());
                    assert_eq!(obadh_abi_version(), 4);
                }
            }
        }
        obadh_session_free(bare);
        obadh_session_free(session);
        obadh_personal_free(personal);
        obadh_model_free(model);
        obadh_engine_free(engine);
    }
});
