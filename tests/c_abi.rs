//! The C ABI through its own boundary: every call, NULL handles, span rules, statuses, sizing
//! calls, record layouts, and the personal store's round trip. Synthetic artifacts (a two-word
//! lexicon and the tiny test model), so it runs everywhere.

#![cfg(all(feature = "cabi", not(target_arch = "wasm32")))]

use std::path::{Path, PathBuf};
use std::ptr;

use obadh_engine::cabi::*;

const OK: u32 = 0;
const NULL_HANDLE: u32 = 1;
const INVALID_ARGUMENT: u32 = 2;
const INVALID_UTF8: u32 = 3;
const TOO_LONG: u32 = 5;
const UNSUPPORTED: u32 = 6;
const NO_MODEL: u32 = 7;
const UNREADABLE: u32 = 8;
const INVALID_ARTIFACT: u32 = 9;
const PERSONAL_CORRUPT: u32 = 12;
const UNKNOWN_EVENT: u32 = 15;
const UNKNOWN_RECEIPT: u32 = 16;
const NOT_SUPPLIED: u32 = 17;

fn lexicon() -> Vec<u8> {
    let mut builder = fst::MapBuilder::memory();
    for (word, freq) in [("বাংলা", 10_000u64), ("বাংলাদেশ", 8_000)] {
        builder.insert(word, freq).unwrap();
    }
    builder.into_inner().unwrap()
}

fn bundle_dir(name: &str, with_model: bool) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("obadh-c-abi-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("bn.fst"), lexicon()).unwrap();
    if with_model {
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/neural/tiny.obnlm"
            ),
            dir.join("obadh-lm.obnlm"),
        )
        .unwrap();
    }
    dir
}

unsafe fn open(dir: &Path) -> (*mut ObadhModel, u32, u32) {
    let path = dir.to_str().unwrap();
    let (mut status, mut parts) = (u32::MAX, u32::MAX);
    let m = obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts);
    (m, status, parts)
}

/// Size, then write; the sizing call must write nothing and agree with the second call.
unsafe fn call(mut f: impl FnMut(*mut u8, usize, *mut u32) -> usize) -> (Vec<u8>, u32) {
    let mut status = u32::MAX;
    let needed = f(ptr::null_mut(), 0, &mut status);
    let mut buf = vec![0xAAu8; needed + 3];
    let mut again = u32::MAX;
    assert_eq!(f(buf.as_mut_ptr(), buf.len(), &mut again), needed);
    assert_eq!(status, again);
    assert!(
        buf[needed..].iter().all(|&b| b == 0xAA),
        "wrote past the result"
    );
    buf.truncate(needed);
    (buf, status)
}

struct Reader<'a>(&'a [u8], usize);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let b = &self.0[self.1..self.1 + n];
        self.1 += n;
        b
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
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn str(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8(self.take(n).to_vec()).unwrap()
    }
    fn done(&self) -> bool {
        self.1 == self.0.len()
    }
}

fn words(list: &[&str]) -> Vec<u8> {
    let mut out = (list.len() as u32).to_le_bytes().to_vec();
    for w in list {
        out.extend_from_slice(&(w.len() as u32).to_le_bytes());
        out.extend_from_slice(w.as_bytes());
    }
    out
}

#[test]
fn opening_reports_status_and_parts() {
    unsafe {
        let dir = bundle_dir("open", true);
        let (m, status, parts) = open(&dir);
        assert!(!m.is_null());
        assert_eq!(status, OK);
        assert_eq!(parts, 0b0100 | NOT_SUPPLIED << 8);
        assert_eq!(obadh_model_part_status(m, 0), NOT_SUPPLIED);
        assert_eq!(obadh_model_part_status(m, 2), OK);
        assert_eq!(obadh_model_part_status(m, 4), NOT_SUPPLIED);
        assert_eq!(obadh_model_part_status(m, 5), INVALID_ARGUMENT);
        assert_ne!(obadh_model_fingerprint(m), 0);
        obadh_model_free(m);

        std::fs::write(dir.join("bn.fst"), b"junk").unwrap();
        let (m, status, parts) = open(&dir);
        assert!(m.is_null());
        assert_eq!((status, parts), (INVALID_ARTIFACT, 0));
        std::fs::remove_file(dir.join("bn.fst")).unwrap();
        let (m, status, _) = open(&dir);
        assert!(m.is_null());
        assert_eq!(status, UNREADABLE);

        let mut status = u32::MAX;
        assert!(obadh_model_open(ptr::null(), 0, &mut status, ptr::null_mut()).is_null());
        assert_eq!(status, INVALID_ARGUMENT);
        assert!(obadh_model_open(ptr::null(), 3, &mut status, ptr::null_mut()).is_null());
        assert_eq!(status, INVALID_ARGUMENT);
        assert!(obadh_model_open([0xff].as_ptr(), 1, &mut status, ptr::null_mut()).is_null());
        assert_eq!(status, INVALID_UTF8);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn null_handles_give_empty_results() {
    unsafe {
        assert_eq!(obadh_model_fingerprint(ptr::null()), 0);
        assert_eq!(obadh_model_part_status(ptr::null(), 0), NULL_HANDLE);
        assert_eq!(obadh_model_frequency(ptr::null(), b"x".as_ptr(), 1), 0);
        let (b, s) =
            call(|o, c, st| obadh_model_detailed(ptr::null(), b"a".as_ptr(), 1, 8, o, c, st));
        assert_eq!((b, s), (vec![0; 4], NULL_HANDLE));
        let (b, s) = call(|o, c, st| {
            obadh_session_rank(
                ptr::null_mut(),
                ptr::null(),
                0,
                b"a".as_ptr(),
                1,
                0,
                0,
                0,
                o,
                c,
                st,
            )
        });
        assert_eq!((b, s), (vec![0; 12], NULL_HANDLE));
        let (b, s) = call(|o, c, st| {
            obadh_session_suggest(
                ptr::null_mut(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                4,
                0,
                o,
                c,
                st,
            )
        });
        assert_eq!((b, s), (vec![0; 4], NULL_HANDLE));
        assert!(obadh_session_new(ptr::null(), ptr::null_mut()).is_null());
        assert_eq!(
            obadh_session_sync(ptr::null_mut(), ptr::null(), 0),
            NULL_HANDLE
        );
        assert_eq!(obadh_personal_unlearn(ptr::null_mut(), 1), NULL_HANDLE);
        assert_eq!(
            obadh_personal_import(ptr::null_mut(), ptr::null(), 0, 0, 0),
            NULL_HANDLE
        );
        assert_eq!(obadh_personal_generation(ptr::null()), 0);
        let mut st = u32::MAX;
        assert_eq!(
            obadh_personal_learn(
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                0,
                b"x".as_ptr(),
                1,
                0,
                0,
                &mut st
            ),
            0
        );
        assert_eq!(st, NULL_HANDLE);
        obadh_model_free(ptr::null_mut());
        obadh_session_free(ptr::null_mut());
        obadh_personal_free(ptr::null_mut());
    }
}

#[test]
fn the_generator_calls_and_the_preview() {
    unsafe {
        let dir = bundle_dir("gen", false);
        let (m, _, _) = open(&dir);
        let w = "বাংলা";
        assert_eq!(obadh_model_frequency(m, w.as_ptr(), w.len()), 10_000);

        let (b, s) = call(|o, c, st| obadh_transliterate_keys(b"utqpol".as_ptr(), 6, o, c, st));
        assert_eq!(s, OK);
        assert_eq!(
            String::from_utf8(b).unwrap(),
            obadh_engine::ObadhEngine::new().transliterate("ut``pol")
        );
        let (b, s) = call(|o, c, st| obadh_transliterate_keys(ptr::null(), 0, o, c, st));
        assert_eq!((b.len(), s), (0, OK));
        let long = "a".repeat(65);
        let (b, s) = call(|o, c, st| obadh_transliterate_keys(long.as_ptr(), long.len(), o, c, st));
        assert_eq!((b.len(), s), (0, TOO_LONG));

        let (b, s) = call(|o, c, st| obadh_model_detailed(m, b"bangla".as_ptr(), 6, 8, o, c, st));
        assert_eq!(s, OK);
        let mut r = Reader(&b, 0);
        let n = r.u32();
        assert!((1..=8).contains(&n));
        for _ in 0..n {
            r.str();
            r.u8();
            r.u16();
            r.u16();
            r.u64();
            r.u16();
        }
        assert!(r.done());
        let (b, s) = call(|o, c, st| obadh_model_detailed(m, b"bangla".as_ptr(), 6, 1, o, c, st));
        assert_eq!((s, u32::from_le_bytes(b[..4].try_into().unwrap())), (OK, 1));
        let (b, s) = call(|o, c, st| obadh_model_detailed(m, ptr::null(), 0, 8, o, c, st));
        assert_eq!((b, s), (vec![0; 4], OK));
        let (b, s) = call(|o, c, st| obadh_model_detailed(m, [0xff].as_ptr(), 1, 8, o, c, st));
        assert_eq!((b, s), (vec![0; 4], INVALID_UTF8));

        let (b, _) = call(|o, c, _| obadh_model_alternatives(m, w.as_ptr(), w.len(), 4, o, c));
        assert!(u32::from_le_bytes(b[..4].try_into().unwrap()) <= 4);
        obadh_model_free(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn rank_falls_back_without_a_ranker_and_carries_the_gate() {
    unsafe {
        let dir = bundle_dir("rank", true);
        let (m, _, _) = open(&dir);
        let s = obadh_session_new(m, ptr::null_mut());
        obadh_model_free(m); // the session keeps the model alive
        let c = "আমি ";
        let rank = |keys: &str, mode: u32, gate: u32| {
            call(|o, cap, st| {
                obadh_session_rank(
                    s,
                    c.as_ptr(),
                    c.len(),
                    keys.as_ptr(),
                    keys.len(),
                    0,
                    mode,
                    gate,
                    o,
                    cap,
                    st,
                )
            })
        };
        let (b, st) = rank("bangla", 0, 0);
        assert_eq!(st, OK);
        let mut r = Reader(&b, 0);
        let (n, flags, none) = (r.u32(), r.u32(), r.f32());
        assert_eq!(flags, 1 << 2, "no ranker, model present, no probabilities");
        assert_eq!(none, 0.0);
        let mut literals = 0;
        for i in 0..n {
            let text = r.str();
            let item_flags = r.u8();
            let g = r.u32();
            let (_source, _edit, _rrc, _freq, _conf) = (r.u8(), r.u16(), r.u16(), r.u64(), r.u16());
            assert_eq!(r.f32(), 0.0);
            if item_flags & 1 != 0 {
                literals += 1;
                assert_eq!(i, 0, "the fallback keeps the literal first");
                assert_eq!(
                    text,
                    obadh_engine::ObadhEngine::new().transliterate("bangla")
                );
            }
            assert_eq!(item_flags & 2, 0, "no proposals without a ranker");
            assert!(g == u32::MAX || g < 8);
        }
        assert_eq!(literals, 1);
        assert!(r.done());

        // The gate section follows, at its own limit.
        let (b, st) = rank("bangla", 1, 2);
        assert_eq!(st, OK);
        let (plain, _) = rank("bangla", 0, 0);
        assert!(b.starts_with(&plain));
        let mut r = Reader(&b[plain.len()..], 0);
        assert!(r.u32() <= 2);

        let (b, st) = rank("", 1, 8);
        assert_eq!(st, OK);
        assert_eq!(&b[..12], &[0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        let (b, st) = rank("bangla", 2, 0);
        assert_eq!((b, st), (vec![0; 12], UNSUPPORTED));
        let (b, st) = call(|o, cap, st| {
            obadh_session_rank(s, ptr::null(), 2, b"a".as_ptr(), 1, 0, 0, 0, o, cap, st)
        });
        assert_eq!((b, st), (vec![0; 12], INVALID_ARGUMENT));
        obadh_session_free(s);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn next_words_and_scores_need_the_model() {
    unsafe {
        let dir = bundle_dir("lm", true);
        let (m, _, _) = open(&dir);
        let s = obadh_session_new(m, ptr::null_mut());
        assert_eq!(obadh_session_sync(s, ptr::null(), 0), OK);
        let (b, st) = call(|o, c, st| {
            obadh_session_suggest(s, ptr::null(), 0, ptr::null(), 0, 20, 0, o, c, st)
        });
        assert_eq!(st, OK);
        let mut r = Reader(&b, 0);
        let n = r.u32();
        assert!(n <= 8);
        for _ in 0..n {
            r.str();
            assert_eq!(
                r.u8(),
                2,
                "cold: offered by the model, no personal evidence"
            );
            assert!(r.f32().is_finite());
        }
        assert!(r.done());
        let (b, st) = call(|o, c, st| {
            obadh_session_suggest(s, ptr::null(), 0, b"a".as_ptr(), 1, 4, 0, o, c, st)
        });
        assert_eq!((b, st), (vec![0; 4], UNSUPPORTED));

        let list = words(&["আমি", "zzz"]);
        let (b, st) = call(|o, c, st| {
            obadh_session_score(s, ptr::null(), 0, list.as_ptr(), list.len(), o, c, st)
        });
        assert_eq!(st, OK);
        let mut r = Reader(&b, 0);
        assert_eq!(r.u32(), 2);
        for _ in 0..2 {
            assert!(r.f32().is_finite());
            r.u8();
        }
        assert!(r.done());
        let bad = [1, 0, 0];
        let (b, st) = call(|o, c, st| {
            obadh_session_score(s, ptr::null(), 0, bad.as_ptr(), bad.len(), o, c, st)
        });
        assert_eq!((b, st), (vec![0; 4], 4));
        obadh_session_free(s);
        obadh_model_free(m);

        let bare = bundle_dir("bare", false);
        let (m, _, _) = open(&bare);
        let s = obadh_session_new(m, ptr::null_mut());
        assert_eq!(obadh_session_sync(s, ptr::null(), 0), NO_MODEL);
        let (b, st) = call(|o, c, st| {
            obadh_session_score(s, ptr::null(), 0, list.as_ptr(), list.len(), o, c, st)
        });
        assert_eq!((b, st), (vec![0; 4], NO_MODEL));
        obadh_session_free(s);
        obadh_model_free(m);
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&bare).unwrap();
    }
}

#[test]
fn the_personal_store_learns_unlearns_and_round_trips() {
    unsafe {
        let dir = bundle_dir("personal", true);
        let (m, _, _) = open(&dir);
        let p = obadh_personal_new();
        let now = 1_765_000_000;
        let (c, w) = ("আমি ", "ভালো");
        let mut st = u32::MAX;
        // Enough uses after the context to outweigh the model's prior there (design 5.2).
        for _ in 0..40 {
            obadh_personal_learn(
                p,
                m,
                c.as_ptr(),
                c.len(),
                w.as_ptr(),
                w.len(),
                0,
                now,
                &mut st,
            );
            assert_eq!(st, OK);
        }
        let receipt = obadh_personal_learn(
            p,
            m,
            c.as_ptr(),
            c.len(),
            w.as_ptr(),
            w.len(),
            2,
            now,
            &mut st,
        );
        assert_eq!(st, OK);
        assert_ne!(receipt, 0);
        assert_eq!(
            obadh_personal_learn(
                p,
                m,
                c.as_ptr(),
                c.len(),
                w.as_ptr(),
                w.len(),
                99,
                now,
                &mut st
            ),
            0
        );
        assert_eq!(st, UNKNOWN_EVENT);

        // The store's word reaches next-word suggestions after the same context.
        let s = obadh_session_new(m, p);
        let (b, _) = call(|o, cap, st| {
            obadh_session_suggest(s, c.as_ptr(), c.len(), ptr::null(), 0, 8, now, o, cap, st)
        });
        let mut r = Reader(&b, 0);
        let n = r.u32();
        let mut seen = false;
        for _ in 0..n {
            let text = r.str();
            let flags = r.u8();
            r.f32();
            if text == w {
                seen = true;
                assert_eq!(flags & 1, 1);
            }
        }
        assert!(seen);
        obadh_session_free(s);

        let (snapshot, _) = call(|o, cap, _| obadh_personal_export(p, o, cap));
        let marker = obadh_personal_generation(p);
        let q = obadh_personal_new();
        assert_eq!(
            obadh_personal_import(q, snapshot.as_ptr(), snapshot.len(), marker, now),
            OK
        );
        let (again, _) = call(|o, cap, _| obadh_personal_export(q, o, cap));
        assert_eq!(snapshot, again);
        assert_eq!(
            obadh_personal_import(q, b"junk".as_ptr(), 4, marker, now),
            PERSONAL_CORRUPT
        );
        let (kept, _) = call(|o, cap, _| obadh_personal_export(q, o, cap));
        assert_eq!(kept, snapshot, "a failed import leaves the store as it was");

        let r = obadh_personal_new();
        assert_eq!(
            obadh_personal_import(r, snapshot.as_ptr(), snapshot.len(), marker + 1, now),
            OK
        );
        assert_eq!(
            obadh_personal_generation(r),
            marker + 1,
            "older than the clear: empty"
        );
        obadh_personal_free(r);

        assert_eq!(obadh_personal_unlearn(p, receipt), OK);
        assert_eq!(obadh_personal_unlearn(p, receipt), UNKNOWN_RECEIPT);
        let g = obadh_personal_generation(p);
        obadh_personal_clear(p, g + 1);
        assert_eq!(obadh_personal_generation(p), g + 1);
        assert_eq!(obadh_personal_is_protected(p, w.as_ptr(), w.len(), now), 0);

        obadh_personal_free(p);
        obadh_personal_free(q);
        obadh_model_free(m);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
