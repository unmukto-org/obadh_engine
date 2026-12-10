//! Any bytes as a personal store: import must fail cleanly or give a store that keeps every
//! invariant, exports to bytes it imports again unchanged, and keeps both through learning,
//! unlearning and clearing. Each input is tried as given and with its CRC repaired, against the
//! generation it claims, so mutations reach the checks behind the checksum. Seed with an exported
//! store.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::personal::{crc32, CacheParams, Event, Personal, MAX_BYTES, MAX_ENTRIES, START};

fn check(p: &Personal) {
    if let Err(e) = p.check_invariants() {
        panic!("invariant: {e}");
    }
    assert!(p.len() <= MAX_ENTRIES);
    let out = p.export();
    assert!(out.len() <= MAX_BYTES);
    let again = Personal::import(&out, p.params(), p.generation(), u64::MAX).expect("own export");
    assert_eq!(again.export(), out);
}

fn exercise(bytes: &[u8], marker: u64) {
    let now = 1_765_000_000;
    // Next words read the evidence, with a low floor so most of it counts.
    let params = CacheParams::new(14.0 * 86_400.0, 2.0, 0.5, 1.0).expect("valid");
    let Ok(mut p) = Personal::import(bytes, params, marker, now) else {
        return;
    };
    check(&p);
    for context in ["আমি", START] {
        if let Some(e) = p.evidence(context, now) {
            assert!(e.mass.is_finite() && e.mass > 0.0);
            assert!(e.words.iter().all(|w| w.count >= 0.5));
        }
    }
    let r = p.learn("আমি ", "ভাত", Event::TypedLiteral, false, now);
    let s = p.learn("", "আমি", Event::Tapped, true, now);
    let _ = p.is_protected("ভাত", now);
    check(&p);
    for r in [r, s].into_iter().flatten() {
        p.unlearn(r);
    }
    for id in 0..4 {
        p.unlearn(id);
        p.unlearn(id | (marker & 0xFFFF) << 48);
    }
    check(&p);
    p.clear(p.generation() + 1);
    check(&p);
}

fuzz_target!(|data: &[u8]| {
    let marker = data
        .get(24..32)
        .map_or(0, |g| u64::from_le_bytes(g.try_into().unwrap()));
    exercise(data, marker);
    if data.len() >= 8 {
        let mut fixed = data.to_vec();
        let n = fixed.len() - 4;
        let crc = crc32(&fixed[..n]);
        fixed[n..].copy_from_slice(&crc.to_le_bytes());
        exercise(&fixed, marker);
    }
});
