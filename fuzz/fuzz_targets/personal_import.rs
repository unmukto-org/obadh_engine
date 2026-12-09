//! Any bytes as a personal store: import must fail cleanly or give a store that exports to bytes
//! it imports again unchanged, and that keeps working through learning and unlearning. Each input
//! is tried as given and with its CRC repaired, so mutations reach the checks behind it. Seed with
//! an exported store.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::personal::{crc32, CacheParams, Event, Personal, MAX_BYTES, MAX_ENTRIES};

fn exercise(bytes: &[u8]) {
    let Ok(mut p) = Personal::import(bytes, CacheParams::DEFAULT) else {
        return;
    };
    let out = p.export();
    let again = Personal::import(&out, CacheParams::DEFAULT).expect("own export imports");
    assert_eq!(again.export(), out);
    let now = 1_765_000_000;
    let _ = p.probability(Some("আমি"), "ভাত", now);
    let _ = p.candidates(Some("আমি"), now, 5);
    let r = p.learn("আমি ", "ভাত", Event::TypedLiteral, false, now);
    let _ = p.is_protected("ভাত", now);
    if let Some(r) = r {
        p.unlearn(r);
    }
    for id in 0..4 {
        p.unlearn(id);
    }
    assert!(p.len() <= MAX_ENTRIES && p.export().len() <= MAX_BYTES);
}

fuzz_target!(|data: &[u8]| {
    exercise(data);
    if data.len() >= 36 {
        let mut fixed = data.to_vec();
        let crc = crc32(&fixed[36..]);
        fixed[32..36].copy_from_slice(&crc.to_le_bytes());
        exercise(&fixed);
    }
});
