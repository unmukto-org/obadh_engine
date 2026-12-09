//! Any bytes as a ranker artifact: loading must fail cleanly or yield a ranker that scores and
//! ranks any inputs (NaN and infinities included) without panicking, looping or reading out of
//! bounds. Each input is tried as given and with its checksum repaired, so mutations reach the
//! structural checks behind the checksum. Seed with a packed artifact (obadh-rank-pack).
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::artifact_fingerprint;
use obadh_engine::rank::{Ranker, N_FEATURES};

fn exercise(bytes: &[u8]) {
    let Ok(ranker) = Ranker::from_bytes(bytes) else {
        return;
    };
    let rows = [
        [0.0f32; N_FEATURES],
        [1.0; N_FEATURES],
        [-50.0; N_FEATURES],
        [f32::NAN; N_FEATURES],
        [f32::INFINITY; N_FEATURES],
        [f32::NEG_INFINITY; N_FEATURES],
    ];
    for row in &rows {
        let _ = ranker.score(row);
    }
    let (ranked, none) = ranker.rank(&rows[..3]);
    assert_eq!(ranked.len(), 3);
    let total = ranked.iter().map(|r| r.probability).sum::<f32>() + none;
    assert!((total - 1.0).abs() < 1e-3, "probabilities sum to {total}");
    let (empty, none) = ranker.rank(&[]);
    assert!(empty.is_empty() && (none - 1.0).abs() < 1e-6);
}

fuzz_target!(|data: &[u8]| {
    exercise(data);
    if data.len() >= 8 {
        let mut fixed = data.to_vec();
        let body = fixed.len() - 8;
        let sum = artifact_fingerprint(&fixed[..body]);
        fixed[body..].copy_from_slice(&sum.to_le_bytes());
        exercise(&fixed);
    }
});
