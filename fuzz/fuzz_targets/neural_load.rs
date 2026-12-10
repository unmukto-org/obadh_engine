//! Any bytes as a model file: loading must fail cleanly or yield a model that scores and predicts
//! without panicking, reading out of bounds or allocating without limit.
//! Seed with tests/fixtures/neural/tiny.obnlm so mutations start from a valid file.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::neural::NeuralLm;

fuzz_target!(|data: &[u8]| {
    let Ok(lm) = NeuralLm::from_bytes(data) else {
        return;
    };
    let mut st = lm.new_state();
    assert!(lm.top_k(&st, 3).is_empty());
    assert!(lm.log_probs_of(&mut st, &[0]).is_none());
    lm.push(&mut st, lm.bos);
    // Ids past the vocabulary are clamped, never indexed raw.
    let probe = [
        0,
        1,
        lm.bos,
        lm.unk,
        u32::MAX,
        (lm.vocab_size as u32).saturating_sub(1),
    ];
    for (i, &id) in probe.iter().enumerate() {
        let lp = lm
            .log_probs_of(&mut st, &probe)
            .expect("state has a hidden vector");
        assert_eq!(lp.len(), probe.len());
        for l in lp {
            assert!(!l.is_nan() && l <= 1e-3, "log-probability {l}");
        }
        for (w, l) in lm.top_k(&st, 4) {
            assert!((w as usize) < lm.vocab_size && w != lm.bos && w != lm.unk && l <= 1e-3);
            assert!(lm.word(w).is_some());
        }
        if i < 3 {
            lm.push(&mut st, id);
        }
    }
    // Slide the window at least once.
    for i in 0..(lm.ctx as u32 + 2).min(200) {
        lm.push(&mut st, i);
    }
    assert!(st.len() <= lm.ctx);
});
