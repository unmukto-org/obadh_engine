//! Differential: the per-context caches a state keeps never change a result. After any sequence
//! of pushes, truncations, top lists and scores on one state, each answer has the same bits as
//! the same question asked of a state built fresh from its words.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::neural::NeuralLm;

const MODEL: &[u8] = include_bytes!("../../tests/fixtures/neural/tiny.obnlm");

fn bits(v: Vec<f32>) -> Vec<u32> {
    v.into_iter().map(f32::to_bits).collect()
}

fuzz_target!(|data: &[u8]| {
    let lm = NeuralLm::from_bytes(MODEL).unwrap();
    let vocab = lm.vocab_size as u32;
    let fresh = |words: &[u32]| {
        let mut s = lm.new_state();
        for &w in words {
            lm.push(&mut s, w);
        }
        s
    };
    let mut st = lm.new_state();
    for op in data.chunks(2) {
        let arg = op.get(1).copied().unwrap_or(0);
        match op[0] % 4 {
            0 => lm.push(&mut st, u32::from(arg) % vocab),
            1 => st.truncate(usize::from(arg) % (st.len() + 1)),
            2 => {
                let k = usize::from(arg) % (lm.vocab_size + 2);
                let got = lm.top_k_cached(&mut st, k);
                let want = lm.top_k(&fresh(st.tokens()), k);
                let b =
                    |v: &[(u32, f32)]| v.iter().map(|&(i, p)| (i, p.to_bits())).collect::<Vec<_>>();
                assert_eq!(b(&got), b(&want), "top {k} after {:?}", st.tokens());
            }
            _ => {
                let ids: Vec<u32> = (0..=u32::from(arg) % 8)
                    .map(|i| (u32::from(arg) * 31 + i * 7) % vocab)
                    .collect();
                let got = lm.log_probs_of(&mut st, &ids).map(bits);
                let want = lm.log_probs_of(&mut fresh(st.tokens()), &ids).map(bits);
                assert_eq!(got, want, "scores after {:?}", st.tokens());
            }
        }
    }
});
