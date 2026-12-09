//! Any sequence of C ABI calls with any argument bytes against a real (tiny) model: every call
//! returns, outputs honour the snprintf contract, and nothing panics or reads out of bounds.
#![no_main]
use libfuzzer_sys::fuzz_target;
use obadh_engine::cabi::*;
use std::sync::OnceLock;

const MODEL: &[u8] = include_bytes!("../../tests/fixtures/neural/tiny.obnlm");

fn model_path() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let p = std::env::temp_dir().join(format!("obadh-fuzz-{}.obnlm", std::process::id()));
        std::fs::write(&p, MODEL).unwrap();
        p.to_string_lossy().into_owned()
    })
}

fuzz_target!(|data: &[u8]| {
    // The entry points turn panics into fallback values, which would hide them from the fuzzer:
    // any panic aborts here, so it is reported as a crash.
    static HOOK: OnceLock<()> = OnceLock::new();
    HOOK.get_or_init(|| std::panic::set_hook(Box::new(|_| std::process::abort())));
    let path = model_path();
    unsafe {
        let n = obadh_neural_open(path.as_ptr(), path.len());
        assert!(!n.is_null());
        let mut rest = data;
        while let Some((&op, tail)) = rest.split_first() {
            // Each op takes a length byte and that many argument bytes.
            let len = tail.first().copied().unwrap_or(0) as usize;
            let arg = tail.get(1..1 + len.min(tail.len().saturating_sub(1))).unwrap_or(&[]);
            rest = tail.get(1 + arg.len()..).unwrap_or(&[]);
            match op % 6 {
                0 => {
                    let known = obadh_neural_push(n, arg.as_ptr(), arg.len());
                    assert!(known <= 1);
                }
                1 => {
                    let mut out = vec![0u8; arg.first().copied().unwrap_or(0) as usize];
                    let need = obadh_neural_score(n, arg.as_ptr(), arg.len(), out.as_mut_ptr(), out.len());
                    if need > 0 && need <= out.len() {
                        let count = u32::from_le_bytes(out[..4].try_into().unwrap()) as usize;
                        assert_eq!(need, 4 + 5 * count);
                    }
                }
                2 => {
                    let k = u32::from(arg.first().copied().unwrap_or(3));
                    let need = obadh_neural_next(n, k, std::ptr::null_mut(), 0);
                    let mut out = vec![0u8; need];
                    let got = obadh_neural_next(n, k, out.as_mut_ptr(), out.len());
                    assert_eq!(got, need);
                }
                3 => obadh_neural_reset(n),
                4 => {
                    // A well-formed candidate list built from the argument bytes.
                    let mut list = Vec::new();
                    let words: Vec<&[u8]> = arg.split(|&b| b == b' ').take(256).collect();
                    list.extend_from_slice(&(words.len() as u32).to_le_bytes());
                    for w in &words {
                        list.extend_from_slice(&(w.len() as u32).to_le_bytes());
                        list.extend_from_slice(w);
                    }
                    let need = obadh_neural_score(n, list.as_ptr(), list.len(), std::ptr::null_mut(), 0);
                    let mut out = vec![0u8; need];
                    assert_eq!(obadh_neural_score(n, list.as_ptr(), list.len(), out.as_mut_ptr(), out.len()), need);
                }
                _ => {
                    // Null and dangling-length misuse must be refused, not dereferenced.
                    assert_eq!(obadh_neural_push(std::ptr::null_mut(), arg.as_ptr(), arg.len()), 0);
                    assert_eq!(obadh_neural_push(n, std::ptr::null(), 0), obadh_neural_push(n, b"".as_ptr(), 0));
                }
            }
        }
        obadh_neural_free(n);
    }
});
