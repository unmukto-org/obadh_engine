//! The heap a transliteration score takes is bounded by its widest positions, whatever the
//! model holds: each position of the forward pass is let go of once it is done.
//!
//! The model reads `a` as nothing through 64 graphones at no cost, so every pair of them is a
//! state at every position of 24 `a`s, and each position holds megabytes of states. Scoring 24
//! `a`s against ক takes about 24 MiB at its peak; holding every position, it would take about
//! 258 MiB.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

use obadh_engine::autocorrect::TranslitModel;

/// Counts the bytes the process holds on the heap, and the most it has held.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

fn grew(by: isize) {
    let live = LIVE.fetch_add(by, Relaxed) + by;
    PEAK.fetch_max(live, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size() as isize);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size() as isize);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, size) };
        if !q.is_null() {
            grew(size as isize - layout.size() as isize);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A transliteration artifact (`OBTRANS1`, version 1) with these graphones and no n-grams: the
/// word start and end, then the graphones sorted by Roman and Bangla text.
fn artifact(graphones: &[(&str, &str, f32)]) -> Vec<u8> {
    let mut sorted = graphones.to_vec();
    sorted.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    let mut entries = vec![("", "", -1.0_f32), ("", "", -1.0)];
    entries.extend(sorted);
    let (mut roman, mut bangla) = (Vec::new(), Vec::new());
    let mut table = Vec::new();
    let mut unigrams = Vec::new();
    for (r, b, logp) in &entries {
        table.extend_from_slice(&(roman.len() as u32).to_le_bytes());
        table.extend_from_slice(&(bangla.len() as u32).to_le_bytes());
        table.extend_from_slice(&[r.len() as u8, b.len() as u8, 0, 0]);
        roman.extend_from_slice(r.as_bytes());
        bangla.extend_from_slice(b.as_bytes());
        unigrams.extend_from_slice(&logp.to_le_bytes());
        unigrams.extend_from_slice(&0.0_f32.to_le_bytes());
    }
    let mut bytes = b"OBTRANS1".to_vec();
    for value in [
        1,
        entries.len() as u32,
        0,
        0,
        0,
        roman.len() as u32,
        bangla.len() as u32,
        0,
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend(table);
    bytes.extend(unigrams);
    bytes.extend(roman);
    bytes.extend(bangla);
    bytes
}

#[test]
fn a_score_lets_go_of_each_position_once_it_is_done() {
    let mut graphones = vec![("a", "", 0.0f32); 64];
    graphones.push(("a", "ক", 0.0));
    let model = TranslitModel::from_data(artifact(&graphones)).unwrap();
    let roman = "a".repeat(24);

    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let score = model.score_word(&roman, "ক");
    let peak = PEAK.load(Relaxed) - before;

    assert!(score.is_some_and(f32::is_finite));
    assert!(
        peak < 32 << 20,
        "a score took {peak} bytes of heap at its peak"
    );
}
