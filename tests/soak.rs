//! Soak (design 11.9): 100,000 simulated keystrokes with random edits over the release files, in
//! one session with one personal store, as a keyboard drives the engine. Live heap memory and the
//! latency of each event class stay flat: the last quarter of the run is compared with the first.
//!
//! The personal store is filled to its entry bound before the run, so its eviction is in steady
//! state and any growth is the engine's. Ignored by default: `make soak` runs it in release mode.
//! Needs the six files of models.lock in models/ (tools/fetch-models.sh).

#![cfg(unix)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use obadh_engine::api;
use obadh_engine::bundle::Bundle;
use obadh_engine::personal::{Personal, MAX_ENTRIES};
use obadh_engine::session::Session;

/// Counts the bytes the process holds on the heap.
struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as isize, Relaxed);
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            LIVE.fetch_add(layout.size() as isize, Relaxed);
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
            LIVE.fetch_add(size as isize - layout.size() as isize, Relaxed);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const KEYSTROKES: usize = 100_000;
/// Keystrokes typed before the measured run.
const WARMUP: usize = 40_000;
/// Memory is sampled this often; the run is split in quarters for the comparison.
const SAMPLE_EVERY: usize = 500;
/// Growth allowed in the heap the engine retains apart from the personal store (whose size
/// follows what it holds, within its bound), from the first quarter to the last: allocator slack,
/// below what a leak of four bytes per keystroke adds over 75,000 keys. The peak within each
/// quarter, store included, is reported too.
const MEMORY_SLACK: isize = 256 << 10;
/// The last quarter's p99 per event class may exceed the first quarter's by this factor plus
/// [`LATENCY_SLACK`]: timing noise on a shared machine, not growth.
const LATENCY_FACTOR: f64 = 1.5;
const LATENCY_SLACK: Duration = Duration::from_micros(500);
/// The committed text is cleared (a new field) when it reaches this length.
const MAX_TEXT_BYTES: usize = 8 << 10;

/// splitmix64: a fixed seed makes every run type the same text.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// A key of the roman layout, vowels and common consonants more often, as typing has them.
    fn key(&mut self) -> char {
        const KEYS: &[u8] = b"aaaaeeiioouukkgcjtdnnpbmrrlsshhyTDRNo";
        KEYS[self.below(KEYS.len())] as char
    }
    fn keys(&mut self) -> String {
        let len = 1 + self.below(8);
        (0..len).map(|_| self.key()).collect()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Letter,
    Space,
    Backspace,
    Sync,
    Other,
}

const CLASSES: [Class; 5] = [
    Class::Letter,
    Class::Space,
    Class::Backspace,
    Class::Sync,
    Class::Other,
];

struct Typist<'b> {
    bundle: &'b Bundle,
    session: Session,
    personal: Personal,
    rng: Rng,
    /// The committed text before the caret.
    text: String,
    /// The open word's keys.
    keys: String,
    now: u64,
    receipts: Vec<u64>,
}

impl Typist<'_> {
    fn rank(&mut self) {
        let response = api::rank(
            self.bundle,
            &mut self.session,
            &self.text,
            &self.keys,
            api::MODE_GATE,
            3,
        )
        .unwrap();
        if let Some(top) = response.items.first() {
            let open = format!("{}{}", self.text, top.text);
            api::word_emoji(self.bundle, &open).unwrap();
        }
    }

    /// Commit the open word as the bar's first, second or third offer, then the next words.
    fn commit(&mut self, after: &str) {
        let response = api::rank(
            self.bundle,
            &mut self.session,
            &self.text,
            &self.keys,
            api::MODE_GATE,
            3,
        )
        .unwrap();
        let word = if response.items.is_empty() {
            api::transliterate_keys(&self.keys).unwrap()
        } else {
            let pick = self.rng.below(response.items.len().min(3));
            response.items[pick].text.clone()
        };
        let event = [0, 1, 2, 3][self.rng.below(4)];
        let receipt = api::learn(
            &mut self.personal,
            Some(self.bundle),
            &self.text,
            &word,
            event,
            self.now,
        )
        .unwrap();
        if receipt != 0 {
            self.receipts.push(receipt);
            if self.receipts.len() > 64 {
                self.receipts.remove(0);
            }
        }
        self.text.push_str(&word);
        self.text.push_str(after);
        self.keys.clear();
        self.next_words();
        api::word_emoji(self.bundle, &self.text).unwrap();
    }

    fn next_words(&mut self) {
        api::next_words(
            &mut self.session,
            Some(&self.personal),
            &self.text,
            "",
            8,
            self.now,
        )
        .unwrap();
    }

    /// A cursor move or a change the keyboard did not make: the text before the caret changes
    /// anywhere, and the session follows it.
    fn edit(&mut self) {
        self.keys.clear();
        match self.rng.below(10) {
            0 => self.text.clear(),
            1..=5 => {
                let at = self.rng.below(self.text.len() + 1);
                let cut = self.boundary(at);
                self.text.truncate(cut);
            }
            _ => {
                let at = self.rng.below(self.text.len() + 1);
                let at = self.boundary(at);
                let pasted = format!("{} ", api::transliterate_keys(&self.rng.keys()).unwrap());
                self.text.insert_str(at, &pasted);
            }
        }
        self.session.sync(&self.text);
        self.next_words();
    }

    fn boundary(&self, mut at: usize) -> usize {
        while !self.text.is_char_boundary(at) {
            at -= 1;
        }
        at
    }

    /// One keystroke; returns its class.
    fn key(&mut self) -> Class {
        self.now += 80 + self.rng.below(400) as u64;
        if self.text.len() > MAX_TEXT_BYTES {
            self.text.clear();
            self.keys.clear();
            self.session.sync(&self.text);
        }
        let roll = self.rng.below(100);
        match roll {
            0..=71 => {
                self.keys.push(self.rng.key());
                self.rank();
                Class::Letter
            }
            72..=85 => {
                if self.keys.is_empty() {
                    self.text.push(' ');
                    self.next_words();
                } else {
                    self.commit(" ");
                }
                Class::Space
            }
            86..=92 => {
                if self.keys.pop().is_some() {
                    if !self.keys.is_empty() {
                        self.rank();
                    }
                } else {
                    self.text.pop();
                    self.session.sync(&self.text);
                    self.next_words();
                }
                Class::Backspace
            }
            93..=95 => {
                self.edit();
                Class::Sync
            }
            96..=97 => {
                let mark = ["। ", "? ", "!", ", ", "\n"][self.rng.below(5)];
                if self.keys.is_empty() {
                    self.text.push_str(mark);
                    self.next_words();
                } else {
                    self.commit(mark);
                }
                Class::Other
            }
            _ => {
                if let Some(receipt) = self.receipts.pop() {
                    let _ = api::unlearn(&mut self.personal, receipt);
                }
                let _ = api::smiley(&self.rng.keys(), 0);
                Class::Other
            }
        }
    }

    /// Save and reload the store, as the app does when the keyboard goes away. Returns the heap
    /// held while the store is out: what the rest of the engine retains.
    fn save_and_load(&mut self) -> isize {
        let bytes = self.personal.export();
        let before = self.personal.len();
        self.personal = Personal::default();
        let retained = LIVE.load(Relaxed) - bytes.capacity() as isize;
        let mut loaded = Personal::default();
        assert_eq!(
            api::import(&mut loaded, &bytes, 0, self.now),
            obadh_engine::bundle::Status::Ok
        );
        assert_eq!(loaded.len(), before);
        self.personal = loaded;
        retained
    }
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore = "release soak: make soak"]
fn a_hundred_thousand_keystrokes_hold_memory_and_latency_flat() {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let bundle = match Bundle::open_dir(&models) {
        Ok(b) if b.parts().mask() & 0xff == 0b1_1111 => b,
        other => panic!(
            "the soak needs every release file in models/: {:?}",
            other.map(|b| b.parts())
        ),
    };
    let mut t = Typist {
        session: Session::new(bundle.language_model().cloned()),
        bundle: &bundle,
        personal: Personal::default(),
        rng: Rng(0x0BAD_1000),
        text: String::new(),
        keys: String::new(),
        now: 1_700_000_000_000,
        receipts: Vec::new(),
    };
    // Fill the store to its bound: from here on every new word evicts.
    let mut filled = 0u32;
    while t.personal.len() < MAX_ENTRIES {
        let word = api::transliterate_keys(&format!("{}{}", t.rng.keys(), t.rng.keys())).unwrap();
        t.now += 1_000;
        api::learn(&mut t.personal, Some(&bundle), "", &word, 0, t.now).unwrap();
        filled += 1;
        assert!(filled < 10 * MAX_ENTRIES as u32, "the store does not fill");
    }

    // Type until the store holds typed words and contexts rather than the fill's, unmeasured.
    for _ in 0..WARMUP {
        t.key();
    }
    let _ = t.save_and_load();

    let quarter = KEYSTROKES / 4;
    let mut stored = [0usize; 4];
    // The heap without the personal store at each reload: what the rest of the engine retains.
    let mut floors: [Vec<isize>; 4] = std::array::from_fn(|_| Vec::with_capacity(8));
    // Allocated up front, so recording a time never moves the heap being measured.
    let mut times: Vec<[Vec<Duration>; 4]> = CLASSES
        .iter()
        .map(|_| std::array::from_fn(|_| Vec::with_capacity(quarter)))
        .collect();
    let mut peaks = [isize::MIN; 4];
    let started = Instant::now();
    for k in 0..KEYSTROKES {
        let start = Instant::now();
        let class = t.key();
        let took = start.elapsed();
        let q = k / quarter;
        let c = CLASSES.iter().position(|&x| x == class).unwrap();
        times[c][q].push(took);
        if k % 5_000 == 4_999 {
            let retained = t.save_and_load();
            floors[q].push(retained);
        }
        if k % SAMPLE_EVERY == SAMPLE_EVERY - 1 {
            peaks[q] = peaks[q].max(LIVE.load(Relaxed));
        }
        if k % quarter == quarter - 1 {
            stored[q] = t.personal.export().len();
        }
    }
    let wall = started.elapsed();

    eprintln!(
        "soak: {KEYSTROKES} keystrokes in {:.1} s; store {} entries, saved {} KiB per quarter; heap peak per quarter {} KiB",
        wall.as_secs_f64(),
        t.personal.len(),
        stored
            .iter()
            .map(|b| (b >> 10).to_string())
            .collect::<Vec<_>>()
            .join(" / "),
        peaks
            .iter()
            .map(|p| (p >> 10).to_string())
            .collect::<Vec<_>>()
            .join(" / ")
    );
    let mut failures = Vec::new();
    for (c, class) in CLASSES.iter().enumerate() {
        let mut all: Vec<Duration> = times[c].iter().flatten().copied().collect();
        all.sort();
        let mut first = times[c][0].clone();
        let mut last = times[c][3].clone();
        first.sort();
        last.sort();
        eprintln!(
            "  {class:?}: {} events; p50 {:?}, p99 {:?}, max {:?}; p99 first quarter {:?}, last {:?}",
            all.len(),
            percentile(&all, 0.50),
            percentile(&all, 0.99),
            all.last().copied().unwrap_or_default(),
            percentile(&first, 0.99),
            percentile(&last, 0.99),
        );
        let bound = percentile(&first, 0.99).mul_f64(LATENCY_FACTOR) + LATENCY_SLACK;
        if percentile(&last, 0.99) > bound {
            failures.push(format!("{class:?} p99 grew past {bound:?}"));
        }
    }
    let floor = |q: usize| floors[q].iter().sum::<isize>() / floors[q].len() as isize;
    eprintln!(
        "  heap without the store at each reload, mean per quarter: {} KiB",
        (0..4)
            .map(|q| (floor(q) >> 10).to_string())
            .collect::<Vec<_>>()
            .join(" / ")
    );
    if floor(3) > floor(0) + MEMORY_SLACK {
        failures.push(format!(
            "retained heap grew {} KiB from the first quarter to the last",
            (floor(3) - floor(0)) >> 10
        ));
    }
    assert!(failures.is_empty(), "{failures:?}");
}
