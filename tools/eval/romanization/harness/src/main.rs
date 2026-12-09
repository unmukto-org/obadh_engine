//! Romanization evaluation harness.
//!
//! Drives the engine through its C ABI exactly as the apps do, so the numbers describe the apps'
//! active-word and next-word paths rather than a re-derived approximation. Scoring lives in
//! `../score.py`; this binary only records what the engine returns and how long each call takes.
//!
//! `active` and `next` open a model directory with `obadh_model_open`: either `--data DIR` (the
//! fixed file names the apps bundle) or single files (`--fst`, `--loanwords`, `--translit`,
//! `--lm`), which the harness links under those names in a private temporary directory. An empty
//! path leaves that part out.
//!
//! Modes (all read TSV on stdin and write JSON lines on stdout):
//!
//! - `active`: input `id<TAB>roman<TAB>gold`. Per row it calls `obadh_transliterate_keys` (the
//!   inline preview), then `obadh_model_detailed` (the generator's list the apps' gates read) and
//!   `obadh_model_frequency` for the literal, and looks up the gold word's lexicon frequency.
//! - `next` (needs obadh-lm): input `id<TAB>context<TAB>gold`. Calls `obadh_session_suggest` with
//!   the context as committed text and no keys, on one session without a personal store.
//! - `bands --fst P`: prints the lexicon size and the frequency found at fixed ranks, so scoring
//!   can bucket gold words by how common they are.
//! - `dump --fst P`: writes every lexicon entry as `word<TAB>frequency`, for offline probes that
//!   need the whole word list.
//! - `channel --fst P --model P [--beam N]`: the transliteration channel's top words per row.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use obadh_engine::cabi::*;
use serde_json::{json, Value};

/// The engine clamps both lists to 8; asking for the cap returns the same ranked prefix an app's
/// shorter request would.
const ACTIVE_LIMIT: u32 = 8;
const NEXT_LIMIT: u32 = 8;

/// The single-file flags and the names `obadh_model_open` reads them under.
const PARTS: [(&str, &str); 4] = [
    ("--fst", "bn.fst"),
    ("--loanwords", "en_bn_loanwords.fst"),
    ("--translit", "translit.bin"),
    ("--lm", "obadh-lm.obnlm"),
];

/// The model directory a mode opens; a temporary one is removed when this drops.
struct ModelDir {
    path: PathBuf,
    temporary: bool,
}

impl ModelDir {
    fn from_args(args: &[String]) -> Self {
        if let Some(dir) = arg(args, "--data") {
            return Self {
                path: dir.into(),
                temporary: false,
            };
        }
        let path = env::temp_dir().join(format!("obadh-eval-{}", std::process::id()));
        fs::create_dir_all(&path).expect("create a temporary model directory");
        let dir = Self {
            path,
            temporary: true,
        };
        for (flag, name) in PARTS {
            if let Some(file) = arg(args, flag).filter(|f| !f.is_empty()) {
                let file =
                    fs::canonicalize(&file).unwrap_or_else(|e| fail(&format!("{file}: {e}")));
                std::os::unix::fs::symlink(file, dir.path.join(name)).expect("link a model part");
            }
        }
        dir
    }

    /// Open the directory, insisting that every part it was given loaded.
    fn open(&self, args: &[String]) -> *mut ObadhModel {
        let path = self.path.to_str().expect("UTF-8 model path");
        let (mut status, mut parts) = (0u32, 0u32);
        let model = unsafe { obadh_model_open(path.as_ptr(), path.len(), &mut status, &mut parts) };
        if model.is_null() {
            fail(&format!(
                "cannot open the model directory {path}: status {status}"
            ));
        }
        for (part, flag) in ["--loanwords", "--translit", "--lm"].iter().enumerate() {
            let given = arg(args, flag).is_some_and(|f| !f.is_empty())
                || (self.path.join(PARTS[part + 1].1).exists() && !self.temporary);
            let status = unsafe { obadh_model_part_status(model, part as u32) };
            if given && status != 0 {
                fail(&format!(
                    "{} did not load: status {status}",
                    PARTS[part + 1].1
                ));
            }
        }
        eprintln!("model fingerprint {:016x}, parts {parts:#06x}", unsafe {
            obadh_model_fingerprint(model)
        });
        model
    }
}

impl Drop for ModelDir {
    fn drop(&mut self) {
        if self.temporary {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1)
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn required(args: &[String], name: &str) -> String {
    arg(args, name).unwrap_or_else(|| {
        eprintln!("missing {name}");
        std::process::exit(2)
    })
}

/// snprintf-style call: try a stack-sized buffer, grow once if needed.
fn call_sized(mut f: impl FnMut(*mut u8, usize) -> usize) -> Vec<u8> {
    let mut buf = vec![0u8; 4096];
    let need = f(buf.as_mut_ptr(), buf.len());
    if need > buf.len() {
        buf = vec![0u8; need];
        f(buf.as_mut_ptr(), buf.len());
    }
    buf.truncate(need);
    buf
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// `suggest`'s record: `[u32 count]`, then `[str text][u8 flags][f32 score]` per entry.
fn parse_suggestions(b: &[u8]) -> Vec<String> {
    if b.len() < 4 {
        return Vec::new();
    }
    let count = u32_at(b, 0);
    let mut o = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u32_at(b, o);
        o += 4;
        out.push(String::from_utf8_lossy(&b[o..o + len]).into_owned());
        o += len + 1 + 4;
    }
    out
}

fn parse_detailed(b: &[u8]) -> Vec<Value> {
    if b.len() < 4 {
        return Vec::new();
    }
    let count = u32_at(b, 0);
    let mut o = 4;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u32_at(b, o);
        o += 4;
        let text = String::from_utf8_lossy(&b[o..o + len]).into_owned();
        o += len;
        let source = b[o];
        o += 1;
        let edit_cost = u16_at(b, o);
        o += 2;
        let rrc = u16_at(b, o);
        o += 2;
        let frequency = u64_at(b, o);
        o += 8;
        let confidence = u16_at(b, o);
        o += 2;
        out.push(json!({
            "text": text,
            "source": source,
            "edit_cost": edit_cost,
            "roman_repair_cost": if rrc == 0xFFFF { Value::Null } else { json!(rrc) },
            "frequency": frequency,
            "confidence": if confidence == 0xFFFF { Value::Null } else { json!(confidence) },
        }));
    }
    out
}

/// Swap between precomposed and decomposed nukta letters (ড় ঢ় য়), so a gold
/// word is found in the lexicon whichever form either side stores.
fn nukta_variant(word: &str) -> String {
    if word.contains('\u{09BC}') {
        word.replace("\u{09A1}\u{09BC}", "\u{09DC}")
            .replace("\u{09A2}\u{09BC}", "\u{09DD}")
            .replace("\u{09AF}\u{09BC}", "\u{09DF}")
    } else {
        word.replace('\u{09DC}', "\u{09A1}\u{09BC}")
            .replace('\u{09DD}', "\u{09A2}\u{09BC}")
            .replace('\u{09DF}', "\u{09AF}\u{09BC}")
    }
}

fn micros(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

fn rows() -> impl Iterator<Item = Vec<String>> {
    io::stdin()
        .lock()
        .lines()
        .map_while(Result::ok)
        .filter_map(|line| {
            let fields: Vec<String> = line.split('\t').map(str::to_owned).collect();
            (fields.len() >= 3).then_some(fields)
        })
}

fn preview(keys: &str) -> String {
    String::from_utf8_lossy(&call_sized(|o, c| unsafe {
        obadh_transliterate_keys(keys.as_ptr(), keys.len(), o, c, ptr::null_mut())
    }))
    .into_owned()
}

fn run_active(args: &[String]) {
    if arg(args, "--data").is_none() {
        required(args, "--fst");
    }
    let dir = ModelDir::from_args(args);
    let model = dir.open(args);
    let freq = |w: &str| unsafe { obadh_model_frequency(model, w.as_ptr(), w.len()) };
    let detailed = |keys: &str| {
        call_sized(|o, c| unsafe {
            obadh_model_detailed(
                model,
                keys.as_ptr(),
                keys.len(),
                ACTIVE_LIMIT,
                o,
                c,
                ptr::null_mut(),
            )
        })
    };

    // Warm the mapping and caches so the first rows do not carry page faults.
    for warm in ["ami", "tumi", "bangla", "kemon"] {
        let _ = detailed(warm);
    }

    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, roman, gold) = (&fields[0], &fields[1], &fields[2]);

        let t = Instant::now();
        let baseline = preview(roman);
        let t_translit = micros(t);

        let t = Instant::now();
        let list = parse_detailed(&detailed(roman));
        let t_detailed = micros(t);

        let t = Instant::now();
        let baseline_freq = freq(&baseline);
        let t_freq = micros(t);

        let mut gold_freq = freq(gold);
        let mut gold_lexicon_form = gold.clone();
        if gold_freq == 0 {
            let alt = nukta_variant(gold);
            if alt != *gold {
                let f = freq(&alt);
                if f > 0 {
                    gold_freq = f;
                    gold_lexicon_form = alt;
                }
            }
        }

        let row = json!({
            "id": id,
            "roman": roman,
            "gold": gold,
            "gold_lexicon_form": gold_lexicon_form,
            "gold_freq": gold_freq,
            "baseline": baseline,
            "baseline_freq": baseline_freq,
            "detailed": list,
            "us": { "translit": t_translit, "detailed": t_detailed, "word_frequency": t_freq },
        });
        serde_json::to_writer(&mut out, &row).unwrap();
        out.write_all(b"\n").unwrap();
    }
    out.flush().unwrap();
    unsafe { obadh_model_free(model) };
}

fn run_next(args: &[String]) {
    if arg(args, "--data").is_none() {
        required(args, "--fst");
        required(args, "--lm");
    }
    let dir = ModelDir::from_args(args);
    let model = dir.open(args);
    if unsafe { obadh_model_part_status(model, 2) } != 0 {
        fail("next words need obadh-lm.obnlm");
    }
    let session = unsafe { obadh_session_new(model, ptr::null_mut()) };
    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, context, gold) = (&fields[0], &fields[1], &fields[2]);
        let t = Instant::now();
        let candidates = parse_suggestions(&call_sized(|o, c| unsafe {
            obadh_session_suggest(
                session,
                context.as_ptr(),
                context.len(),
                ptr::null(),
                0,
                NEXT_LIMIT,
                0,
                o,
                c,
                ptr::null_mut(),
            )
        }));
        let us = micros(t);
        let row = json!({ "id": id, "context": context, "gold": gold, "candidates": candidates, "us": us });
        serde_json::to_writer(&mut out, &row).unwrap();
        out.write_all(b"\n").unwrap();
    }
    out.flush().unwrap();
    unsafe {
        obadh_session_free(session);
        obadh_model_free(model);
    }
}

/// `channel --fst P --model P [--beam N]`: input `id<TAB>roman<TAB>gold`. Per row, the
/// transliteration channel's top words with channel log-probability and lexicon frequency, for
/// offline tuning of how the channel is ranked.
fn run_channel(args: &[String]) {
    let fst = required(args, "--fst");
    let model_path = required(args, "--model");
    let beam: usize = arg(args, "--beam")
        .map(|b| b.parse().unwrap())
        .unwrap_or(64);
    let file = File::open(&fst).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let map = fst::Map::new(mmap).unwrap();
    let model =
        obadh_engine::TranslitModel::from_data(std::fs::read(&model_path).unwrap()).unwrap();
    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, roman, gold) = (&fields[0], &fields[1], &fields[2]);
        let lower = roman.to_lowercase();
        let t = Instant::now();
        let words = model.decode(&map, &lower, beam, 16);
        let us = micros(t);
        let baseline = preview(roman);
        let cands: Vec<Value> = words
            .iter()
            .map(|w| json!({"text": w.text, "lp": w.channel_logp, "f": w.frequency}))
            .collect();
        let row = json!({"id": id, "roman": roman, "gold": gold, "baseline": baseline,
                         "baseline_freq": map.get(baseline.as_bytes()).unwrap_or(0),
                         "gold_freq": map.get(gold.as_bytes()).unwrap_or(0),
                         "channel": cands, "us": us});
        serde_json::to_writer(&mut out, &row).unwrap();
        out.write_all(b"\n").unwrap();
    }
    out.flush().unwrap();
}

fn run_bands(args: &[String]) {
    use fst::Streamer;
    let path = required(args, "--fst");
    let file = File::open(&path).expect("open fst");
    let mmap = unsafe { memmap2::MmapOptions::new().map(&file).expect("mmap fst") };
    let map = fst::Map::new(mmap).expect("parse fst");
    let mut freqs = Vec::with_capacity(map.len());
    let mut stream = map.stream();
    while let Some((_, v)) = stream.next() {
        freqs.push(v);
    }
    freqs.sort_unstable_by(|a, b| b.cmp(a));
    let at = |rank: usize| freqs.get(rank.saturating_sub(1)).copied().unwrap_or(0);
    let ranks = [1_000usize, 5_000, 10_000, 30_000, 100_000, 300_000];
    let thresholds: Vec<Value> = ranks
        .iter()
        .map(|&r| json!({ "rank": r, "min_frequency": at(r) }))
        .collect();
    println!(
        "{}",
        json!({ "entries": freqs.len(), "max_frequency": at(1), "thresholds": thresholds })
    );
}

fn run_dump(args: &[String]) {
    use fst::Streamer;
    let path = required(args, "--fst");
    let file = File::open(&path).expect("open fst");
    let mmap = unsafe { memmap2::MmapOptions::new().map(&file).expect("mmap fst") };
    let map = fst::Map::new(mmap).expect("parse fst");
    let mut out = BufWriter::new(io::stdout().lock());
    let mut stream = map.stream();
    while let Some((k, v)) = stream.next() {
        out.write_all(k).unwrap();
        writeln!(out, "\t{v}").unwrap();
    }
    out.flush().unwrap();
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("active") => run_active(&args),
        Some("next") => run_next(&args),
        Some("bands") => run_bands(&args),
        Some("dump") => run_dump(&args),
        Some("channel") => run_channel(&args),
        _ => {
            eprintln!("usage: obadh_romanization_eval active|next|bands|dump|channel [--data DIR] [--fst P] [--loanwords P] [--translit P] [--lm P] [--model P]");
            std::process::exit(2);
        }
    }
}
