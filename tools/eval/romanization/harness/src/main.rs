//! Romanization evaluation harness.
//!
//! Drives the engine through its C ABI exactly as the iOS keyboard does, so the
//! numbers describe the shipped active-word and next-word paths rather than a
//! re-derived approximation. Scoring lives in `../score.py`; this binary only
//! records what the engine returns and how long each call takes.
//!
//! Modes (all read TSV on stdin and write JSON lines on stdout):
//!
//! - `active --fst P --loanwords P`: input `id<TAB>roman<TAB>gold`. Per row it
//!   calls `obadh_transliterate` (the inline preview), then
//!   `obadh_autocorrect_suggest_detailed` and `obadh_autocorrect_word_frequency`
//!   (the client's one async query per keystroke), and looks up the gold word's
//!   lexicon frequency.
//! - `next --ngram P`: input `id<TAB>context<TAB>gold`. Calls
//!   `obadh_autosuggest_suggest_for_context`, the client's context lookup.
//! - `bands --fst P`: prints the lexicon size and the frequency found at fixed
//!   ranks, so scoring can bucket gold words by how common they are.
//! - `dump --fst P`: writes every lexicon entry as `word<TAB>frequency`, for
//!   offline probes that need the whole word list.

use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::time::Instant;

use obadh_engine::cabi::*;
use serde_json::{json, Value};

/// The engine clamps detailed and context lists to these; asking for the cap
/// returns the same ranked prefix the client's shorter request would.
const ACTIVE_LIMIT: usize = 8;
const NEXT_LIMIT: usize = 16;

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

fn parse_str_list(b: &[u8]) -> Vec<String> {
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
        o += len;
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

/// The iOS composer rewrites `t`/`T` + a single `q` to the khanda-ta escape
/// before every engine call (`KeyboardComposer.engineInput`).
fn client_engine_input(input: &str) -> String {
    let keys: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() + 2);
    let mut i = 0;
    while i < keys.len() {
        if (keys[i] == 't' || keys[i] == 'T')
            && i + 1 < keys.len()
            && keys[i + 1] == 'q'
            && (i + 2 == keys.len() || keys[i + 2] != 'q')
        {
            out.push(keys[i]);
            out.push_str("``");
            i += 2;
        } else {
            out.push(keys[i]);
            i += 1;
        }
    }
    out
}

fn rows() -> impl Iterator<Item = Vec<String>> {
    io::stdin().lock().lines().map_while(Result::ok).filter_map(|line| {
        let fields: Vec<String> = line.split('\t').map(str::to_owned).collect();
        (fields.len() >= 3).then_some(fields)
    })
}

fn run_active(args: &[String]) {
    let fst = required(args, "--fst");
    let loan = arg(args, "--loanwords").unwrap_or_default();
    let engine = obadh_engine_new();
    let ac = unsafe { obadh_autocorrect_open(fst.as_ptr(), fst.len(), loan.as_ptr(), loan.len()) };
    if ac.is_null() {
        eprintln!("failed to open autocorrect artifacts");
        std::process::exit(1);
    }
    let fingerprint = unsafe { obadh_autocorrect_fingerprint(ac) };
    eprintln!("autocorrect fingerprint {fingerprint:016x}");
    if let Some(model) = arg(args, "--translit").filter(|p| !p.is_empty()) {
        let ok = unsafe { obadh_autocorrect_load_transliteration(ac, model.as_ptr(), model.len()) };
        assert!(ok, "failed to load transliteration model {model}");
        let fp = unsafe { obadh_autocorrect_transliteration_fingerprint(ac) };
        eprintln!("transliteration fingerprint {fp:016x}");
    }
    let freq = |w: &str| unsafe { obadh_autocorrect_word_frequency(ac, w.as_ptr(), w.len()) };

    // Warm the mapping and caches so the first rows do not carry page faults.
    for warm in ["ami", "tumi", "bangla", "kemon"] {
        let _ = call_sized(|o, c| unsafe {
            obadh_autocorrect_suggest_detailed(ac, warm.as_ptr(), warm.len(), ACTIVE_LIMIT, o, c)
        });
    }

    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, roman, gold) = (&fields[0], &fields[1], &fields[2]);
        let input = client_engine_input(roman);

        let t = Instant::now();
        let baseline = String::from_utf8_lossy(&call_sized(|o, c| unsafe {
            obadh_transliterate(engine, input.as_ptr(), input.len(), o, c)
        }))
        .into_owned();
        let t_translit = micros(t);

        let t = Instant::now();
        let detailed = parse_detailed(&call_sized(|o, c| unsafe {
            obadh_autocorrect_suggest_detailed(ac, input.as_ptr(), input.len(), ACTIVE_LIMIT, o, c)
        }));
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
            "detailed": detailed,
            "us": { "translit": t_translit, "detailed": t_detailed, "word_frequency": t_freq },
        });
        serde_json::to_writer(&mut out, &row).unwrap();
        out.write_all(b"\n").unwrap();
    }
    out.flush().unwrap();
    unsafe {
        obadh_autocorrect_free(ac);
        obadh_engine_free(engine);
    }
}

fn run_next(args: &[String]) {
    let path = required(args, "--ngram");
    let handle = unsafe { obadh_autosuggest_open(path.as_ptr(), path.len()) };
    if handle.is_null() {
        eprintln!("failed to open autosuggest artifact");
        std::process::exit(1);
    }
    eprintln!("autosuggest fingerprint {:016x}", unsafe {
        obadh_autosuggest_fingerprint(handle)
    });
    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, context, gold) = (&fields[0], &fields[1], &fields[2]);
        let t = Instant::now();
        let candidates = parse_str_list(&call_sized(|o, c| unsafe {
            obadh_autosuggest_suggest_for_context(
                handle,
                context.as_ptr(),
                context.len(),
                NEXT_LIMIT,
                o,
                c,
            )
        }));
        let us = micros(t);
        let row = json!({ "id": id, "context": context, "gold": gold, "candidates": candidates, "us": us });
        serde_json::to_writer(&mut out, &row).unwrap();
        out.write_all(b"\n").unwrap();
    }
    out.flush().unwrap();
    unsafe { obadh_autosuggest_free(handle) };
}

/// `channel --fst P --model P [--beam N]`: input `id<TAB>roman<TAB>gold`. Per row,
/// the transliteration channel's top words with channel log-probability and
/// lexicon frequency, for offline tuning of how the channel is ranked.
fn run_channel(args: &[String]) {
    let fst = required(args, "--fst");
    let model_path = required(args, "--model");
    let beam: usize = arg(args, "--beam").map(|b| b.parse().unwrap()).unwrap_or(64);
    let file = File::open(&fst).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let map = fst::Map::new(mmap).unwrap();
    let model = obadh_engine::TranslitModel::from_data(std::fs::read(&model_path).unwrap()).unwrap();
    let engine = obadh_engine::ObadhEngine::new();
    let mut out = BufWriter::new(io::stdout().lock());
    for fields in rows() {
        let (id, roman, gold) = (&fields[0], &fields[1], &fields[2]);
        let lower = roman.to_lowercase();
        let t = Instant::now();
        let words = model.decode(&map, &lower, beam, 16);
        let us = micros(t);
        let baseline = engine.transliterate(&client_engine_input(roman));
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
            eprintln!("usage: obadh_romanization_eval active|next|bands|dump|channel [--fst P] [--model P] [--loanwords P] [--ngram P]");
            std::process::exit(2);
        }
    }
}
