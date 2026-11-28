//! Transliteration-channel trainer.
//!
//! Learns how people actually spell Bangla words in Roman letters:
//!
//! 1. Many-to-many EM alignment of `(roman, bangla)` word pairs into graphones,
//!    joint units of a Roman chunk (0..=R letters) and a Bangla chunk (0..=B
//!    code points), never both empty.
//! 2. Viterbi segmentation of every pair with the converged unigram model.
//! 3. A Witten-Bell smoothed graphone trigram over those segmentations, with
//!    `<s>`/`</s>` word boundaries, pruned and written in backoff form.
//!
//! Output is the engine's `translit` artifact (see `src/autocorrect/translit.rs`
//! for the reader and the byte layout).
//!
//! ```text
//! obadh_translit_trainer --pairs a.tsv:1.0 --pairs b.tsv:4.0 --out model.bin
//!     [--max-roman 3] [--max-bangla 3] [--iterations 6] [--min-count 2]
//! ```

use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

use rayon::prelude::*;
use rustc_hash::FxHashMap;

const BOS: u32 = 0;
const EOS: u32 = 1;

struct Pair {
    roman: Vec<u8>,
    bangla: Vec<u8>, // Bangla code points packed as byte codes, see `bcode`.
    weight: f64,
}

/// Bangla block code points map to 0..=127; ZWNJ and ZWJ to 128 and 129.
fn bcode(ch: char) -> Option<u8> {
    match ch {
        '\u{0980}'..='\u{09FF}' => Some((ch as u32 - 0x0980) as u8),
        '\u{200C}' => Some(128),
        '\u{200D}' => Some(129),
        _ => None,
    }
}

fn bchar(code: u8) -> char {
    match code {
        128 => '\u{200C}',
        129 => '\u{200D}',
        c => char::from_u32(0x0980 + c as u32).unwrap(),
    }
}

/// A graphone key: roman letters (5 bits each, 1-based) and bangla codes
/// (8 bits each, 1-based) with their lengths.
fn key(roman: &[u8], bangla: &[u8]) -> u64 {
    let mut k = 0u64;
    for &c in roman {
        k = (k << 5) | (c - b'a' + 1) as u64;
    }
    k = (k << 2) | roman.len() as u64;
    let mut b = 0u64;
    for &c in bangla {
        b = (b << 8) | (c as u64 + 1);
    }
    (b << 2 | bangla.len() as u64) << 20 | k
}

fn unkey(k: u64) -> (String, String) {
    let r = k & 0xF_FFFF;
    let rlen = (r & 3) as usize;
    let mut rv = Vec::new();
    let mut rr = r >> 2;
    for _ in 0..rlen {
        rv.push(((rr & 31) as u8 - 1 + b'a') as char);
        rr >>= 5;
    }
    rv.reverse();
    let b = k >> 20;
    let blen = (b & 3) as usize;
    let mut bv = Vec::new();
    let mut bb = b >> 2;
    for _ in 0..blen {
        bv.push(bchar((bb & 255) as u8 - 1));
        bb >>= 8;
    }
    bv.reverse();
    (rv.into_iter().collect(), bv.into_iter().collect())
}

fn load(path: &str, scale: f64, pairs: &mut Vec<Pair>) {
    let reader = BufReader::new(File::open(path).expect("open pairs"));
    for line in reader.lines() {
        let line = line.unwrap();
        let mut it = line.split('\t');
        let (Some(r), Some(b), Some(n)) = (it.next(), it.next(), it.next()) else { continue };
        if !r.bytes().all(|c| c.is_ascii_lowercase()) || r.is_empty() {
            continue;
        }
        let Some(bangla) = b.chars().map(bcode).collect::<Option<Vec<u8>>>() else { continue };
        if bangla.is_empty() || r.len() > 24 || bangla.len() > 24 {
            continue;
        }
        let n: f64 = n.parse().unwrap_or(1.0);
        pairs.push(Pair { roman: r.as_bytes().to_vec(), bangla, weight: n * scale });
    }
}

struct Limits {
    r: usize,
    b: usize,
}

/// One EM pass: expected graphone counts under `prob` (absent keys get `floor`).
/// Chunks are merged in order, so the floating-point sums (and the artifact)
/// are identical from run to run.
fn e_step(pairs: &[Pair], prob: &FxHashMap<u64, f64>, floor: f64, lim: &Limits) -> (FxHashMap<u64, f64>, f64) {
    let chunk = pairs.len().div_ceil(64).max(1);
    let parts: Vec<(FxHashMap<u64, f64>, f64)> = pairs
        .par_chunks(chunk)
        .map(|chunk| {
            let mut counts: FxHashMap<u64, f64> = FxHashMap::default();
            let mut loglik = 0.0;
            let mut alpha = Vec::new();
            let mut beta = Vec::new();
            for p in chunk {
                let (rn, bn) = (p.roman.len(), p.bangla.len());
                let w = bn + 1;
                alpha.clear();
                alpha.resize((rn + 1) * w, 0.0f64);
                beta.clear();
                beta.resize((rn + 1) * w, 0.0f64);
                let pr = |i: usize, dr: usize, j: usize, db: usize| -> f64 {
                    let k = key(&p.roman[i..i + dr], &p.bangla[j..j + db]);
                    *prob.get(&k).unwrap_or(&floor)
                };
                alpha[0] = 1.0;
                for i in 0..=rn {
                    for j in 0..=bn {
                        let a = alpha[i * w + j];
                        if a == 0.0 {
                            continue;
                        }
                        for dr in 0..=lim.r.min(rn - i) {
                            for db in 0..=lim.b.min(bn - j) {
                                if dr + db == 0 {
                                    continue;
                                }
                                alpha[(i + dr) * w + j + db] += a * pr(i, dr, j, db);
                            }
                        }
                    }
                }
                let total = alpha[rn * w + bn];
                if total <= 0.0 || !total.is_finite() {
                    continue;
                }
                loglik += p.weight * total.ln();
                beta[rn * w + bn] = 1.0;
                for i in (0..=rn).rev() {
                    for j in (0..=bn).rev() {
                        let mut s = if i == rn && j == bn { 1.0 } else { 0.0 };
                        for dr in 0..=lim.r.min(rn - i) {
                            for db in 0..=lim.b.min(bn - j) {
                                if dr + db == 0 {
                                    continue;
                                }
                                s += pr(i, dr, j, db) * beta[(i + dr) * w + j + db];
                            }
                        }
                        beta[i * w + j] = s;
                    }
                }
                for i in 0..=rn {
                    for j in 0..=bn {
                        let a = alpha[i * w + j];
                        if a == 0.0 {
                            continue;
                        }
                        for dr in 0..=lim.r.min(rn - i) {
                            for db in 0..=lim.b.min(bn - j) {
                                if dr + db == 0 {
                                    continue;
                                }
                                let k = key(&p.roman[i..i + dr], &p.bangla[j..j + db]);
                                let q = *prob.get(&k).unwrap_or(&floor);
                                let post = a * q * beta[(i + dr) * w + j + db] / total;
                                if post > 1e-9 {
                                    *counts.entry(k).or_insert(0.0) += post * p.weight;
                                }
                            }
                        }
                    }
                }
            }
            (counts, loglik)
        })
        .collect();
    let mut total: FxHashMap<u64, f64> = FxHashMap::default();
    let mut loglik = 0.0;
    for (counts, ll) in parts {
        let mut keys: Vec<u64> = counts.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            *total.entry(k).or_insert(0.0) += counts[&k];
        }
        loglik += ll;
    }
    (total, loglik)
}

fn viterbi(p: &Pair, prob: &FxHashMap<u64, f64>, lim: &Limits) -> Option<Vec<u64>> {
    let (rn, bn) = (p.roman.len(), p.bangla.len());
    let w = bn + 1;
    let mut best = vec![f64::NEG_INFINITY; (rn + 1) * w];
    let mut back = vec![(0usize, 0usize, 0u64); (rn + 1) * w];
    best[0] = 0.0;
    for i in 0..=rn {
        for j in 0..=bn {
            let s = best[i * w + j];
            if s == f64::NEG_INFINITY {
                continue;
            }
            for dr in 0..=lim.r.min(rn - i) {
                for db in 0..=lim.b.min(bn - j) {
                    if dr + db == 0 {
                        continue;
                    }
                    let k = key(&p.roman[i..i + dr], &p.bangla[j..j + db]);
                    let Some(&q) = prob.get(&k) else { continue };
                    let t = s + q.ln();
                    let cell = (i + dr) * w + j + db;
                    if t > best[cell] {
                        best[cell] = t;
                        back[cell] = (i, j, k);
                    }
                }
            }
        }
    }
    if best[rn * w + bn] == f64::NEG_INFINITY {
        return None;
    }
    let mut seq = Vec::new();
    let (mut i, mut j) = (rn, bn);
    while i > 0 || j > 0 {
        let (pi, pj, k) = back[i * w + j];
        seq.push(k);
        i = pi;
        j = pj;
    }
    seq.reverse();
    Some(seq)
}

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut pairs = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--pairs" {
            let spec = &args[i + 1];
            let (path, scale) = spec.rsplit_once(':').map(|(p, s)| (p, s.parse().unwrap())).unwrap_or((spec, 1.0));
            load(path, scale, &mut pairs);
        }
    }
    let out = arg(&args, "--out", "translit.bin");
    let lim = Limits { r: arg(&args, "--max-roman", "3").parse().unwrap(), b: arg(&args, "--max-bangla", "3").parse().unwrap() };
    let iterations: usize = arg(&args, "--iterations", "6").parse().unwrap();
    let min_count: f64 = arg(&args, "--min-count", "2").parse().unwrap();
    let prune: f64 = arg(&args, "--prune", "1e-6").parse().unwrap();
    eprintln!("pairs {}", pairs.len());

    // EM. Start uniform over every graphone the data allows.
    let mut prob: FxHashMap<u64, f64> = FxHashMap::default();
    let mut floor = 1e-3;
    for it in 0..iterations {
        let (counts, ll) = e_step(&pairs, &prob, floor, &lim);
        let mut keys: Vec<u64> = counts.keys().copied().collect();
        keys.sort_unstable();
        let total: f64 = keys.iter().map(|k| counts[k]).sum();
        prob = counts
            .into_iter()
            .filter(|&(_, c)| c >= 0.5)
            .map(|(k, c)| (k, c / total))
            .collect();
        floor = 0.0;
        eprintln!("em {it}: loglik {ll:.1} graphones {}", prob.len());
    }

    // Viterbi segmentation and graphone ids, sorted by (roman, bangla).
    let seqs: Vec<(Vec<u64>, f64)> = pairs
        .par_iter()
        .filter_map(|p| viterbi(p, &prob, &lim).map(|s| (s, p.weight)))
        .collect();
    eprintln!("segmented {}/{}", seqs.len(), pairs.len());
    let mut usage: FxHashMap<u64, f64> = FxHashMap::default();
    for (s, w) in &seqs {
        for &k in s {
            *usage.entry(k).or_insert(0.0) += w;
        }
    }
    let mut names: Vec<(String, String, u64)> = usage
        .iter()
        .filter(|&(_, &c)| c >= min_count)
        .map(|(&k, _)| {
            let (r, b) = unkey(k);
            (r, b, k)
        })
        .collect();
    names.sort();
    let mut id_of: FxHashMap<u64, u32> = FxHashMap::default();
    for (i, (_, _, k)) in names.iter().enumerate() {
        id_of.insert(*k, i as u32 + 2);
    }
    let g = names.len() + 2;
    eprintln!("graphones kept {g}");

    // N-gram counts. Sequences using a pruned graphone are dropped whole.
    let mut c1: Vec<f64> = vec![0.0; g];
    let mut c2: FxHashMap<(u32, u32), f64> = FxHashMap::default();
    let mut c3: FxHashMap<(u32, u32, u32), f64> = FxHashMap::default();
    let mut dropped = 0usize;
    for (s, w) in &seqs {
        let Some(ids) = s.iter().map(|k| id_of.get(k).copied()).collect::<Option<Vec<u32>>>() else {
            dropped += 1;
            continue;
        };
        let mut h = vec![BOS, BOS];
        h.extend(ids);
        h.push(EOS);
        for t in 2..h.len() {
            c1[h[t] as usize] += w;
            *c2.entry((h[t - 1], h[t])).or_insert(0.0) += w;
            *c3.entry((h[t - 2], h[t - 1], h[t])).or_insert(0.0) += w;
        }
    }
    eprintln!("dropped {dropped}; bigrams {} trigrams {}", c2.len(), c3.len());

    // Witten-Bell interpolation: p(w|h) = (c(h,w) + T(h) p_lower(w)) / (c(h) + T(h)),
    // T(h) the number of distinct followers of h.
    let total1: f64 = c1.iter().sum();
    let nonzero1 = c1.iter().filter(|&&c| c > 0.0).count() as f64;
    let p1: Vec<f64> = c1.iter().map(|&c| (c + 1.0) / (total1 + g as f64 + nonzero1 * 0.0)).collect();
    let mut h2_tot: FxHashMap<u32, (f64, f64)> = FxHashMap::default();
    for (&(a, _), &c) in &c2 {
        let e = h2_tot.entry(a).or_insert((0.0, 0.0));
        e.0 += c;
        e.1 += 1.0;
    }
    let p2 = |a: u32, b: u32| -> f64 {
        let (ct, t) = h2_tot.get(&a).copied().unwrap_or((0.0, 0.0));
        let c = c2.get(&(a, b)).copied().unwrap_or(0.0);
        if ct + t == 0.0 {
            p1[b as usize]
        } else {
            (c + t * p1[b as usize]) / (ct + t)
        }
    };
    let mut h3_tot: FxHashMap<(u32, u32), (f64, f64)> = FxHashMap::default();
    for (&(a, b, _), &c) in &c3 {
        let e = h3_tot.entry((a, b)).or_insert((0.0, 0.0));
        e.0 += c;
        e.1 += 1.0;
    }
    let p3 = |a: u32, b: u32, c: u32| -> f64 {
        let (ct, t) = h3_tot.get(&(a, b)).copied().unwrap_or((0.0, 0.0));
        let n = c3.get(&(a, b, c)).copied().unwrap_or(0.0);
        if ct + t == 0.0 {
            p2(b, c)
        } else {
            (n + t * p2(b, c)) / (ct + t)
        }
    };

    // Prune: keep an explicit trigram only when it moves the probability enough.
    let mut tri: BTreeMap<u64, f32> = BTreeMap::new();
    for (&(a, b, c), &n) in &c3 {
        let pi = p3(a, b, c);
        let pb = p2(b, c);
        if n >= min_count && (pi.ln() - pb.ln()).abs() * pi > prune {
            tri.insert(((a as u64) << 32) | ((b as u64) << 16) | c as u64, pi.ln() as f32);
        }
    }
    let mut bi: BTreeMap<u32, f32> = BTreeMap::new();
    for (&(a, b), &n) in &c2 {
        let pi = p2(a, b);
        if n >= min_count.min(1.0) {
            bi.insert((a << 16) | b, pi.ln() as f32);
        }
    }
    // Backoff weights so the stored model reproduces the interpolated one for
    // explicit entries and backs off consistently for the rest.
    let mut bow2: BTreeMap<u32, f32> = BTreeMap::new();
    {
        let mut seen_hi: FxHashMap<u32, f64> = FxHashMap::default();
        let mut seen_lo: FxHashMap<u32, f64> = FxHashMap::default();
        for (&k, &lp) in &bi {
            let (a, b) = (k >> 16, k & 0xFFFF);
            *seen_hi.entry(a).or_insert(0.0) += (lp as f64).exp();
            *seen_lo.entry(a).or_insert(0.0) += p1[b as usize];
        }
        for (a, hi) in seen_hi {
            let lo = seen_lo[&a];
            let bow = ((1.0 - hi).max(1e-9) / (1.0 - lo).max(1e-9)).ln();
            bow2.insert(a, bow as f32);
        }
    }
    let mut bow3: BTreeMap<u32, f32> = BTreeMap::new();
    {
        let mut seen_hi: FxHashMap<(u32, u32), f64> = FxHashMap::default();
        let mut seen_lo: FxHashMap<(u32, u32), f64> = FxHashMap::default();
        for (&k, &lp) in &tri {
            let (a, b, c) = ((k >> 32) as u32, ((k >> 16) & 0xFFFF) as u32, (k & 0xFFFF) as u32);
            *seen_hi.entry((a, b)).or_insert(0.0) += (lp as f64).exp();
            let lo = bi.get(&((b << 16) | c)).map(|&l| (l as f64).exp()).unwrap_or_else(|| {
                bow2.get(&b).map(|&w| (w as f64).exp()).unwrap_or(1.0) * p1[c as usize]
            });
            *seen_lo.entry((a, b)).or_insert(0.0) += lo;
        }
        for ((a, b), hi) in seen_hi {
            let lo = seen_lo[&(a, b)];
            let bow = ((1.0 - hi).max(1e-9) / (1.0 - lo).max(1e-9)).ln();
            // Bigram-context backoff weights are keyed by the history pair.
            bow3.insert((a << 16) | b, bow as f32);
        }
    }
    eprintln!("stored bigrams {} trigrams {} bow3 {}", bi.len(), tri.len(), bow3.len());

    // Write the artifact. All integers little-endian.
    let mut roman_blob = Vec::new();
    let mut bangla_blob = Vec::new();
    let mut table = Vec::new();
    let mut put = |r: &str, b: &str, table: &mut Vec<u8>| {
        table.extend_from_slice(&(roman_blob.len() as u32).to_le_bytes());
        table.extend_from_slice(&(bangla_blob.len() as u32).to_le_bytes());
        table.push(r.len() as u8);
        table.push(b.len() as u8);
        table.extend_from_slice(&[0, 0]);
        roman_blob.extend_from_slice(r.as_bytes());
        bangla_blob.extend_from_slice(b.as_bytes());
    };
    put("", "", &mut table); // <s>
    put("", "", &mut table); // </s>
    for (r, b, _) in &names {
        put(r, b, &mut table);
    }
    let mut buf = Vec::new();
    buf.extend_from_slice(b"OBTRANS1");
    for v in [1u32, g as u32, bi.len() as u32, tri.len() as u32, bow3.len() as u32, roman_blob.len() as u32, bangla_blob.len() as u32, 0] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&table);
    for id in 0..g {
        let lp = p1[id].ln() as f32;
        let bow = bow2.get(&(id as u32)).copied().unwrap_or(0.0);
        buf.extend_from_slice(&lp.to_le_bytes());
        buf.extend_from_slice(&bow.to_le_bytes());
    }
    for (&k, &lp) in &bi {
        buf.extend_from_slice(&k.to_le_bytes());
        buf.extend_from_slice(&lp.to_le_bytes());
    }
    for (&k, &lp) in &tri {
        buf.extend_from_slice(&k.to_le_bytes());
        buf.extend_from_slice(&lp.to_le_bytes());
    }
    for (&k, &bow) in &bow3 {
        buf.extend_from_slice(&k.to_le_bytes());
        buf.extend_from_slice(&bow.to_le_bytes());
    }
    buf.extend_from_slice(&roman_blob);
    buf.extend_from_slice(&bangla_blob);
    let mut f = BufWriter::new(File::create(&out).unwrap());
    f.write_all(&buf).unwrap();
    eprintln!("wrote {out}: {} bytes", buf.len());
}
