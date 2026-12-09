//! Candidate recall while a word is typed (design 6.2), a study tool: for every prefix of every
//! word's Roman keys, which candidate sources hold the intended word and at what rank, and where
//! obadh-lm alone ranks it within their union. It measures sources; it is not the engine's 6.2.
//!
//!   obadh-typing-oracle --model obadh-lm.obnlm --fst bn.fst --loanwords loan.fst
//!       [--translit translit.bin] --index NAME=FILE.tsv [--index ...]
//!       [--max-prefix 8] [--cap 64] [--max-sentences N] < rows.tsv > out.jsonl
//!
//! rows.tsv: prepared rows (`set:split:sentence:position`, Roman keys, intended word), the words of
//! a sentence consecutive and in order. The context is the intended words before (a ceiling: the
//! user fixed everything). Index files: `native \t roman [\t count]`, observed Roman spellings
//! from training splits only.
//!
//! Output, one line per word and prefix length p (1 to --max-prefix and the whole word):
//!   {"id", "p", "n" (letters in the word), "whole", "known" (in obadh-lm's vocabulary),
//!    "bar": rank of the intended word in today's bar (the literal, then the generator's
//!           candidates), or null,
//!    "<index>": its rank in that index's list for the prefix (most observations first),
//!    "bpre": its rank among obadh-lm's words that begin with the literal or a candidate (most
//!            frequent first),
//!    "u": size of the union (bar + each index's first --cap + bpre's first --cap),
//!    "lm": its rank by obadh-lm alone within the union (words outside its vocabulary last), or
//!          null when the union lacks it or the model does not know it}
//! Ranks are 0-based. Spellings are compared with nukta letters decomposed.

use std::collections::HashMap;
use std::io::{BufRead, BufWriter, Write};
use std::rc::Rc;

use obadh_engine::cabi::*;
use obadh_engine::session::{Model, Session};
use serde_json::{json, Map, Value};

fn norm(w: &str) -> String {
    w.replace('\u{09DC}', "\u{09A1}\u{09BC}")
        .replace('\u{09DD}', "\u{09A2}\u{09BC}")
        .replace('\u{09DF}', "\u{09AF}\u{09BC}")
}

/// The iOS composer's khanda-ta escape, as the measurement harness applies it.
fn engine_input(keys: &str) -> String {
    let k: Vec<char> = keys.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < k.len() {
        if (k[i] == 't' || k[i] == 'T') && k.get(i + 1) == Some(&'q') && k.get(i + 2) != Some(&'q')
        {
            out.push(k[i]);
            out.push_str("``");
            i += 2;
        } else {
            out.push(k[i]);
            i += 1;
        }
    }
    out
}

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

/// The texts of a detailed candidate list, engine channels only, in order.
fn detailed_texts(b: &[u8]) -> Vec<String> {
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    if b.len() < 4 {
        return Vec::new();
    }
    let mut o = 4;
    let mut out = Vec::new();
    for _ in 0..u32_at(0) {
        let len = u32_at(o);
        o += 4;
        let text = String::from_utf8_lossy(&b[o..o + len]).into_owned();
        o += len;
        let source = b[o] as i8;
        o += 1 + 2 + 2 + 8 + 2;
        if source >= 0 {
            out.push(text);
        }
    }
    out
}

struct Words {
    text: Vec<String>,
    id: HashMap<String, u32>,
}

impl Words {
    fn intern(&mut self, w: &str) -> u32 {
        let w = norm(w);
        if let Some(&i) = self.id.get(&w) {
            return i;
        }
        let i = self.text.len() as u32;
        self.text.push(w.clone());
        self.id.insert(w, i);
        i
    }
}

struct Index {
    name: String,
    /// (Roman spelling lower-cased, word, observations), sorted.
    rows: Vec<(String, u32, u32)>,
    cache: HashMap<String, Rc<Vec<u32>>>,
}

impl Index {
    fn load(name: &str, path: &str, words: &mut Words) -> Self {
        let mut rows = Vec::new();
        for line in std::fs::read_to_string(path).expect("index file").lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 2 || f[0].is_empty() || f[1].is_empty() {
                continue;
            }
            let count = f.get(2).and_then(|c| c.parse().ok()).unwrap_or(1u32).max(1);
            rows.push((f[1].to_lowercase(), words.intern(f[0]), count));
        }
        rows.sort();
        eprintln!("index {name}: {} spellings", rows.len());
        Self {
            name: name.to_string(),
            rows,
            cache: HashMap::new(),
        }
    }

    /// Words with a spelling that starts with `prefix`, most observations first, then most
    /// frequent in the model, then by text.
    fn lookup(&mut self, prefix: &str, rank: &dyn Fn(u32) -> u32) -> Rc<Vec<u32>> {
        if let Some(v) = self.cache.get(prefix) {
            return v.clone();
        }
        let lo = self.rows.partition_point(|r| r.0.as_str() < prefix);
        let mut seen: HashMap<u32, u64> = HashMap::new();
        for r in self.rows[lo..]
            .iter()
            .take_while(|r| r.0.starts_with(prefix))
        {
            *seen.entry(r.1).or_default() += u64::from(r.2);
        }
        let mut v: Vec<(u32, u64)> = seen.into_iter().collect();
        v.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(rank(a.0).cmp(&rank(b.0)))
                .then(a.0.cmp(&b.0))
        });
        let v = Rc::new(v.into_iter().map(|(w, _)| w).collect::<Vec<_>>());
        self.cache.insert(prefix.to_string(), v.clone());
        v
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let need = |n: &str| arg(&args, n).unwrap_or_else(|| panic!("{n} is required"));
    let max_prefix: usize = arg(&args, "--max-prefix").map_or(8, |v| v.parse().unwrap());
    let cap: usize = arg(&args, "--cap").map_or(64, |v| v.parse().unwrap());
    let max_sentences: usize =
        arg(&args, "--max-sentences").map_or(usize::MAX, |v| v.parse().unwrap());

    let model = std::sync::Arc::new(
        Model::open(std::path::Path::new(&need("--model"))).expect("model opens"),
    );
    let mut session = Session::new(Some(model.clone()));
    let lm = model.lm();
    let (fst, loan) = (need("--fst"), need("--loanwords"));
    let engine = obadh_engine_new();
    let ac = unsafe { obadh_autocorrect_open(fst.as_ptr(), fst.len(), loan.as_ptr(), loan.len()) };
    assert!(!ac.is_null(), "autocorrect artifacts open");
    if let Some(t) = arg(&args, "--translit").filter(|t| !t.is_empty()) {
        assert!(unsafe { obadh_autocorrect_load_transliteration(ac, t.as_ptr(), t.len()) });
    }

    let mut words = Words {
        text: Vec::new(),
        id: HashMap::new(),
    };
    let mut indices: Vec<Index> = args
        .iter()
        .enumerate()
        .filter(|(_, a)| *a == "--index")
        .filter_map(|(i, _)| args.get(i + 1))
        .map(|spec| {
            let (name, path) = spec.split_once('=').expect("--index NAME=FILE");
            Index::load(name, path, &mut words)
        })
        .collect();
    // A word's place in the model's frequency order (its id), unknown words last.
    let model_rank = |text: &str| -> u32 {
        let id = lm.id(text);
        if id == lm.unk {
            u32::MAX
        } else {
            id
        }
    };
    let ranks: Vec<u32> = words.text.iter().map(|w| model_rank(w)).collect();
    let rank_of_word = |w: u32| ranks.get(w as usize).copied().unwrap_or(u32::MAX);
    let mut bpre_cache: HashMap<String, Rc<Vec<u32>>> = HashMap::new();

    let mut out = BufWriter::new(std::io::stdout().lock());
    let (mut sentence, mut sentences, mut committed) = (String::new(), 0usize, String::new());
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 3 {
            continue;
        }
        let (id, roman, gold) = (f[0], f[1], norm(f[2]));
        let sid = id.rsplit_once(':').map_or("", |x| x.0).to_string();
        if sid != sentence {
            sentences += 1;
            if sentences > max_sentences {
                break;
            }
            sentence = sid;
            committed.clear();
        }
        let keys: Vec<char> = roman.chars().collect();
        let n = keys.len();
        let known = session
            .score(&committed, &[gold.as_str()])
            .is_some_and(|s| s[0].known);
        let mut lengths: Vec<usize> = (1..n.min(max_prefix + 1)).collect();
        lengths.push(n);
        for p in lengths {
            let prefix: String = keys[..p].iter().collect();
            let input = engine_input(&prefix);
            let literal = String::from_utf8_lossy(&call_sized(|o, c| unsafe {
                obadh_transliterate(engine, input.as_ptr(), input.len(), o, c)
            }))
            .into_owned();
            let detailed = detailed_texts(&call_sized(|o, c| unsafe {
                obadh_autocorrect_suggest_detailed(ac, input.as_ptr(), input.len(), 8, o, c)
            }));
            // The union, by normalized text, in first-seen order; texts kept as offered.
            let mut union: Vec<String> = Vec::new();
            let mut in_union: HashMap<String, usize> = HashMap::new();
            let mut add = |t: &str, union: &mut Vec<String>| {
                let k = norm(t);
                if !k.is_empty() && !in_union.contains_key(&k) {
                    in_union.insert(k, union.len());
                    union.push(t.to_string());
                }
            };
            let mut bar: Vec<String> = Vec::new();
            for t in std::iter::once(&literal).chain(&detailed) {
                if !bar.contains(&norm(t)) {
                    bar.push(norm(t));
                }
                add(t, &mut union);
            }
            let mut row = Map::new();
            row.insert("id".into(), json!(id));
            row.insert("p".into(), json!(p));
            row.insert("n".into(), json!(n));
            row.insert("whole".into(), json!(p == n));
            row.insert("known".into(), json!(known));
            row.insert("bar".into(), json!(bar.iter().position(|t| *t == gold)));
            let lower = prefix.to_lowercase();
            for ix in indices.iter_mut() {
                let list = ix.lookup(&lower, &rank_of_word);
                let r = list.iter().position(|&w| words.text[w as usize] == gold);
                row.insert(ix.name.clone(), json!(r));
                for &w in list.iter().take(cap) {
                    add(&words.text[w as usize], &mut union);
                }
            }
            // obadh-lm's words beginning with the literal or a candidate, most frequent first.
            let mut b: Vec<u32> = Vec::new();
            for seed in std::iter::once(&literal).chain(&detailed) {
                let ids = bpre_cache
                    .entry(seed.clone())
                    .or_insert_with(|| {
                        let mut v = lm.ids_with_prefix(seed, 20_000);
                        v.sort_unstable();
                        Rc::new(v)
                    })
                    .clone();
                b.extend(ids.iter());
            }
            b.sort_unstable();
            b.dedup();
            let btexts: Vec<String> = b
                .iter()
                .filter_map(|&i| lm.word(i))
                .map(str::to_string)
                .collect();
            row.insert(
                "bpre".into(),
                json!(btexts.iter().position(|t| norm(t) == gold)),
            );
            for t in btexts.iter().take(cap) {
                add(t, &mut union);
            }
            row.insert("u".into(), json!(union.len()));
            let refs: Vec<&str> = union.iter().map(String::as_str).collect();
            // An unknown word's log-probability is all unknown words together, not its own, so
            // unknown words rank last and an unknown intended word has no rank here.
            let lm_rank = session.score(&committed, &refs).and_then(|s| {
                let g = refs.iter().position(|t| norm(t) == gold)?;
                let mine = s[g].known.then_some(s[g].log_prob)?;
                Some(s.iter().filter(|x| x.known && x.log_prob > mine).count())
            });
            row.insert("lm".into(), json!(lm_rank));
            serde_json::to_writer(&mut out, &Value::Object(row)).unwrap();
            out.write_all(b"\n").unwrap();
        }
        committed.push_str(f[2]);
        committed.push(' ');
    }
    out.flush().unwrap();
    unsafe {
        obadh_autocorrect_free(ac);
        obadh_engine_free(engine);
    }
}
