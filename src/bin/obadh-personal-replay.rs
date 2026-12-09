//! Prequential replay of personal learning (design 5.2): every word is predicted before it is
//! learned, by the engine's own next-word path, once for each cache configuration and once cold,
//! over the same observations.
//!
//!   obadh-personal-replay --model obadh-lm.obnlm --configs configs.json
//!       [--threads N] [--oracle CONFIG --oracle-every N] < episodes.jsonl > counts.jsonl
//!
//! Each input line is one episode (one simulated user): {"id", "group" (the writer, for
//! clustered intervals), "fields": [[time in seconds, document number, "word word ..."], ...]}.
//! A field is one sentence typed into a fresh text field: the typed context resets, the store
//! does not. Words are in obadh-lm's form; the i-th word of a field is committed at time + 2i.
//!
//! configs.json: [{"name", "half_life_days", "mix", "warmup", "shrink"}, ...]. Output: one line per
//! episode and configuration (plus "cold") with counts:
//!   "slices": {slice: [positions, hits at 1, 2, 3, 5]} for all, known / unknown words (to the
//!     model), first sighting / repeat in the episode, and words of context 0, 1, 2, 3+;
//!   "rescued" / "displaced": [at 2, at 5], against cold;
//!   "new_slots" / "new_hits" / "stale_slots": [at 2, at 5], slots holding a word the cold list
//!     did not show there, those that were the next word, and those whose word does not occur
//!     in the current document;
//!   "oracle" (for --oracle): [positions sampled, top-5 differs from scoring every stored word,
//!     the next word in the exact top 2 but not the shown, the same for 5].

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use obadh_engine::personal::{CacheParams, Event, Personal};
use obadh_engine::session::{Model, Session};
use obadh_engine::suggest::{self, Suggestion};
use serde_json::{json, Value};

const KS: [usize; 4] = [1, 2, 3, 5];
const SHOWN: usize = 5;
const SLICES: [&str; 11] = [
    "all",
    "known",
    "unknown",
    "first",
    "repeat",
    "known_repeat",
    "unknown_repeat",
    "ctx0",
    "ctx1",
    "ctx2",
    "ctx3+",
];

struct Config {
    name: String,
    params: CacheParams,
}

#[derive(Default, Clone)]
struct Counts {
    slices: [[u64; 5]; SLICES.len()],
    rescued: [u64; 2],
    displaced: [u64; 2],
    new_slots: [u64; 2],
    new_hits: [u64; 2],
    stale_slots: [u64; 2],
    oracle: [u64; 4],
}

impl Counts {
    fn json(&self) -> Value {
        let slices: serde_json::Map<String, Value> = SLICES
            .iter()
            .zip(&self.slices)
            .filter(|(_, c)| c[0] > 0)
            .map(|(n, c)| (n.to_string(), json!(c)))
            .collect();
        json!({"slices": slices, "rescued": self.rescued, "displaced": self.displaced,
               "new_slots": self.new_slots, "new_hits": self.new_hits,
               "stale_slots": self.stale_slots, "oracle": self.oracle})
    }
}

fn rank_of(list: &[Suggestion], gold: &str) -> Option<usize> {
    list.iter().position(|s| {
        s.text == gold || obadh_engine::neural_text::model_word(&s.text).as_deref() == Some(gold)
    })
}

fn within(r: Option<usize>, k: usize) -> bool {
    r.is_some_and(|r| r < k)
}

fn key(s: &Suggestion) -> String {
    obadh_engine::neural_text::model_word(&s.text).unwrap_or_else(|| s.text.clone())
}

struct Field {
    t: u64,
    doc: usize,
    words: Vec<String>,
}

fn parse(line: &str) -> (String, String, Vec<Field>) {
    let v: Value = serde_json::from_str(line).expect("episode line is JSON");
    let id = v["id"].as_str().expect("id").to_string();
    let group = v["group"].as_str().unwrap_or("").to_string();
    let fields = v["fields"]
        .as_array()
        .expect("fields")
        .iter()
        .map(|f| Field {
            t: f[0].as_u64().expect("field time"),
            doc: f[1].as_u64().expect("field document") as usize,
            words: f[2]
                .as_str()
                .expect("field text")
                .split_whitespace()
                .map(str::to_string)
                .collect(),
        })
        .collect();
    (id, group, fields)
}

fn replay(
    model: &Arc<Model>,
    configs: &[Config],
    oracle: Option<(usize, usize)>,
    line: &str,
) -> Vec<String> {
    let (id, group, fields) = parse(line);
    let mut docs: Vec<HashSet<&str>> = Vec::new();
    for f in &fields {
        if docs.len() <= f.doc {
            docs.resize_with(f.doc + 1, HashSet::new);
        }
        docs[f.doc].extend(f.words.iter().map(String::as_str));
    }
    let mut session = Session::new(Some(model.clone()));
    let mut stores: Vec<Personal> = configs.iter().map(|c| Personal::new(c.params)).collect();
    let mut cold_counts = Counts::default();
    let mut counts = vec![Counts::default(); configs.len()];
    let mut seen: HashSet<String> = HashSet::new();
    let mut position = 0usize;
    for f in &fields {
        let mut committed = String::new();
        for (i, gold) in f.words.iter().enumerate() {
            let now = f.t + 2 * i as u64;
            let known = session
                .score(&committed, &[gold.as_str()])
                .is_some_and(|s| s[0].known);
            let repeat = seen.contains(gold);
            let ctx = ["ctx0", "ctx1", "ctx2", "ctx3+"][i.min(3)];
            let slices: Vec<usize> = SLICES
                .iter()
                .enumerate()
                .filter(|(_, s)| match **s {
                    "all" => true,
                    "known" => known,
                    "unknown" => !known,
                    "first" => !repeat,
                    "repeat" => repeat,
                    "known_repeat" => known && repeat,
                    "unknown_repeat" => !known && repeat,
                    s => s == ctx,
                })
                .map(|(j, _)| j)
                .collect();
            let tally = |c: &mut Counts, r: Option<usize>| {
                for &j in &slices {
                    c.slices[j][0] += 1;
                    for (n, &k) in KS.iter().enumerate() {
                        c.slices[j][n + 1] += u64::from(within(r, k));
                    }
                }
            };

            let cold = suggest::cold(&mut session, &committed, SHOWN);
            let cold_rank = rank_of(&cold, gold);
            tally(&mut cold_counts, cold_rank);
            let mut pool: Option<Vec<(String, f32)>> = None;
            for (c, store) in counts.iter_mut().zip(stores.iter()) {
                // As suggest::next_words, with the model's side drawn once for every store.
                let list = if store.weight(now) > 0.0 {
                    let pool = pool.get_or_insert_with(|| {
                        suggest::model_pool(&mut session, &committed, SHOWN)
                    });
                    suggest::merge(&mut session, pool, store, &committed, now, SHOWN)
                } else {
                    cold.clone()
                };
                if position % 50 == 0 {
                    let direct =
                        suggest::next_words(&mut session, Some(store), &committed, now, SHOWN);
                    assert_eq!(list, direct, "the replay's path is the engine's");
                }
                let r = rank_of(&list, gold);
                tally(c, r);
                for (n, k) in [2usize, 5].into_iter().enumerate() {
                    c.rescued[n] += u64::from(within(r, k) && !within(cold_rank, k));
                    c.displaced[n] += u64::from(!within(r, k) && within(cold_rank, k));
                    let shown_cold: HashSet<String> = cold.iter().take(k).map(key).collect();
                    for (j, s) in list.iter().take(k).enumerate() {
                        let k_s = key(s);
                        if !shown_cold.contains(&k_s) {
                            c.new_slots[n] += 1;
                            c.new_hits[n] += u64::from(Some(j) == r);
                            c.stale_slots[n] += u64::from(!docs[f.doc].contains(k_s.as_str()));
                        }
                    }
                }
            }
            if let Some((ci, every)) = oracle {
                let store = &stores[ci];
                if position % every == 0 && store.weight(now) > 0.0 {
                    let pool = pool.get_or_insert_with(|| {
                        suggest::model_pool(&mut session, &committed, SHOWN)
                    });
                    let shown = suggest::merge(&mut session, pool, store, &committed, now, SHOWN);
                    let exact = suggest::merge_offering(
                        &mut session,
                        pool,
                        store,
                        &committed,
                        now,
                        SHOWN,
                        usize::MAX,
                    );
                    let o = &mut counts[ci].oracle;
                    o[0] += 1;
                    let ks = |v: &[Suggestion]| v.iter().map(key).collect::<Vec<_>>();
                    o[1] += u64::from(ks(&shown) != ks(&exact));
                    let (rs, re) = (rank_of(&shown, gold), rank_of(&exact, gold));
                    o[2] += u64::from(within(re, 2) && !within(rs, 2));
                    o[3] += u64::from(within(re, 5) && !within(rs, 5));
                }
            }
            for store in stores.iter_mut() {
                store.learn(&committed, gold, Event::TypedLiteral, known, now);
            }
            seen.insert(gold.clone());
            committed.push_str(gold);
            committed.push(' ');
            position += 1;
        }
    }
    std::iter::once(("cold", &cold_counts))
        .chain(configs.iter().map(|c| c.name.as_str()).zip(counts.iter()))
        .map(|(name, c)| {
            let mut v = c.json();
            v["episode"] = json!(id);
            v["group"] = json!(group);
            v["config"] = json!(name);
            v.to_string()
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let model_path = arg("--model").expect("--model obadh-lm.obnlm");
    let model = Arc::new(Model::open(std::path::Path::new(&model_path)).expect("model opens"));
    let raw: Value = serde_json::from_str(
        &std::fs::read_to_string(arg("--configs").expect("--configs configs.json"))
            .expect("configs readable"),
    )
    .expect("configs are JSON");
    let configs: Vec<Config> = raw
        .as_array()
        .expect("configs are a list")
        .iter()
        .map(|c| {
            let f = |k: &str| c[k].as_f64().unwrap_or_else(|| panic!("config {k}"));
            Config {
                name: c["name"].as_str().expect("config name").to_string(),
                params: CacheParams::new(
                    f("half_life_days") * 86_400.0,
                    f("mix"),
                    f("warmup"),
                    f("shrink"),
                )
                .unwrap_or_else(|| panic!("config {} out of range", c["name"])),
            }
        })
        .collect();
    let oracle = arg("--oracle").map(|name| {
        let i = configs
            .iter()
            .position(|c| c.name == name)
            .expect("--oracle names a config");
        let every = arg("--oracle-every")
            .and_then(|n| n.parse().ok())
            .unwrap_or(10usize);
        (i, every.max(1))
    });
    let threads: usize = arg("--threads")
        .and_then(|t| t.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let lines: Vec<String> = std::io::stdin()
        .lock()
        .lines()
        .map(|l| l.expect("stdin readable"))
        .filter(|l| !l.trim().is_empty())
        .collect();
    // Longest episodes first, so one long book does not finish alone at the end.
    let mut order: Vec<usize> = (0..lines.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lines[i].len()));
    let next = AtomicUsize::new(0);
    let mut outputs: Vec<Option<Vec<String>>> = vec![None; lines.len()];
    let done: Vec<(usize, Vec<String>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.max(1))
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let n = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order.get(n) else {
                            return out;
                        };
                        out.push((i, replay(&model, &configs, oracle, &lines[i])));
                        eprintln!("episode {} of {} done", n + 1, lines.len());
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("replay thread"))
            .collect()
    });
    for (i, o) in done {
        outputs[i] = Some(o);
    }
    let stdout = std::io::stdout();
    let mut w = std::io::BufWriter::new(stdout.lock());
    for o in outputs.into_iter().flatten() {
        for line in o {
            writeln!(w, "{line}").expect("stdout writable");
        }
    }
}
