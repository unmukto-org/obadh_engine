//! Prequential replay of personal learning (design 5.2): every word is predicted before it is
//! learned, by the engine's own next-word path, once for each cache configuration and once cold,
//! over the same observations.
//!
//!   obadh-personal-replay --model obadh-lm.obnlm --configs configs.json
//!       [--threads N] [--oracle CONFIG --oracle-every N] < episodes.jsonl > counts.jsonl
//!
//! Each input line is one episode (one simulated user): {"id", "group" (the writer, for
//! clustered intervals), "kind" ("author" or "document": how the writer is known), "fields":
//! [[time in seconds, document number, "word word ..."], ...]}. A field is one sentence typed into
//! a fresh text field: the typed context resets, the store does not. Words are in obadh-lm's form;
//! the i-th word of a field is committed at time + 2i, and a field must start after the previous
//! one ends.
//!
//! The shown list is a five-slot request; a two-slot bar is its first two (the engine guarantees
//! it, and the replay checks it against real two- and five-slot requests as it goes).
//!
//! configs.json: [{"name", "half_life_days", "mix", "warmup", "shrink"}, ...]. Output: one line per
//! episode and configuration (plus "cold") with counts:
//!   "slices": {slice: [positions, hits at 1, 2, 3, 5]}: all; known / unknown to the model; first
//!     sighting / repeat in the episode; words of context 0, 1, 2, 3+; early (the episode's first
//!     EARLY words); after_gap (the first field after an hour or more without typing); after_topic
//!     (the first TOPIC fields of every document but the first);
//!   "rescued" / "displaced": [at 2, at 5], against cold;
//!   "moves": {slice: [rescued at 2, displaced at 2, rescued at 5, displaced at 5]}, the same by
//!     slice, to show where losses concentrate;
//!   "new_slots" / "new_hits" / "stale_slots": [at 2, at 5], slots holding a word the cold list
//!     did not show at that width, those that were the next word, and those whose word does not
//!     occur in the current document; "new_positions": positions with at least one such slot;
//!   "stale_first": positions whose first slot is such a word and stale;
//!   "topic_stale": [at 2, at 5], stale slots at after_topic positions;
//!   "oracle" (for --oracle): [positions sampled, top-5 order differs from scoring every stored
//!     word, top-5 set differs, the next word in the exact top 2 but not the shown, same for 5].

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
const EARLY: usize = 1000;
const TOPIC: usize = 5;
const GAP: u64 = 3600;
const CHECK_EVERY: usize = 50;
const SLICES: [&str; 14] = [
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
    "early",
    "after_gap",
    "after_topic",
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
    moves: [[u64; 4]; SLICES.len()],
    new_slots: [u64; 2],
    new_hits: [u64; 2],
    stale_slots: [u64; 2],
    new_positions: [u64; 2],
    stale_first: u64,
    topic_stale: [u64; 2],
    oracle: [u64; 5],
}

impl Counts {
    fn json(&self) -> Value {
        let slices: serde_json::Map<String, Value> = SLICES
            .iter()
            .zip(&self.slices)
            .filter(|(_, c)| c[0] > 0)
            .map(|(n, c)| (n.to_string(), json!(c)))
            .collect();
        let moves: serde_json::Map<String, Value> = SLICES
            .iter()
            .zip(&self.moves)
            .filter(|(_, m)| m.iter().any(|&v| v > 0))
            .map(|(n, m)| (n.to_string(), json!(m)))
            .collect();
        json!({"slices": slices, "rescued": self.rescued, "displaced": self.displaced, "moves": moves,
               "new_slots": self.new_slots, "new_hits": self.new_hits,
               "stale_slots": self.stale_slots, "new_positions": self.new_positions,
               "stale_first": self.stale_first, "topic_stale": self.topic_stale,
               "oracle": self.oracle})
    }
}

fn key(s: &Suggestion) -> String {
    obadh_engine::neural_text::model_word(&s.text).unwrap_or_else(|| s.text.clone())
}

fn rank_of(list: &[Suggestion], gold: &str) -> Option<usize> {
    list.iter().position(|s| key(s) == gold)
}

fn within(r: Option<usize>, k: usize) -> bool {
    r.is_some_and(|r| r < k)
}

struct Field {
    t: u64,
    doc: usize,
    words: Vec<String>,
}

struct Episode {
    id: String,
    group: String,
    kind: String,
    fields: Vec<Field>,
}

fn parse(line: &str) -> Episode {
    let v: Value = serde_json::from_str(line).expect("episode line is JSON");
    let fields: Vec<Field> = v["fields"]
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
    for w in fields.windows(2) {
        let end = w[0].t + 2 * w[0].words.len() as u64;
        assert!(w[1].t >= end, "a field starts before the previous one ends");
    }
    Episode {
        id: v["id"].as_str().expect("id").to_string(),
        group: v["group"].as_str().unwrap_or("").to_string(),
        kind: v["kind"].as_str().unwrap_or("").to_string(),
        fields,
    }
}

fn replay(
    model: &Arc<Model>,
    configs: &[Config],
    oracle: Option<(usize, usize)>,
    line: &str,
) -> Vec<String> {
    let ep = parse(line);
    let mut docs: Vec<HashSet<&str>> = Vec::new();
    for f in &ep.fields {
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
    let (mut doc_start, mut fields_in_doc) = (usize::MAX, 0usize);
    let mut last_start: Option<u64> = None;
    for f in &ep.fields {
        if f.doc != doc_start {
            doc_start = f.doc;
            fields_in_doc = 0;
        }
        fields_in_doc += 1;
        let after_topic = f.doc != ep.fields[0].doc && fields_in_doc <= TOPIC;
        let after_gap = last_start.is_some_and(|s| f.t >= s + GAP);
        last_start = Some(f.t);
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
                    "early" => position < EARLY,
                    "after_gap" => after_gap,
                    "after_topic" => after_topic,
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
            let check = position % CHECK_EVERY == 0;
            let mut pool: Option<Vec<(String, f32)>> = None;
            for (c, store) in counts.iter_mut().zip(stores.iter()) {
                // As suggest::next_words, with the model's side drawn once for every store.
                let list = if store.weight(now) > 0.0 {
                    let pool =
                        pool.get_or_insert_with(|| suggest::model_pool(&mut session, &committed));
                    suggest::merge(&mut session, pool, store, &committed, now, SHOWN)
                } else {
                    cold.clone()
                };
                if check {
                    for k in [2, SHOWN] {
                        let direct =
                            suggest::next_words(&mut session, Some(store), &committed, now, k);
                        assert_eq!(
                            direct,
                            list[..k.min(list.len())],
                            "the engine's {k}-slot list"
                        );
                    }
                }
                let r = rank_of(&list, gold);
                tally(c, r);
                for (n, k) in [2usize, SHOWN].into_iter().enumerate() {
                    let rescued = within(r, k) && !within(cold_rank, k);
                    let displaced = !within(r, k) && within(cold_rank, k);
                    c.rescued[n] += u64::from(rescued);
                    c.displaced[n] += u64::from(displaced);
                    for &j in &slices {
                        c.moves[j][2 * n] += u64::from(rescued);
                        c.moves[j][2 * n + 1] += u64::from(displaced);
                    }
                    let shown_cold: HashSet<String> = cold.iter().take(k).map(key).collect();
                    let mut any = false;
                    for (j, s) in list.iter().take(k).enumerate() {
                        let w = key(s);
                        if shown_cold.contains(&w) {
                            continue;
                        }
                        any = true;
                        let stale = !docs[f.doc].contains(w.as_str());
                        c.new_slots[n] += 1;
                        c.new_hits[n] += u64::from(Some(j) == r);
                        c.stale_slots[n] += u64::from(stale);
                        c.topic_stale[n] += u64::from(stale && after_topic);
                        if n == 0 && j == 0 && stale {
                            c.stale_first += 1;
                        }
                    }
                    c.new_positions[n] += u64::from(any);
                }
            }
            if let Some((ci, every)) = oracle {
                let store = &stores[ci];
                if position % every == 0 && store.weight(now) > 0.0 {
                    let pool =
                        pool.get_or_insert_with(|| suggest::model_pool(&mut session, &committed));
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
                    let keys = |v: &[Suggestion]| v.iter().map(key).collect::<Vec<_>>();
                    let (a, b) = (keys(&shown), keys(&exact));
                    let set = |v: &[String]| v.iter().cloned().collect::<HashSet<_>>();
                    let (rs, re) = (rank_of(&shown, gold), rank_of(&exact, gold));
                    let o = &mut counts[ci].oracle;
                    o[0] += 1;
                    o[1] += u64::from(a != b);
                    o[2] += u64::from(set(&a) != set(&b));
                    o[3] += u64::from(within(re, 2) && !within(rs, 2));
                    o[4] += u64::from(within(re, 5) && !within(rs, 5));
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
            v["episode"] = json!(ep.id);
            v["group"] = json!(ep.group);
            v["kind"] = json!(ep.kind);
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
    let mut outputs: Vec<Option<Vec<String>>> = vec![None; lines.len()];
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
