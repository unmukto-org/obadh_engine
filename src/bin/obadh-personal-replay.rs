//! Prequential replay of personal learning (design 5.2): every word is predicted before it is
//! learned, by the engine's own next-word path, once for each configuration and once cold, over
//! the same observations.
//!
//!   obadh-personal-replay --model obadh-lm.obnlm --configs configs.json [--threads N]
//!       < episodes.jsonl > counts.jsonl
//!
//! Each input line is one episode (one simulated user): {"id", "group" (the writer, for
//! clustered intervals), "kind" ("author" or "document": how the writer is known), "fields":
//! [[time in seconds, document number, "word word ..."], ...]}. A field is one sentence typed into
//! a fresh text field: the typed context resets, the store does not. Words are in obadh-lm's form;
//! the i-th word of a field is committed at time + 2i, and a field must start after the previous
//! one ends.
//!
//! The shown list is a five-slot request; a two-slot bar is its first two (the engine guarantees
//! it, and the replay checks it against real two-, three- and five-slot requests as it goes).
//!
//! configs.json: [{"name", "half_life_days", "tau", "floor", "start" (true, false, or the prior at
//! the sentence start as a multiple of tau)}, ...]. Output: one line per
//! episode and configuration (plus "cold") with counts:
//!   "slices": {slice: [positions, hits at 1, 2, 3, 5]}: all; known / unknown to the model; first
//!     sighting / repeat in the episode; words of context 0 (the sentence start), 1, 2, 3+; early
//!     (the episode's first EARLY words); after_gap (the first field after an hour or more without
//!     typing); after_topic (the first TOPIC fields of every document but the first); ctx_once
//!     (the previous word was typed exactly once before in the episode); ctx_heavy (it was typed
//!     HEAVY times or more);
//!   "rescued" / "displaced": [at 2, at 5], against cold;
//!   "moves": {slice: [rescued at 2, displaced at 2, rescued at 5, displaced at 5]}, the same by
//!     slice, to show where losses concentrate;
//!   "new_slots" / "new_hits" / "stale_slots": [at 2, at 5], slots holding a word the cold list
//!     did not show at that width, those that were the next word, and those whose word does not
//!     occur in the current document; "new_positions": positions with at least one such slot;
//!   "stale_first": positions whose first slot is such a word and stale;
//!   "topic_stale": [at 2, at 5], stale slots at after_topic positions;
//!   "echo_slots" / "echo_fields": [at 2, at 5], new slots whose word is not in the actual
//!     continuation (the rest of the field from the predicted word on), and fields with any;
//!   "wrong_repeat" / "wrong_repeat_fields": [at 2, at 5], slots (new or not) holding a word typed
//!     earlier in the episode that is not in the actual continuation, and fields with any (the cold
//!     line has its own, to compare);
//!   "top_new": [positions whose first slot is a word not in the cold five, those where it is not
//!     the next word];
//!   "diag": {slice: [wrong top_new, echo at 2, echo at 5, wrong_repeat at 2, wrong_repeat at 5]}
//!     for the DIAG slices.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use obadh_engine::personal::{self, CacheParams, Event, Personal};
use obadh_engine::session::{Model, Session};
use obadh_engine::suggest::{self, Suggestion};
use serde_json::{json, Value};

const KS: [usize; 4] = [1, 2, 3, 5];
const SHOWN: usize = 5;
const EARLY: usize = 1000;
const TOPIC: usize = 5;
const GAP: u64 = 3600;
const HEAVY: usize = 50;
const CHECK_EVERY: usize = 50;
const SLICES: [&str; 16] = [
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
    "ctx_once",
    "ctx_heavy",
];
const DIAG: [&str; 7] = [
    "all",
    "ctx0",
    "ctx_once",
    "early",
    "ctx_heavy",
    "after_topic",
    "after_gap",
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
    echo_slots: [u64; 2],
    echo_fields: [u64; 2],
    wrong_repeat: [u64; 2],
    wrong_repeat_fields: [u64; 2],
    top_new: [u64; 2],
    diag: [[u64; 5]; DIAG.len()],
    /// Whether the current field has had an echo / wrong repeat at 2, at 5.
    field_echo: [bool; 2],
    field_wrong: [bool; 2],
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
        let diag: serde_json::Map<String, Value> = DIAG
            .iter()
            .zip(&self.diag)
            .map(|(n, d)| (n.to_string(), json!(d)))
            .collect();
        json!({"slices": slices, "rescued": self.rescued, "displaced": self.displaced, "moves": moves,
               "new_slots": self.new_slots, "new_hits": self.new_hits,
               "stale_slots": self.stale_slots, "new_positions": self.new_positions,
               "stale_first": self.stale_first, "topic_stale": self.topic_stale,
               "echo_slots": self.echo_slots, "echo_fields": self.echo_fields,
               "wrong_repeat": self.wrong_repeat, "wrong_repeat_fields": self.wrong_repeat_fields,
               "top_new": self.top_new, "diag": diag})
    }

    /// The end of a field: count the fields that had an echo or a wrong repeat.
    fn end_field(&mut self) {
        for n in 0..2 {
            self.echo_fields[n] += u64::from(self.field_echo[n]);
            self.wrong_repeat_fields[n] += u64::from(self.field_wrong[n]);
        }
        self.field_echo = [false; 2];
        self.field_wrong = [false; 2];
    }
}

/// What one position looks like to the tallies.
struct Position<'a> {
    gold: &'a str,
    slices: &'a [usize],
    diag: &'a [usize],
    after_topic: bool,
    doc: &'a HashSet<&'a str>,
    continuation: &'a HashSet<&'a str>,
    typed_before: &'a HashSet<String>,
}

/// Tally one shown `list` against the `cold` list at one position.
fn tally(c: &mut Counts, list: &[Suggestion], cold: &[Suggestion], at: &Position) {
    let r = rank_of(list, at.gold);
    let cold_rank = rank_of(cold, at.gold);
    for &j in at.slices {
        c.slices[j][0] += 1;
        for (n, &k) in KS.iter().enumerate() {
            c.slices[j][n + 1] += u64::from(within(r, k));
        }
    }
    let cold_five: HashSet<String> = cold.iter().take(SHOWN).map(key).collect();
    if let Some(first) = list.first().map(key) {
        if !cold_five.contains(&first) {
            let wrong = Some(0) != r;
            c.top_new[0] += 1;
            c.top_new[1] += u64::from(wrong);
            for &d in at.diag {
                c.diag[d][0] += u64::from(wrong);
            }
        }
    }
    for (n, k) in [2usize, SHOWN].into_iter().enumerate() {
        let rescued = within(r, k) && !within(cold_rank, k);
        let displaced = !within(r, k) && within(cold_rank, k);
        c.rescued[n] += u64::from(rescued);
        c.displaced[n] += u64::from(displaced);
        for &j in at.slices {
            c.moves[j][2 * n] += u64::from(rescued);
            c.moves[j][2 * n + 1] += u64::from(displaced);
        }
        let shown_cold: HashSet<String> = cold.iter().take(k).map(key).collect();
        let mut any = false;
        for (j, s) in list.iter().take(k).enumerate() {
            let w = key(s);
            let absent = !at.continuation.contains(w.as_str());
            if absent && at.typed_before.contains(&w) {
                c.wrong_repeat[n] += 1;
                c.field_wrong[n] = true;
                for &d in at.diag {
                    c.diag[d][3 + n] += 1;
                }
            }
            if shown_cold.contains(&w) {
                continue;
            }
            any = true;
            let stale = !at.doc.contains(w.as_str());
            c.new_slots[n] += 1;
            c.new_hits[n] += u64::from(Some(j) == r);
            c.stale_slots[n] += u64::from(stale);
            c.topic_stale[n] += u64::from(stale && at.after_topic);
            if n == 0 && j == 0 && stale {
                c.stale_first += 1;
            }
            if absent {
                c.echo_slots[n] += 1;
                c.field_echo[n] = true;
                for &d in at.diag {
                    c.diag[d][1 + n] += 1;
                }
            }
        }
        c.new_positions[n] += u64::from(any);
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

fn replay(model: &Arc<Model>, configs: &[Config], line: &str) -> Vec<String> {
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
    let mut contexts_seen: HashMap<String, usize> = HashMap::new();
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
            let context = personal::context_key(&committed, true);
            let typed = context
                .as_ref()
                .map_or(0, |c| contexts_seen.get(c).copied().unwrap_or(0));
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
                    "ctx_once" => typed == 1,
                    "ctx_heavy" => typed >= HEAVY,
                    s => s == ctx,
                })
                .map(|(j, _)| j)
                .collect();
            let diag: Vec<usize> = DIAG
                .iter()
                .enumerate()
                .filter(|(_, d)| slices.iter().any(|&j| SLICES[j] == **d))
                .map(|(j, _)| j)
                .collect();
            let continuation: HashSet<&str> = f.words[i..].iter().map(String::as_str).collect();
            let at = Position {
                gold,
                slices: &slices,
                diag: &diag,
                after_topic,
                doc: &docs[f.doc],
                continuation: &continuation,
                typed_before: &seen,
            };

            let cold = suggest::cold(&mut session, &committed, SHOWN);
            tally(&mut cold_counts, &cold, &cold, &at);
            let check = position % CHECK_EVERY == 0;
            let mut pool: Option<Vec<(String, f32)>> = None;
            for (c, store) in counts.iter_mut().zip(stores.iter()) {
                // As suggest::next_words, with the model's side drawn once for every store.
                let list = match suggest::evidence(&session, Some(store), context.as_deref(), now) {
                    Some(ev) => {
                        let pool = pool
                            .get_or_insert_with(|| suggest::model_pool(&mut session, &committed));
                        suggest::merge(&mut session, pool, &ev, &committed, SHOWN)
                    }
                    None => cold.clone(),
                };
                if check {
                    for k in [2, 3, SHOWN] {
                        let direct =
                            suggest::next_words(&mut session, Some(store), &committed, now, k);
                        assert_eq!(
                            direct,
                            list[..k.min(list.len())],
                            "the engine's {k}-slot list"
                        );
                    }
                }
                tally(c, &list, &cold, &at);
            }
            for store in stores.iter_mut() {
                store.learn(&committed, gold, Event::TypedLiteral, known, now);
            }
            if let Some(c) = context {
                *contexts_seen.entry(c).or_default() += 1;
            }
            seen.insert(gold.clone());
            committed.push_str(gold);
            committed.push(' ');
            position += 1;
        }
        cold_counts.end_field();
        for c in counts.iter_mut() {
            c.end_field();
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
                    f("tau"),
                    f("floor"),
                    // true / false, or the prior at the sentence start as a multiple of tau.
                    match &c["start"] {
                        Value::Bool(b) => f64::from(u8::from(*b)),
                        v => v.as_f64().expect("config start"),
                    },
                )
                .unwrap_or_else(|| panic!("config {} out of range", c["name"])),
            }
        })
        .collect();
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
                        out.push((i, replay(&model, &configs, &lines[i])));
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
