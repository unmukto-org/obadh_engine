//! Pack a trained ranker into the engine's artifact, or check an artifact against the trainer.
//!
//!   obadh-rank-pack --trees trees.json --model obadh-lm.obnlm --translit translit.bin
//!       --lexicon bn.fst --loanwords en_bn_loanwords.fst --calibration calibration.json --out FILE
//!   obadh-rank-pack --check FILE --golden golden.jsonl
//!
//! trees.json comes from tools/eval/rank/export.py: {"feature_version", "features": \[names\],
//! "trees": [[node, ...], ...]}, each node {"f": input, "t": threshold, "l": left, "r": right}
//! or {"v": leaf value}, every number given as the bits of a double (JSON numbers are not
//! exact). The input names must be the engine's, in its order.
//!
//! calibration.json comes from tools/eval/rank/train.py --final: {"temperature": T, "none": B,
//! "none_terms": {input name: weight}}.
//!
//! A golden line is {"x": [[inputs of each item]], "s": [bits of the trainer's score per item],
//! "none": the trainer's probability of none of these (optional)}; --check requires every score
//! to match bit for bit and every probability of none to within 1e-6.

use std::io::{BufRead, BufReader};

use obadh_engine::artifact_fingerprint;
use obadh_engine::rank::{
    self, pack, Binding, Calibration, PackNode, Ranker, FEATURE_VERSION, N_FEATURES,
};
use serde_json::Value;

fn fail(msg: String) -> ! {
    eprintln!("obadh-rank-pack: {msg}");
    std::process::exit(1)
}

fn bits(v: &Value) -> f64 {
    f64::from_bits(
        v.as_u64()
            .unwrap_or_else(|| fail(format!("not a bit pattern: {v}"))),
    )
}

fn index(v: &Value) -> usize {
    v.as_u64()
        .unwrap_or_else(|| fail(format!("not an index: {v}"))) as usize
}

fn read_trees(path: &str) -> Vec<Vec<PackNode>> {
    let doc: Value = serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| fail(format!("{path}: {e}"))),
    )
    .unwrap_or_else(|e| fail(format!("{path}: {e}")));
    if doc["feature_version"].as_u64() != Some(u64::from(FEATURE_VERSION)) {
        fail(format!(
            "trained on input version {}, engine computes {FEATURE_VERSION}",
            doc["feature_version"]
        ));
    }
    let names: Vec<&str> = doc["features"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if names != rank::FEATURES {
        fail("input names differ from the engine's".into());
    }
    doc["trees"]
        .as_array()
        .unwrap_or_else(|| fail("no trees".into()))
        .iter()
        .map(|t| {
            t.as_array()
                .unwrap_or_else(|| fail("a tree is not a list".into()))
                .iter()
                .map(|n| match n.get("v") {
                    Some(v) => PackNode::Leaf(bits(v)),
                    None => PackNode::Split {
                        feature: index(&n["f"]),
                        threshold: bits(&n["t"]),
                        left: index(&n["l"]),
                        right: index(&n["r"]),
                    },
                })
                .collect()
        })
        .collect()
}

fn read_calibration(path: &str) -> Calibration {
    let doc: Value = serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| fail(format!("{path}: {e}"))),
    )
    .unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let number = |v: &Value, what: &str| {
        v.as_f64()
            .unwrap_or_else(|| fail(format!("{path}: {what} is not a number"))) as f32
    };
    let mut none_terms: Vec<(usize, f32)> = doc["none_terms"]
        .as_object()
        .map(|terms| {
            terms
                .iter()
                .map(|(name, w)| {
                    let f = rank::FEATURES
                        .iter()
                        .position(|n| n == name)
                        .unwrap_or_else(|| fail(format!("{path}: no input {name}")));
                    (f, number(w, name))
                })
                .collect()
        })
        .unwrap_or_default();
    none_terms.sort_by_key(|t| t.0);
    Calibration {
        temperature: number(&doc["temperature"], "temperature"),
        none_bias: number(&doc["none"], "none"),
        none_terms,
    }
}

fn fingerprint(path: &str) -> u64 {
    artifact_fingerprint(&std::fs::read(path).unwrap_or_else(|e| fail(format!("{path}: {e}"))))
}

fn check(path: &str, golden: &str) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let ranker = Ranker::from_bytes(bytes).unwrap_or_else(|e| fail(format!("{path}: {e}")));
    let file = std::fs::File::open(golden).unwrap_or_else(|e| fail(format!("{golden}: {e}")));
    let (mut queries, mut items, mut nones) = (0usize, 0usize, 0usize);
    for (n, line) in BufReader::new(file).lines().enumerate() {
        let line = line.unwrap_or_else(|e| fail(format!("{golden}: {e}")));
        let v: Value =
            serde_json::from_str(&line).unwrap_or_else(|e| fail(format!("line {n}: {e}")));
        let xs = v["x"]
            .as_array()
            .unwrap_or_else(|| fail(format!("line {n}: no x")));
        let ss = v["s"]
            .as_array()
            .unwrap_or_else(|| fail(format!("line {n}: no s")));
        if xs.len() != ss.len() {
            fail(format!("line {n}: {} items, {} scores", xs.len(), ss.len()));
        }
        let mut inputs = Vec::with_capacity(xs.len());
        for (x, s) in xs.iter().zip(ss) {
            let mut input = [0.0f32; N_FEATURES];
            let row = x
                .as_array()
                .unwrap_or_else(|| fail(format!("line {n}: bad row")));
            if row.len() != N_FEATURES {
                fail(format!("line {n}: {} inputs", row.len()));
            }
            for (slot, value) in input.iter_mut().zip(row) {
                *slot = value
                    .as_f64()
                    .unwrap_or_else(|| fail(format!("line {n}: bad input")))
                    as f32;
            }
            let (got, want) = (ranker.score(&input), bits(s));
            if got.to_bits() != want.to_bits() {
                fail(format!("line {n}: score {got:e}, trainer {want:e}"));
            }
            inputs.push(input);
            items += 1;
        }
        if let Some(want) = v.get("none").and_then(Value::as_f64) {
            let (_, got) = ranker.rank(&inputs);
            if (f64::from(got) - want).abs() > 1e-6 {
                fail(format!("line {n}: none {got}, trainer {want}"));
            }
            nones += 1;
        }
        queries += 1;
    }
    println!(
        "{path}: {items} scores in {queries} queries match the trainer bit for bit, \
         {nones} probabilities of none to 1e-6"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str| {
        args.iter().position(|a| a == name).map(|i| {
            args.get(i + 1)
                .cloned()
                .unwrap_or_else(|| fail(format!("{name} needs a value")))
        })
    };
    let need = |name: &str| arg(name).unwrap_or_else(|| fail(format!("{name} is required")));
    if let Some(path) = arg("--check") {
        return check(&path, &need("--golden"));
    }
    let binding = Binding {
        model: fingerprint(&need("--model")),
        translit: fingerprint(&need("--translit")),
        lexicon: fingerprint(&need("--lexicon")),
        loanwords: fingerprint(&need("--loanwords")),
    };
    let trees = read_trees(&need("--trees"));
    let nodes: usize = trees.iter().map(Vec::len).sum();
    let calibration = read_calibration(&need("--calibration"));
    let bytes = pack(&trees, binding, &calibration).unwrap_or_else(|e| fail(e.to_string()));
    let out = need("--out");
    std::fs::write(&out, &bytes).unwrap_or_else(|e| fail(format!("{out}: {e}")));
    println!(
        "{out}: {} trees, {nodes} nodes, {} bytes, fingerprint {:016x}",
        trees.len(),
        bytes.len(),
        artifact_fingerprint(&bytes)
    );
}
