//! The shared query builder against the frozen harness fixture (tests/fixtures/query): for every
//! query, the literal and its frequency, the generator's corrections with their provenance, and
//! the ranked items with their inputs must be exactly what the measured pipeline produced (the
//! romanization harness through the C ABI, then `obadh-rank-features`), on the artifacts the
//! fixture names by SHA-256.
//!
//! Needs data/autocorrect/models/{bn.fst, en_bn_loanwords.fst, translit.bin} and
//! models/obadh-lm.obnlm. Without them the test reports what is missing and passes, unless
//! OBADH_REQUIRE_ARTIFACTS is set. Artifacts that differ from the fixture's fail it: regenerate
//! the fixture with tests/fixtures/query/make.py and review the difference.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use obadh_engine::generator::{Bytes, Generator};
use obadh_engine::rank::{self, Proposals};
use obadh_engine::session::{Model, Session};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn read_artifact(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    let pointer = bytes.len() < 200 && bytes.starts_with(b"version https://git-lfs");
    (!pointer).then_some(bytes)
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn shared_builder_reproduces_the_harness() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(root.join("tests/fixtures/query/harness.jsonl")).unwrap();
    let mut lines = text.lines();
    let header: Value = serde_json::from_str(lines.next().unwrap()).unwrap();

    let models = root.join("data/autocorrect/models");
    let names = [
        ("bn.fst", models.join("bn.fst")),
        ("en_bn_loanwords.fst", models.join("en_bn_loanwords.fst")),
        ("translit.bin", models.join("translit.bin")),
        ("obadh-lm.obnlm", root.join("models/obadh-lm.obnlm")),
    ];
    let mut artifacts = Vec::new();
    for (name, path) in &names {
        match read_artifact(path) {
            Some(bytes) => {
                let sha = hex(&Sha256::digest(&bytes));
                assert_eq!(
                    header[name].as_str(),
                    Some(sha.as_str()),
                    "{name} differs from the fixture's; regenerate it with \
                     tests/fixtures/query/make.py and review the difference"
                );
                artifacts.push(bytes);
            }
            None if std::env::var_os("OBADH_REQUIRE_ARTIFACTS").is_some() => {
                panic!("missing artifact {}", path.display())
            }
            None => {
                eprintln!("skipped: missing artifact {}", path.display());
                return;
            }
        }
    }
    let mut artifacts = artifacts.into_iter();
    let (fst, loanwords, translit) = (
        artifacts.next().unwrap(),
        artifacts.next().unwrap(),
        artifacts.next().unwrap(),
    );
    let generator =
        Generator::new(Bytes::new(fst), Some(loanwords), Some(Bytes::new(translit))).unwrap();
    let model = Arc::new(Model::open(&names[3].1).unwrap());
    let mut session = Session::new(Some(model));

    let mut queries = 0;
    for line in lines {
        let want: Value = serde_json::from_str(line).unwrap();
        let raw = want["roman"].as_str().unwrap();
        let committed = want["c"].as_str().unwrap();
        let at = format!("query {} ({raw:?} after {committed:?})", want["id"]);

        let typed = generator.typed(raw);
        assert_eq!(
            typed.literal,
            want["literal"].as_str().unwrap(),
            "{at}: literal"
        );
        assert_eq!(
            Some(typed.literal_frequency),
            want["literal_frequency"].as_u64(),
            "{at}: literal frequency"
        );
        let detailed: Vec<Value> = typed
            .candidates
            .iter()
            .map(|e| {
                json!({
                    "text": e.text, "source": e.source, "edit_cost": e.edit_cost,
                    "roman_repair_cost": e.roman_repair_cost, "frequency": e.frequency,
                    "confidence": e.confidence,
                })
            })
            .collect();
        assert_eq!(
            Value::Array(detailed),
            want["detailed"],
            "{at}: corrections"
        );

        let items = rank::items(&mut session, &typed.query(committed, Proposals::DEFAULT));
        let got: Vec<Value> = items
            .iter()
            .map(
                |i| json!({"t": i.text, "lit": i.literal, "g": i.generator_index, "p": i.proposed}),
            )
            .collect();
        assert_eq!(Value::Array(got), want["items"], "{at}: items");
        let hashes: Vec<Value> = items
            .iter()
            .map(|i| {
                let bytes: Vec<u8> = i.features.iter().flat_map(|f| f.to_le_bytes()).collect();
                Value::from(hex(&Sha256::digest(&bytes))[..16].to_string())
            })
            .collect();
        assert_eq!(Value::Array(hashes), want["xh"], "{at}: ranking inputs");
        queries += 1;
    }
    assert_eq!(queries, 240);
}
