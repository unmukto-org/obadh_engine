//! The web build under Node: `wasm-pack test --node -- --features wasm --test wasm`.
//!
//! Every value crossing into JavaScript is checked here for its shape (objects, `null` for absent
//! values, `bigint` for 64-bit values) and every refusal for its status. Agreement with the C ABI
//! on the same inputs is the parity check's job (`tools/parity`).

#![cfg(all(target_arch = "wasm32", feature = "wasm"))]

#[path = "support/bundle.rs"]
mod bundle;

use js_sys::{Array, BigInt, Object, Reflect, Uint8Array};
use obadh_engine::wasm::{
    engine_version, limits, smiley, status_names, transliterate, transliterate_keys, Model,
    Personal, Session,
};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_test::*;

fn files(entries: &[(&str, &[u8])]) -> JsValue {
    let o = Object::new();
    for (name, bytes) in entries {
        Reflect::set(&o, &(*name).into(), &Uint8Array::from(*bytes)).unwrap();
    }
    o.into()
}

fn full() -> Model {
    let all = bundle::files();
    let entries: Vec<(&str, &[u8])> = all.iter().map(|(n, b)| (*n, b.as_slice())).collect();
    Model::open(files(&entries)).unwrap()
}

fn get(v: &JsValue, key: &str) -> JsValue {
    Reflect::get(v, &key.into()).unwrap()
}

fn s(text: &str) -> JsValue {
    JsValue::from_str(text)
}

/// The status name and code of a thrown error.
fn status<T>(result: Result<T, JsValue>) -> (String, u32) {
    let Err(e) = result else {
        panic!("expected an error");
    };
    let name = get(&e, "name").as_string().unwrap();
    let code = get(&e, "status").as_f64().unwrap() as u32;
    assert!(e.is_instance_of::<js_sys::Error>());
    (name, code)
}

fn lone_surrogate() -> JsValue {
    js_sys::JsString::from_char_code1(0xD800).into()
}

#[wasm_bindgen_test]
fn status_names_follow_the_shared_codes() {
    let names = status_names();
    assert_eq!(names.length(), 18);
    assert_eq!(names.get(0).as_string().unwrap(), "Ok");
    assert_eq!(names.get(3).as_string().unwrap(), "InvalidUtf8");
    assert_eq!(names.get(17).as_string().unwrap(), "NotSupplied");
    assert_eq!(engine_version(), env!("CARGO_PKG_VERSION"));
    assert_eq!(get(&limits(), "preeditScalars").as_f64(), Some(64.0));
}

#[wasm_bindgen_test]
fn a_full_model_opens_with_its_parts() {
    let model = full();
    let parts = model.parts();
    assert_eq!(get(&parts, "loanwords").as_string().unwrap(), "Ok");
    assert_eq!(
        get(&parts, "transliteration").as_string().unwrap(),
        "NotSupplied"
    );
    assert_eq!(get(&parts, "languageModel").as_string().unwrap(), "Ok");
    assert_eq!(get(&parts, "ranker").as_string().unwrap(), "Ok");
    assert_eq!(get(&parts, "wordEmoji").as_string().unwrap(), "Ok");
    assert_ne!(model.fingerprint(), 0);
    assert_eq!(model.fingerprint(), full().fingerprint());
}

#[wasm_bindgen_test]
fn opening_refuses_what_it_cannot_use() {
    let lexicon = bundle::lexicon();
    assert_eq!(
        status(Model::open(files(&[]))),
        ("UnreadableFile".into(), 8)
    );
    assert_eq!(
        status(Model::open(files(&[("bn.fst", b"not an fst")]))),
        ("InvalidArtifact".into(), 9)
    );
    assert_eq!(
        status(Model::open(files(&[
            ("bn.fst", &lexicon),
            ("ranker.bin", b"")
        ]))),
        ("InvalidArgument".into(), 2)
    );
    let o = files(&[]);
    Reflect::set(&o, &"bn.fst".into(), &"bytes".into()).unwrap();
    assert_eq!(status(Model::open(o)), ("InvalidArgument".into(), 2));
    assert_eq!(
        status(Model::open(JsValue::NULL)),
        ("InvalidArgument".into(), 2)
    );

    // A bad optional part is reported, never thrown.
    let model = Model::open(files(&[("bn.fst", &lexicon), ("obadh-lm.obnlm", b"junk")])).unwrap();
    let parts = model.parts();
    assert_eq!(
        get(&parts, "languageModel").as_string().unwrap(),
        "InvalidArtifact"
    );
    assert_eq!(get(&parts, "ranker").as_string().unwrap(), "NotSupplied");

    // A ranker bound to other files is left out.
    let (_, ranker) = bundle::files()
        .into_iter()
        .find(|(name, _)| *name == "ranker.obrank")
        .unwrap();
    let model = Model::open(files(&[("bn.fst", &lexicon), ("ranker.obrank", &ranker)])).unwrap();
    assert_eq!(
        get(&model.parts(), "ranker").as_string().unwrap(),
        "BoundToOtherFiles"
    );
}

#[wasm_bindgen_test]
fn text_must_be_well_formed() {
    assert_eq!(
        status(transliterate(lone_surrogate())),
        ("InvalidUtf8".into(), 3)
    );
    assert_eq!(
        status(transliterate(JsValue::from(5))),
        ("InvalidArgument".into(), 2)
    );
    // U+FFFD typed by the user is text like any other.
    assert!(transliterate(s("a\u{FFFD}b")).is_ok());
    assert_eq!(transliterate(s("bangla")).unwrap(), "বাংলা");
    assert_eq!(
        status(transliterate_keys(s(&"a".repeat(65)))),
        ("InputTooLong".into(), 5)
    );
}

#[wasm_bindgen_test]
fn smileys_are_plain_objects() {
    let heart = smiley(s("<৩"), 1.0).unwrap();
    assert_eq!(get(&heart, "emoji").as_string().unwrap(), "❤️");
    assert_eq!(get(&heart, "longer").as_bool(), Some(false));
    let colon = smiley(s(":"), 0.0).unwrap();
    assert!(get(&colon, "emoji").is_null());
    assert_eq!(get(&colon, "longer").as_bool(), Some(true));
    assert!(get(&smiley(s("<৩"), 0.0).unwrap(), "emoji").is_null());
    assert_eq!(status(smiley(s(":)"), 2.0)), ("UnsupportedMode".into(), 6));
    assert_eq!(status(smiley(s(":)"), 0.5)), ("InvalidArgument".into(), 2));
    assert_eq!(
        status(smiley(lone_surrogate(), 0.0)),
        ("InvalidUtf8".into(), 3)
    );
}

/// A word emoji record as (words, emoji).
fn word_emoji(model: &Model, text: &str) -> (u32, Vec<String>) {
    let record = model.word_emoji(s(text)).unwrap();
    let emoji = Array::from(&get(&record, "emoji"));
    let emoji = emoji.iter().map(|v| v.as_string().unwrap()).collect();
    (get(&record, "words").as_f64().unwrap() as u32, emoji)
}

#[wasm_bindgen_test]
fn word_emoji_are_a_record() {
    let model = full();
    let all = |list: &[&str]| list.iter().map(|e| e.to_string()).collect::<Vec<_>>();
    assert_eq!(
        word_emoji(&model, " আ\u{200D}মি "),
        (1, all(&["🙋", "🙋‍♂️", "🙋‍♀️"]))
    );
    assert_eq!(word_emoji(&model, "আজ শুভ জন্মদিন"), (2, all(&["🎂", "🎉"])));
    assert_eq!(word_emoji(&model, "জন্মদিন। শুভ"), (1, all(&["✨"])));
    assert_eq!(word_emoji(&model, "xyz"), (0, vec![]));
    assert_eq!(word_emoji(&model, "হ্যাঁ,শুভ কামনা"), (2, all(&["🍀"])));
    assert_eq!(word_emoji(&model, "শুভ\nকামনা"), (0, vec![]));
    assert_eq!(word_emoji(&model, "শুভ কামনা\n"), (0, vec![]));
    // Any length is taken: the last 4,096 bytes are read.
    let long = format!("{}শুভ কামনা ", "a ".repeat(4096));
    assert_eq!(word_emoji(&model, &long), (2, all(&["🍀"])));
    let lexicon = bundle::lexicon();
    let bare = Model::open(files(&[("bn.fst", &lexicon)])).unwrap();
    assert_eq!(word_emoji(&bare, "আমি"), (0, vec![]));
    assert_eq!(
        get(&bare.parts(), "wordEmoji").as_string().unwrap(),
        "NotSupplied"
    );
}

#[wasm_bindgen_test]
fn numbers_are_never_wrapped() {
    let model = full();
    let personal = Personal::new();
    for bad in [-1.0, 1.5, f64::NAN, f64::INFINITY, 9_007_199_254_740_992.0] {
        assert_eq!(
            status(personal.is_protected(s("আমি"), bad)),
            ("InvalidArgument".into(), 2)
        );
    }
    assert!(personal
        .is_protected(s("আমি"), 9_007_199_254_740_991.0)
        .is_ok());
    for bad in [-1.0, 0.5, 4_294_967_296.0] {
        assert_eq!(
            status(model.detailed(s("bangla"), bad)),
            ("InvalidArgument".into(), 2)
        );
    }
    // 64-bit values are bigints from 0 to 2^64 - 1.
    assert_eq!(
        status(personal.clear(JsValue::from(3))),
        ("InvalidArgument".into(), 2)
    );
    assert_eq!(
        status(personal.clear(BigInt::from(-1).into())),
        ("InvalidArgument".into(), 2)
    );
    let too_big = BigInt::new(&JsValue::from_str("18446744073709551616")).unwrap();
    assert_eq!(
        status(personal.clear(too_big.into())),
        ("InvalidArgument".into(), 2)
    );
    assert!(personal.clear(JsValue::from(u64::MAX)).is_ok());
    assert_eq!(personal.generation(), u64::MAX);
}

#[wasm_bindgen_test]
fn receipts_past_two_to_the_53_survive() {
    let model = full();
    let personal = Personal::new();
    // The generation sits in a receipt's top 16 bits: from generation 32 a receipt passes 2^53.
    personal.clear(JsValue::from(40_000u64)).unwrap();
    let receipt = personal
        .learn(&model, s("আমি"), s("ভালো"), 2.0, 1_000.0)
        .unwrap();
    assert!(receipt > 1 << 53, "receipt {receipt}");
    assert!(personal.unlearn(JsValue::from(receipt)).unwrap());
    // A receipt that no longer applies is an outcome, not an error.
    assert!(!personal.unlearn(JsValue::from(receipt)).unwrap());
    assert_eq!(
        status(personal.learn(&model, s(""), s("ভালো"), 9.0, 1_000.0)),
        ("UnknownEvent".into(), 15)
    );
    assert!(personal
        .learn_without_model(s(""), s("ভালো"), 0.0, 1_000.0)
        .is_ok());
}

#[wasm_bindgen_test]
fn the_store_round_trips() {
    let model = full();
    let personal = Personal::new();
    for (i, word) in ["ভালো", "বাংলা", "আমি"].iter().enumerate() {
        personal
            .learn(&model, s("আমি"), s(word), 3.0, 1_000.0 + i as f64)
            .unwrap();
    }
    let bytes = personal.export();
    let copy = Personal::new();
    let marker = JsValue::from(personal.generation());
    copy.import(&Uint8Array::from(bytes.as_slice()), marker.clone(), 2_000.0)
        .unwrap();
    assert_eq!(copy.export(), bytes);
    assert_eq!(
        status(copy.import(&Uint8Array::from(&b"junk"[..]), marker, 2_000.0)),
        ("PersonalStoreCorrupt".into(), 12)
    );
    // A refused import leaves the store as it was.
    assert_eq!(copy.export(), bytes);
}

#[wasm_bindgen_test]
fn ranking_has_one_literal_and_calibrated_probabilities() {
    let model = full();
    let mut session = Session::new(&model);
    let ranking = session.rank(s("আমি"), s("bangla"), 1.0, 3.0).unwrap();
    let items: Array = get(&ranking, "items").dyn_into().unwrap();
    assert!(items.length() > 0);
    let literals: Vec<JsValue> = items
        .iter()
        .filter(|i| get(i, "literal").as_bool().unwrap())
        .collect();
    assert_eq!(literals.len(), 1);
    assert_eq!(
        get(&literals[0], "text").as_string(),
        Some(transliterate_keys(s("bangla")).unwrap())
    );
    assert_eq!(get(&ranking, "probabilities").as_bool(), Some(true));
    let none = get(&ranking, "none").as_f64().unwrap();
    let total: f64 = items
        .iter()
        .map(|i| get(&i, "probability").as_f64().unwrap())
        .sum::<f64>()
        + none;
    assert!((total - 1.0).abs() < 1e-4, "{total}");
    for item in items.iter() {
        let generator = get(&item, "generator");
        if !generator.is_null() {
            assert!(get(&generator, "frequency").is_bigint());
            let repair = get(&generator, "romanRepairCost");
            assert!(repair.is_null() || repair.as_f64().is_some());
        }
    }
    let gate: Array = get(&ranking, "gate").dyn_into().unwrap();
    assert!(gate.length() <= 3);
    assert_eq!(get(&ranking, "noRanker").as_bool(), Some(false));

    // Without the gate mode there is no gate list.
    let plain = session.rank(s(""), s("bangla"), 0.0, 3.0).unwrap();
    assert!(get(&plain, "gate").is_null());
    assert_eq!(
        status(session.rank(s(""), s("bangla"), 2.0, 3.0)),
        ("UnsupportedMode".into(), 6)
    );
}

#[wasm_bindgen_test]
fn without_a_ranker_the_generators_order_comes_back() {
    let model = Model::open(files(&[("bn.fst", &bundle::lexicon())])).unwrap();
    let mut session = Session::new(&model);
    let ranking = session.rank(s(""), s("bangla"), 0.0, 1.0).unwrap();
    assert_eq!(get(&ranking, "probabilities").as_bool(), Some(false));
    assert_eq!(get(&ranking, "noRanker").as_bool(), Some(true));
    assert_eq!(get(&ranking, "noModel").as_bool(), Some(true));
    assert!(get(&ranking, "none").is_null());
    let items: Array = get(&ranking, "items").dyn_into().unwrap();
    assert!(items.iter().all(|i| get(&i, "probability").is_null()));
    assert!(!session.sync(s("আমি")).unwrap());
    assert_eq!(
        status(session.score(s(""), Array::of1(&s("আমি")).into())),
        ("NoModel".into(), 7)
    );
}

#[wasm_bindgen_test]
fn next_words_and_scores() {
    let model = full();
    let personal = Personal::new();
    let mut session = Session::with_personal(&model, &personal);
    assert!(session.sync(s("আমি ")).unwrap());
    let words = session.suggest(s("আমি "), s(""), 5.0, 1_000.0).unwrap();
    assert!(words.length() <= 5);
    for w in words.iter() {
        assert!(get(&w, "score").as_f64().is_some());
        assert!(get(&w, "personalEvidence").as_bool().is_some());
        assert!(get(&w, "offeredByModel").as_bool().is_some());
    }
    assert_eq!(
        status(session.suggest(s("আমি "), s("b"), 5.0, 1_000.0)),
        ("UnsupportedMode".into(), 6)
    );

    let scores = session
        .score(s("আমি"), Array::of2(&s("ভালো"), &s("xyz")).into())
        .unwrap();
    assert_eq!(scores.length(), 2);
    assert!(get(&scores.get(0), "logProbability").as_f64().unwrap() <= 0.0);
    assert!(get(&scores.get(0), "known").as_bool().is_some());
    let many: Array = (0..65).map(|_| s("a")).collect();
    assert_eq!(
        status(session.score(s(""), many.into())),
        ("InputTooLong".into(), 5)
    );
    let long = Array::of1(&s(&"a".repeat(257)));
    assert_eq!(
        status(session.score(s(""), long.into())),
        ("InputTooLong".into(), 5)
    );
    assert_eq!(
        status(session.score(s(""), s("ভালো"))),
        ("InvalidArgument".into(), 2)
    );
    let mixed = Array::of2(&s("ভালো"), &lone_surrogate());
    assert_eq!(
        status(session.score(s(""), mixed.into())),
        ("InvalidUtf8".into(), 3)
    );
}

#[wasm_bindgen_test]
fn a_session_outlives_its_model_and_store() {
    let model = full();
    let personal = Personal::new();
    let mut session = Session::with_personal(&model, &personal);
    drop(model);
    drop(personal);
    assert!(session.rank(s(""), s("bangla"), 0.0, 1.0).is_ok());
    assert!(session.suggest(s("আমি "), s(""), 3.0, 10.0).is_ok());
}

#[wasm_bindgen_test]
fn lists_and_menus() {
    let model = full();
    let detailed = model.detailed(s("bangla"), 8.0).unwrap();
    assert!(detailed.length() >= 1 && detailed.length() <= 8);
    let first = detailed.get(0);
    assert!(get(&first, "text").as_string().is_some());
    assert!(get(&first, "frequency").is_bigint());
    assert!(model.alternatives(s("বাংলা"), 4.0).unwrap().length() <= 4);
    assert_eq!(model.frequency(s("বাংলা")).unwrap(), 137_381);
    assert_eq!(model.frequency(s("nothing")).unwrap(), 0);
}
