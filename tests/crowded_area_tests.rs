//! The crowded areas: Roman keys that several Bangla letters share (r/R/rh/Rh,
//! n/N/ng/Ng, s/S/sh/Sh, t/T/th/Th, d/D/dh/Dh, j/z/y/Y, o/O/w, the vowels, the
//! marks, the kh/x/ksh family, capitals, hasant and numerals).
//!
//! `tests/data/crowded_areas.tsv` holds, for each input, what Obadh writes and
//! what Avro Phonetic writes, with a verdict where they differ.

use obadh_engine::autocorrect::is_deliberate_roman_input;
use obadh_engine::ObadhEngine;

const TABLE: &str = include_str!("data/crowded_areas.tsv");

struct Row<'a> {
    area: &'a str,
    input: &'a str,
    obadh: &'a str,
    verdict: &'a str,
}

fn rows() -> Vec<Row<'static>> {
    TABLE
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let cells: Vec<&str> = line.split('\t').collect();
            assert_eq!(cells.len(), 5, "malformed row: {line:?}");
            Row {
                area: cells[0],
                input: cells[1],
                obadh: cells[2],
                verdict: cells[4],
            }
        })
        .collect()
}

#[test]
fn every_crowded_area_input_gives_its_recorded_output() {
    let engine = ObadhEngine::new();
    let rows = rows();
    assert!(rows.len() >= 450, "only {} rows", rows.len());
    let mut failures = Vec::new();
    for row in &rows {
        let actual = engine.transliterate(row.input);
        if actual != row.obadh {
            failures.push(format!(
                "[{}] {:?}: got {actual:?}, table says {:?}",
                row.area, row.input, row.obadh
            ));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

#[test]
fn every_difference_from_avro_names_its_rule() {
    for row in rows() {
        assert!(
            row.verdict == "same" || row.verdict.starts_with("obadh-rule: "),
            "{:?} has no verdict",
            row.input
        );
    }
}

/// A capital after the first letter, a digit or a symbol is a deliberate
/// signal. The learned channel reads only plain letters, so it never proposes a
/// reading for such input, and a leading capital alone does not count.
#[test]
fn deliberate_signals_are_recognised() {
    for (input, deliberate) in [
        ("aShaRh", true),
        ("poRh", true),
        ("baRi", true),
        ("dIn", true),
        ("cha^d", true),
        ("k,,k", true),
        ("t``", true),
        ("5ta", true),
        ("bari", false),
        ("Bari", false),
        ("Rahim", false),
        // A capital that only starts the word may be the keyboard's doing.
        ("Rh", false),
        ("ami", false),
    ] {
        assert_eq!(is_deliberate_roman_input(input), deliberate, "{input}");
    }
    for row in rows() {
        let has_signal = row.input.chars().skip(1).any(|c| c.is_ascii_uppercase())
            || row.input.chars().any(|c| !c.is_ascii_alphabetic());
        assert_eq!(
            is_deliberate_roman_input(row.input),
            has_signal,
            "{:?}",
            row.input
        );
    }
}

/// The same inputs through the engine's calls on the release artifacts (data/autocorrect/models
/// and models/): the literal is always ranked, no listed word is offered, a deliberate spelling
/// keeps the transliteration channel out and is only ever extended, and no next word after the
/// typed output is listed. Skips when an artifact is missing, unless OBADH_REQUIRE_ARTIFACTS is set.
#[cfg(unix)]
#[test]
fn suggestions_respect_deliberate_crowded_area_spellings() {
    use obadh_engine::api;
    use obadh_engine::bundle::{self, Bundle};
    use obadh_engine::safety::{is_suppressed, is_suppressed_after};
    use obadh_engine::session::Session;

    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let m = root.join("data/autocorrect/models");
    let files = [
        (bundle::LEXICON, m.join("bn.fst")),
        (bundle::LOANWORDS, m.join("en_bn_loanwords.fst")),
        (bundle::TRANSLITERATION, m.join("translit.bin")),
        (bundle::LANGUAGE_MODEL, root.join("models/obadh-lm.obnlm")),
        (bundle::RANKER, root.join("models/obadh-rank.obrank")),
    ];
    let real = |p: &std::path::Path| std::fs::metadata(p).is_ok_and(|m| m.len() > 200);
    if let Some((_, missing)) = files.iter().find(|(_, p)| !real(p)) {
        assert!(
            std::env::var_os("OBADH_REQUIRE_ARTIFACTS").is_none(),
            "missing artifact {}",
            missing.display()
        );
        eprintln!("skipped: missing artifact {}", missing.display());
        return;
    }
    let dir = std::env::temp_dir().join(format!("obadh-crowded-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, path) in &files {
        let link = dir.join(name);
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(path, &link).unwrap();
    }
    let bundle = Bundle::open_dir(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let bundle = bundle.expect("the release artifacts open");
    assert_eq!(bundle.parts().mask() & 0b1111, 0b1111, "every part loads");
    let mut session = Session::new(bundle.language_model().cloned());

    let mut failures = Vec::new();
    for row in rows() {
        let input = row.input;
        let baseline = api::transliterate_keys(input).unwrap();

        let ranked = api::rank(&bundle, &mut session, "", input, 0, 0).unwrap();
        let literal_ranked = ranked.items.iter().any(|i| i.literal && i.text == baseline);
        if obadh_engine::emoticon_emoji(input).is_none() && !literal_ranked {
            failures.push(format!("{input}: the literal {baseline} is not ranked"));
        }
        for item in ranked.items.iter().filter(|i| !i.literal) {
            if is_suppressed(&item.text) {
                failures.push(format!("{input}: ranked listed word {}", item.text));
            }
        }

        let frequency = bundle.generator().frequency(&baseline);
        for e in api::detailed(&bundle, input, 8).unwrap() {
            let (text, source) = (&e.text, e.source);
            if *text != baseline && is_suppressed(text) {
                failures.push(format!("{input}: offered listed word {text}"));
            }
            if !is_deliberate_roman_input(input) {
                continue;
            }
            // Deliberate input: the channel stays out, and a real word is only ever extended,
            // never swapped for a neighbour.
            if source == 12 {
                failures.push(format!("{input}: channel proposed {text}"));
            }
            if frequency > 0 && *text != baseline && !matches!(source, 0 | 4 | 5 | 9 | 11) {
                failures.push(format!(
                    "{input}: deliberate word {baseline} offered {text} (source {source})"
                ));
            }
        }

        // Next word after the typed output: never a listed word.
        let committed = format!("{baseline} ");
        for next in api::next_words(&mut session, None, &committed, "", 8, 0).unwrap() {
            if is_suppressed_after(&baseline, &next.text) {
                failures.push(format!("{input}: next word {} is listed", next.text));
            }
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
