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

/// The same inputs through the suggestion layers, on the shipped artifacts.
/// Skips when the LFS data is not checked out.
#[cfg(feature = "cabi")]
#[test]
fn suggestions_respect_deliberate_crowded_area_spellings() {
    use obadh_engine::cabi::*;
    use obadh_engine::safety::is_suppressed;

    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/data");
    let fst = format!("{data}/autocorrect/models/bn.fst");
    let loanwords = format!("{data}/autocorrect/models/en_bn_loanwords.fst");
    let translit = format!("{data}/autocorrect/models/translit.bin");
    let ngram = format!("{data}/autosuggest/models/ngram/autosuggest-ngram-c64.bin");
    let resolved = |path: &str| std::fs::metadata(path).is_ok_and(|meta| meta.len() > 4096);
    if ![&fst, &loanwords, &translit, &ngram]
        .iter()
        .all(|path| resolved(path))
    {
        eprintln!("skipped: runtime artifacts are not checked out");
        return;
    }

    fn strings(bytes: &[u8]) -> Vec<String> {
        let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut offset = 4;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            items.push(String::from_utf8(bytes[offset..offset + len].to_vec()).unwrap());
            offset += len;
        }
        items
    }
    /// `(text, source)` for each detailed record.
    fn detailed(bytes: &[u8]) -> Vec<(String, u8)> {
        let count = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let mut offset = 4;
        let mut items = Vec::with_capacity(count);
        for _ in 0..count {
            let len = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            let text = String::from_utf8(bytes[offset..offset + len].to_vec()).unwrap();
            offset += len;
            items.push((text, bytes[offset]));
            offset += 15;
        }
        items
    }

    let engine = ObadhEngine::new();
    let mut buffer = vec![0_u8; 1 << 16];
    let mut failures = Vec::new();
    unsafe {
        let autocorrect =
            obadh_autocorrect_open(fst.as_ptr(), fst.len(), loanwords.as_ptr(), loanwords.len());
        assert!(!autocorrect.is_null());
        assert!(obadh_autocorrect_load_transliteration(
            autocorrect,
            translit.as_ptr(),
            translit.len()
        ));
        let autosuggest = obadh_autosuggest_open(ngram.as_ptr(), ngram.len());
        assert!(!autosuggest.is_null());

        for row in rows() {
            let input = row.input;
            let baseline = engine.transliterate(input);
            let (out, cap) = (buffer.as_mut_ptr(), buffer.len());

            // The strip always leads with what was typed.
            let needed =
                obadh_compose_suggestions(autocorrect, input.as_ptr(), input.len(), 8, out, cap);
            let strip = strings(&buffer[..needed]);
            if obadh_engine::emoticon_emoji(input).is_none() && strip.first() != Some(&baseline) {
                failures.push(format!("{input}: strip starts with {:?}", strip.first()));
            }

            let needed = obadh_autocorrect_suggest_detailed(
                autocorrect,
                input.as_ptr(),
                input.len(),
                8,
                out,
                cap,
            );
            let corrections = if needed == 0 {
                Vec::new()
            } else {
                detailed(&buffer[..needed])
            };
            let frequency =
                obadh_autocorrect_word_frequency(autocorrect, baseline.as_ptr(), baseline.len());
            for (text, source) in &corrections {
                if *text != baseline && is_suppressed(text) {
                    failures.push(format!("{input}: offered listed word {text}"));
                }
                if !is_deliberate_roman_input(input) {
                    continue;
                }
                // Deliberate input: the channel stays out, and a real word is
                // only ever extended, never swapped for a neighbour.
                if *source == 12 {
                    failures.push(format!("{input}: channel proposed {text}"));
                }
                if frequency > 0 && *text != baseline && !matches!(*source, 0 | 4 | 5 | 9 | 11) {
                    failures.push(format!(
                        "{input}: deliberate word {baseline} offered {text} (source {source})"
                    ));
                }
            }

            // Next word after the typed output: never a listed word.
            let needed = obadh_autosuggest_suggest_for_context(
                autosuggest,
                baseline.as_ptr(),
                baseline.len(),
                8,
                out,
                cap,
            );
            for next in strings(&buffer[..needed]) {
                if obadh_engine::safety::is_suppressed_after(&baseline, &next) {
                    failures.push(format!("{input}: next word {next} is listed"));
                }
            }
            obadh_autosuggest_commit(autosuggest, baseline.as_ptr(), baseline.len());
            obadh_autosuggest_suggest(autosuggest, 8, out, cap);
        }

        obadh_autosuggest_free(autosuggest);
        obadh_autocorrect_free(autocorrect);
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}
