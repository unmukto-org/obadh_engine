use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use obadh_engine::{weighted_edit_distance, ObadhEngine};
use serde::Serialize;

#[path = "obadh_autocorrect/corpus.rs"]
mod corpus;
#[path = "obadh_autocorrect/fst_cli.rs"]
mod fst_cli;
#[path = "obadh_autocorrect/loanword_cli.rs"]
mod loanword_cli;

use corpus::{
    expand_corpus_inputs, is_bangla_lexicon_word, is_clean_roman_word_input, normalize_bangla_text,
    read_corpus_text, BanglaTokenIter, CorpusSourceStats,
};

/// Candidates `suggest-fst` gathers before it trims the response.
const CANDIDATE_POOL_SIZE: usize = 512;
/// Candidates `suggest-fst` prints.
const RESPONSE_CANDIDATES: usize = 24;

#[derive(Debug, Parser)]
#[command(
    name = "obadh-autocorrect",
    about = "Build and inspect the candidate generator's lexicon artifacts"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    ExtractLexicon {
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 1)]
        min_frequency: u32,
        #[arg(long)]
        max_entries: Option<usize>,
    },
    AuditLexicon {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = false)]
        allow_non_bangla: bool,
        #[arg(long, default_value_t = false)]
        pretty: bool,
    },
    AuditPairs {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, value_enum, default_value_t = PairInputKind::Bangla)]
        input_kind: PairInputKind,
        #[arg(long, default_value_t = false)]
        pretty: bool,
    },
    MergeLexicon {
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 1)]
        min_frequency: u32,
        #[arg(long)]
        max_entries: Option<usize>,
        #[arg(long, default_value_t = false)]
        allow_non_bangla: bool,
        #[arg(long, default_value_t = false)]
        drop_invalid: bool,
    },
    BuildFstLexicon {
        #[arg(long, required = true)]
        input: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        allow_non_bangla: bool,
    },
    ExportLoanwordBanglaLexicon {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = loanword_cli::default_frequency())]
        frequency: u32,
    },
    BuildLoanwordLexicon {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = loanword_cli::default_frequency())]
        frequency: u32,
    },
    InspectFstLexicon {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = false)]
        pretty: bool,
    },
    InspectLoanwordLexicon {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value_t = false)]
        pretty: bool,
    },
    SuggestFst {
        #[arg(long)]
        lexicon: PathBuf,
        #[arg(long)]
        loanwords: Option<PathBuf>,
        /// Learned transliteration channel artifact (translit.bin).
        #[arg(long)]
        translit: Option<PathBuf>,
        #[arg(long)]
        input: String,
        #[arg(long, default_value_t = fst_cli::default_max_distance())]
        max_distance: u32,
        #[arg(long)]
        max_edit_cost: Option<u16>,
        #[arg(long, default_value_t = CANDIDATE_POOL_SIZE)]
        max_candidates: usize,
        #[arg(long, default_value_t = fst_cli::default_prefix_candidates())]
        max_prefix_candidates: usize,
        #[arg(long, default_value_t = RESPONSE_CANDIDATES)]
        response_candidates: usize,
        #[arg(long, default_value_t = false)]
        pretty: bool,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PairInputKind {
    Bangla,
    Roman,
}

impl PairInputKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Bangla => "bangla",
            Self::Roman => "roman",
        }
    }
}

#[derive(Debug, Serialize)]
struct ExtractReport {
    inputs: Vec<String>,
    expanded_inputs: usize,
    output: String,
    text_inputs: usize,
    html_inputs: usize,
    json_inputs: usize,
    epub_inputs: usize,
    epub_spine_items: usize,
    epub_fallback_inputs: usize,
    epub_fallback_items: usize,
    corpus_bytes: u64,
    token_count: usize,
    unique_words: usize,
    emitted_entries: usize,
    min_frequency: u32,
    max_entries: Option<usize>,
}

#[derive(Debug, Serialize)]
struct AuditReport {
    input: String,
    rows: usize,
    accepted_rows: usize,
    unique_words: usize,
    duplicate_rows: usize,
    empty_rows: usize,
    malformed_rows: usize,
    non_bangla_rows: usize,
    invalid_frequency_rows: usize,
    total_frequency: u64,
    max_frequency: u32,
}

#[derive(Debug, Serialize)]
struct MergeReport {
    inputs: Vec<String>,
    output: String,
    rows: usize,
    accepted_rows: usize,
    duplicate_rows: usize,
    dropped_rows: usize,
    malformed_rows: usize,
    empty_rows: usize,
    non_bangla_rows: usize,
    invalid_frequency_rows: usize,
    unique_words: usize,
    emitted_entries: usize,
    total_frequency: u64,
    min_frequency: u32,
    max_entries: Option<usize>,
}

/// One lexicon word and its corpus frequency.
#[derive(Debug)]
struct WordEntry {
    word: String,
    frequency: u32,
}

#[derive(Debug)]
struct LexiconInput {
    entries: Vec<WordEntry>,
    rows: usize,
    duplicate_rows: usize,
    total_frequency: u64,
    max_frequency: u32,
}

#[derive(Debug, Serialize)]
struct AuditPairsReport {
    input: String,
    input_kind: &'static str,
    rows: usize,
    accepted_rows: usize,
    unique_pairs: usize,
    duplicate_rows: usize,
    malformed_rows: usize,
    empty_source_rows: usize,
    empty_expected_rows: usize,
    non_bangla_source_rows: usize,
    non_roman_source_rows: usize,
    non_bangla_expected_rows: usize,
    identity_rows: usize,
    baseline_exact_rows: usize,
    baseline_total_edit_cost: u64,
    baseline_max_edit_cost: u16,
}

impl AuditPairsReport {
    fn accepted_rate(&self) -> f64 {
        ratio(self.accepted_rows, self.rows)
    }

    fn baseline_exact_rate(&self) -> f64 {
        ratio(self.baseline_exact_rows, self.accepted_rows)
    }

    fn baseline_mean_edit_cost(&self) -> f64 {
        if self.accepted_rows == 0 {
            0.0
        } else {
            self.baseline_total_edit_cost as f64 / self.accepted_rows as f64
        }
    }
}

#[derive(Debug, Serialize)]
struct AuditPairsReportJson<'a> {
    #[serde(flatten)]
    report: &'a AuditPairsReport,
    accepted_rate: f64,
    baseline_exact_rate: f64,
    baseline_mean_edit_cost: f64,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    match args.command {
        Command::ExtractLexicon {
            input,
            output,
            min_frequency,
            max_entries,
        } => {
            let report = extract_lexicon(&input, &output, min_frequency, max_entries)?;
            print_json(&report, true)?;
        }
        Command::AuditLexicon {
            input,
            allow_non_bangla,
            pretty,
        } => {
            let report = audit_lexicon_tsv(&input, allow_non_bangla)?;
            print_json(&report, pretty)?;
        }
        Command::AuditPairs {
            input,
            input_kind,
            pretty,
        } => {
            let report = audit_pairs(&input, input_kind)?;
            print_json(
                &AuditPairsReportJson {
                    report: &report,
                    accepted_rate: report.accepted_rate(),
                    baseline_exact_rate: report.baseline_exact_rate(),
                    baseline_mean_edit_cost: report.baseline_mean_edit_cost(),
                },
                pretty,
            )?;
        }
        Command::MergeLexicon {
            input,
            output,
            min_frequency,
            max_entries,
            allow_non_bangla,
            drop_invalid,
        } => {
            let report = merge_lexicon_tsvs(
                &input,
                &output,
                min_frequency,
                max_entries,
                allow_non_bangla,
                drop_invalid,
            )?;
            print_json(&report, true)?;
        }
        Command::BuildFstLexicon {
            input,
            output,
            allow_non_bangla,
        } => {
            let report = fst_cli::build_fst_lexicon_artifact(&input, &output, allow_non_bangla)?;
            print_json(&report, true)?;
        }
        Command::ExportLoanwordBanglaLexicon {
            input,
            output,
            frequency,
        } => {
            let report = loanword_cli::export_loanword_bangla_lexicon(&input, &output, frequency)?;
            print_json(&report, true)?;
        }
        Command::BuildLoanwordLexicon {
            input,
            output,
            frequency,
        } => {
            let report = loanword_cli::build_loanword_lexicon_artifact(&input, &output, frequency)?;
            print_json(&report, true)?;
        }
        Command::InspectFstLexicon { input, pretty } => {
            let report = fst_cli::inspect_fst_lexicon(&input)?;
            print_json(&report, pretty)?;
        }
        Command::InspectLoanwordLexicon { input, pretty } => {
            let report = loanword_cli::inspect_loanword_lexicon(&input)?;
            print_json(&report, pretty)?;
        }
        Command::SuggestFst {
            lexicon,
            loanwords,
            translit,
            input,
            max_distance,
            max_edit_cost,
            max_candidates,
            max_prefix_candidates,
            response_candidates,
            pretty,
        } => {
            let lexicon_model = fst_cli::read_fst_lexicon(&lexicon)?;
            let loanword_model = loanwords
                .as_ref()
                .map(loanword_cli::read_loanword_lexicon)
                .transpose()?;
            let translit_model = translit
                .as_ref()
                .map(|path| -> Result<_, Box<dyn std::error::Error>> {
                    Ok(obadh_engine::TranslitModel::from_data(std::fs::read(
                        path,
                    )?)?)
                })
                .transpose()?;
            let report = fst_cli::suggest_fst(
                &input,
                &lexicon_model,
                loanword_model.as_ref(),
                translit_model.as_ref(),
                max_distance,
                max_edit_cost,
                max_candidates,
                max_prefix_candidates,
                response_candidates,
            )?;
            print_json(&report, pretty)?;
        }
    }

    Ok(())
}

fn extract_lexicon(
    inputs: &[PathBuf],
    output: &PathBuf,
    min_frequency: u32,
    max_entries: Option<usize>,
) -> Result<ExtractReport, Box<dyn std::error::Error>> {
    let expanded_inputs = expand_corpus_inputs(inputs)?;
    let mut frequencies = BTreeMap::<String, u32>::new();
    let mut corpus_bytes = 0_u64;
    let mut token_count = 0_usize;
    let mut source_stats = CorpusSourceStats::default();

    for input in &expanded_inputs {
        let corpus = read_corpus_text(input)?;
        corpus_bytes = corpus_bytes.saturating_add(corpus.source_bytes);
        source_stats.add(corpus.stats);
        for token in BanglaTokenIter::new(&corpus.text) {
            token_count += 1;
            let token = normalize_bangla_text(token);
            frequencies
                .entry(token)
                .and_modify(|frequency| *frequency = frequency.saturating_add(1))
                .or_insert(1);
        }
    }

    let unique_words = frequencies.len();
    let mut entries = frequencies
        .into_iter()
        .filter(|(_, frequency)| *frequency >= min_frequency)
        .collect::<Vec<_>>();
    entries.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    if let Some(max_entries) = max_entries {
        entries.truncate(max_entries);
    }

    let mut tsv = String::new();
    for (word, frequency) in &entries {
        tsv.push_str(word);
        tsv.push('\t');
        tsv.push_str(&frequency.to_string());
        tsv.push('\n');
    }
    fs::write(output, tsv)?;

    Ok(ExtractReport {
        inputs: inputs
            .iter()
            .map(|input| input.display().to_string())
            .collect(),
        expanded_inputs: expanded_inputs.len(),
        output: output.display().to_string(),
        text_inputs: source_stats.text_inputs,
        html_inputs: source_stats.html_inputs,
        json_inputs: source_stats.json_inputs,
        epub_inputs: source_stats.epub_inputs,
        epub_spine_items: source_stats.epub_spine_items,
        epub_fallback_inputs: source_stats.epub_fallback_inputs,
        epub_fallback_items: source_stats.epub_fallback_items,
        corpus_bytes,
        token_count,
        unique_words,
        emitted_entries: entries.len(),
        min_frequency,
        max_entries,
    })
}

fn ensure_parent_dir(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    Ok(())
}

fn merge_lexicon_tsvs(
    inputs: &[PathBuf],
    output: &PathBuf,
    min_frequency: u32,
    max_entries: Option<usize>,
    allow_non_bangla: bool,
    drop_invalid: bool,
) -> Result<MergeReport, Box<dyn std::error::Error>> {
    let mut words = BTreeMap::<String, u32>::new();
    let mut report = MergeReport {
        inputs: inputs
            .iter()
            .map(|input| input.display().to_string())
            .collect(),
        output: output.display().to_string(),
        rows: 0,
        accepted_rows: 0,
        duplicate_rows: 0,
        dropped_rows: 0,
        malformed_rows: 0,
        empty_rows: 0,
        non_bangla_rows: 0,
        invalid_frequency_rows: 0,
        unique_words: 0,
        emitted_entries: 0,
        total_frequency: 0,
        min_frequency,
        max_entries,
    };

    for input in inputs {
        let content = fs::read_to_string(input)?;
        for (line_index, line) in content.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            report.rows += 1;

            let mut columns = line.split('\t');
            let word = normalize_bangla_text(columns.next().unwrap_or_default().trim());
            let frequency_text = columns
                .next()
                .map(str::trim)
                .filter(|value| !value.is_empty());
            if word.is_empty() {
                report.empty_rows += 1;
                handle_merge_drop(&mut report, input, line_index, "empty word", drop_invalid)?;
                continue;
            }
            if columns.next().is_some() {
                report.malformed_rows += 1;
                handle_merge_drop(
                    &mut report,
                    input,
                    line_index,
                    "too many columns",
                    drop_invalid,
                )?;
                continue;
            }

            let frequency = match frequency_text {
                Some(value) => match value.parse::<u32>() {
                    Ok(frequency) => frequency,
                    Err(error) => {
                        report.invalid_frequency_rows += 1;
                        handle_merge_drop(
                            &mut report,
                            input,
                            line_index,
                            &format!("invalid frequency: {error}"),
                            drop_invalid,
                        )?;
                        continue;
                    }
                },
                None => 1,
            };

            if !allow_non_bangla && !is_bangla_lexicon_word(&word) {
                report.non_bangla_rows += 1;
                handle_merge_drop(
                    &mut report,
                    input,
                    line_index,
                    &format!("non-Bangla lexicon word: {word}"),
                    drop_invalid,
                )?;
                continue;
            }

            report.accepted_rows += 1;
            if let Some(existing) = words.get_mut(word.as_str()) {
                report.duplicate_rows += 1;
                *existing = existing.saturating_add(frequency);
            } else {
                words.insert(word, frequency);
            }
        }
    }

    report.unique_words = words.len();
    report.total_frequency = words.values().fold(0_u64, |total, frequency| {
        total.saturating_add(*frequency as u64)
    });

    let mut entries = words
        .into_iter()
        .filter(|(_, frequency)| *frequency >= min_frequency)
        .collect::<Vec<_>>();
    entries.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    if let Some(max_entries) = max_entries {
        entries.truncate(max_entries);
    }
    report.emitted_entries = entries.len();

    let mut tsv = String::new();
    for (word, frequency) in entries {
        tsv.push_str(&word);
        tsv.push('\t');
        tsv.push_str(&frequency.to_string());
        tsv.push('\n');
    }
    fs::write(output, tsv)?;

    Ok(report)
}

fn handle_merge_drop(
    report: &mut MergeReport,
    input: &Path,
    line_index: usize,
    reason: &str,
    drop_invalid: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    if drop_invalid {
        report.dropped_rows += 1;
        Ok(())
    } else {
        Err(format!("{}:{}: {reason}", input.display(), line_index + 1).into())
    }
}

fn audit_lexicon_tsv(
    input: &PathBuf,
    allow_non_bangla: bool,
) -> Result<AuditReport, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(input)?;
    let mut report = AuditReport {
        input: input.display().to_string(),
        rows: 0,
        accepted_rows: 0,
        unique_words: 0,
        duplicate_rows: 0,
        empty_rows: 0,
        malformed_rows: 0,
        non_bangla_rows: 0,
        invalid_frequency_rows: 0,
        total_frequency: 0,
        max_frequency: 0,
    };
    let mut seen = BTreeMap::<String, ()>::new();

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        report.rows += 1;

        let mut columns = line.split('\t');
        let word = normalize_bangla_text(columns.next().unwrap_or_default().trim());
        let frequency_text = columns
            .next()
            .map(str::trim)
            .filter(|value| !value.is_empty());
        if word.is_empty() {
            report.empty_rows += usize::from(word.is_empty());
            continue;
        }
        if columns.next().is_some() {
            report.malformed_rows += 1;
            continue;
        }

        let frequency = match frequency_text {
            Some(value) => match value.parse::<u32>() {
                Ok(frequency) => frequency,
                Err(_) => {
                    report.invalid_frequency_rows += 1;
                    continue;
                }
            },
            None => 1,
        };

        if !allow_non_bangla && !is_bangla_lexicon_word(&word) {
            report.non_bangla_rows += 1;
            continue;
        }
        if seen.insert(word, ()).is_some() {
            report.duplicate_rows += 1;
        }

        report.accepted_rows += 1;
        report.total_frequency = report.total_frequency.saturating_add(frequency as u64);
        report.max_frequency = report.max_frequency.max(frequency);
    }

    report.unique_words = seen.len();
    Ok(report)
}

fn read_lexicon_tsvs(
    inputs: &[PathBuf],
    allow_non_bangla: bool,
) -> Result<LexiconInput, Box<dyn std::error::Error>> {
    let mut words = BTreeMap::<String, u32>::new();
    let mut rows = 0_usize;
    let mut duplicate_rows = 0_usize;

    for input in inputs {
        for entry in read_lexicon_tsv(input, allow_non_bangla)? {
            rows += 1;
            if let Some(frequency) = words.get_mut(&entry.word) {
                duplicate_rows += 1;
                *frequency = frequency.saturating_add(entry.frequency);
            } else {
                words.insert(entry.word, entry.frequency);
            }
        }
    }

    let total_frequency = words.values().fold(0_u64, |total, frequency| {
        total.saturating_add(*frequency as u64)
    });
    let max_frequency = words.values().copied().max().unwrap_or(0);
    let entries = words
        .into_iter()
        .map(|(word, frequency)| WordEntry { word, frequency })
        .collect();

    Ok(LexiconInput {
        entries,
        rows,
        duplicate_rows,
        total_frequency,
        max_frequency,
    })
}

fn read_lexicon_tsv(
    input: &PathBuf,
    allow_non_bangla: bool,
) -> Result<Vec<WordEntry>, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(input)?;
    let mut entries = Vec::new();

    for (line_index, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let mut columns = line.split('\t');
        let word = normalize_bangla_text(columns.next().unwrap_or_default().trim());
        let frequency = match columns
            .next()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(value) => value.parse::<u32>().map_err(|error| {
                format!(
                    "invalid frequency at {}:{}: {error}",
                    input.display(),
                    line_index + 1
                )
            })?,
            None => 1,
        };

        if columns.next().is_some() {
            return Err(
                format!("too many columns at {}:{}", input.display(), line_index + 1).into(),
            );
        }
        if word.is_empty() {
            return Err(format!("empty word at {}:{}", input.display(), line_index + 1).into());
        }
        if !allow_non_bangla && !is_bangla_lexicon_word(&word) {
            return Err(format!(
                "non-Bangla lexicon word at {}:{}: {word}",
                input.display(),
                line_index + 1
            )
            .into());
        }

        entries.push(WordEntry { word, frequency });
    }

    Ok(entries)
}

fn audit_pairs(
    input: &PathBuf,
    input_kind: PairInputKind,
) -> Result<AuditPairsReport, Box<dyn std::error::Error>> {
    let content = fs::read_to_string(input)?;
    let obadh = ObadhEngine::new();
    let mut report = AuditPairsReport {
        input: input.display().to_string(),
        input_kind: input_kind.as_str(),
        rows: 0,
        accepted_rows: 0,
        unique_pairs: 0,
        duplicate_rows: 0,
        malformed_rows: 0,
        empty_source_rows: 0,
        empty_expected_rows: 0,
        non_bangla_source_rows: 0,
        non_roman_source_rows: 0,
        non_bangla_expected_rows: 0,
        identity_rows: 0,
        baseline_exact_rows: 0,
        baseline_total_edit_cost: 0,
        baseline_max_edit_cost: 0,
    };
    let mut seen = BTreeMap::<(String, String), ()>::new();

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        report.rows += 1;

        let mut columns = line.split('\t');
        let source = columns.next().unwrap_or_default().trim();
        let expected = columns.next().unwrap_or_default().trim();
        if columns.next().is_some() {
            report.malformed_rows += 1;
            continue;
        }
        if source.is_empty() {
            report.empty_source_rows += 1;
        }
        if expected.is_empty() {
            report.empty_expected_rows += 1;
        }
        if source.is_empty() || expected.is_empty() {
            continue;
        }

        let expected = normalize_bangla_text(expected);
        if !is_bangla_lexicon_word(&expected) {
            report.non_bangla_expected_rows += 1;
            continue;
        }

        let (source, baseline) = match input_kind {
            PairInputKind::Bangla => {
                let source = normalize_bangla_text(source);
                if !is_bangla_lexicon_word(&source) {
                    report.non_bangla_source_rows += 1;
                    continue;
                }
                let baseline = source.clone();
                (source, baseline)
            }
            PairInputKind::Roman => {
                if !is_clean_roman_word_input(source) {
                    report.non_roman_source_rows += 1;
                    continue;
                }
                (source.to_string(), obadh.transliterate(source))
            }
        };

        report.identity_rows += usize::from(source == expected);
        report.baseline_exact_rows += usize::from(baseline == expected);
        let edit_cost = weighted_edit_distance(&baseline, &expected).0;
        report.baseline_total_edit_cost = report
            .baseline_total_edit_cost
            .saturating_add(edit_cost as u64);
        report.baseline_max_edit_cost = report.baseline_max_edit_cost.max(edit_cost);

        if seen.insert((source, expected), ()).is_some() {
            report.duplicate_rows += 1;
        }
        report.accepted_rows += 1;
    }

    report.unique_pairs = seen.len();
    Ok(report)
}

fn print_json<T: Serialize>(value: &T, pretty: bool) -> Result<(), Box<dyn std::error::Error>> {
    if pretty {
        println!("{}", serde_json::to_string_pretty(value)?);
    } else {
        println!("{}", serde_json::to_string(value)?);
    }
    Ok(())
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}
