use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use obadh_engine::{
    FstLexicon, FstSuggestOptions, LoanwordLexicon, LoanwordSearchOptions, ObadhEngine, Tokenizer,
};
use std::fs;
use std::time::Duration;

const RULE_STRESS_TEXT: &str =
    "kha gha kkA kko rrka rrko kShya k,,Ya n,,d,,rA songskrriti bidyuT`` rrT``sa 123.45";
const CONJUNCT_STRESS_WORD: &str = "rrkShkShmyntrngghya";
const MIXED_RULE_TEXT: &str =
    "kA khA gA. rrkSh rrT``sa; k,,y k,,w m,,w,,ra\nngga ngghAt jNG jn 123.45";
const LENIENT_MIXED_TEXT: &str = "ami😀 12.34 Taka. rZyab🔥 rrkSh 1.a2 songskrriti🚫";
const SHIPPED_FST_PATHS: &[&str] = &["models/bn.fst"];

fn bench_tokenizer(c: &mut Criterion) {
    let tokenizer = Tokenizer::new();

    let mut group = c.benchmark_group("tokenizer");
    group.throughput(Throughput::Bytes(RULE_STRESS_TEXT.len() as u64));
    group.bench_function("tokenize_text_rule_stress", |b| {
        b.iter(|| tokenizer.tokenize_text(black_box(RULE_STRESS_TEXT)));
    });

    group.throughput(Throughput::Bytes(CONJUNCT_STRESS_WORD.len() as u64));
    group.bench_function("tokenize_word_conjunct_stress", |b| {
        b.iter(|| tokenizer.tokenize_word(black_box(CONJUNCT_STRESS_WORD)));
    });
    group.finish();
}

fn bench_transliterator(c: &mut Criterion) {
    let engine = ObadhEngine::new();
    let tokens = engine.tokenize(MIXED_RULE_TEXT);

    let mut group = c.benchmark_group("transliterator");
    group.throughput(Throughput::Bytes(MIXED_RULE_TEXT.len() as u64));
    group.bench_function("transliterate_mixed_rule_text", |b| {
        b.iter(|| engine.transliterate(black_box(MIXED_RULE_TEXT)));
    });

    group.bench_function("render_pre_tokenized_mixed_rule_text", |b| {
        b.iter(|| engine.transliterate_tokens(black_box(&tokens)));
    });

    group.throughput(Throughput::Bytes(LENIENT_MIXED_TEXT.len() as u64));
    group.bench_function("transliterate_lenient_mixed_invalid_text", |b| {
        b.iter(|| engine.transliterate_lenient(black_box(LENIENT_MIXED_TEXT)));
    });
    group.finish();
}

fn bench_fst_lexicon(c: &mut Criterion) {
    let Some(shipped_fst_bytes) = read_first_existing(SHIPPED_FST_PATHS) else {
        return;
    };

    let mut init_group = c.benchmark_group("fst_lexicon_init");
    init_group.throughput(Throughput::Bytes(shipped_fst_bytes.len() as u64));
    init_group.bench_function("shipped_fst_map_from_bytes", |b| {
        b.iter(|| {
            FstLexicon::from_bytes(black_box(shipped_fst_bytes.clone()))
                .expect("shipped FST lexicon should load")
        });
    });
    init_group.finish();

    let shipped_fst =
        FstLexicon::from_bytes(shipped_fst_bytes).expect("shipped FST lexicon should load");
    let fst_options = FstSuggestOptions {
        max_distance: 2,
        max_candidates: 512,
        max_prefix_candidates: 24,
        response_candidates: 12,
        ..FstSuggestOptions::default()
    };
    let mut group = c.benchmark_group("fst_lexicon_shipped");
    group.throughput(Throughput::Elements(1));
    group.bench_function("shipped_fst_suggest_sushil_512", |b| {
        b.iter(|| {
            shipped_fst
                .suggest(black_box("সুশিল"), black_box(fst_options))
                .expect("shipped FST suggestion should succeed")
        });
    });
    for (name, input) in [
        ("shipped_fst_suggest_kolom_512", "কলম"),
        ("shipped_fst_suggest_k_512", "ক"),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                shipped_fst
                    .suggest(black_box(input), black_box(fst_options))
                    .expect("shipped FST suggestion should succeed")
            });
        });
    }
    group.finish();
}

fn bench_loanword_lookup(c: &mut Criterion) {
    let Some(bytes) = read_first_existing(&["models/en_bn_loanwords.fst"]) else {
        return;
    };
    let lexicon = LoanwordLexicon::from_bytes(bytes).expect("shipped loanwords should load");
    let mut group = c.benchmark_group("loanword_shipped");
    for (name, input) in [
        ("exact", "keyboard"),
        ("single_swap", "ekyboard"),
        ("two_swaps", "ekyborad"),
        ("swap_and_substitution", "ekyboarx"),
    ] {
        let options = LoanwordSearchOptions::for_input(input);
        group.bench_function(name, |b| {
            b.iter(|| {
                lexicon
                    .suggestions(black_box(input), black_box(options))
                    .unwrap()
            });
        });
    }
    group.finish();
}

fn read_first_existing(paths: &[&str]) -> Option<Vec<u8>> {
    for path in paths {
        match fs::read(path) {
            Ok(bytes) => return Some(bytes),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => eprintln!("skipping benchmark artifact {path}: {error}"),
        }
    }

    eprintln!(
        "skipping shipped-artifact benchmarks; none of these paths exist: {}",
        paths.join(", ")
    );
    None
}

/// A personal store at its entry cap: twenty thousand words and pairs from short Bangla words.
fn full_personal_store() -> obadh_engine::personal::Personal {
    use obadh_engine::personal::{CacheParams, Event, Personal};
    let letters: Vec<char> = ('\u{0995}'..='\u{09A8}').collect();
    let word = |mut n: usize| -> String {
        (0..4)
            .map(|_| {
                let c = letters[n % letters.len()];
                n /= letters.len();
                c
            })
            .collect()
    };
    // Next words read the evidence, so the evidence bench does the work.
    let params = CacheParams::new(60.0 * 86_400.0, 8.0, 0.5, 1.0).expect("valid");
    let mut p = Personal::new(params);
    for n in 0..12_000usize {
        let previous = format!("{} ", word((n * 7) % 400));
        p.learn(
            &previous,
            &word(n % 9_000),
            Event::TypedLiteral,
            true,
            1_765_000_000 + n as u64,
        );
    }
    p
}

fn bench_personal(c: &mut Criterion) {
    use obadh_engine::personal::{CacheParams, Event, Personal};
    let store = full_personal_store();
    let now = 1_765_100_000;
    let bytes = store.export();
    let mut group = c.benchmark_group("personal");
    group.bench_function("evidence_full_store", |b| {
        b.iter(|| store.evidence(black_box("কককক"), now));
    });
    group.bench_function("learn_full_store", |b| {
        let mut p = store.clone();
        let mut t = now;
        b.iter(|| {
            t += 1;
            p.learn("কখগক ", black_box("চছজঝ"), Event::TypedLiteral, true, t)
        });
    });
    group.bench_function("export_full_store", |b| b.iter(|| store.export()));
    group.bench_function("import_full_store", |b| {
        b.iter(|| Personal::import(black_box(&bytes), CacheParams::DEFAULT, 0, now))
    });
    group.finish();
}

/// obadh-lm per context, as a keyboard pays it: each iteration moves the cached context one word
/// along a sentence, then asks one question. Skipped without the model file.
fn bench_neural(c: &mut Criterion) {
    use obadh_engine::session::{Model, Session};
    use std::sync::Arc;
    let Ok(model) = Model::open(std::path::Path::new("models/obadh-lm.obnlm")) else {
        eprintln!("skipping neural benches: models/obadh-lm.obnlm missing");
        return;
    };
    let model = Arc::new(model);
    let sentence: Vec<&str> = "আমি আজ সকালে বাজারে গিয়ে কিছু সবজি আর মাছ কিনে বাড়ি ফিরলাম তারপর রান্না করলাম"
        .split(' ')
        .collect();
    let prefixes: Vec<String> = (1..sentence.len())
        .map(|n| sentence[..n].iter().map(|w| format!("{w} ")).collect())
        .collect();
    let lm = model.lm();
    // Words spread over the vocabulary, so tail bands are scored too.
    let spread: Vec<String> = (0..10)
        .filter_map(|i| lm.word((i * 19_997 + 11) as u32).map(str::to_string))
        .collect();
    let spread: Vec<&str> = spread.iter().map(String::as_str).collect();
    let mut group = c.benchmark_group("neural");
    let run = |group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
               name: &str,
               f: &dyn Fn(&mut Session, &str)| {
        let mut s = Session::new(Some(model.clone()));
        let mut i = 0usize;
        group.bench_function(name, |b| {
            b.iter(|| {
                let c = &prefixes[i % prefixes.len()];
                i += 1;
                f(&mut s, c);
            })
        });
    };
    run(&mut group, "next_word_context_only", &|s, c| {
        black_box(s.sync(c));
    });
    run(&mut group, "score_one_common_word", &|s, c| {
        black_box(s.score(c, &["আর"]));
    });
    run(&mut group, "score_ten_spread_words", &|s, c| {
        black_box(s.score(c, &spread));
    });
    run(&mut group, "next_words_5", &|s, c| {
        black_box(s.next_words(c, 5));
    });
    run(&mut group, "next_words_10_then_score_10", &|s, c| {
        black_box(s.next_words(c, 10));
        black_box(s.score(c, &spread));
    });
    run(&mut group, "next_words_200", &|s, c| {
        black_box(s.next_words(c, 200));
    });
    group.finish();
}

/// Everyday prose as typed: Roman keys per word, with the word committed for it.
const PROSE: &[&[(&str, &str)]] = &[
    &[
        ("ami", "আমি"),
        ("tomake", "তোমাকে"),
        ("khub", "খুব"),
        ("bhalobashi", "ভালোবাসি"),
    ],
    &[
        ("ajke", "আজকে"),
        ("amra", "আমরা"),
        ("bangladesher", "বাংলাদেশের"),
        ("itihash", "ইতিহাস"),
        ("niye", "নিয়ে"),
        ("porikkha", "পরীক্ষা"),
        ("dibo", "দিব"),
    ],
    &[("tumi", "তুমি"), ("kemon", "কেমন"), ("acho", "আছো")],
    &[
        ("bishwobidyaloyer", "বিশ্ববিদ্যালয়ের"),
        ("chhatrora", "ছাত্ররা"),
        ("ekhon", "এখন"),
        ("chhutite", "ছুটিতে"),
        ("bari", "বাড়ি"),
        ("jacche", "যাচ্ছে"),
    ],
    &[
        ("kalke", "কালকে"),
        ("shokale", "সকালে"),
        ("bajare", "বাজারে"),
        ("giye", "গিয়ে"),
        ("kichhu", "কিছু"),
        ("shobji", "সবজি"),
        ("kinechhi", "কিনেছি"),
    ],
    &[
        ("amar", "আমার"),
        ("bondhu", "বন্ধু"),
        ("dhakay", "ঢাকায়"),
        ("ekta", "একটা"),
        ("notun", "নতুন"),
        ("chakri", "চাকরি"),
        ("peyechhe", "পেয়েছে"),
    ],
    &[
        ("brishti", "বৃষ্টি"),
        ("hole", "হলে"),
        ("rastay", "রাস্তায়"),
        ("onek", "অনেক"),
        ("jam", "জ্যাম"),
        ("hoy", "হয়"),
    ],
    &[
        ("shondhay", "সন্ধ্যায়"),
        ("ammur", "আম্মুর"),
        ("shathe", "সাথে"),
        ("kotha", "কথা"),
        ("bolbo", "বলবো"),
    ],
];

/// One ranking per keystroke while typing [`PROSE`], as a keyboard asks for them: each word a
/// letter at a time after the words committed before it, with the model's next words asked at
/// every word boundary (not timed). Prints the per-keystroke p50 and p99 over several passes,
/// then times keystrokes in turn. Skipped without the release files.
fn bench_rank(c: &mut Criterion) {
    use obadh_engine::api;
    use obadh_engine::bundle::Bundle;
    use obadh_engine::session::Session;
    use std::time::Instant;
    let Ok(bundle) = Bundle::open_dir(std::path::Path::new("models")) else {
        eprintln!("skipping rank benches: models/ not resolved");
        return;
    };
    // (text before the word, keys so far, whether the word boundary comes first).
    let mut steps: Vec<(String, String, bool)> = Vec::new();
    for sentence in PROSE {
        let mut before = String::new();
        for (roman, word) in sentence.iter() {
            for n in 1..=roman.len() {
                steps.push((before.clone(), roman[..n].to_string(), n == 1));
            }
            before.push_str(word);
            before.push(' ');
        }
    }
    let keystroke = |s: &mut Session, (before, keys, boundary): &(String, String, bool)| {
        if *boundary {
            black_box(api::next_words(s, None, before, "", 8, 0).ok());
        }
        let t = Instant::now();
        black_box(api::rank(&bundle, s, before, keys, api::MODE_GATE, 8).ok());
        t.elapsed()
    };
    let mut session = Session::new(bundle.language_model().cloned());
    let mut times: Vec<Duration> = Vec::new();
    for _ in 0..5 {
        times.extend(steps.iter().map(|step| keystroke(&mut session, step)));
    }
    times.sort();
    let at = |p: f64| times[((times.len() - 1) as f64 * p).round() as usize].as_secs_f64() * 1e3;
    eprintln!(
        "rank/keystroke_prose: p50 {:.3} ms, p99 {:.3} ms over {} keystrokes",
        at(0.5),
        at(0.99),
        times.len()
    );
    let mut group = c.benchmark_group("rank");
    let mut i = 0usize;
    group.bench_function("keystroke_prose", |b| {
        b.iter_custom(|iters| {
            let mut total = Duration::ZERO;
            for _ in 0..iters {
                total += keystroke(&mut session, &steps[i % steps.len()]);
                i += 1;
            }
            total
        })
    });
    group.finish();
}

/// Scoring 32 rare words (all in the model's last band, so a context the state has no answers
/// for computes that band's normalizer) after the words of [`PROSE`], as a swipe asks for it:
/// for a new context (the state one word behind it), for a context one word off a cached one
/// (its last word replaced), and back to a context the session held before; then a swipe's
/// whole sequence after the next words at the boundary (its context, two look-back alternatives
/// and its context again). Prints each one's p50 and p99 over several passes, then times them
/// in turn. Skipped without the release files.
fn bench_score(c: &mut Criterion) {
    use obadh_engine::api;
    use obadh_engine::session::Session;
    use std::time::Instant;
    let Some(model) = obadh_engine::bundle::Bundle::open_dir(std::path::Path::new("models"))
        .ok()
        .and_then(|b| b.language_model().cloned())
    else {
        eprintln!("skipping score benches: models/ not resolved");
        return;
    };
    let lm = model.lm();
    let rare: Vec<String> = (0..32u32)
        .filter_map(|i| {
            lm.word(lm.vocab_size as u32 - 1 - i * 7)
                .map(str::to_string)
        })
        .collect();
    let rare: Vec<&str> = rare.iter().map(String::as_str).collect();
    // Common words, as a swipe's alternatives for the last word.
    let alts: Vec<String> = (10..40u32)
        .filter_map(|i| lm.word(i * 13).map(str::to_string))
        .collect();
    // (a context, the context with its last word replaced, with another one).
    let mut contexts: Vec<(String, String, String)> = Vec::new();
    for sentence in PROSE {
        let mut before = String::new();
        for (_, word) in sentence.iter() {
            let n = contexts.len();
            contexts.push((
                format!("{before}{word} "),
                format!("{before}{} ", alts[n % alts.len()]),
                format!("{before}{} ", alts[(n + 7) % alts.len()]),
            ));
            before.push_str(word);
            before.push(' ');
        }
    }
    let score = |s: &mut Session, context: &str| {
        black_box(api::score(s, context, &rare).ok());
    };
    let timed = |s: &mut Session, context: &str| {
        let t = Instant::now();
        score(s, context);
        t.elapsed()
    };
    type Case<'c> = (
        &'static str,
        &'c dyn Fn(&mut Session, &(String, String, String)) -> Duration,
    );
    let new_context =
        |s: &mut Session, (context, _, _): &(String, String, String)| timed(s, context);
    let one_word_off = |s: &mut Session, (context, off, _): &(String, String, String)| {
        score(s, context);
        timed(s, off)
    };
    let back = |s: &mut Session, (context, off, _): &(String, String, String)| {
        score(s, context);
        score(s, off);
        timed(s, context)
    };
    let swipe = |s: &mut Session, (context, off, off2): &(String, String, String)| {
        black_box(api::next_words(s, None, context, "", 8, 0).ok());
        let t = Instant::now();
        for c in [context, off, off2, context] {
            score(s, c);
        }
        t.elapsed()
    };
    let cases: [Case<'_>; 4] = [
        ("rare_32_new_context", &new_context),
        ("rare_32_one_word_off", &one_word_off),
        ("rare_32_back", &back),
        ("swipe_sequence", &swipe),
    ];
    let mut group = c.benchmark_group("score");
    for (name, case) in cases {
        let mut session = Session::new(Some(model.clone()));
        let mut times: Vec<Duration> = Vec::new();
        for _ in 0..5 {
            times.extend(contexts.iter().map(|c| case(&mut session, c)));
        }
        times.sort();
        let at =
            |p: f64| times[((times.len() - 1) as f64 * p).round() as usize].as_secs_f64() * 1e3;
        eprintln!(
            "score/{name}: p50 {:.3} ms, p99 {:.3} ms over {} calls",
            at(0.5),
            at(0.99),
            times.len()
        );
        let mut i = 0usize;
        group.bench_function(name, |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    total += case(&mut session, &contexts[i % contexts.len()]);
                    i += 1;
                }
                total
            })
        });
    }
    group.finish();
}

criterion_group! {
    name = hot_path;
    config = Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = bench_tokenizer, bench_transliterator, bench_fst_lexicon, bench_loanword_lookup,
        bench_personal, bench_neural, bench_rank, bench_score
}
criterion_main!(hot_path);
