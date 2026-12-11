//! The release artifacts open as one bundle with every part loaded: the ranker's recorded binding
//! (written by obadh-rank-pack) matches the files beside it. Needs the six files of models.lock
//! in models/ (tools/fetch-models.sh); without them the test reports what is missing and passes,
//! unless OBADH_REQUIRE_ARTIFACTS is set.

#![cfg(unix)]

use std::path::PathBuf;

use obadh_engine::bundle::{self, Bundle, Status};

#[test]
fn release_artifacts_open_as_one_bound_bundle() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let m = root.join("models");
    let files = [
        (bundle::LEXICON, m.join("bn.fst")),
        (bundle::LOANWORDS, m.join("en_bn_loanwords.fst")),
        (bundle::TRANSLITERATION, m.join("translit.bin")),
        (bundle::LANGUAGE_MODEL, root.join("models/obadh-lm.obnlm")),
        (bundle::RANKER, root.join("models/ranker.obrank")),
        (bundle::WORD_EMOJI, m.join("bn_emoji.bin")),
    ];
    for (_, path) in &files {
        let real = std::fs::metadata(path).is_ok_and(|m| m.len() > 200);
        if !real {
            assert!(
                std::env::var_os("OBADH_REQUIRE_ARTIFACTS").is_none(),
                "missing artifact {}",
                path.display()
            );
            eprintln!("skipped: missing artifact {}", path.display());
            return;
        }
    }
    let dir = std::env::temp_dir().join(format!("obadh-release-bundle-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, path) in &files {
        let link = dir.join(name);
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(path, &link).unwrap();
    }
    let b = Bundle::open_dir(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let p = b.parts();
    assert_eq!(
        (
            p.loanwords,
            p.transliteration,
            p.language_model,
            p.ranker,
            p.word_emoji
        ),
        (Status::Ok, Status::Ok, Status::Ok, Status::Ok, Status::Ok)
    );
    assert_eq!(p.mask() & 0xff, 0b1_1111);
    assert!(b.ranker().is_some());
}
