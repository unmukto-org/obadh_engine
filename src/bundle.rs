//! Every artifact the engine reads, opened together as one immutable set (design 10.1): the
//! generator (lexicon, loanwords, transliteration channel), obadh-lm, the ranker and the word
//! emoji file.
//!
//! Native callers open a directory of fixed names ([`Bundle::open_dir`]); the web build passes the
//! same files as named bytes ([`Bundle::load`]); both reach the same loader. The lexicon is
//! required. Every other part is optional and never fatal: a missing, unreadable or invalid part
//! is left out and reported in [`Parts`]. The ranker's binding (the exact obadh-lm,
//! transliteration, lexicon and loanword files it is trained with, and the input version) is
//! checked here, once, against the parts that actually loaded; a ranker bound to anything else is
//! left out too, and ranking falls back to the generator's order. Nothing in a bundle changes
//! after it is opened, so no later call can pair it with other files.

use std::sync::Arc;

use crate::emoji::WordEmoji;
use crate::fingerprint::artifact_fingerprint;
use crate::generator::{parse_lexicon, parse_loanwords, parse_transliteration, Bytes, Generator};
use crate::rank::{Ranker, RankerError};
use crate::session::Model;

/// File names in a bundle directory.
pub const LEXICON: &str = "bn.fst";
pub const LOANWORDS: &str = "en_bn_loanwords.fst";
pub const TRANSLITERATION: &str = "translit.bin";
pub const LANGUAGE_MODEL: &str = "obadh-lm.obnlm";
pub const RANKER: &str = "ranker.obrank";
pub const WORD_EMOJI: &str = "bn_emoji.bin";

/// Outcomes shared with the C ABI's status codes (design 10.1).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    NullHandle = 1,
    InvalidArgument = 2,
    InvalidUtf8 = 3,
    MalformedInput = 4,
    InputTooLong = 5,
    UnsupportedMode = 6,
    NoModel = 7,
    UnreadableFile = 8,
    InvalidArtifact = 9,
    BoundToOtherFiles = 10,
    PersonalStoreNewer = 11,
    PersonalStoreCorrupt = 12,
    PersonalStoreBeforeClear = 13,
    PersonalStoreTooLarge = 14,
    UnknownEvent = 15,
    UnknownReceipt = 16,
    NotSupplied = 17,
}

impl Status {
    /// Every status, indexed by its code.
    pub const ALL: [Status; 18] = [
        Status::Ok,
        Status::NullHandle,
        Status::InvalidArgument,
        Status::InvalidUtf8,
        Status::MalformedInput,
        Status::InputTooLong,
        Status::UnsupportedMode,
        Status::NoModel,
        Status::UnreadableFile,
        Status::InvalidArtifact,
        Status::BoundToOtherFiles,
        Status::PersonalStoreNewer,
        Status::PersonalStoreCorrupt,
        Status::PersonalStoreBeforeClear,
        Status::PersonalStoreTooLarge,
        Status::UnknownEvent,
        Status::UnknownReceipt,
        Status::NotSupplied,
    ];

    /// The status's name, shared by every transport (the web build's error names).
    pub fn name(self) -> &'static str {
        match self {
            Status::Ok => "Ok",
            Status::NullHandle => "NullHandle",
            Status::InvalidArgument => "InvalidArgument",
            Status::InvalidUtf8 => "InvalidUtf8",
            Status::MalformedInput => "MalformedInput",
            Status::InputTooLong => "InputTooLong",
            Status::UnsupportedMode => "UnsupportedMode",
            Status::NoModel => "NoModel",
            Status::UnreadableFile => "UnreadableFile",
            Status::InvalidArtifact => "InvalidArtifact",
            Status::BoundToOtherFiles => "BoundToOtherFiles",
            Status::PersonalStoreNewer => "PersonalStoreNewer",
            Status::PersonalStoreCorrupt => "PersonalStoreCorrupt",
            Status::PersonalStoreBeforeClear => "PersonalStoreBeforeClear",
            Status::PersonalStoreTooLarge => "PersonalStoreTooLarge",
            Status::UnknownEvent => "UnknownEvent",
            Status::UnknownReceipt => "UnknownReceipt",
            Status::NotSupplied => "NotSupplied",
        }
    }

    /// One sentence on what the status means, for error messages.
    pub fn describe(self) -> &'static str {
        match self {
            Status::Ok => "the call succeeded",
            Status::NullHandle => "the handle is null or already freed",
            Status::InvalidArgument => "an argument is out of range or of the wrong type",
            Status::InvalidUtf8 => "the text is not well-formed Unicode",
            Status::MalformedInput => "the packed input does not follow its layout",
            Status::InputTooLong => "the input is longer than the engine accepts",
            Status::UnsupportedMode => "this call does not serve that request",
            Status::NoModel => "obadh-lm is not loaded",
            Status::UnreadableFile => "a file could not be read",
            Status::InvalidArtifact => "a file is not a valid engine artifact",
            Status::BoundToOtherFiles => "the ranker was trained with other files",
            Status::PersonalStoreNewer => "the personal store was written by a newer engine",
            Status::PersonalStoreCorrupt => "the personal store is damaged",
            Status::PersonalStoreBeforeClear => "the personal store is from before the last clear",
            Status::PersonalStoreTooLarge => "the personal store is larger than the engine accepts",
            Status::UnknownEvent => "the learning event code is unknown",
            Status::UnknownReceipt => "the receipt is unknown or no longer applies",
            Status::NotSupplied => "the file was not supplied",
        }
    }
}

/// One input file as the caller found it.
pub enum Input {
    /// No such file (or no bytes passed).
    Missing,
    /// The file exists but could not be read or mapped.
    Unreadable,
    Bytes(Bytes),
}

/// Every file of a bundle.
pub struct Inputs {
    pub lexicon: Input,
    pub loanwords: Input,
    pub transliteration: Input,
    pub language_model: Input,
    pub ranker: Input,
    pub word_emoji: Input,
}

/// What happened to each optional part: [`Status::Ok`] (loaded), `NotSupplied`, `UnreadableFile`,
/// `InvalidArtifact`, or for the ranker `BoundToOtherFiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parts {
    pub loanwords: Status,
    pub transliteration: Status,
    pub language_model: Status,
    pub ranker: Status,
    pub word_emoji: Status,
}

impl Parts {
    /// The C ABI's `parts`: bit 0 loanwords, 1 transliteration, 2 obadh-lm, 3 ranker, 4 word
    /// emoji loaded; bits 8 to 15 the ranker's outcome.
    pub fn mask(&self) -> u32 {
        let bit = |s: Status, b: u32| u32::from(s == Status::Ok) << b;
        bit(self.loanwords, 0)
            | bit(self.transliteration, 1)
            | bit(self.language_model, 2)
            | bit(self.ranker, 3)
            | bit(self.word_emoji, 4)
            | (self.ranker as u32) << 8
    }
}

pub struct Bundle {
    generator: Generator,
    language_model: Option<Arc<Model>>,
    ranker: Option<Ranker<Bytes>>,
    word_emoji: Option<WordEmoji>,
    parts: Parts,
    fingerprint: u64,
}

fn optional<T>(input: Input, parse: impl FnOnce(Bytes) -> Option<T>) -> (Option<T>, Status) {
    match input {
        Input::Missing => (None, Status::NotSupplied),
        Input::Unreadable => (None, Status::UnreadableFile),
        Input::Bytes(bytes) => match parse(bytes) {
            Some(part) => (Some(part), Status::Ok),
            None => (None, Status::InvalidArtifact),
        },
    }
}

impl Bundle {
    /// Open a bundle from its files' bytes. Fails only when the lexicon is missing
    /// ([`Status::UnreadableFile`]) or invalid ([`Status::InvalidArtifact`]).
    pub fn load(inputs: Inputs) -> Result<Self, Status> {
        let lexicon = match inputs.lexicon {
            Input::Bytes(bytes) => parse_lexicon(bytes).map_err(|_| Status::InvalidArtifact)?,
            Input::Missing | Input::Unreadable => return Err(Status::UnreadableFile),
        };
        let (loanwords, loanwords_status) = optional(inputs.loanwords, |b| {
            parse_loanwords(b.as_ref().to_vec()).ok()
        });
        let (translit, translit_status) =
            optional(inputs.transliteration, |b| parse_transliteration(b).ok());
        let (language_model, lm_status) =
            optional(inputs.language_model, |b| Model::from_bytes(b).ok());
        let generator = Generator::from_parts(lexicon, loanwords, translit);
        let language_model = language_model.map(Arc::new);
        let lm_fingerprint = language_model.as_ref().map_or(0, |m| m.fingerprint());

        let mut ranker_fingerprint = 0;
        let (ranker, ranker_status) = match inputs.ranker {
            Input::Missing => (None, Status::NotSupplied),
            Input::Unreadable => (None, Status::UnreadableFile),
            Input::Bytes(bytes) => {
                let fingerprint = artifact_fingerprint(bytes.as_ref());
                match Ranker::from_bytes(bytes) {
                    // An input list other than the one this engine computes is a binding to other
                    // code, like a binding to other files.
                    Err(RankerError::FeatureVersion { .. }) => (None, Status::BoundToOtherFiles),
                    Err(_) => (None, Status::InvalidArtifact),
                    Ok(ranker) => {
                        let b = ranker.binding();
                        let bound = b.model == lm_fingerprint
                            && b.translit == generator.transliteration_fingerprint()
                            && b.lexicon == generator.lexicon_fingerprint()
                            && b.loanwords == generator.loanwords_fingerprint();
                        if bound {
                            ranker_fingerprint = fingerprint;
                            (Some(ranker), Status::Ok)
                        } else {
                            (None, Status::BoundToOtherFiles)
                        }
                    }
                }
            }
        };
        // The word emoji file stands apart from the ranker's binding.
        let mut word_emoji_fingerprint = 0;
        let (word_emoji, word_emoji_status) = optional(inputs.word_emoji, |b| {
            let fingerprint = artifact_fingerprint(b.as_ref());
            let file = WordEmoji::parse(b).ok()?;
            word_emoji_fingerprint = fingerprint;
            Some(file)
        });
        let parts = Parts {
            loanwords: loanwords_status,
            transliteration: translit_status,
            language_model: lm_status,
            ranker: ranker_status,
            word_emoji: word_emoji_status,
        };
        let set: Vec<u8> = [
            generator.lexicon_fingerprint(),
            generator.loanwords_fingerprint(),
            generator.transliteration_fingerprint(),
            lm_fingerprint,
            ranker_fingerprint,
            word_emoji_fingerprint,
            u64::from(parts.mask()),
        ]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
        Ok(Self {
            generator,
            language_model,
            ranker,
            word_emoji,
            parts,
            fingerprint: artifact_fingerprint(&set),
        })
    }

    /// Open the fixed names in `dir` (memory-mapped, except the small loanword file). Files must
    /// be replaced atomically, never rewritten in place while a bundle maps them: hosts stage a
    /// new directory and switch to it (design 10.1).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn open_dir(dir: &std::path::Path) -> Result<Self, Status> {
        let input = |name: &str| {
            let path = dir.join(name);
            let file = match std::fs::File::open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Input::Missing,
                Err(_) => return Input::Unreadable,
            };
            // SAFETY: read-only mapping of a file the host promises not to rewrite in place.
            #[cfg(not(miri))]
            let bytes = unsafe { memmap2::Mmap::map(&file) }.map(Bytes::new);
            // Miri cannot interpret a file mapping: under it the file is read instead.
            #[cfg(miri)]
            let bytes = {
                use std::io::Read;
                let mut bytes = Vec::new();
                (&file).read_to_end(&mut bytes).map(|_| Bytes::new(bytes))
            };
            match bytes {
                Ok(bytes) => Input::Bytes(bytes),
                Err(_) => Input::Unreadable,
            }
        };
        Self::load(Inputs {
            lexicon: input(LEXICON),
            loanwords: input(LOANWORDS),
            transliteration: input(TRANSLITERATION),
            language_model: input(LANGUAGE_MODEL),
            ranker: input(RANKER),
            word_emoji: input(WORD_EMOJI),
        })
    }

    pub fn generator(&self) -> &Generator {
        &self.generator
    }

    /// obadh-lm, shared with every session opened on this bundle.
    pub fn language_model(&self) -> Option<&Arc<Model>> {
        self.language_model.as_ref()
    }

    /// The ranker, present only when it is bound to exactly this bundle's other parts.
    pub fn ranker(&self) -> Option<&Ranker<Bytes>> {
        self.ranker.as_ref()
    }

    /// The word emoji file, when it loaded.
    pub fn word_emoji(&self) -> Option<&WordEmoji> {
        self.word_emoji.as_ref()
    }

    pub fn parts(&self) -> Parts {
        self.parts
    }

    /// Identity of the whole opened set: a hash of every part's fingerprint (0 for a part left
    /// out) and the parts mask. Equal fingerprints mean the same files with the same outcomes.
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rank::{pack, Binding, Calibration, PackNode};

    fn lexicon() -> Vec<u8> {
        let mut builder = fst::MapBuilder::memory();
        for (word, freq) in [("বাংলা", 10_000u64), ("বাংলাদেশ", 8_000)] {
            builder.insert(word, freq).unwrap();
        }
        builder.into_inner().unwrap()
    }

    fn tiny_lm() -> Vec<u8> {
        std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/neural/tiny.obnlm"
        ))
        .unwrap()
    }

    fn ranker(binding: Binding) -> Vec<u8> {
        let stump = vec![
            PackNode::Split {
                feature: 0,
                threshold: 0.5,
                left: 1,
                right: 2,
            },
            PackNode::Leaf(-1.0),
            PackNode::Leaf(1.0),
        ];
        pack(&[stump], binding, &Calibration::constant(1.0, 0.0)).unwrap()
    }

    fn bytes(v: &[u8]) -> Input {
        Input::Bytes(Bytes::new(v.to_vec()))
    }

    fn inputs(lm: Input, ranker: Input) -> Inputs {
        Inputs {
            lexicon: bytes(&lexicon()),
            loanwords: Input::Missing,
            transliteration: Input::Missing,
            language_model: lm,
            ranker,
            word_emoji: Input::Missing,
        }
    }

    fn bound() -> Binding {
        Binding {
            model: artifact_fingerprint(&tiny_lm()),
            translit: 0,
            lexicon: artifact_fingerprint(&lexicon()),
            loanwords: 0,
        }
    }

    #[test]
    fn the_lexicon_is_required_and_checked() {
        let none = |lexicon| Inputs {
            lexicon,
            loanwords: Input::Missing,
            transliteration: Input::Missing,
            language_model: Input::Missing,
            ranker: Input::Missing,
            word_emoji: Input::Missing,
        };
        assert_eq!(
            Bundle::load(none(Input::Missing)).err(),
            Some(Status::UnreadableFile)
        );
        assert_eq!(
            Bundle::load(none(Input::Unreadable)).err(),
            Some(Status::UnreadableFile)
        );
        assert_eq!(
            Bundle::load(none(bytes(b"not an fst"))).err(),
            Some(Status::InvalidArtifact)
        );
        let mut damaged = lexicon();
        let mid = damaged.len() / 2;
        damaged[mid] ^= 0xff;
        assert_eq!(
            Bundle::load(none(bytes(&damaged))).err(),
            Some(Status::InvalidArtifact)
        );
        let b = Bundle::load(none(bytes(&lexicon()))).unwrap();
        assert_eq!(b.generator().frequency("বাংলা"), 10_000);
        assert_eq!(b.parts().mask(), (Status::NotSupplied as u32) << 8);
    }

    #[test]
    fn a_ranker_loads_only_with_the_files_it_was_trained_with() {
        let b = Bundle::load(inputs(bytes(&tiny_lm()), bytes(&ranker(bound())))).unwrap();
        assert!(b.ranker().is_some() && b.language_model().is_some());
        assert_eq!(b.parts().mask(), 0b1100);

        // Another lexicon, another model, a model left out, a transliteration it never saw.
        for binding in [
            Binding {
                lexicon: 7,
                ..bound()
            },
            Binding {
                model: 7,
                ..bound()
            },
            Binding {
                translit: 7,
                ..bound()
            },
        ] {
            let b = Bundle::load(inputs(bytes(&tiny_lm()), bytes(&ranker(binding)))).unwrap();
            assert!(b.ranker().is_none());
            assert_eq!(b.parts().ranker, Status::BoundToOtherFiles);
            assert_eq!(b.parts().mask(), 0b0100 | (10 << 8));
        }
        let b = Bundle::load(inputs(Input::Missing, bytes(&ranker(bound())))).unwrap();
        assert_eq!(b.parts().ranker, Status::BoundToOtherFiles);
        assert_eq!(b.parts().language_model, Status::NotSupplied);
    }

    #[test]
    fn bad_optional_parts_are_left_out_and_reported() {
        let b = Bundle::load(Inputs {
            lexicon: bytes(&lexicon()),
            loanwords: bytes(b"junk"),
            transliteration: Input::Unreadable,
            language_model: bytes(b"junk"),
            ranker: bytes(b"junk"),
            word_emoji: bytes(b"OBEMOJIBN1 and then junk"),
        })
        .unwrap();
        assert_eq!(
            b.parts(),
            Parts {
                loanwords: Status::InvalidArtifact,
                transliteration: Status::UnreadableFile,
                language_model: Status::InvalidArtifact,
                ranker: Status::InvalidArtifact,
                word_emoji: Status::InvalidArtifact,
            }
        );
        assert_eq!(b.parts().mask(), 9 << 8);
        assert!(b.language_model().is_none() && b.ranker().is_none());
    }

    #[test]
    fn the_fingerprint_names_the_whole_set() {
        let full = Bundle::load(inputs(bytes(&tiny_lm()), bytes(&ranker(bound())))).unwrap();
        let again = Bundle::load(inputs(bytes(&tiny_lm()), bytes(&ranker(bound())))).unwrap();
        let no_ranker = Bundle::load(inputs(bytes(&tiny_lm()), Input::Missing)).unwrap();
        let other_ranker = Bundle::load(inputs(
            bytes(&tiny_lm()),
            bytes(&ranker(Binding {
                lexicon: 7,
                ..bound()
            })),
        ))
        .unwrap();
        assert_eq!(full.fingerprint(), again.fingerprint());
        assert_ne!(full.fingerprint(), no_ranker.fingerprint());
        // A rejected ranker counts as absent, but its outcome is part of the identity.
        assert_ne!(no_ranker.fingerprint(), other_ranker.fingerprint());
    }

    #[test]
    fn the_word_emoji_file_is_its_own_part() {
        let emoji = crate::emoji::layout(&[("রাগ", &["😠"])]);
        let with = |word_emoji| Inputs {
            word_emoji,
            ..inputs(bytes(&tiny_lm()), bytes(&ranker(bound())))
        };
        let b = Bundle::load(with(bytes(&emoji))).unwrap();
        assert_eq!(b.parts().mask(), 0b1_1100);
        assert_eq!(
            b.word_emoji().unwrap().lookup("রাগ").collect::<Vec<_>>(),
            ["😠"]
        );
        // Not part of the ranker's binding; part of the set's identity.
        let without = Bundle::load(with(Input::Missing)).unwrap();
        assert!(without.ranker().is_some() && without.word_emoji().is_none());
        assert_ne!(b.fingerprint(), without.fingerprint());
        let other = crate::emoji::layout(&[("রাগ", &["😡"])]);
        let b2 = Bundle::load(with(bytes(&other))).unwrap();
        assert_ne!(b.fingerprint(), b2.fingerprint());
        // Four emoji for a word: the emoji panel's search file, not this one.
        let search = crate::emoji::layout(&[("রাগ", &["😠", "😡", "🤬", "👿"])]);
        let b3 = Bundle::load(with(bytes(&search))).unwrap();
        assert_eq!(b3.parts().word_emoji, Status::InvalidArtifact);
        assert!(b3.word_emoji().is_none() && b3.ranker().is_some());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn a_directory_opens_by_fixed_names() {
        let dir = std::env::temp_dir().join(format!("obadh-bundle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(LEXICON), lexicon()).unwrap();
        std::fs::write(dir.join(LANGUAGE_MODEL), tiny_lm()).unwrap();
        std::fs::write(dir.join(RANKER), ranker(bound())).unwrap();
        let b = Bundle::open_dir(&dir).unwrap();
        assert_eq!(b.parts().mask(), 0b1100);
        let from_bytes = Bundle::load(inputs(bytes(&tiny_lm()), bytes(&ranker(bound())))).unwrap();
        assert_eq!(b.fingerprint(), from_bytes.fingerprint());
        std::fs::remove_file(dir.join(LEXICON)).unwrap();
        assert_eq!(Bundle::open_dir(&dir).err(), Some(Status::UnreadableFile));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
