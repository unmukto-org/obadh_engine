//! The web build's result records: plain JavaScript objects, with the TypeScript schema they
//! follow. Field names are the C ABI's record fields in camelCase; a C sentinel is `null` here;
//! flag bits are named booleans.

use js_sys::{Array, Object, Reflect};
use wasm_bindgen::prelude::*;

use crate::api::RANK_RANKER_BOUND_ELSEWHERE;
use crate::api::{RankResponse, WordEmojiMatch, RANK_NO_MODEL, RANK_NO_RANKER, RANK_PROBABILITIES};
use crate::autocorrect::Smiley;
use crate::bundle::Parts;
use crate::rank::Evidence;
use crate::suggest::Suggestion;

#[wasm_bindgen(typescript_custom_section)]
const SCHEMA: &str = r#"
/** A status name; its index in `statusNames()` is the code shared with the C ABI. */
export type StatusName =
  | "Ok" | "NullHandle" | "InvalidArgument" | "InvalidUtf8" | "MalformedInput"
  | "InputTooLong" | "UnsupportedMode" | "NoModel" | "UnreadableFile" | "InvalidArtifact"
  | "BoundToOtherFiles" | "PersonalStoreNewer" | "PersonalStoreCorrupt"
  | "PersonalStoreBeforeClear" | "PersonalStoreTooLarge" | "UnknownEvent" | "UnknownReceipt"
  | "NotSupplied";

/** The files of a model, by their fixed names. Only `bn.fst` is required. */
export interface ModelFiles {
  "bn.fst": Uint8Array;
  "en_bn_loanwords.fst"?: Uint8Array;
  "translit.bin"?: Uint8Array;
  "obadh-lm.obnlm"?: Uint8Array;
  "ranker.obrank"?: Uint8Array;
  "bn_emoji.bin"?: Uint8Array;
}

/** What happened to an optional part. */
export type PartStatus =
  "Ok" | "NotSupplied" | "UnreadableFile" | "InvalidArtifact" | "BoundToOtherFiles";

export interface Parts {
  loanwords: PartStatus;
  transliteration: PartStatus;
  languageModel: PartStatus;
  ranker: PartStatus;
  wordEmoji: PartStatus;
}

/** What the smiley table says about a whole token as typed. */
export interface Smiley {
  /** The emoji when the token is a smiley, otherwise `null`. */
  emoji: string | null;
  /** A longer smiley starts with the token. */
  longer: boolean;
}

/** The emoji for the words before the caret. */
export interface WordEmoji {
  /** The words the matched key covers: 0 when nothing matched, otherwise 1 to 3. */
  words: number;
  /** Best first, at most three. */
  emoji: string[];
}

/** One correction from the generator, with its evidence. */
export interface Correction {
  text: string;
  source: number;
  editCost: number;
  romanRepairCost: number | null;
  frequency: bigint;
  confidence: number | null;
}

/** The generator's offer of a ranked item: its place in the generator's own order. */
export interface GeneratorOffer {
  index: number;
  source: number;
  editCost: number;
  romanRepairCost: number | null;
  frequency: bigint;
  confidence: number | null;
}

export interface RankedItem {
  text: string;
  /** The deterministic transliteration of the keys. Exactly one item is the literal. */
  literal: boolean;
  /** Proposed by obadh-lm rather than the generator. */
  proposed: boolean;
  /** `null` when the generator did not offer the item. */
  generator: GeneratorOffer | null;
  /** `null` without probabilities. */
  probability: number | null;
}

export interface Ranking {
  /** Best first. */
  items: RankedItem[];
  /** The probability that none of the items is meant; `null` without probabilities. */
  none: number | null;
  probabilities: boolean;
  /** The ranker was trained with other files, so the generator's order is kept. */
  rankerBoundElsewhere: boolean;
  /** No ranker was supplied or it did not load. */
  noRanker: boolean;
  noModel: boolean;
  /** With the gate mode: the generator's original list at the gate limit. */
  gate: Correction[] | null;
}

export interface NextWord {
  text: string;
  /** Natural-log score. */
  score: number;
  /** Personal evidence contributed to the score. */
  personalEvidence: boolean;
  /** obadh-lm's list offered the word. */
  offeredByModel: boolean;
}

export interface WordScore {
  /** obadh-lm's natural-log probability of the word as the next word. */
  logProbability: number;
  /** The word is in obadh-lm's vocabulary. */
  known: boolean;
  /** The safety list hides the word after this context. */
  suppressed: boolean;
}

export interface Limits {
  preeditScalars: number;
  preeditBytes: number;
  committedBytes: number;
  scoreWords: number;
  scoreWordBytes: number;
  scoreTextBytes: number;
}
"#;

/// A plain object from its fields, in order.
pub(crate) fn object(fields: &[(&str, JsValue)]) -> JsValue {
    let o = Object::new();
    for (k, v) in fields {
        let _ = Reflect::set(&o, &JsValue::from_str(k), v);
    }
    o.into()
}

fn optional_u16(v: Option<u16>) -> JsValue {
    v.map_or(JsValue::NULL, JsValue::from)
}

pub(crate) fn correction(e: &Evidence) -> JsValue {
    object(&[
        ("text", e.text.as_str().into()),
        ("source", e.source.into()),
        ("editCost", e.edit_cost.into()),
        ("romanRepairCost", optional_u16(e.roman_repair_cost)),
        ("frequency", e.frequency.into()),
        ("confidence", optional_u16(e.confidence)),
    ])
}

pub(crate) fn corrections(list: &[Evidence]) -> Array {
    list.iter().map(correction).collect()
}

pub(crate) fn strings(list: &[String]) -> Array {
    list.iter().map(|s| JsValue::from_str(s)).collect()
}

pub(crate) fn parts(p: &Parts) -> JsValue {
    object(&[
        ("loanwords", p.loanwords.name().into()),
        ("transliteration", p.transliteration.name().into()),
        ("languageModel", p.language_model.name().into()),
        ("ranker", p.ranker.name().into()),
        ("wordEmoji", p.word_emoji.name().into()),
    ])
}

pub(crate) fn smiley(s: &Smiley) -> JsValue {
    object(&[
        ("emoji", s.emoji.map_or(JsValue::NULL, JsValue::from_str)),
        ("longer", s.longer.into()),
    ])
}

pub(crate) fn word_emoji(m: &WordEmojiMatch) -> JsValue {
    let emoji: Array = m.emoji.iter().map(|e| JsValue::from_str(e)).collect();
    object(&[("words", (m.words as u32).into()), ("emoji", emoji.into())])
}

pub(crate) fn ranking(r: &RankResponse) -> JsValue {
    let probabilities = r.flags & RANK_PROBABILITIES != 0;
    let items: Array = r
        .items
        .iter()
        .map(|item| {
            let generator = match &item.generator {
                Some((index, e)) => object(&[
                    ("index", (*index).into()),
                    ("source", e.source.into()),
                    ("editCost", e.edit_cost.into()),
                    ("romanRepairCost", optional_u16(e.roman_repair_cost)),
                    ("frequency", e.frequency.into()),
                    ("confidence", optional_u16(e.confidence)),
                ]),
                None => JsValue::NULL,
            };
            object(&[
                ("text", item.text.as_str().into()),
                ("literal", item.literal.into()),
                ("proposed", item.proposed.into()),
                ("generator", generator),
                (
                    "probability",
                    if probabilities {
                        item.probability.into()
                    } else {
                        JsValue::NULL
                    },
                ),
            ])
        })
        .collect();
    object(&[
        ("items", items.into()),
        (
            "none",
            if probabilities {
                r.none.into()
            } else {
                JsValue::NULL
            },
        ),
        ("probabilities", probabilities.into()),
        (
            "rankerBoundElsewhere",
            (r.flags & RANK_RANKER_BOUND_ELSEWHERE != 0).into(),
        ),
        ("noRanker", (r.flags & RANK_NO_RANKER != 0).into()),
        ("noModel", (r.flags & RANK_NO_MODEL != 0).into()),
        (
            "gate",
            r.gate
                .as_ref()
                .map_or(JsValue::NULL, |g| corrections(g).into()),
        ),
    ])
}

pub(crate) fn next_words(list: &[Suggestion]) -> Array {
    list.iter()
        .map(|s| {
            object(&[
                ("text", s.text.as_str().into()),
                ("score", s.score.into()),
                ("personalEvidence", s.evidence.into()),
                ("offeredByModel", s.model.into()),
            ])
        })
        .collect()
}

pub(crate) fn word_scores(list: &[(f32, u8)]) -> Array {
    list.iter()
        .map(|&(lp, flags)| {
            object(&[
                ("logProbability", lp.into()),
                ("known", (flags & crate::api::SCORE_KNOWN != 0).into()),
                (
                    "suppressed",
                    (flags & crate::api::SCORE_SUPPRESSED != 0).into(),
                ),
            ])
        })
        .collect()
}
