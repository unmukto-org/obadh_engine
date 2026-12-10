//! The learned ranker: an ensemble of regression trees over [`super::FEATURES`], with a
//! calibration that turns scores into probabilities, including "none of these".
//!
//! # Artifact layout (`OBRANK01`, version 1, little-endian)
//!
//! ```text
//! [8]  magic "OBRANK01"
//! [u32 version][u32 feature_version][u32 features][u32 trees][u32 nodes][u32 none terms]
//! [u64 fingerprint: obadh-lm][u64 translit][u64 lexicon][u64 loanwords]
//! [f32 temperature][f32 none bias]
//! none terms x [u16 input][u16 0][f32 weight]   (inputs strictly increasing)
//! trees x [u32 root node]
//! nodes x split [u16 feature][u16 0][f32 threshold][u32 left][u32 right]
//!         or leaf [u16 0xFFFF][u16 0][u32 0][f64 value]
//! [u64 FNV-1a of every byte before it]
//! ```
//!
//! A split sends `x[feature] <= threshold` left. Children always have larger indices than their
//! parent, so evaluation ends within `nodes` steps on any accepted file. Leaves keep the trainer's
//! double-precision values and are summed in tree order, as the trainer sums them, so scores
//! match the trainer's bit for bit.
//!
//! Probabilities: `p_i = exp(s_i / T) / (exp(none) + sum_j exp(s_j / T))`, and "none of these"
//! gets `exp(none) / (...)`, where `s` are the tree scores, `T` the temperature and `none` the
//! score of the intended word being absent: the bias plus each term's weight times that input
//! of the first item. The terms may use only inputs that describe the query, the same for every
//! item ([`super::QUERY_FEATURES`]), so it does not matter which item is first. All of it is
//! fitted on held-out data.

use std::fmt;

use super::{is_query_input, FEATURE_VERSION, N_FEATURES};
use crate::fingerprint::artifact_fingerprint;
use crate::math::Libm;

const MAGIC: &[u8; 8] = b"OBRANK01";
const VERSION: u32 = 1;
const HEADER: usize = 8 + 6 * 4 + 4 * 8 + 2 * 4;
const NODE: usize = 16;
const LEAF: u16 = 0xFFFF;
/// Resource bounds on an accepted artifact.
pub const MAX_TREES: usize = 4096;
pub const MAX_NODES: usize = 1 << 20;
/// Value bounds on an accepted artifact, far beyond any trained ranker (leaves of a boosted ranker
/// are small numbers), so that scores and probabilities stay finite for any input.
const MAX_LEAF: f64 = 1e3;
const TEMPERATURE: std::ops::RangeInclusive<f32> = 1e-2..=1e2;
const MAX_NONE: f32 = 1e4;
const TERM: usize = 8;

/// The artifacts a ranker was trained with; it is only valid together with them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Binding {
    pub model: u64,
    pub translit: u64,
    pub lexicon: u64,
    pub loanwords: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RankerError {
    Truncated,
    BadMagic,
    UnsupportedVersion(u32),
    /// Trained on a different input list than this engine computes.
    FeatureVersion {
        found: u32,
        expected: u32,
    },
    Checksum,
    Invalid(&'static str),
}

impl fmt::Display for RankerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => write!(f, "ranker artifact is truncated or has trailing bytes"),
            Self::BadMagic => write!(f, "not a ranker artifact"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported ranker version {v}"),
            Self::FeatureVersion { found, expected } => {
                write!(
                    f,
                    "ranker trained on input version {found}, engine computes {expected}"
                )
            }
            Self::Checksum => write!(f, "ranker artifact checksum mismatch"),
            Self::Invalid(what) => write!(f, "invalid ranker artifact: {what}"),
        }
    }
}

impl std::error::Error for RankerError {}

/// How scores become probabilities (see the module documentation).
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    pub temperature: f32,
    pub none_bias: f32,
    /// (input, weight), inputs strictly increasing.
    pub none_terms: Vec<(usize, f32)>,
}

impl Calibration {
    /// A fixed score for "none of these".
    pub fn constant(temperature: f32, none: f32) -> Self {
        Self {
            temperature,
            none_bias: none,
            none_terms: Vec::new(),
        }
    }

    fn valid(&self) -> bool {
        let finite = |v: f32| v.abs() <= MAX_NONE; // false for NaN
        TEMPERATURE.contains(&self.temperature)
            && finite(self.none_bias)
            && self.none_terms.len() <= N_FEATURES
            && self
                .none_terms
                .iter()
                .all(|&(f, w)| is_query_input(f) && finite(w))
            && self.none_terms.windows(2).all(|p| p[0].0 < p[1].0)
    }

    /// The score of "none of these" for a query whose first item has inputs `x`.
    fn none(&self, x: Option<&[f32; N_FEATURES]>) -> f64 {
        let bias = f64::from(self.none_bias);
        let Some(x) = x else {
            return bias;
        };
        let v = self
            .none_terms
            .iter()
            .fold(bias, |acc, &(f, w)| acc + f64::from(w) * f64::from(x[f]));
        if v.is_finite() {
            v
        } else {
            bias
        }
    }
}

/// A loaded ranker. Reads its tables in place from the bytes it owns or borrows.
pub struct Ranker<D: AsRef<[u8]> = Vec<u8>> {
    data: D,
    trees: usize,
    /// Where the tree roots start.
    tables: usize,
    binding: Binding,
    calibration: Calibration,
}

/// One item's place in the ranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ranked {
    /// Index into the items given to [`Ranker::rank`].
    pub index: usize,
    pub score: f64,
    /// Probability that this item is the intended word.
    pub probability: f32,
}

fn u16_at(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}

impl<D: AsRef<[u8]>> Ranker<D> {
    pub fn from_bytes(data: D) -> Result<Self, RankerError> {
        let b = data.as_ref();
        if b.len() < HEADER + 8 {
            return Err(RankerError::Truncated);
        }
        if &b[..8] != MAGIC {
            return Err(RankerError::BadMagic);
        }
        let version = u32_at(b, 8);
        if version != VERSION {
            return Err(RankerError::UnsupportedVersion(version));
        }
        let feature_version = u32_at(b, 12);
        if feature_version != FEATURE_VERSION {
            return Err(RankerError::FeatureVersion {
                found: feature_version,
                expected: FEATURE_VERSION,
            });
        }
        if u32_at(b, 16) as usize != N_FEATURES {
            return Err(RankerError::Invalid("input count"));
        }
        let trees = u32_at(b, 20) as usize;
        let nodes = u32_at(b, 24) as usize;
        let terms = u32_at(b, 28) as usize;
        if trees == 0 || trees > MAX_TREES || nodes == 0 || nodes > MAX_NODES || terms > N_FEATURES
        {
            return Err(RankerError::Invalid("table sizes"));
        }
        let tables = HEADER + TERM * terms;
        // Sizes are bounded above, so this cannot overflow.
        if b.len() != tables + 4 * trees + NODE * nodes + 8 {
            return Err(RankerError::Truncated);
        }
        let body = b.len() - 8;
        if artifact_fingerprint(&b[..body]) != u64_at(b, body) {
            return Err(RankerError::Checksum);
        }
        let binding = Binding {
            model: u64_at(b, 32),
            translit: u64_at(b, 40),
            lexicon: u64_at(b, 48),
            loanwords: u64_at(b, 56),
        };
        let calibration = Calibration {
            temperature: f32_at(b, 64),
            none_bias: f32_at(b, 68),
            none_terms: (0..terms)
                .map(|k| {
                    let o = HEADER + TERM * k;
                    (u16_at(b, o) as usize, u16_at(b, o + 2), f32_at(b, o + 4))
                })
                .map(|(f, pad, w)| (if pad == 0 { f } else { usize::MAX }, w))
                .collect(),
        };
        if !calibration.valid() {
            return Err(RankerError::Invalid("calibration"));
        }
        let ranker = Self {
            data,
            trees,
            tables,
            binding,
            calibration,
        };
        for t in 0..trees {
            if ranker.root(t) >= nodes {
                return Err(RankerError::Invalid("tree root"));
            }
        }
        for i in 0..nodes {
            match ranker.node(i) {
                Node::Leaf(v) if v.is_nan() || v.abs() > MAX_LEAF => {
                    return Err(RankerError::Invalid("node value"))
                }
                Node::Leaf(_) => {}
                Node::Split { threshold, .. } if threshold.is_nan() => {
                    return Err(RankerError::Invalid("node value"))
                }
                Node::Split {
                    feature,
                    left,
                    right,
                    ..
                } => {
                    if feature >= N_FEATURES
                        || left <= i
                        || right <= i
                        || left >= nodes
                        || right >= nodes
                    {
                        return Err(RankerError::Invalid("node links"));
                    }
                }
            }
        }
        Ok(ranker)
    }

    pub fn binding(&self) -> Binding {
        self.binding
    }

    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    fn root(&self, t: usize) -> usize {
        u32_at(self.data.as_ref(), self.tables + 4 * t) as usize
    }

    fn node(&self, i: usize) -> Node {
        let b = self.data.as_ref();
        let o = self.tables + 4 * self.trees + NODE * i;
        match u16_at(b, o) {
            LEAF => Node::Leaf(f64::from_bits(u64_at(b, o + 8))),
            feature => Node::Split {
                feature: feature as usize,
                threshold: f32_at(b, o + 4),
                left: u32_at(b, o + 8) as usize,
                right: u32_at(b, o + 12) as usize,
            },
        }
    }

    /// The ensemble's score for one item (higher is more likely the intended word).
    pub fn score(&self, x: &[f32; N_FEATURES]) -> f64 {
        let mut total = 0.0f64;
        for t in 0..self.trees {
            let mut i = self.root(t);
            loop {
                match self.node(i) {
                    Node::Leaf(v) => {
                        total += v;
                        break;
                    }
                    Node::Split {
                        feature,
                        threshold,
                        left,
                        right,
                    } => i = if x[feature] <= threshold { left } else { right },
                }
            }
        }
        total
    }

    /// Rank items (as [`super::items`] returns their inputs) best first, with probabilities; also
    /// returns the probability that the intended word is none of them. Ties keep the given order.
    pub fn rank(&self, inputs: &[[f32; N_FEATURES]]) -> (Vec<Ranked>, f32) {
        let scores: Vec<f64> = inputs.iter().map(|x| self.score(x)).collect();
        let t = f64::from(self.calibration.temperature);
        let none = self.calibration.none(inputs.first());
        let top = scores.iter().map(|s| s / t).fold(none, f64::max);
        let denom =
            (none - top).libm_exp() + scores.iter().map(|s| (s / t - top).libm_exp()).sum::<f64>();
        let mut ranked: Vec<Ranked> = scores
            .iter()
            .enumerate()
            .map(|(index, &score)| Ranked {
                index,
                score,
                probability: ((score / t - top).libm_exp() / denom) as f32,
            })
            .collect();
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.index.cmp(&b.index)));
        (ranked, ((none - top).libm_exp() / denom) as f32)
    }
}

enum Node {
    Split {
        feature: usize,
        threshold: f32,
        left: usize,
        right: usize,
    },
    Leaf(f64),
}

/// One node as the packing tool receives it from training (pre-order within its tree).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PackNode {
    Split {
        feature: usize,
        /// The trainer's threshold in double precision.
        threshold: f64,
        left: usize,
        right: usize,
    },
    Leaf(f64),
}

/// The largest f32 that is not above `t` (infinite beyond the f32 range). Inputs are f32, so
/// `x <= t` and `x <= floor_f32(t)` agree for every input: the packed split decides exactly as
/// the trainer's.
pub fn floor_f32(t: f64) -> f32 {
    let mut v = t as f32;
    if f64::from(v) > t {
        v = if v == 0.0 {
            -f32::from_bits(1)
        } else if v > 0.0 {
            f32::from_bits(v.to_bits() - 1)
        } else {
            f32::from_bits(v.to_bits() + 1)
        };
    }
    v
}

/// Write a ranker artifact. Each tree is a node list whose links index into that list.
pub fn pack(
    trees: &[Vec<PackNode>],
    binding: Binding,
    calibration: &Calibration,
) -> Result<Vec<u8>, RankerError> {
    let total: usize = trees.iter().map(Vec::len).sum();
    if trees.is_empty() || trees.len() > MAX_TREES || total == 0 || total > MAX_NODES {
        return Err(RankerError::Invalid("table sizes"));
    }
    if !calibration.valid() {
        return Err(RankerError::Invalid("calibration"));
    }
    let terms = &calibration.none_terms;
    let mut out =
        Vec::with_capacity(HEADER + TERM * terms.len() + 4 * trees.len() + NODE * total + 8);
    out.extend_from_slice(MAGIC);
    for v in [
        VERSION,
        FEATURE_VERSION,
        N_FEATURES as u32,
        trees.len() as u32,
        total as u32,
        terms.len() as u32,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for v in [
        binding.model,
        binding.translit,
        binding.lexicon,
        binding.loanwords,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&calibration.temperature.to_le_bytes());
    out.extend_from_slice(&calibration.none_bias.to_le_bytes());
    for &(f, w) in terms {
        out.extend_from_slice(&(f as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
    }
    let mut base = 0usize;
    for tree in trees {
        out.extend_from_slice(&(base as u32).to_le_bytes());
        base += tree.len();
    }
    let mut base = 0usize;
    for tree in trees {
        for node in tree {
            match *node {
                PackNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    if feature >= N_FEATURES || left >= tree.len() || right >= tree.len() {
                        return Err(RankerError::Invalid("node links"));
                    }
                    out.extend_from_slice(&(feature as u16).to_le_bytes());
                    out.extend_from_slice(&0u16.to_le_bytes());
                    out.extend_from_slice(&floor_f32(threshold).to_le_bytes());
                    out.extend_from_slice(&((base + left) as u32).to_le_bytes());
                    out.extend_from_slice(&((base + right) as u32).to_le_bytes());
                }
                PackNode::Leaf(v) => {
                    out.extend_from_slice(&LEAF.to_le_bytes());
                    out.extend_from_slice(&[0; 6]);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        base += tree.len();
    }
    let sum = artifact_fingerprint(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    // Everything the loader checks, checked here too.
    Ranker::from_bytes(out.as_slice())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stump(feature: usize, threshold: f64, left: f64, right: f64) -> Vec<PackNode> {
        vec![
            PackNode::Split {
                feature,
                threshold,
                left: 1,
                right: 2,
            },
            PackNode::Leaf(left),
            PackNode::Leaf(right),
        ]
    }

    fn x(values: &[(usize, f32)]) -> [f32; N_FEATURES] {
        let mut x = [0.0; N_FEATURES];
        for &(i, v) in values {
            x[i] = v;
        }
        x
    }

    #[test]
    fn scores_sum_the_trees_and_rank_with_probabilities() {
        let binding = Binding {
            model: 1,
            translit: 2,
            lexicon: 3,
            loanwords: 4,
        };
        let bytes = pack(
            &[stump(0, 0.5, -1.0, 2.0), stump(3, 1.5, 0.25, -0.5)],
            binding,
            &Calibration::constant(1.0, 0.0),
        )
        .unwrap();
        let r = Ranker::from_bytes(bytes.as_slice()).unwrap();
        assert_eq!(r.binding(), binding);
        assert_eq!(r.score(&x(&[])), -0.75);
        assert_eq!(r.score(&x(&[(0, 1.0)])), 2.25);
        assert_eq!(r.score(&x(&[(0, 1.0), (3, 2.0)])), 1.5);
        let (ranked, none) = r.rank(&[x(&[]), x(&[(0, 1.0)]), x(&[(0, 1.0), (3, 2.0)])]);
        assert_eq!(
            ranked.iter().map(|r| r.index).collect::<Vec<_>>(),
            [1, 2, 0]
        );
        let total: f32 = ranked.iter().map(|r| r.probability).sum::<f32>() + none;
        assert!((total - 1.0).abs() < 1e-6);
        let want = (2.25f64.libm_exp()
            / (1.0 + (-0.75f64).libm_exp() + 2.25f64.libm_exp() + 1.5f64.libm_exp()))
            as f32;
        assert!((ranked[0].probability - want).abs() < 1e-6);
    }

    #[test]
    fn packed_thresholds_split_exactly_like_double_precision() {
        // 0.1 is not an f32; rounding to nearest would put the f32 just above 0.1 on the wrong side.
        let t = 0.1f64;
        let above = 0.1f32; // the nearest f32, which is greater than 0.1
        assert!(f64::from(above) > t);
        let r = Ranker::from_bytes(
            pack(
                &[stump(0, t, 1.0, -1.0)],
                Binding::default(),
                &Calibration::constant(1.0, 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(r.score(&x(&[(0, above)])), -1.0);
        assert_eq!(
            r.score(&x(&[(0, f32::from_bits(above.to_bits() - 1))])),
            1.0
        );
        assert_eq!(floor_f32(1e300), f32::MAX);
        assert_eq!(floor_f32(-1e300), f32::NEG_INFINITY);
        let exact = Ranker::from_bytes(
            pack(
                &[stump(0, 1e300, 1.0, -1.0), stump(1, -1e300, 0.5, 0.25)],
                Binding::default(),
                &Calibration::constant(1.0, 0.0),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(exact.score(&x(&[(0, f32::MAX), (1, -f32::MAX)])), 1.25);
        for t in [0.0, -0.0, 1e-50, -1e-50, -0.1, 3.4e38, -3.4e38, 7.0] {
            let f = floor_f32(t);
            assert!(f64::from(f) <= t, "{t}");
        }
    }

    #[test]
    fn malformed_artifacts_are_rejected() {
        let good = pack(
            &[stump(0, 0.5, 1.0, -1.0)],
            Binding::default(),
            &Calibration::constant(1.0, 0.0),
        )
        .unwrap();
        assert!(Ranker::from_bytes(good.as_slice()).is_ok());
        for cut in [0, 7, HEADER, good.len() - 1] {
            assert!(Ranker::from_bytes(&good[..cut]).is_err(), "cut {cut}");
        }
        let mut extra = good.clone();
        extra.push(0);
        assert_eq!(
            Ranker::from_bytes(extra.as_slice()).err(),
            Some(RankerError::Truncated)
        );
        let mut flipped = good.clone();
        flipped[HEADER + 6] ^= 1;
        assert_eq!(
            Ranker::from_bytes(flipped.as_slice()).err(),
            Some(RankerError::Checksum)
        );
        let mut magic = good.clone();
        magic[0] = b'X';
        assert_eq!(
            Ranker::from_bytes(magic.as_slice()).err(),
            Some(RankerError::BadMagic)
        );

        // A link back to the node itself (a loop) is refused even with a valid checksum.
        let mut looped = good.clone();
        let node0 = HEADER + 4;
        looped[node0 + 8..node0 + 12].copy_from_slice(&0u32.to_le_bytes());
        let body = looped.len() - 8;
        let sum = artifact_fingerprint(&looped[..body]);
        looped[body..].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(
            Ranker::from_bytes(looped.as_slice()).err(),
            Some(RankerError::Invalid("node links"))
        );

        assert!(pack(&[], Binding::default(), &Calibration::constant(1.0, 0.0)).is_err());
        assert!(pack(
            &[stump(N_FEATURES, 0.5, 1.0, -1.0)],
            Binding::default(),
            &Calibration::constant(1.0, 0.0)
        )
        .is_err());
        assert!(pack(
            &[stump(0, 0.5, 1.0, -1.0)],
            Binding::default(),
            &Calibration::constant(0.0, 0.0)
        )
        .is_err());
        assert!(pack(
            &[stump(0, 0.5, 1.0, -1.0)],
            Binding::default(),
            &Calibration::constant(1e-3, 0.0)
        )
        .is_err());
        assert!(pack(
            &[stump(0, 0.5, 1.0, -1.0)],
            Binding::default(),
            &Calibration::constant(1.0, f32::NAN)
        )
        .is_err());
        assert!(pack(
            &[stump(0, 0.5, 1e4, -1.0)],
            Binding::default(),
            &Calibration::constant(1.0, 0.0)
        )
        .is_err());
        // The largest accepted values still give finite probabilities.
        let wide: Vec<Vec<PackNode>> = (0..MAX_TREES).map(|_| stump(0, 0.5, 1e3, -1e3)).collect();
        let r = Ranker::from_bytes(
            pack(
                &wide,
                Binding::default(),
                &Calibration::constant(1e-2, -1e4),
            )
            .unwrap(),
        )
        .unwrap();
        let (ranked, none) = r.rank(&[x(&[]), x(&[(0, 1.0)])]);
        assert!(ranked.iter().all(|r| r.probability.is_finite()) && none.is_finite());
        assert!(pack(
            &[stump(0, 0.5, f64::NAN, -1.0)],
            Binding::default(),
            &Calibration::constant(1.0, 0.0)
        )
        .is_err());
    }

    #[test]
    fn the_none_score_follows_the_first_items_query_inputs() {
        let calibration = Calibration {
            temperature: 2.0,
            none_bias: -1.0,
            none_terms: vec![(25, 0.5), (26, -2.0)],
        };
        let bytes = pack(
            &[stump(0, 0.5, -1.0, 2.0)],
            Binding::default(),
            &calibration,
        )
        .unwrap();
        let r = Ranker::from_bytes(bytes.as_slice()).unwrap();
        assert_eq!(r.calibration(), &calibration);
        // The query inputs come from the first item; the others' are ignored.
        let first = x(&[(25, 3.0), (26, 0.25)]);
        let (ranked, none) = r.rank(&[first, x(&[(0, 1.0), (25, 99.0)])]);
        let b: f64 = -1.0 + 0.5 * 3.0 - 2.0 * 0.25;
        let denom = b.libm_exp() + (-0.5f64).libm_exp() + 1.0f64.libm_exp();
        assert!((f64::from(none) - b.libm_exp() / denom).abs() < 1e-7);
        assert!((f64::from(ranked[0].probability) - 1.0f64.libm_exp() / denom).abs() < 1e-7);
        // An input that would make the score infinite falls back to the bias.
        let (_, none) = r.rank(&[x(&[(25, f32::INFINITY)])]);
        assert!(none.is_finite());
        // A constant calibration is the layout without terms.
        let plain = pack(
            &[stump(0, 0.5, -1.0, 2.0)],
            Binding::default(),
            &Calibration::constant(2.0, -1.0),
        )
        .unwrap();
        assert_eq!(bytes.len(), plain.len() + 2 * TERM);

        for terms in [
            vec![(26, 1.0), (25, 1.0)],
            vec![(25, 1.0), (25, 1.0)],
            vec![(N_FEATURES, 1.0)],
            vec![(0, 1.0)], // an item input, not a query input
            vec![(25, f32::NAN)],
            vec![(25, 1e5)],
        ] {
            let bad = Calibration {
                none_terms: terms.clone(),
                ..calibration.clone()
            };
            assert!(
                pack(&[stump(0, 0.5, 1.0, -1.0)], Binding::default(), &bad).is_err(),
                "{terms:?}"
            );
        }
        // A nonzero pad is refused even with a valid checksum.
        let mut padded = bytes.clone();
        padded[HEADER + 2] = 1;
        let body = padded.len() - 8;
        let sum = artifact_fingerprint(&padded[..body]);
        padded[body..].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(
            Ranker::from_bytes(padded.as_slice()).err(),
            Some(RankerError::Invalid("calibration"))
        );
    }
}
