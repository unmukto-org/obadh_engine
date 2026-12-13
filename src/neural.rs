//! On-device neural word language model (`OBNEURALLM_V1`).
//!
//! One model answers one question: how likely is each word to come next, given the words so far.
//! Autocorrect asks it about the candidates for the word being typed; suggestions ask it for the
//! most likely next words. The network is a small decoder transformer (RMSNorm, rotary positions,
//! grouped-query attention, SwiGLU) with one adaptive word table shared by input and output, so
//! rare words cost few bytes. Int8 weights and the binary16 rare-word table are read straight
//! from the mapped artifact. Small f32 projections, scales and norms are decoded on load.
//!
//! [`NeuralState`] keeps the attention keys and values of the words already seen, so adding a word
//! costs one position through the network rather than the whole sentence again.

use crate::math::Libm;
use std::collections::HashMap;
use std::error::Error;
use std::fmt;
use std::str;

pub const MAGIC: &[u8; 16] = b"OBNEURALLM_V1\0\0\0";
pub const VERSION: u32 = 1;
const HEADER_LEN: usize = 104;
const TABLE_ENTRY_LEN: usize = 56;
const KIND_F32: u32 = 0;
const KIND_I8: u32 = 1;
const KIND_F16: u32 = 2;
const KIND_F16_TILED: u32 = 3;

mod tiles;
const MAX_BANDS: usize = 4;
// Upper bounds on every header dimension. They are far above any real model and keep a damaged or
// hostile header from requesting gigabytes before a size check fails (or from overflowing `usize`
// arithmetic on 32-bit targets such as wasm32).
const MAX_VOCAB: usize = 1 << 24;
const MAX_DIM: usize = 4096;
const MAX_LAYERS: usize = 64;
const MAX_HEADS: usize = 64;
const MAX_FF: usize = 16384;
const MAX_CTX: usize = 4096;
const MAX_TENSORS: usize = 4096;
/// Most f32 values in one attention cache (keys or values) or rotary table: 16 MB each.
const MAX_STATE: usize = 1 << 22;
pub const BOS: &str = "<s>";
pub const UNK: &str = "<unk>";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NeuralLoadError {
    InvalidMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    InvalidHeader(&'static str),
    MissingTensor(String),
    TensorShape(String),
    InvalidVocabulary,
}

impl fmt::Display for NeuralLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("neural LM artifact has an invalid magic header"),
            Self::UnsupportedVersion(v) => {
                write!(f, "neural LM artifact version {v} is not supported")
            }
            Self::Truncated(what) => write!(f, "neural LM artifact is truncated in {what}"),
            Self::InvalidHeader(what) => write!(f, "neural LM artifact header is invalid: {what}"),
            Self::MissingTensor(name) => write!(f, "neural LM artifact lacks tensor {name}"),
            Self::TensorShape(name) => write!(f, "neural LM tensor {name} has an unexpected shape"),
            Self::InvalidVocabulary => f.write_str("neural LM vocabulary section is invalid"),
        }
    }
}

impl Error for NeuralLoadError {}

/// A weight matrix: int8 rows with one f32 scale each (value = `q[r][c] * scale[r]`); plain f32 in
/// `dense` for the small projections whose rounding flips near-tied words; or IEEE half floats read
/// in place from `half` for the rare-word table (one dominant column makes per-row int8 too coarse).
struct Q8<'a> {
    rows: usize,
    cols: usize,
    scale: Vec<f32>,
    q: &'a [u8],
    dense: Vec<f32>,
    half: &'a [u8],
    tiled: bool,
    /// One bit per complete block for the short half conversion. The block size and
    /// eligible values are determined by the weight layout.
    normal: Vec<u64>,
}

impl Q8<'_> {
    #[inline]
    fn row(&self, r: usize) -> &[u8] {
        &self.q[r * self.cols..(r + 1) * self.cols]
    }

    /// `dot(row r, x)`, whatever the storage.
    #[inline]
    fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        if !self.half.is_empty() {
            if self.tiled {
                return x
                    .iter()
                    .enumerate()
                    .map(|(c, &v)| finite_f16_to_f32(self.half_bits(r, c)) * v)
                    .fold(-0.0, |s, p| s + p);
            }
            let row = &self.half[2 * r * self.cols..2 * (r + 1) * self.cols];
            // In column order from -0.0, as `matvec` sums every row.
            return row
                .chunks_exact(2)
                .zip(x)
                .map(|(h, &v)| finite_f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * v)
                .fold(-0.0, |s, p| s + p);
        }
        if !self.dense.is_empty() {
            return dot_f32(&self.dense[r * self.cols..(r + 1) * self.cols], x);
        }
        dot_q8(self.row(r), x) * self.scale[r]
    }

    fn half_bits(&self, r: usize, c: usize) -> u16 {
        let at = if self.tiled {
            tiles::index(self.rows, self.cols, r, c)
        } else {
            r * self.cols + c
        } * 2;
        u16::from_le_bytes([self.half[at], self.half[at + 1]])
    }

    /// Row `r` as f32 values.
    fn row_values(&self, r: usize, out: &mut [f32]) {
        for (c, o) in out.iter_mut().enumerate().take(self.cols) {
            let at = r * self.cols + c;
            *o = if !self.half.is_empty() {
                f16_to_f32(self.half_bits(r, c))
            } else if !self.dense.is_empty() {
                self.dense[at]
            } else {
                f32::from(self.q[at] as i8) * self.scale[r]
            };
        }
    }

    /// `out[r] = dot(row r, x)` for every row.
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        if self.tiled {
            let used = tiles::matvec(self.half, x, out, &self.normal);
            for (row, value) in out.iter_mut().enumerate().take(self.rows).skip(used) {
                *value = self.row_dot(row, x);
            }
            return;
        }
        if !self.half.is_empty() {
            // Products first, a row at a time (they vectorize), then the row summed in column
            // order from -0.0, as `row_dot` sums it: the same bits. Native builds take the
            // products of a block of rows in one run (against `x` repeated), which leaves no
            // short remainder per row for the vector loop, and convert the rows of a block of
            // normal numbers the short way, to the same values.
            let mut p = vec![0.0f32; self.cols];
            #[cfg(not(target_arch = "wasm32"))]
            let done = {
                let cols = self.cols;
                let blocks = self.rows.min(out.len()) / HALF_ROWS;
                let xs: Vec<f32> = x[..cols].repeat(HALF_ROWS);
                let mut ps = vec![0.0f32; cols * HALF_ROWS];
                for (i, (block, o)) in self
                    .half
                    .chunks_exact(2 * cols * HALF_ROWS)
                    .zip(out.chunks_exact_mut(HALF_ROWS))
                    .take(blocks)
                    .enumerate()
                {
                    if self
                        .normal
                        .get(i / 64)
                        .is_some_and(|w| w >> (i % 64) & 1 == 1)
                    {
                        normal_half_products(block, &xs, &mut ps);
                    } else {
                        half_products(block, &xs, &mut ps);
                    }
                    for (row, o) in ps.chunks_exact(cols).zip(o) {
                        *o = row.iter().fold(-0.0, |s, v| s + v);
                    }
                }
                blocks * HALF_ROWS
            };
            #[cfg(target_arch = "wasm32")]
            let done = 0;
            for (o, row) in out
                .iter_mut()
                .zip(self.half.chunks_exact(2 * self.cols))
                .take(self.rows)
                .skip(done)
            {
                half_products(row, x, &mut p);
                *o = p.iter().fold(-0.0, |s, v| s + v);
            }
            return;
        }
        if !self.dense.is_empty() {
            for (o, row) in out.iter_mut().zip(self.dense.chunks_exact(self.cols)) {
                *o = dot_f32(row, x);
            }
            return;
        }
        for (r, o) in out.iter_mut().enumerate().take(self.rows) {
            *o = dot_q8(self.row(r), x) * self.scale[r];
        }
    }

    /// `out += sum_r x[r] * row r` (a row-vector times this matrix).
    fn vecmat_acc(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.rows);
        if !self.half.is_empty() {
            let mut row = vec![0.0; self.cols];
            for (r, &xr) in x.iter().enumerate() {
                self.row_values(r, &mut row);
                for (o, &w) in out.iter_mut().zip(&row) {
                    *o += xr * w;
                }
            }
            return;
        }
        if !self.dense.is_empty() {
            for (&xr, row) in x.iter().zip(self.dense.chunks_exact(self.cols)) {
                for (o, &w) in out.iter_mut().zip(row) {
                    *o += xr * w;
                }
            }
            return;
        }
        for (r, &xr) in x.iter().enumerate() {
            let s = xr * self.scale[r];
            for (o, &q) in out.iter_mut().zip(self.row(r)) {
                *o += s * f32::from(q as i8);
            }
        }
    }
}

/// Sixteen independent lanes so the compiler can keep them in vector registers; a single
/// running f32 sum cannot be vectorized, because reordering float additions changes the result.
/// IEEE 754 binary16 to f32 (normals, subnormals, infinities, NaN).
#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1f);
    let man = u32::from(h & 0x3ff);
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: shift the mantissa up until its leading bit is the implicit one.
            let mut e = 113u32;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// [`f16_to_f32`] for finite values (the loader refuses infinities and NaNs), without branches,
/// so it vectorizes: the exponent is rebased by integer addition, and a subnormal is rebuilt by
/// subtracting the implicit bit as a normal float, so flush-to-zero modes cannot change it.
#[inline(always)]
fn finite_f16_to_f32(h: u16) -> f32 {
    let h = u32::from(h);
    let o = (h & 0x7fff) << 13;
    let normal = f32::from_bits(o + (112 << 23));
    let subnormal = f32::from_bits(o + (113 << 23)) - f32::from_bits(113 << 23);
    let v = if o & 0x0f80_0000 == 0 {
        subnormal
    } else {
        normal
    };
    f32::from_bits(v.to_bits() | ((h & 0x8000) << 16))
}

/// `p[c] = row[c] * x[c]` for one row of IEEE half floats.
#[inline]
fn half_products(row: &[u8], x: &[f32], p: &mut [f32]) {
    #[cfg(target_arch = "wasm32")]
    simd::half_products(row, x, p);
    #[cfg(not(target_arch = "wasm32"))]
    half_products_scalar(row, x, p);
}

/// Rows of half floats that share one bit of [`Q8::normal`].
const HALF_ROWS: usize = 8;

/// Checks `rows` rows of `cols` half floats in one pass: `None` when a value is an infinity or a
/// NaN (exponent all ones), else [`Q8::normal`], a bit per whole block of [`HALF_ROWS`] rows, set
/// when no value in the block has a zero exponent (a zero or a subnormal).
fn half_blocks(half: &[u8], rows: usize, cols: usize) -> Option<Vec<u64>> {
    let blocks = rows / HALF_ROWS;
    let mut normal = vec![0u64; blocks.div_ceil(64)];
    for (i, block) in half.chunks((2 * cols * HALF_ROWS).max(1)).enumerate() {
        let (mut finite, mut all_normal) = (true, true);
        for h in block.chunks_exact(2) {
            // The exponent is bits 2..7 of a half's high byte.
            let exponent = h[1] & 0x7c;
            finite &= exponent != 0x7c;
            all_normal &= exponent != 0;
        }
        if !finite {
            return None;
        }
        if all_normal && i < blocks {
            normal[i / 64] |= 1 << (i % 64);
        }
    }
    Some(normal)
}

/// [`finite_f16_to_f32`] of a normal half (exponent neither 0 nor 31): the subnormal case
/// cannot arise, which leaves the exponent's rebasing and the sign. The same value.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[inline(always)]
fn normal_f16_to_f32(h: u16) -> f32 {
    let h = u32::from(h);
    f32::from_bits((((h & 0x7fff) << 13) + (112 << 23)) | ((h & 0x8000) << 16))
}

/// [`half_products`] of a row of normal halfs.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[inline]
fn normal_half_products(row: &[u8], x: &[f32], p: &mut [f32]) {
    for ((pc, h), &v) in p.iter_mut().zip(row.chunks_exact(2)).zip(x) {
        *pc = normal_f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * v;
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[inline]
fn half_products_scalar(row: &[u8], x: &[f32], p: &mut [f32]) {
    for ((pc, h), &v) in p.iter_mut().zip(row.chunks_exact(2)).zip(x) {
        *pc = finite_f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * v;
    }
}

#[inline]
fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "wasm32")]
    return simd::dot_f32(w, x);
    #[cfg(not(target_arch = "wasm32"))]
    dot_f32_scalar(w, x)
}

#[inline]
fn dot_q8(q: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "wasm32")]
    return simd::dot_q8(q, x);
    #[cfg(not(target_arch = "wasm32"))]
    dot_q8_scalar(q, x)
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[inline]
fn dot_f32_scalar(w: &[f32], x: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [0.0f32; L];
    let (wc, wr) = w.split_at(w.len() / L * L);
    let (xc, xr) = x.split_at(wc.len());
    for (ww, xx) in wc.chunks_exact(L).zip(xc.chunks_exact(L)) {
        for k in 0..L {
            acc[k] += ww[k] * xx[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (&a, &b) in wr.iter().zip(xr) {
        s += a * b;
    }
    s
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
#[inline]
fn dot_q8_scalar(q: &[u8], x: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [0.0f32; L];
    let (qc, qr) = q.split_at(q.len() / L * L);
    let (xc, xr) = x.split_at(qc.len());
    for (qq, xx) in qc.chunks_exact(L).zip(xc.chunks_exact(L)) {
        for k in 0..L {
            acc[k] += f32::from(qq[k] as i8) * xx[k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (&a, &b) in qr.iter().zip(xr) {
        s += f32::from(a as i8) * b;
    }
    s
}

/// The web build's kernels in 128-bit SIMD. Each computes exactly what its scalar version
/// computes, so every platform gets the same bits (the parity check compares them): the sixteen
/// accumulator lanes of `dot_q8_scalar` and `dot_f32_scalar` are four vectors of four lanes with
/// the same per-lane multiply then add (WebAssembly has no fused multiply-add, and Rust never fuses
/// one natively), and the half-float conversion is the same integer operations on four lanes.
///
/// The web build requires simd128: every browser the design supports has it, and a runtime
/// without it rejects the module when it is compiled, before any call.
#[cfg(target_arch = "wasm32")]
mod simd {
    use core::arch::wasm32::*;

    const L: usize = 16;

    /// The four accumulators back in lane order, summed as the scalar version sums them.
    #[target_feature(enable = "simd128")]
    fn finish(a: [v128; 4]) -> f32 {
        let mut acc = [0.0f32; L];
        for (k, v) in a.iter().enumerate() {
            // SAFETY: four f32 lanes into acc[4k..4k+4], in bounds; v128 stores need no alignment.
            unsafe { v128_store(acc.as_mut_ptr().add(4 * k).cast::<v128>(), *v) };
        }
        acc.iter().sum()
    }

    #[target_feature(enable = "simd128")]
    pub(super) fn dot_q8(q: &[u8], x: &[f32]) -> f32 {
        let n = q.len() / L * L;
        assert!(x.len() >= n);
        let mut a = [f32x4_splat(0.0); 4];
        let mut i = 0;
        while i < n {
            // SAFETY: i + 16 <= n <= q.len() and n <= x.len(); v128 loads need no alignment.
            unsafe {
                let v = v128_load(q.as_ptr().add(i).cast::<v128>());
                let (lo, hi) = (i16x8_extend_low_i8x16(v), i16x8_extend_high_i8x16(v));
                let f = [
                    f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)),
                    f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)),
                    f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)),
                    f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)),
                ];
                for k in 0..4 {
                    let xv = v128_load(x.as_ptr().add(i + 4 * k).cast::<v128>());
                    a[k] = f32x4_add(a[k], f32x4_mul(f[k], xv));
                }
            }
            i += L;
        }
        let mut s = finish(a);
        for (&b, &v) in q[n..].iter().zip(&x[n..]) {
            s += f32::from(b as i8) * v;
        }
        s
    }

    #[target_feature(enable = "simd128")]
    pub(super) fn dot_f32(w: &[f32], x: &[f32]) -> f32 {
        let n = w.len() / L * L;
        assert!(x.len() >= n);
        let mut a = [f32x4_splat(0.0); 4];
        let mut i = 0;
        while i < n {
            for (k, acc) in a.iter_mut().enumerate() {
                // SAFETY: i + 16 <= n <= w.len() and n <= x.len().
                unsafe {
                    let wv = v128_load(w.as_ptr().add(i + 4 * k).cast::<v128>());
                    let xv = v128_load(x.as_ptr().add(i + 4 * k).cast::<v128>());
                    *acc = f32x4_add(*acc, f32x4_mul(wv, xv));
                }
            }
            i += L;
        }
        let mut s = finish(a);
        for (&b, &v) in w[n..].iter().zip(&x[n..]) {
            s += b * v;
        }
        s
    }

    /// `finite_f16_to_f32` on four lanes, then times `x`.
    #[target_feature(enable = "simd128")]
    pub(super) fn half_products(row: &[u8], x: &[f32], p: &mut [f32]) {
        let len = p.len().min(x.len()).min(row.len() / 2);
        let n = len / 8 * 8;
        let m7fff = u32x4_splat(0x7fff);
        let m8000 = u32x4_splat(0x8000);
        let exp_mask = u32x4_splat(0x0f80_0000);
        let rebase = u32x4_splat(112 << 23);
        let sub_bias = u32x4_splat(113 << 23);
        let zero = u32x4_splat(0);
        let mut c = 0;
        while c < n {
            // SAFETY: c + 8 <= n <= len: 16 bytes of row, 8 floats of x and p, all in bounds.
            unsafe {
                let h8 = v128_load(row.as_ptr().add(2 * c).cast::<v128>());
                for (k, h) in [u32x4_extend_low_u16x8(h8), u32x4_extend_high_u16x8(h8)]
                    .into_iter()
                    .enumerate()
                {
                    let o = u32x4_shl(v128_and(h, m7fff), 13);
                    let normal = i32x4_add(o, rebase);
                    let subnormal = f32x4_sub(i32x4_add(o, sub_bias), sub_bias);
                    let is_sub = i32x4_eq(v128_and(o, exp_mask), zero);
                    let v = v128_bitselect(subnormal, normal, is_sub);
                    let f = v128_or(v, u32x4_shl(v128_and(h, m8000), 16));
                    let xv = v128_load(x.as_ptr().add(c + 4 * k).cast::<v128>());
                    v128_store(
                        p.as_mut_ptr().add(c + 4 * k).cast::<v128>(),
                        f32x4_mul(f, xv),
                    );
                }
            }
            c += 8;
        }
        super::half_products_scalar(&row[2 * n..], &x[n..], &mut p[n..]);
    }
}

struct Layer<'a> {
    n1: Vec<f32>,
    qkv: Q8<'a>,
    o: Q8<'a>,
    n2: Vec<f32>,
    up: Q8<'a>,
    down: Q8<'a>,
}

/// A loaded model. Borrows the artifact bytes; keep them alive (for example, memory-mapped).
pub struct NeuralLm<'a> {
    pub vocab_size: usize,
    pub dim: usize,
    pub layers_n: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ctx: usize,
    edges: Vec<usize>,
    emb: Vec<Q8<'a>>,
    proj: Vec<Q8<'a>>,
    cluster: Q8<'a>,
    layers: Vec<Layer<'a>>,
    norm: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// The vocabulary, read in place from the artifact (no copies on the heap).
    vocab: VocabView<'a>,
    pub bos: u32,
    pub unk: u32,
}

fn u32_at(b: &[u8], at: usize, what: &'static str) -> Result<u32, NeuralLoadError> {
    b.get(at..at + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or(NeuralLoadError::Truncated(what))
}

/// `b[at..at + len]`, with the end computed without overflow.
fn bytes_at<'b>(
    b: &'b [u8],
    at: usize,
    len: Option<usize>,
    what: &'static str,
) -> Result<&'b [u8], NeuralLoadError> {
    len.and_then(|len| at.checked_add(len))
        .and_then(|end| b.get(at..end))
        .ok_or(NeuralLoadError::Truncated(what))
}

/// `n` little-endian f32 values at `at`; every value must be finite.
fn f32s(b: &[u8], at: usize, n: usize, what: &'static str) -> Result<Vec<f32>, NeuralLoadError> {
    let s = bytes_at(b, at, n.checked_mul(4), what)?;
    let v: Vec<f32> = s
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if v.iter().any(|x| !x.is_finite()) {
        return Err(NeuralLoadError::InvalidHeader("non-finite weight"));
    }
    Ok(v)
}

fn align16(n: usize) -> usize {
    n.div_ceil(16) * 16
}

impl<'a> NeuralLm<'a> {
    pub fn from_bytes(b: &'a [u8]) -> Result<Self, NeuralLoadError> {
        if b.get(..16) != Some(&MAGIC[..]) {
            return Err(NeuralLoadError::InvalidMagic);
        }
        let version = u32_at(b, 16, "header")?;
        if version != VERSION {
            return Err(NeuralLoadError::UnsupportedVersion(version));
        }
        if b.len() < HEADER_LEN {
            return Err(NeuralLoadError::Truncated("header"));
        }
        let h = |i: usize| u32_at(b, 20 + 4 * i, "header").map(|v| v as usize);
        let (vocab, dim, layers_n, heads, kv_heads, ff, ctx, nb) =
            (h(0)?, h(1)?, h(2)?, h(3)?, h(4)?, h(5)?, h(6)?, h(7)?);
        if nb == 0
            || nb > MAX_BANDS
            || vocab > MAX_VOCAB
            || dim == 0
            || dim > MAX_DIM
            || layers_n > MAX_LAYERS
            || heads > MAX_HEADS
            || ff == 0
            || ff > MAX_FF
            || ctx > MAX_CTX
            || heads == 0
            || kv_heads == 0
            || heads % kv_heads != 0
            || dim % heads != 0
        {
            return Err(NeuralLoadError::InvalidHeader("shape"));
        }
        let dh = dim / heads;
        if dh % 2 != 0 || ctx < 2 || vocab < 2 {
            return Err(NeuralLoadError::InvalidHeader("shape"));
        }
        if layers_n * ctx * kv_heads * dh > MAX_STATE || ctx * dh > MAX_STATE {
            return Err(NeuralLoadError::InvalidHeader("state size"));
        }
        let mut edges = Vec::with_capacity(nb + 1);
        for i in 0..=nb {
            edges.push(u32_at(b, 52 + 4 * i, "header")? as usize);
        }
        if edges[0] != 0 || edges[nb] != vocab || edges.windows(2).any(|w| w[0] >= w[1]) {
            return Err(NeuralLoadError::InvalidHeader("band edges"));
        }
        let rope_base = f32::from_le_bytes(b[88..92].try_into().unwrap());
        if !rope_base.is_finite() || rope_base <= 1.0 {
            return Err(NeuralLoadError::InvalidHeader("rope base"));
        }
        let ntens = u32_at(b, 92, "header")? as usize;
        if ntens > MAX_TENSORS {
            return Err(NeuralLoadError::InvalidHeader("tensor count"));
        }
        let vbytes = u32_at(b, 96, "header")? as usize;

        let table_at = align16(HEADER_LEN);
        let mut table: HashMap<String, (u32, usize, usize, usize)> = HashMap::new();
        for k in 0..ntens {
            let e = table_at + k * TABLE_ENTRY_LEN;
            let raw = b
                .get(e..e + TABLE_ENTRY_LEN)
                .ok_or(NeuralLoadError::Truncated("tensor table"))?;
            let name_end = raw[..32].iter().position(|&c| c == 0).unwrap_or(32);
            let name = str::from_utf8(&raw[..name_end])
                .map_err(|_| NeuralLoadError::InvalidHeader("tensor name"))?;
            let kind = u32_at(raw, 32, "tensor table")?;
            let rows = u32_at(raw, 36, "tensor table")? as usize;
            let cols = u32_at(raw, 40, "tensor table")? as usize;
            let off = usize::try_from(u64::from_le_bytes(raw[48..56].try_into().unwrap()))
                .map_err(|_| NeuralLoadError::Truncated("tensor data"))?;
            table.insert(name.to_string(), (kind, rows, cols, off));
        }
        let q8 = |name: &str, rows: usize, cols: usize| -> Result<Q8<'a>, NeuralLoadError> {
            let &(kind, r, c, off) = table
                .get(name)
                .ok_or_else(|| NeuralLoadError::MissingTensor(name.into()))?;
            if r != rows
                || c != cols
                || !matches!(kind, KIND_I8 | KIND_F32 | KIND_F16 | KIND_F16_TILED)
            {
                return Err(NeuralLoadError::TensorShape(name.into()));
            }
            if kind == KIND_F32 {
                let dense = f32s(b, off, rows * cols, "tensor data")?;
                return Ok(Q8 {
                    rows,
                    cols,
                    scale: Vec::new(),
                    q: &[],
                    dense,
                    half: &[],
                    tiled: false,
                    normal: Vec::new(),
                });
            }
            let n = rows.checked_mul(cols);
            if matches!(kind, KIND_F16 | KIND_F16_TILED) {
                let half = bytes_at(b, off, n.and_then(|n| n.checked_mul(2)), "tensor data")?;
                let tiled = kind == KIND_F16_TILED;
                let normal = if tiled {
                    tiles::validate(half, rows, cols)
                } else {
                    half_blocks(half, rows, cols)
                }
                .ok_or(NeuralLoadError::InvalidHeader("non-finite weight"))?;
                return Ok(Q8 {
                    rows,
                    cols,
                    scale: Vec::new(),
                    q: &[],
                    dense: Vec::new(),
                    half,
                    tiled,
                    normal,
                });
            }
            let scale = f32s(b, off, rows, "tensor data")?;
            let q = bytes_at(b, off + 4 * rows, n, "tensor data")?;
            Ok(Q8 {
                rows,
                cols,
                scale,
                q,
                dense: Vec::new(),
                half: &[],
                tiled: false,
                normal: Vec::new(),
            })
        };
        let vecf = |name: &str, n: usize| -> Result<Vec<f32>, NeuralLoadError> {
            let &(kind, r, c, off) = table
                .get(name)
                .ok_or_else(|| NeuralLoadError::MissingTensor(name.into()))?;
            if kind != KIND_F32 || r.checked_mul(c) != Some(n) {
                return Err(NeuralLoadError::TensorShape(name.into()));
            }
            f32s(b, off, n, "tensor data")
        };

        let mut emb = Vec::with_capacity(nb);
        let mut proj = Vec::with_capacity(nb);
        for i in 0..nb {
            let di = u32_at(b, 72 + 4 * i, "header")? as usize;
            if di == 0 || di > dim {
                return Err(NeuralLoadError::InvalidHeader("band width"));
            }
            let e = q8(&format!("emb.{i}"), edges[i + 1] - edges[i], di)?;
            emb.push(e);
            proj.push(q8(&format!("proj.{i}"), di, dim)?);
        }
        let cluster = q8("cluster", nb - 1, dim)?;
        let qkv_rows = (heads + 2 * kv_heads) * dh;
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("blocks.{l}.");
            layers.push(Layer {
                n1: vecf(&(p.clone() + "n1"), dim)?,
                qkv: q8(&(p.clone() + "qkv"), qkv_rows, dim)?,
                o: q8(&(p.clone() + "o"), dim, dim)?,
                n2: vecf(&(p.clone() + "n2"), dim)?,
                up: q8(&(p.clone() + "up"), 2 * ff, dim)?,
                down: q8(&(p + "down"), dim, ff)?,
            });
        }
        let norm = vecf("norm", dim)?;

        // Bounded by MAX_TENSORS and MAX_VOCAB, so none of this overflows even on 32-bit targets.
        let vocab_at = align16(table_at + ntens * TABLE_ENTRY_LEN);
        let offs_len = 4 * (vocab + 1);
        let text_at = vocab_at + offs_len;
        let offsets = bytes_at(b, vocab_at, Some(offs_len), "vocabulary")?;
        let text = bytes_at(b, text_at, Some(vbytes), "vocabulary")?;
        let sorted_at = align16(text_at + vbytes);
        let sorted = bytes_at(b, sorted_at, Some(4 * vocab), "vocabulary index")?;
        // Validate once, so reads in place never fail: offsets rise within the text, every word is
        // UTF-8 on its own, and the index holds valid ids in strictly increasing word order.
        let view = VocabView {
            offsets,
            text,
            sorted,
            n: vocab,
        };
        if view.off(0) != 0 || view.off(vocab) != vbytes {
            return Err(NeuralLoadError::InvalidVocabulary);
        }
        for i in 0..vocab {
            let (lo, hi) = (view.off(i), view.off(i + 1));
            if lo > hi || hi > vbytes || str::from_utf8(&text[lo..hi]).is_err() {
                return Err(NeuralLoadError::InvalidVocabulary);
            }
        }
        for i in 0..vocab {
            let id = view.sorted_id(i) as usize;
            if id >= vocab || (i > 0 && view.word(view.sorted_id(i - 1) as usize) >= view.word(id))
            {
                return Err(NeuralLoadError::InvalidVocabulary);
            }
        }
        let bos = view.lookup(BOS).ok_or(NeuralLoadError::InvalidVocabulary)?;
        let unk = view.lookup(UNK).ok_or(NeuralLoadError::InvalidVocabulary)?;

        let half = dh / 2;
        let mut cos = vec![0.0; ctx * half];
        let mut sin = vec![0.0; ctx * half];
        for t in 0..ctx {
            for j in 0..half {
                let inv = 1.0 / (rope_base as f64).libm_powf((2 * j) as f64 / dh as f64);
                let a = t as f64 * inv;
                cos[t * half + j] = a.libm_cos() as f32;
                sin[t * half + j] = a.libm_sin() as f32;
            }
        }
        let lm = Self {
            vocab_size: vocab,
            dim,
            layers_n,
            heads,
            kv_heads,
            ctx,
            edges,
            emb,
            proj,
            cluster,
            layers,
            norm,
            cos,
            sin,
            vocab: view,
            bos,
            unk,
        };
        // Finite weights can still overflow in use. One step from the sentence start must give a
        // finite hidden vector and finite head scores, or the file is not a usable model.
        let mut st = lm.new_state();
        lm.step(&mut st, lm.bos);
        if !st.hidden.iter().all(|v| v.is_finite())
            || !lm.head(&st.hidden).iter().all(|v| v.is_finite())
        {
            return Err(NeuralLoadError::InvalidHeader("numerics"));
        }
        Ok(lm)
    }

    pub fn word(&self, id: u32) -> Option<&'a str> {
        ((id as usize) < self.vocab_size).then(|| self.vocab.word(id as usize))
    }

    /// The id of `word`, or `<unk>` when the model does not know it.
    pub fn id(&self, word: &str) -> u32 {
        self.vocab.lookup(word).unwrap_or(self.unk)
    }

    pub fn knows(&self, word: &str) -> bool {
        self.vocab.lookup(word).is_some()
    }

    /// Up to `max` ids of vocabulary words that start with `prefix` (model form), in byte order of
    /// the words. An empty prefix matches nothing.
    pub fn ids_with_prefix(&self, prefix: &str, max: usize) -> Vec<u32> {
        if prefix.is_empty() {
            return Vec::new();
        }
        self.vocab.with_prefix(prefix.as_bytes(), max)
    }

    fn band_of(&self, id: usize) -> usize {
        (0..self.edges.len() - 1)
            .find(|&i| id < self.edges[i + 1])
            .unwrap_or(0)
    }

    fn embed(&self, id: u32, out: &mut [f32]) {
        let id = (id as usize).min(self.vocab_size - 1);
        let i = self.band_of(id);
        let row = id - self.edges[i];
        let e = &self.emb[i];
        let mut x = vec![0.0; e.cols];
        e.row_values(row, &mut x);
        out.iter_mut().for_each(|o| *o = 0.0);
        self.proj[i].vecmat_acc(&x, out);
        let s = (self.dim as f32).sqrt();
        out.iter_mut().for_each(|o| *o *= s);
    }

    /// Whether `st` has the shape this model writes (it was made by a model of this shape).
    fn owns(&self, st: &NeuralState) -> bool {
        let kvd = self.kv_heads * (self.dim / self.heads);
        st.hidden.len() == self.dim
            && st.hiddens.len() == self.ctx * self.dim
            && st.k.len() == self.layers_n * self.ctx * kvd
    }

    pub fn new_state(&self) -> NeuralState {
        let kvd = self.kv_heads * (self.dim / self.heads);
        NeuralState {
            tokens: Vec::new(),
            k: vec![0.0; self.layers_n * self.ctx * kvd],
            v: vec![0.0; self.layers_n * self.ctx * kvd],
            hidden: vec![0.0; self.dim],
            hiddens: vec![0.0; self.ctx * self.dim],
            has_hidden: false,
            lse_tail: Vec::new(),
            head: Vec::new(),
            top: Vec::new(),
            top_asked: 0,
            kept: Vec::new(),
            #[cfg(test)]
            steps: 0,
        }
    }

    /// Bring `st` to the ids `want`: the positions it shares with `want` are kept and the rest
    /// fed. Before `st` leaves a context it keeps that context's last position and answers (see
    /// [`KeptContext`]), and a context it comes back to is restored from them rather than computed
    /// again. A position depends only on the ids up to it, so a restored state is the state the
    /// ids give: the same bits.
    pub(crate) fn sync(&self, st: &mut NeuralState, want: &[u32]) {
        if !self.owns(st) {
            *st = self.new_state();
        }
        let common = st
            .tokens
            .iter()
            .zip(want)
            .take_while(|(a, b)| a == b)
            .count();
        if common == st.tokens.len() && common == want.len() {
            return;
        }
        self.keep_context(st, want);
        st.truncate(common);
        if common == want.len() {
            self.restore_context(st, want);
            return;
        }
        for &id in &want[common..want.len() - 1] {
            self.push(st, id);
        }
        if !self.restore_context(st, want) {
            self.push(st, want[want.len() - 1]);
        }
    }

    /// Keep the context `st` holds (its last position and answers) before `st` leaves it for
    /// `want`. When the kept contexts are full, the oldest one other than `want` makes room.
    fn keep_context(&self, st: &mut NeuralState, want: &[u32]) {
        let Some(pos) = st.tokens.len().checked_sub(1) else {
            return;
        };
        if !st.has_hidden {
            return;
        }
        let kvd = self.kv_heads * (self.dim / self.heads);
        let rows = |kv: &[f32]| -> Vec<f32> {
            (0..self.layers_n)
                .flat_map(|l| {
                    let base = (l * self.ctx + pos) * kvd;
                    kv[base..base + kvd].iter().copied()
                })
                .collect()
        };
        let (k, v) = (rows(&st.k), rows(&st.v));
        st.kept.retain(|c| c.tokens != st.tokens);
        if st.kept.len() >= KEPT_CONTEXTS {
            let oldest = st.kept.iter().position(|c| c.tokens != want).unwrap_or(0);
            st.kept.remove(oldest);
        }
        let (mut top, top_asked) = if st.top.len() <= KEPT_TOP {
            (std::mem::take(&mut st.top), st.top_asked)
        } else {
            (Vec::new(), 0)
        };
        // A list may sit in room a longer one left; it is kept at its own size.
        top.shrink_to_fit();
        let context = KeptContext {
            tokens: st.tokens.clone(),
            k,
            v,
            hidden: st.hidden.clone(),
            lse_tail: std::mem::take(&mut st.lse_tail),
            head: std::mem::take(&mut st.head),
            top,
            top_asked,
        };
        st.forget_context_caches();
        st.kept.push(context);
    }

    /// Restore the kept context `want` into `st` when there is one, from a state at its first
    /// `want.len() - 1` ids or at `want` itself. Returns whether it was kept.
    fn restore_context(&self, st: &mut NeuralState, want: &[u32]) -> bool {
        let Some(pos) = want.len().checked_sub(1) else {
            return false;
        };
        let at_prefix = st.tokens.len() == pos && st.tokens[..] == want[..pos];
        if !(at_prefix || st.tokens == want) || pos >= self.ctx {
            return false;
        }
        let Some(i) = st.kept.iter().position(|c| c.tokens == want) else {
            return false;
        };
        let c = st.kept.remove(i);
        let kvd = self.kv_heads * (self.dim / self.heads);
        for l in 0..self.layers_n {
            let base = (l * self.ctx + pos) * kvd;
            st.k[base..base + kvd].copy_from_slice(&c.k[l * kvd..(l + 1) * kvd]);
            st.v[base..base + kvd].copy_from_slice(&c.v[l * kvd..(l + 1) * kvd]);
        }
        let d = self.dim;
        st.hiddens[pos * d..(pos + 1) * d].copy_from_slice(&c.hidden);
        st.hidden = c.hidden;
        st.has_hidden = true;
        if at_prefix {
            st.tokens.push(want[pos]);
        }
        st.lse_tail = c.lse_tail;
        st.head = c.head;
        st.top = c.top;
        st.top_asked = c.top_asked;
        true
    }

    /// Feed one word id. When the window is full, the older half is dropped and the rest replayed.
    /// A state made by another model is reset first.
    pub fn push(&self, st: &mut NeuralState, id: u32) {
        if !self.owns(st) {
            *st = self.new_state();
        }
        if st.tokens.len() >= self.ctx {
            let keep: Vec<u32> = st.tokens[st.tokens.len() - self.ctx / 2..].to_vec();
            st.tokens.clear();
            for t in keep {
                self.step(st, t);
            }
        }
        self.step(st, id);
    }

    fn step(&self, st: &mut NeuralState, id: u32) {
        #[cfg(test)]
        {
            st.steps += 1;
        }
        let (d, h, kvh) = (self.dim, self.heads, self.kv_heads);
        let dh = d / h;
        let half = dh / 2;
        let kvd = kvh * dh;
        let pos = st.tokens.len();
        st.tokens.push(id);
        let mut x = vec![0.0; d];
        self.embed(id, &mut x);
        let mut xn = vec![0.0; d];
        let mut qkv = vec![0.0; (h + 2 * kvh) * dh];
        let mut att = vec![0.0; d];
        let mut tmp = vec![0.0; d];
        let mut scores = vec![0.0; pos + 1];
        let mut silu_exp = Vec::with_capacity(self.layers.first().map_or(0, |l| l.down.cols));
        for (l, layer) in self.layers.iter().enumerate() {
            rms(&x, &layer.n1, &mut xn);
            layer.qkv.matvec(&xn, &mut qkv);
            let (q, rest) = qkv.split_at_mut(h * dh);
            let (k, v) = rest.split_at_mut(kvd);
            let (c, s) = (
                &self.cos[pos * half..(pos + 1) * half],
                &self.sin[pos * half..(pos + 1) * half],
            );
            for head in q.chunks_exact_mut(dh).chain(k.chunks_exact_mut(dh)) {
                rotate(head, c, s);
            }
            let base = (l * self.ctx + pos) * kvd;
            st.k[base..base + kvd].copy_from_slice(k);
            st.v[base..base + kvd].copy_from_slice(v);
            let inv = 1.0 / (dh as f32).sqrt();
            for hh in 0..h {
                let g = hh / (h / kvh);
                let qh = &q[hh * dh..(hh + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                for (t, sc) in scores.iter_mut().enumerate() {
                    let kt = &st.k[(l * self.ctx + t) * kvd + g * dh..][..dh];
                    *sc = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * inv;
                    mx = mx.max(*sc);
                }
                let mut z = 0.0;
                for sc in scores.iter_mut() {
                    *sc = (*sc - mx).libm_exp();
                    z += *sc;
                }
                let out = &mut att[hh * dh..(hh + 1) * dh];
                out.iter_mut().for_each(|o| *o = 0.0);
                for (t, sc) in scores.iter().enumerate() {
                    let vt = &st.v[(l * self.ctx + t) * kvd + g * dh..][..dh];
                    let w = sc / z;
                    for (o, vv) in out.iter_mut().zip(vt) {
                        *o += w * vv;
                    }
                }
            }
            layer.o.matvec(&att, &mut tmp);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
            rms(&x, &layer.n2, &mut xn);
            let ff = layer.down.cols;
            let mut gu = vec![0.0; 2 * ff];
            layer.up.matvec(&xn, &mut gu);
            let (g, u) = gu.split_at_mut(ff);
            // SiLU(g) * u, with the exponentials computed together through `expf_each` first.
            silu_exp.clear();
            silu_exp.extend(g.iter().map(|v| -v));
            crate::math::expf_each(&mut silu_exp);
            for ((gg, uu), e) in g.iter_mut().zip(u.iter()).zip(&silu_exp) {
                *gg = *gg / (1.0 + e) * uu;
            }
            layer.down.matvec(g, &mut tmp);
            x.iter_mut().zip(&tmp).for_each(|(a, b)| *a += b);
        }
        rms(&x, &self.norm, &mut st.hidden);
        st.hiddens[pos * d..(pos + 1) * d].copy_from_slice(&st.hidden);
        st.has_hidden = true;
        st.forget_context_caches();
    }

    /// Logits of every word in band `i` for the current hidden state.
    fn band_logits(&self, i: usize, hv: &[f32]) -> Vec<f32> {
        let mut z = vec![0.0; self.proj[i].rows];
        self.proj[i].matvec(hv, &mut z);
        let mut out = vec![0.0; self.emb[i].rows];
        self.emb[i].matvec(&z, &mut out);
        out
    }

    fn head(&self, hv: &[f32]) -> Vec<f32> {
        // The first band's logits, then the clusters', in one vector of their own length.
        let mut z = vec![0.0; self.proj[0].rows];
        self.proj[0].matvec(hv, &mut z);
        let mut head = vec![0.0; self.emb[0].rows + self.cluster.rows];
        let (band, clusters) = head.split_at_mut(self.emb[0].rows);
        self.emb[0].matvec(&z, band);
        self.cluster.matvec(hv, clusters);
        log_softmax(&mut head);
        head
    }

    /// Log-probabilities (natural log) of the given word ids as the next word, or `None` before
    /// any word (feed the sentence start, [`NeuralLm::bos`], first) or for another model's state.
    pub fn log_probs_of(&self, st: &mut NeuralState, ids: &[u32]) -> Option<Vec<f32>> {
        if !st.has_hidden || !self.owns(st) {
            return None;
        }
        if st.head.is_empty() {
            st.head = self.head(&st.hidden);
        }
        let head = std::mem::take(&mut st.head);
        let n0 = self.edges[1];
        let nb = self.edges.len() - 1;
        if st.lse_tail.is_empty() {
            st.lse_tail = vec![None; nb];
        }
        // Per tail band: the projected hidden state once per call, the band's normalizer once per
        // context (cached in the state), and one row dot product per candidate.
        let mut z: Vec<Option<Vec<f32>>> = vec![None; nb];
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            let id = (id as usize).min(self.vocab_size - 1);
            let band = self.band_of(id);
            if band == 0 {
                out.push(head[id]);
                continue;
            }
            if st.lse_tail[band].is_none() {
                st.lse_tail[band] = Some(log_sum_exp(&self.band_logits(band, &st.hidden)));
            }
            let zb = z[band].get_or_insert_with(|| {
                let mut v = vec![0.0; self.proj[band].rows];
                self.proj[band].matvec(&st.hidden, &mut v);
                v
            });
            let e = &self.emb[band];
            let row = id - self.edges[band];
            let logit = e.row_dot(row, zb);
            out.push(head[n0 + band - 1] + logit - st.lse_tail[band].unwrap_or(0.0));
        }
        st.head = head;
        // A score that is not a number is reported as impossible, never as NaN.
        for v in &mut out {
            if v.is_nan() {
                *v = f32::NEG_INFINITY;
            }
        }
        Some(out)
    }

    /// The `k` most likely next words, excluding `<s>` and `<unk>`, with natural-log probabilities,
    /// most likely first (equal probabilities by word id, so the `k` best are always the start of
    /// the `k + 1` best). Empty before any word or for another model's state.
    pub fn top_k(&self, st: &NeuralState, k: usize) -> Vec<(u32, f32)> {
        if !st.has_hidden || !self.owns(st) || k == 0 {
            return Vec::new();
        }
        let head = self.head(&st.hidden);
        self.top_from(&st.hidden, &head, k, &mut |_, _| {})
    }

    /// [`NeuralLm::top_k`], keeping what it computes for the state's context: the head, each
    /// tail band's normalizer (which [`NeuralLm::log_probs_of`] then reuses) and the list, so a
    /// shorter request in the same context is its start. The results are the same bits.
    pub fn top_k_cached(&self, st: &mut NeuralState, k: usize) -> Vec<(u32, f32)> {
        if !st.has_hidden || !self.owns(st) || k == 0 {
            return Vec::new();
        }
        if k <= st.top_asked {
            return st.top[..k.min(st.top.len())].to_vec();
        }
        if st.head.is_empty() {
            st.head = self.head(&st.hidden);
        }
        let nb = self.edges.len() - 1;
        if st.lse_tail.is_empty() {
            st.lse_tail = vec![None; nb];
        }
        let NeuralState {
            hidden,
            head,
            lse_tail,
            ..
        } = st;
        let top = self.top_from(hidden, head, k, &mut |band, lse| {
            lse_tail[band] = Some(lse);
        });
        st.top.clone_from(&top);
        st.top_asked = k;
        top
    }

    /// The `k` best words from the head's log-probabilities; `on_band` receives each tail band's
    /// normalizer as it is computed.
    fn top_from(
        &self,
        hidden: &[f32],
        head: &[f32],
        k: usize,
        on_band: &mut dyn FnMut(usize, f32),
    ) -> Vec<(u32, f32)> {
        let n0 = self.edges[1];
        let (bos, unk) = (self.bos, self.unk);
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let best = |mut v: Vec<(u32, f32)>, k: usize| {
            v.retain(|&(id, l)| id != bos && id != unk && l.is_finite());
            let k = k.min(v.len());
            if k > 0 {
                v.select_nth_unstable_by(k - 1, order);
            }
            v.truncate(k);
            v.sort_by(order);
            v
        };
        let mut top = best((0..n0).map(|i| (i as u32, head[i])).collect(), k);
        // A word in a tail band can score at most its band's own log-probability, so a band
        // whose cluster cannot reach the current k-th best word is skipped without computing it.
        for band in 1..self.edges.len() - 1 {
            let cluster = head[n0 + band - 1];
            if top.len() == k && top.last().is_some_and(|w| w.1 > cluster) {
                continue;
            }
            let mut logits = self.band_logits(band, hidden);
            let lse = log_sum_exp(&logits);
            on_band(band, lse);
            logits.iter_mut().for_each(|v| *v -= lse);
            let lo = self.edges[band];
            top.extend(
                logits
                    .iter()
                    .enumerate()
                    .map(|(j, &l)| ((lo + j) as u32, cluster + l)),
            );
            top = best(top, k);
        }
        top
    }
}

/// The vocabulary sections of the artifact: word offsets, UTF-8 text, and word ids sorted by the
/// bytes of their words, so a lookup is a binary search over the file itself.
#[derive(Clone, Copy)]
struct VocabView<'a> {
    offsets: &'a [u8],
    text: &'a [u8],
    sorted: &'a [u8],
    n: usize,
}

impl<'a> VocabView<'a> {
    fn off(&self, i: usize) -> usize {
        u32::from_le_bytes(self.offsets[4 * i..4 * i + 4].try_into().unwrap()) as usize
    }

    fn word(&self, id: usize) -> &'a str {
        // Every word was checked to be UTF-8 at load.
        str::from_utf8(&self.text[self.off(id)..self.off(id + 1)]).unwrap_or("")
    }

    fn sorted_id(&self, i: usize) -> u32 {
        u32::from_le_bytes(self.sorted[4 * i..4 * i + 4].try_into().unwrap())
    }

    /// Ids whose words start with `p`: the sorted index puts them in one run, found by a binary
    /// search for its first element.
    fn with_prefix(&self, p: &[u8], max: usize) -> Vec<u32> {
        let (mut lo, mut hi) = (0usize, self.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.word(self.sorted_id(mid) as usize).as_bytes() < p {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        (lo..self.n)
            .map(|i| self.sorted_id(i))
            .take_while(|&id| self.word(id as usize).as_bytes().starts_with(p))
            .take(max)
            .collect()
    }

    fn lookup(&self, w: &str) -> Option<u32> {
        let (mut lo, mut hi) = (0usize, self.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let id = self.sorted_id(mid);
            match self.word(id as usize).as_bytes().cmp(w.as_bytes()) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Some(id),
            }
        }
        None
    }
}

/// The words seen so far, with their cached attention keys and values and the hidden vector of
/// every position, so dropping the last words is exact and costs nothing.
pub struct NeuralState {
    tokens: Vec<u32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hidden: Vec<f32>,
    hiddens: Vec<f32>,
    has_hidden: bool,
    // Per-context caches, emptied whenever the hidden vector changes: each tail band's
    // normalizer, the head's log-probabilities, and the longest top list asked for.
    lse_tail: Vec<Option<f32>>,
    head: Vec<f32>,
    top: Vec<(u32, f32)>,
    top_asked: usize,
    /// Contexts the state held before, most recent last.
    kept: Vec<KeptContext>,
    /// Model steps run on this state.
    #[cfg(test)]
    steps: usize,
}

/// How many contexts a state keeps besides its own: a keyboard moves between a few contexts that
/// differ in the last word (the text before the cursor and the alternatives a swipe looks back
/// at), and each costs a model step and the band normalizers to compute again.
const KEPT_CONTEXTS: usize = 4;

/// A kept list longer than this is dropped from a [`KeptContext`] (it is computed again when
/// asked for) so that a large next-word request does not multiply what the state holds.
const KEPT_TOP: usize = 1024;

/// One context's last position (its keys and values in every layer and its hidden vector) and
/// the answers computed for it: everything a state at that context holds that a state at its
/// first `n - 1` ids does not.
struct KeptContext {
    tokens: Vec<u32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hidden: Vec<f32>,
    lse_tail: Vec<Option<f32>>,
    head: Vec<f32>,
    top: Vec<(u32, f32)>,
    top_asked: usize,
}

impl NeuralState {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn forget_context_caches(&mut self) {
        self.lse_tail.clear();
        self.head.clear();
        self.top.clear();
        self.top_asked = 0;
    }

    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// The word ids the state holds, oldest first.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Keep only the first `n` positions. The state is then exactly what feeding those `n` ids
    /// from empty would give (keys, values and the hidden vector of position `n - 1` are kept).
    pub fn truncate(&mut self, n: usize) {
        if n >= self.tokens.len() {
            return;
        }
        self.tokens.truncate(n);
        self.forget_context_caches();
        if n == 0 {
            self.has_hidden = false;
        } else {
            let d = self.hidden.len();
            self.hidden
                .copy_from_slice(&self.hiddens[(n - 1) * d..n * d]);
            self.has_hidden = true;
        }
    }
}

fn rms(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + 1e-6).sqrt();
    for ((o, v), g) in out.iter_mut().zip(x).zip(w) {
        *o = v * r * g;
    }
}

fn rotate(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for j in 0..half {
        let (a, b) = (x[j], x[j + half]);
        x[j] = a * cos[j] - b * sin[j];
        x[j + half] = a * sin[j] + b * cos[j];
    }
}

fn log_sum_exp(z: &[f32]) -> f32 {
    let mx = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // The exponentials a chunk at a time through `expf_each`, summed in order from where
    // `Iterator::sum` starts: the sum of `exp(v - mx)` over `z`, the same bits.
    let mut sum: f32 = std::iter::empty::<f32>().sum();
    let mut e = [0.0f32; 64];
    for chunk in z.chunks(e.len()) {
        let e = &mut e[..chunk.len()];
        for (e, &v) in e.iter_mut().zip(chunk) {
            *e = v - mx;
        }
        crate::math::expf_each(e);
        for &v in e.iter() {
            sum += v;
        }
    }
    mx + sum.libm_ln()
}

fn log_softmax(z: &mut [f32]) {
    let lse = log_sum_exp(z);
    z.iter_mut().for_each(|v| *v -= lse);
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../tests/fixtures/neural/tiny.obnlm");
    const VECTORS: &str = include_str!("../tests/fixtures/neural/tiny-vectors.json");

    fn cases() -> Vec<serde_json::Value> {
        let v: serde_json::Value = serde_json::from_str(VECTORS).unwrap();
        v["cases"].as_array().unwrap().clone()
    }

    fn ids(v: &serde_json::Value) -> Vec<u32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect()
    }

    fn floats(v: &serde_json::Value) -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    /// The short conversion is the full one on every normal half.
    #[test]
    fn normal_halfs_convert_the_short_way_to_the_same_values() {
        for h in 0..=u16::MAX {
            if (1..31).contains(&((h >> 10) & 0x1f)) {
                assert_eq!(
                    normal_f16_to_f32(h).to_bits(),
                    finite_f16_to_f32(h).to_bits(),
                    "{h:#x}"
                );
            }
        }
    }

    /// A half-float matrix times a vector, a block of rows at a time, gives each row the bits of
    /// that row's own product: rows of normal numbers, blocks with zeros and subnormals (of
    /// either sign), and rows past the last whole block.
    #[test]
    fn half_float_blocks_answer_like_single_rows() {
        let cols = 20;
        let rows = 7 * HALF_ROWS + 5;
        let mut seed = 3u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u16
        };
        let mut half = Vec::new();
        for r in 0..rows {
            for _ in 0..cols {
                // A sign, an exponent from 1 to 30 and a mantissa: a normal number.
                let bits = next();
                let mut h = (bits & 0x83ff) | (1 + next() % 30) << 10;
                // Zeros and subnormals in some blocks only.
                if r / HALF_ROWS % 3 == 1 && next() % 7 == 0 {
                    h &= if next() % 2 == 0 { 0x83ff } else { 0x8000 };
                }
                half.extend_from_slice(&h.to_le_bytes());
            }
        }
        let normal = half_blocks(&half, rows, cols).unwrap();
        let m = Q8 {
            rows,
            cols,
            scale: Vec::new(),
            q: &[],
            dense: Vec::new(),
            half: &half,
            tiled: false,
            normal,
        };
        let some_normal = (0..rows / HALF_ROWS).any(|i| m.normal[i / 64] >> (i % 64) & 1 == 1);
        let some_not = (0..rows / HALF_ROWS).any(|i| m.normal[i / 64] >> (i % 64) & 1 == 0);
        assert!(some_normal && some_not);
        let x: Vec<f32> = (0..cols)
            .map(|_| f32::from(next()) / 9000.0 - 3.0)
            .collect();
        let mut out = vec![0.0; rows];
        m.matvec(&x, &mut out);
        for (r, o) in out.iter().enumerate() {
            assert_eq!(o.to_bits(), m.row_dot(r, &x).to_bits(), "row {r}");
        }

        let mut tiled = Vec::with_capacity(half.len());
        let mut blocks = half.chunks_exact(16 * cols);
        for block in &mut blocks {
            for col in 0..cols {
                for row in 0..8 {
                    let at = 2 * (row * cols + col);
                    tiled.extend_from_slice(&block[at..at + 2]);
                }
            }
        }
        tiled.extend_from_slice(blocks.remainder());
        let packed = Q8 {
            half: &tiled,
            tiled: true,
            normal: tiles::validate(&tiled, rows, cols).unwrap(),
            ..m
        };
        let mut actual = vec![0.0; rows];
        packed.matvec(&x, &mut actual);
        for (r, (a, b)) in out.iter().zip(&actual).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "tiled row {r}");
            assert_eq!(a.to_bits(), packed.row_dot(r, &x).to_bits());
            let mut values = vec![0.0; cols];
            packed.row_values(r, &mut values);
            for (c, v) in values.iter().enumerate() {
                let at = 2 * (r * cols + c);
                let h = u16::from_le_bytes([half[at], half[at + 1]]);
                assert_eq!(v.to_bits(), f16_to_f32(h).to_bits());
            }
        }
    }

    /// An infinity or a NaN anywhere in a half-float tensor fails its check, in a whole block
    /// and in the rows past the last one.
    #[test]
    fn half_blocks_refuse_infinities_and_nans() {
        let (rows, cols) = (2 * HALF_ROWS + 3, 5);
        let one = 0x3c00u16.to_le_bytes();
        let ones: Vec<u8> = one.repeat(rows * cols);
        assert_eq!(half_blocks(&ones, rows, cols), Some(vec![0b11]));
        for at in [0, HALF_ROWS * cols + 2, rows * cols - 1] {
            for bad in [0x7c00u16, 0xfc00, 0x7e00, 0x7c01] {
                let mut half = ones.clone();
                half[2 * at..2 * at + 2].copy_from_slice(&bad.to_le_bytes());
                assert_eq!(half_blocks(&half, rows, cols), None, "{bad:#x} at {at}");
            }
        }
        // A zero clears its block's bit only.
        let mut half = ones.clone();
        half[2 * (HALF_ROWS * cols + 1) + 1] = 0x80;
        half[2 * (HALF_ROWS * cols + 1)] = 0;
        assert_eq!(half_blocks(&half, rows, cols), Some(vec![0b01]));
    }

    #[test]
    fn half_floats_decode() {
        for (h, want) in [
            (0x0000u16, 0.0f32),
            (0x3c00, 1.0),
            (0xc000, -2.0),
            (0x3555, 0.333_251_95),
            (0x7bff, 65504.0),
            (0x0001, 5.960_464_5e-8),
            (0x03ff, 6.097_555e-5),
        ] {
            assert_eq!(f16_to_f32(h), want, "half {h:#06x}");
        }
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7e00).is_nan());
        // The branchless form gives the same bits for every finite half.
        for h in 0..=u16::MAX {
            if h & 0x7c00 != 0x7c00 {
                assert_eq!(
                    finite_f16_to_f32(h).to_bits(),
                    f16_to_f32(h).to_bits(),
                    "{h:#06x}"
                );
            }
        }
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        assert_eq!(
            NeuralLm::from_bytes(b"not a model").err(),
            Some(NeuralLoadError::InvalidMagic)
        );
        assert!(NeuralLm::from_bytes(&FIXTURE[..200]).is_err());
    }

    #[test]
    fn matches_reference_outputs() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        for case in cases() {
            let mut st = lm.new_state();
            for id in ids(&case["ids"]) {
                lm.push(&mut st, id);
            }
            let probe = ids(&case["probe_ids"]);
            let got = lm.log_probs_of(&mut st, &probe).unwrap();
            for (g, want) in got.iter().zip(floats(&case["probe_lp"])) {
                assert!(
                    (g - want).abs() < 2e-3,
                    "probe log-prob {g} vs reference {want}"
                );
            }
            let top: Vec<u32> = lm.top_k(&st, 5).iter().map(|t| t.0).collect();
            let want_top: Vec<u32> = ids(&case["top_ids"])
                .into_iter()
                .filter(|&i| i != lm.bos && i != lm.unk)
                .take(5)
                .collect();
            assert_eq!(
                top,
                want_top,
                "top-5 next words differ for a context of {} words",
                st.len()
            );
        }
    }

    #[test]
    fn distribution_sums_to_one() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let mut st = lm.new_state();
        lm.push(&mut st, lm.bos);
        let all: Vec<u32> = (0..lm.vocab_size as u32).collect();
        let total: f32 = lm
            .log_probs_of(&mut st, &all)
            .unwrap()
            .iter()
            .map(|l| l.libm_exp())
            .sum();
        assert!((total - 1.0).abs() < 1e-3, "probabilities sum to {total}");
    }

    /// Speed on a real model kept outside the repository:
    /// `OBADH_NEURAL_MODEL=/path/model.obnlm cargo test --release --lib neural::tests::speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn speed() {
        let path = std::env::var("OBADH_NEURAL_MODEL").expect("set OBADH_NEURAL_MODEL");
        let bytes = std::fs::read(path).unwrap();
        let t = std::time::Instant::now();
        let lm = NeuralLm::from_bytes(&bytes).unwrap();
        println!(
            "load {:.1} ms, vocab {}, {} layers",
            t.elapsed().as_secs_f64() * 1e3,
            lm.vocab_size,
            lm.layers_n
        );
        let words = ["আমি", "আজ", "বাসায়", "ফিরে", "তোমাকে", "ফোন", "করব"];
        let mut st = lm.new_state();
        lm.push(&mut st, lm.bos);
        let (mut push_t, mut score_t, mut top_t) = (0.0, 0.0, 0.0);
        for w in words {
            let cands: Vec<u32> = ["করব", "করবো", "কোরবো", "কোর্বো", "করবু"]
                .iter()
                .map(|c| lm.id(c))
                .collect();
            let t = std::time::Instant::now();
            let lp = lm.log_probs_of(&mut st, &cands).unwrap();
            score_t += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let top = lm.top_k(&st, 3);
            top_t += t.elapsed().as_secs_f64();
            println!(
                "after {:>2} words: next {:?}  score(করব) {:.2}",
                st.len(),
                top.iter()
                    .map(|x| lm.word(x.0).unwrap())
                    .collect::<Vec<_>>(),
                lp[0]
            );
            let t = std::time::Instant::now();
            lm.push(&mut st, lm.id(w));
            push_t += t.elapsed().as_secs_f64();
        }
        let n = words.len() as f64;
        println!(
            "per word: add word {:.2} ms, score 5 candidates {:.2} ms, top-3 next words {:.2} ms",
            push_t / n * 1e3,
            score_t / n * 1e3,
            top_t / n * 1e3
        );
    }

    /// Files found by the fuzzer: each must be refused, or load and give finite (or impossible)
    /// scores without panicking.
    #[test]
    fn fuzz_regressions_stay_fixed() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/neural/fuzz-regressions"
        );
        let mut seen = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let bytes = std::fs::read(entry.unwrap().path()).unwrap();
            seen += 1;
            let Ok(lm) = NeuralLm::from_bytes(&bytes) else {
                continue;
            };
            let mut st = lm.new_state();
            for id in [lm.bos, 0, 1, u32::MAX] {
                lm.push(&mut st, id);
                let lp = lm.log_probs_of(&mut st, &[0, 1, lm.unk]).unwrap();
                assert!(lp.iter().all(|l| !l.is_nan() && *l <= 1e-3));
                assert!(lm.top_k(&st, 4).iter().all(|w| w.1.is_finite()));
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn prefix_search_finds_exactly_the_matching_words() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        for prefix in ["শব্দ১", "শব্দ২৯", "শ", "শব্দ২৯৭", "শব্দ২৯৮", "x", ""]
        {
            let got: Vec<&str> = lm
                .ids_with_prefix(prefix, 1000)
                .iter()
                .map(|&i| lm.word(i).unwrap())
                .collect();
            let mut want: Vec<&str> = (0..lm.vocab_size as u32)
                .map(|i| lm.word(i).unwrap())
                .filter(|w| !prefix.is_empty() && w.starts_with(prefix))
                .collect();
            want.sort();
            assert_eq!(got, want, "prefix {prefix:?}");
        }
        assert_eq!(lm.ids_with_prefix("শ", 3).len(), 3);
    }

    #[test]
    fn truncation_equals_a_fresh_state() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let ids = [lm.bos, 5, 9, 33, 120, 250, 7];
        let probe: Vec<u32> = (0..lm.vocab_size as u32).collect();
        let mut long = lm.new_state();
        for &id in &ids {
            lm.push(&mut long, id);
        }
        for n in (1..ids.len()).rev() {
            long.truncate(n);
            let mut fresh = lm.new_state();
            for &id in &ids[..n] {
                lm.push(&mut fresh, id);
            }
            let a = lm.log_probs_of(&mut long, &probe).unwrap();
            let b = lm.log_probs_of(&mut fresh, &probe).unwrap();
            assert!(
                a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "after truncating to {n}"
            );
            // And growing again from the truncated state is also identical.
            lm.push(&mut long, 77);
            lm.push(&mut fresh, 77);
            let a = lm.log_probs_of(&mut long, &probe).unwrap();
            let b = lm.log_probs_of(&mut fresh, &probe).unwrap();
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
            long.truncate(n);
        }
        long.truncate(0);
        assert!(lm.top_k(&long, 3).is_empty());
    }

    #[test]
    fn long_input_slides_the_window() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let mut st = lm.new_state();
        for i in 0..(3 * lm.ctx as u32) {
            lm.push(&mut st, 2 + i % 50);
        }
        assert!(st.len() <= lm.ctx);
        assert_eq!(lm.top_k(&st, 3).len(), 3);
    }

    /// The per-context caches give the same bits as computing from scratch, in any order of
    /// questions, and a shorter top list is the start of a longer one.
    #[test]
    fn context_caches_change_no_result() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let ids: Vec<u32> = (0..lm.vocab_size as u32).collect();
        for words in [vec![lm.bos], vec![lm.bos, 5, 9], vec![lm.bos, 3, 3, 7, 2]] {
            let fresh = || {
                let mut st = lm.new_state();
                for &w in &words {
                    lm.push(&mut st, w);
                }
                st
            };
            let reference_lp = lm.log_probs_of(&mut fresh(), &ids).unwrap();
            let reference_top = lm.top_k(&fresh(), lm.vocab_size);
            for k in [1, 3, 7, lm.vocab_size] {
                assert_eq!(
                    lm.top_k(&fresh(), k),
                    reference_top[..k.min(reference_top.len())]
                );
            }
            // Questions in different orders on one state.
            let mut st = fresh();
            assert_eq!(lm.top_k_cached(&mut st, 3), reference_top[..3]);
            assert_eq!(lm.log_probs_of(&mut st, &ids).unwrap(), reference_lp);
            assert_eq!(lm.top_k_cached(&mut st, 2), reference_top[..2]);
            assert_eq!(lm.top_k_cached(&mut st, 6), reference_top[..6]);
            let mut st = fresh();
            assert_eq!(
                lm.log_probs_of(&mut st, &ids[..4]).unwrap(),
                reference_lp[..4]
            );
            assert_eq!(lm.top_k_cached(&mut st, 5), reference_top[..5]);
            assert_eq!(lm.log_probs_of(&mut st, &ids).unwrap(), reference_lp);
            // A new word forgets them.
            lm.push(&mut st, 4);
            let mut again = fresh();
            lm.push(&mut again, 4);
            assert_eq!(lm.top_k_cached(&mut st, 4), lm.top_k(&again, 4));
            assert_eq!(
                lm.log_probs_of(&mut st, &ids).unwrap(),
                lm.log_probs_of(&mut again, &ids).unwrap()
            );
            // And so does going back.
            st.truncate(words.len());
            assert_eq!(lm.top_k_cached(&mut st, 3), reference_top[..3]);
            assert_eq!(lm.log_probs_of(&mut st, &ids).unwrap(), reference_lp);
        }
    }

    /// A state that has left as many contexts as it keeps, and one more, comes back to the
    /// oldest of them without a step: the context it goes to is kept past the one it leaves.
    #[test]
    fn the_context_a_state_goes_back_to_outlasts_the_one_it_leaves() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let mut st = lm.new_state();
        let context = |last: u32| vec![lm.bos, 2, last];
        // A, B, C, D, E: the same first words and another last word each.
        let contexts: Vec<Vec<u32>> = (0..=KEPT_CONTEXTS as u32).map(|i| context(3 + i)).collect();
        for c in &contexts {
            lm.sync(&mut st, c);
            lm.log_probs_of(&mut st, &[1]).unwrap();
        }
        assert_eq!(st.kept.len(), KEPT_CONTEXTS);
        let steps = st.steps;
        lm.sync(&mut st, &contexts[0]);
        assert_eq!(st.tokens(), &contexts[0][..]);
        assert_eq!(st.steps, steps, "going back to A ran a step");
        let mut fresh = lm.new_state();
        for &id in &contexts[0] {
            lm.push(&mut fresh, id);
        }
        let ids: Vec<u32> = (0..lm.vocab_size as u32).collect();
        let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(lm.log_probs_of(&mut st, &ids).unwrap()),
            bits(lm.log_probs_of(&mut fresh, &ids).unwrap())
        );
    }

    /// A state moved between contexts by `sync` (words replaced, added and dropped, back and
    /// forth past what it keeps) answers every question with the bits of a state fed its
    /// context from empty, with its answers asked in any order and only some of them asked.
    #[test]
    fn kept_contexts_answer_like_fresh_states() {
        let lm = NeuralLm::from_bytes(FIXTURE).unwrap();
        let ids: Vec<u32> = (0..lm.vocab_size as u32).collect();
        let mut st = lm.new_state();
        let mut seed = 7u64;
        let mut next = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let mut want = vec![lm.bos];
        let mut restored = 0;
        for step in 0..400 {
            match next(6) {
                // Another last word, as a swipe's alternatives are.
                0 | 1 if want.len() > 1 => {
                    let n = want.len();
                    want[n - 1] = 2 + next(6) as u32;
                }
                2 | 3 if want.len() < lm.ctx => want.push(2 + next(6) as u32),
                4 if want.len() > 1 => {
                    want.pop();
                }
                _ => want.truncate(1 + next(want.len())),
            }
            let was_kept = st.tokens() != &want[..] && st.kept.iter().any(|c| c.tokens == want);
            lm.sync(&mut st, &want);
            assert_eq!(st.tokens(), &want[..]);
            // A kept context is restored, not computed again.
            assert!(!st.kept.iter().any(|c| c.tokens == want));
            restored += usize::from(was_kept);
            let mut fresh = lm.new_state();
            for &id in &want {
                lm.push(&mut fresh, id);
            }
            let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            // Some questions, so that a context is left with some of its answers computed.
            for _ in 0..next(3) {
                if next(2) == 0 {
                    let k = [1, 2, 3, 4, 5, 8, 1 + next(lm.vocab_size)][next(7)];
                    assert_eq!(
                        lm.top_k_cached(&mut st, k),
                        lm.top_k(&fresh, k),
                        "step {step}"
                    );
                } else {
                    let from = next(ids.len());
                    let some = &ids[from..from + next(ids.len() - from) + 1];
                    assert_eq!(
                        bits(lm.log_probs_of(&mut st, some).unwrap()),
                        bits(lm.log_probs_of(&mut fresh, some).unwrap()),
                        "step {step}: {want:?}"
                    );
                }
            }
        }
        assert!(st.kept.len() <= KEPT_CONTEXTS);
        assert!(restored > 50, "{restored} contexts restored");
    }
}
