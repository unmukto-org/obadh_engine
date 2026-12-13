//! Column-major tiles of eight rows of little-endian binary16 weights.
//!
//! Each SIMD lane accumulates one row in column order, with separate multiply
//! and add operations. Rows after the last tile are stored in row order.

const ROWS: usize = 8;

pub(super) fn index(rows: usize, cols: usize, row: usize, col: usize) -> usize {
    if row / ROWS < rows / ROWS {
        (row / ROWS * cols + col) * ROWS + row % ROWS
    } else {
        row * cols + col
    }
}

/// The hardware conversion can read a tile directly if it has no subnormals.
pub(super) fn validate(half: &[u8], rows: usize, cols: usize) -> Option<Vec<u64>> {
    let tiles = rows / ROWS;
    let mut direct = vec![0u64; tiles.div_ceil(64)];
    for (i, block) in half.chunks(2 * ROWS * cols).enumerate() {
        let mut no_subnormals = true;
        for bytes in block.chunks_exact(2) {
            let magnitude = u16::from_le_bytes([bytes[0], bytes[1]]) & 0x7fff;
            if magnitude >= 0x7c00 {
                return None;
            }
            no_subnormals &= magnitude == 0 || magnitude >= 0x0400;
        }
        if i < tiles && no_subnormals {
            direct[i / 64] |= 1 << (i % 64);
        }
    }
    Some(direct)
}

/// Write complete output tiles and return the number of rows written.
pub(super) fn matvec(half: &[u8], x: &[f32], out: &mut [f32], direct: &[u64]) -> usize {
    #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
    let fp16 = std::arch::is_aarch64_feature_detected!("fp16");

    let tiles = half
        .chunks_exact(2 * ROWS * x.len())
        .zip(out.chunks_exact_mut(ROWS));
    let mut used = 0;
    for (i, (tile, result)) in tiles.enumerate() {
        #[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
        {
            let eligible = direct.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 == 1);
            // SAFETY: the chunks supply a complete tile and eight output slots.
            // All AArch64 builds here have NEON. FP16 is checked at runtime.
            unsafe {
                if fp16 && eligible {
                    arm::fp16(tile, x, result);
                } else {
                    arm::neon(tile, x, result);
                }
            }
        }
        #[cfg(target_arch = "wasm32")]
        wasm::simd(tile, x, result);
        #[cfg(not(any(
            target_arch = "wasm32",
            all(target_arch = "aarch64", target_endian = "little", not(miri))
        )))]
        scalar(tile, x, result);

        let _ = (i, direct);
        used += ROWS;
    }
    used
}

#[cfg(any(
    test,
    not(any(
        target_arch = "wasm32",
        all(target_arch = "aarch64", target_endian = "little", not(miri))
    ))
))]
fn scalar(tile: &[u8], x: &[f32], result: &mut [f32]) {
    let mut sums = [-0.0; ROWS];
    for (column, &v) in tile.chunks_exact(2 * ROWS).zip(x) {
        for (sum, h) in sums.iter_mut().zip(column.chunks_exact(2)) {
            *sum += super::finite_f16_to_f32(u16::from_le_bytes([h[0], h[1]])) * v;
        }
    }
    result.copy_from_slice(&sums);
}

#[cfg(all(target_arch = "aarch64", target_endian = "little", not(miri)))]
mod arm {
    use super::ROWS;
    use core::arch::{aarch64::*, asm};

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn widen(h: uint32x4_t) -> float32x4_t {
        let magnitude = vshlq_n_u32::<13>(vandq_u32(h, vdupq_n_u32(0x7fff)));
        let normal = vaddq_u32(magnitude, vdupq_n_u32(112 << 23));
        let bias = vdupq_n_u32(113 << 23);
        let subnormal = vreinterpretq_u32_f32(vsubq_f32(
            vreinterpretq_f32_u32(vaddq_u32(magnitude, bias)),
            vreinterpretq_f32_u32(bias),
        ));
        let is_subnormal = vceqq_u32(
            vandq_u32(magnitude, vdupq_n_u32(0x0f80_0000)),
            vdupq_n_u32(0),
        );
        let magnitude = vbslq_u32(is_subnormal, subnormal, normal);
        let sign = vshlq_n_u32::<16>(vandq_u32(h, vdupq_n_u32(0x8000)));
        vreinterpretq_f32_u32(vorrq_u32(magnitude, sign))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn neon(tile: &[u8], x: &[f32], result: &mut [f32]) {
        let mut lo = vdupq_n_f32(-0.0);
        let mut hi = lo;
        for (column, &v) in tile.chunks_exact(2 * ROWS).zip(x) {
            // SAFETY: the column is 16 bytes; loading bytes needs no alignment.
            let half = vreinterpretq_u16_u8(unsafe { vld1q_u8(column.as_ptr()) });
            let v = vdupq_n_f32(v);
            // SAFETY: this function requires NEON, and the model was validated as finite.
            let (a, b) = unsafe {
                (
                    vmulq_f32(widen(vmovl_u16(vget_low_u16(half))), v),
                    vmulq_f32(widen(vmovl_u16(vget_high_u16(half))), v),
                )
            };
            lo = vaddq_f32(lo, a);
            hi = vaddq_f32(hi, b);
        }
        // SAFETY: the caller supplies eight output slots.
        unsafe {
            vst1q_f32(result.as_mut_ptr(), lo);
            vst1q_f32(result.as_mut_ptr().add(4), hi);
        }
    }

    #[target_feature(enable = "neon,fp16")]
    pub(super) unsafe fn fp16(tile: &[u8], x: &[f32], result: &mut [f32]) {
        let mut lo = vdupq_n_f32(-0.0);
        let mut hi = lo;
        for (column, &v) in tile.chunks_exact(2 * ROWS).zip(x) {
            // SAFETY: the column is 16 bytes and the caller checked FP16.
            let half = unsafe { vld1q_u8(column.as_ptr()) };
            let a: float32x4_t;
            let b: float32x4_t;
            // SAFETY: the tile contains only finite normals and signed zeros.
            unsafe {
                asm!(
                    "fcvtl {a:v}.4s, {half:v}.4h",
                    "fcvtl2 {b:v}.4s, {half:v}.8h",
                    half = in(vreg) half,
                    a = out(vreg) a,
                    b = out(vreg) b,
                    options(nomem, nostack, preserves_flags)
                );
            }
            let v = vdupq_n_f32(v);
            lo = vaddq_f32(lo, vmulq_f32(a, v));
            hi = vaddq_f32(hi, vmulq_f32(b, v));
        }
        // SAFETY: the caller supplies eight output slots.
        unsafe {
            vst1q_f32(result.as_mut_ptr(), lo);
            vst1q_f32(result.as_mut_ptr().add(4), hi);
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm {
    use super::ROWS;
    use core::arch::wasm32::*;

    #[target_feature(enable = "simd128")]
    fn widen(h: v128) -> v128 {
        let magnitude = u32x4_shl(v128_and(h, u32x4_splat(0x7fff)), 13);
        let normal = i32x4_add(magnitude, u32x4_splat(112 << 23));
        let bias = u32x4_splat(113 << 23);
        let subnormal = f32x4_sub(i32x4_add(magnitude, bias), bias);
        let is_subnormal = i32x4_eq(
            v128_and(magnitude, u32x4_splat(0x0f80_0000)),
            u32x4_splat(0),
        );
        let magnitude = v128_bitselect(subnormal, normal, is_subnormal);
        let sign = u32x4_shl(v128_and(h, u32x4_splat(0x8000)), 16);
        v128_or(magnitude, sign)
    }

    #[target_feature(enable = "simd128")]
    pub(super) fn simd(tile: &[u8], x: &[f32], result: &mut [f32]) {
        let mut lo = f32x4_splat(-0.0);
        let mut hi = lo;
        for (column, &v) in tile.chunks_exact(2 * ROWS).zip(x) {
            // SAFETY: the column is 16 bytes; SIMD loads need no alignment.
            let h = unsafe { v128_load(column.as_ptr().cast()) };
            let v = f32x4_splat(v);
            let a = f32x4_mul(widen(u32x4_extend_low_u16x8(h)), v);
            let b = f32x4_mul(widen(u32x4_extend_high_u16x8(h)), v);
            lo = f32x4_add(lo, a);
            hi = f32x4_add(hi, b);
        }
        // SAFETY: the caller supplies eight output slots.
        unsafe {
            v128_store(result.as_mut_ptr().cast(), lo);
            v128_store(result.as_mut_ptr().add(4).cast(), hi);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_rows_keep_the_scalar_bits() {
        let mut tile = Vec::new();
        for column in 0..20 {
            for lane in 0..ROWS {
                let signed = if lane % 2 == 0 { 0 } else { 0x8000 };
                let value: u16 = signed | if column % 3 == 0 { lane as u16 } else { 0x3555 };
                tile.extend(value.to_le_bytes());
            }
        }
        let x: Vec<_> = (0..20).map(|c| c as f32 / 7.0 - 1.0).collect();
        for tile in [tile, vec![0; 2 * 20 * ROWS]] {
            let flags = validate(&tile, ROWS, x.len()).unwrap();
            let mut expected = [0.0; ROWS];
            let mut actual = expected;
            scalar(&tile, &x, &mut expected);
            assert_eq!(matvec(&tile, &x, &mut actual, &flags), ROWS);
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }

    #[test]
    fn detects_nonfinite_weights_in_the_trailing_rows() {
        let mut weights = vec![0; 2 * (ROWS + 1)];
        assert_eq!(validate(&weights, ROWS + 1, 1), Some(vec![1]));
        weights[2 * ROWS + 1] = 0x7c;
        assert_eq!(validate(&weights, ROWS + 1, 1), None);
    }

    #[test]
    fn widens_every_finite_half_exactly() {
        let values: Vec<u16> = (0..=u16::MAX).filter(|h| h & 0x7c00 != 0x7c00).collect();
        let weights: Vec<u8> = values.iter().flat_map(|h| h.to_le_bytes()).collect();
        let direct = validate(&weights, values.len(), 1).unwrap();
        let expected: Vec<_> = values
            .iter()
            .map(|&h| super::super::f16_to_f32(h).to_bits())
            .collect();
        for flags in [&direct[..], &[]] {
            let mut result = vec![0.0; values.len()];
            assert_eq!(matvec(&weights, &[1.0], &mut result, flags), values.len());
            assert!(result
                .iter()
                .map(|r| r.to_bits())
                .eq(expected.iter().copied()));
        }
    }
}
