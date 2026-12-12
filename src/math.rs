//! Portable math. Every transcendental function the engine computes comes from the `libm` crate, a
//! Rust port of musl's math library, so every platform computes the same bits from the same
//! inputs: the native apps, the web build and the tools. A platform's own math library rounds some
//! results differently in the last bit, which would make the C ABI and the web build disagree.
//! `sqrt` and the four basic operations are exactly rounded by IEEE 754 everywhere and need no
//! port. `clippy.toml` forbids the platform versions.

pub trait Libm: Sized {
    fn libm_exp(self) -> Self;
    fn libm_exp2(self) -> Self;
    fn libm_ln(self) -> Self;
    fn libm_ln_1p(self) -> Self;
    fn libm_sin(self) -> Self;
    fn libm_cos(self) -> Self;
    fn libm_powf(self, n: Self) -> Self;
}

impl Libm for f32 {
    #[inline]
    fn libm_exp(self) -> f32 {
        libm::expf(self)
    }
    #[inline]
    fn libm_exp2(self) -> f32 {
        libm::exp2f(self)
    }
    #[inline]
    fn libm_ln(self) -> f32 {
        libm::logf(self)
    }
    #[inline]
    fn libm_ln_1p(self) -> f32 {
        libm::log1pf(self)
    }
    #[inline]
    fn libm_sin(self) -> f32 {
        libm::sinf(self)
    }
    #[inline]
    fn libm_cos(self) -> f32 {
        libm::cosf(self)
    }
    #[inline]
    fn libm_powf(self, n: f32) -> f32 {
        libm::powf(self, n)
    }
}

impl Libm for f64 {
    #[inline]
    fn libm_exp(self) -> f64 {
        libm::exp(self)
    }
    #[inline]
    fn libm_exp2(self) -> f64 {
        libm::exp2(self)
    }
    #[inline]
    fn libm_ln(self) -> f64 {
        libm::log(self)
    }
    #[inline]
    fn libm_ln_1p(self) -> f64 {
        libm::log1p(self)
    }
    #[inline]
    fn libm_sin(self) -> f64 {
        libm::sin(self)
    }
    #[inline]
    fn libm_cos(self) -> f64 {
        libm::cos(self)
    }
    #[inline]
    fn libm_powf(self, n: f64) -> f64 {
        libm::pow(self, n)
    }
}

/// Values [`expf_runs`] computes in one pass.
const EXP_LANES: usize = 64;

/// Whether [`expf_each`] runs [`expf_runs`]: on targets whose `f32` arithmetic is IEEE single
/// precision with vector instructions (aarch64, x86_64, and x86 with SSE2). x86 without SSE2
/// computes in x87 registers with excess precision, where `libm::expf`'s rounding differs from
/// the run's; the web build compiles for size without vector instructions.
const EXP_RUNS: bool = cfg!(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "x86", target_feature = "sse2")
));

/// Each value replaced by its `libm::expf`, with the same bits: by [`expf_runs`] where
/// [`EXP_RUNS`] allows it, otherwise value by value.
pub(crate) fn expf_each(v: &mut [f32]) {
    if EXP_RUNS {
        expf_runs(v);
    } else {
        for x in v.iter_mut() {
            *x = libm::expf(*x);
        }
    }
}

/// Each value replaced by its `libm::expf`, a run of values at a time. `libm::expf` (FreeBSD's
/// `expf`) branches on the argument's range; for arguments in the main range
/// (`2^-14 < |x| < 87.33`) this runs its operations on a run of values, choosing each value's
/// branch by selecting rather than by jumping, so the compiler uses vector instructions. Every
/// other value (zero and tiny arguments, overflow, underflow, infinities, NaN) is passed to
/// `libm::expf` itself. The tests compare both on every `f32`.
fn expf_runs(v: &mut [f32]) {
    let mut y = [0.0f32; EXP_LANES];
    let mut main = [0u8; EXP_LANES];
    for chunk in v.chunks_mut(EXP_LANES) {
        let n = chunk.len();
        for ((y, m), &x) in y[..n].iter_mut().zip(&mut main[..n]).zip(chunk.iter()) {
            let (v, in_main) = expf_main(x);
            *y = v;
            *m = u8::from(in_main);
        }
        for ((x, &y), &m) in chunk.iter_mut().zip(&y[..n]).zip(&main[..n]) {
            *x = if m == 1 { y } else { libm::expf(*x) };
        }
    }
}

/// `libm::expf(x)` for `x` in its main range, and whether `x` is in it (when not, the value is
/// not used). The constants and operations are `libm::expf`'s, in its order.
#[inline(always)]
fn expf_main(x: f32) -> (f32, bool) {
    const LN2_HI: f32 = 6.931_457_5e-1;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    const P1: f32 = 1.666_662_5e-1;
    const P2: f32 = -2.766_733_3e-3;
    let hx = x.to_bits() & 0x7fff_ffff;
    let sign = x.to_bits() >> 31;
    let main = (hx < 0x42ae_ac50) & (hx > 0x3900_0000);
    // |x| > 0.5 ln 2: reduced by k ln 2, where above 1.5 ln 2 k is x / ln 2 rounded (0.5 with
    // the sign of x added, then truncated) and below it k is 1 with the sign of x.
    let reduce = hx > 0x3eb1_7218;
    let half = f32::from_bits(0x3f00_0000 | (sign << 31));
    let k = if hx > 0x3f85_1592 {
        (INV_LN2 * x + half) as i32
    } else if reduce {
        1 - 2 * sign as i32
    } else {
        0
    };
    let kf = k as f32;
    let hi = if reduce { x - kf * LN2_HI } else { x };
    let lo = if reduce { kf * LN2_LO } else { 0.0 };
    let x = if reduce { hi - lo } else { x };
    let xx = x * x;
    let c = x - xx * (P1 + xx * P2);
    let y = 1. + (x * c / (2. - c) - lo + hi);
    // `scalbnf(y, k)`: for the k of the main range (|k| <= 126), y times 2^k. Outside it the
    // value is not used, and the wrapping keeps that lane's arithmetic defined.
    let scale = f32::from_bits((0x7f_i32.wrapping_add(k) as u32) << 23);
    (if reduce { y * scale } else { y }, main)
}

#[cfg(test)]
mod tests {
    use super::Libm;

    fn check_expf(xs: &mut [f32], f: fn(&mut [f32])) {
        let want: Vec<u32> = xs.iter().map(|&x| libm::expf(x).to_bits()).collect();
        let inputs = xs.to_vec();
        f(xs);
        for ((x, got), want) in inputs.iter().zip(xs.iter()).zip(want) {
            assert_eq!(got.to_bits(), want, "expf({x:e}) bits {:#x}", x.to_bits());
        }
    }

    /// Every boundary of `libm::expf`'s branches and its neighbours, the special values, a value
    /// whose rounding differs under x87 excess precision, and every 257th `f32`.
    fn expf_inputs() -> Vec<f32> {
        let mut xs = Vec::new();
        for edge in [
            0x42ae_ac50u32,
            0x42b1_7218,
            0x42cf_f1b5,
            0x3f85_1592,
            0x3eb1_7218,
            0x3900_0000,
            0x7f80_0000,
            0,
            1,
        ] {
            for sign in [0, 0x8000_0000] {
                for d in 0..5u32 {
                    xs.push(f32::from_bits(sign | (edge.saturating_sub(2) + d)));
                }
            }
        }
        xs.extend([f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        xs.push(f32::from_bits(0xbfc3_ca8e));
        let mut bits = 0u32;
        while let Some(next) = bits.checked_add(257) {
            xs.push(f32::from_bits(bits));
            bits = next;
        }
        xs
    }

    /// The runs are used only where `f32` arithmetic is IEEE single precision: aarch64, x86_64
    /// and x86 with SSE2, never x86 on the x87 unit or the web build.
    #[test]
    fn expf_runs_only_where_f32_arithmetic_is_single_precision() {
        let single = cfg!(target_arch = "aarch64")
            || cfg!(target_arch = "x86_64")
            || (cfg!(target_arch = "x86") && cfg!(target_feature = "sse2"));
        assert_eq!(super::EXP_RUNS, single);
        if cfg!(target_arch = "wasm32")
            || (cfg!(target_arch = "x86") && !cfg!(target_feature = "sse2"))
        {
            assert!(!super::EXP_RUNS);
        }
    }

    /// `expf_each`, by whichever path the target takes, is `libm::expf`.
    #[test]
    fn expf_each_is_libm_expf() {
        check_expf(&mut expf_inputs(), super::expf_each);
    }

    #[test]
    fn expf_runs_are_libm_expf() {
        if super::EXP_RUNS {
            check_expf(&mut expf_inputs(), super::expf_runs);
        }
    }

    /// Every `f32`, in release builds (`cargo test --release -- --ignored expf_runs`).
    #[test]
    #[ignore]
    fn expf_runs_are_libm_expf_on_every_f32() {
        if !super::EXP_RUNS {
            return;
        }
        for high in 0..=u16::MAX {
            let mut xs: Vec<f32> = (0..=u16::MAX)
                .map(|low| f32::from_bits(u32::from(high) << 16 | u32::from(low)))
                .collect();
            check_expf(&mut xs, super::expf_runs);
        }
    }

    #[test]
    fn the_ports_agree_with_the_platform_within_an_ulp() {
        let ulps = |a: f64, b: f64| (a.to_bits() as i64 - b.to_bits() as i64).abs();
        for x in [-20.5f64, -1.0, -1e-9, 0.0, 0.3, 1.0, 2.25, 10.0, 88.0] {
            #[allow(clippy::disallowed_methods)]
            let (e, l1p) = (x.exp(), x.abs().ln_1p());
            assert!(ulps(x.libm_exp(), e) <= 1, "{x}");
            assert!(ulps(x.abs().libm_ln_1p(), l1p) <= 1, "{x}");
        }
        assert_eq!(0.0f32.libm_exp(), 1.0);
        assert_eq!(1.0f64.libm_ln(), 0.0);
        assert_eq!(2.0f64.libm_powf(10.0), 1024.0);
    }
}
