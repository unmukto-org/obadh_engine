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

#[cfg(test)]
mod tests {
    use super::Libm;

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
