//! Small numeric helpers shared by every module.

/// Lowest frequency any filter or oscillator is asked to run at, Hz.
pub const F_MIN: f64 = 10.0;
/// Highest, before the per-instance Nyquist guard.
pub const F_MAX: f64 = 20_000.0;

pub const RPM_PER_RADS: f64 = 60.0 / (2.0 * std::f64::consts::PI);
pub const RADS_PER_RPM: f64 = (2.0 * std::f64::consts::PI) / 60.0;

/// NaN-safe clamp: a NaN comes out as `lo` instead of poisoning the graph.
#[inline(always)]
pub fn clamp(v: f64, lo: f64, hi: f64) -> f64 {
    if v >= lo {
        if v > hi {
            hi
        } else {
            v
        }
    } else {
        lo
    }
}

/// Finite-or-fallback.
#[inline(always)]
pub fn fin(v: f64, d: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        d
    }
}

/// The xorshift32 the JS original uses, bit for bit — including its quirk of an
/// ARITHMETIC right shift (JS `>>` on an int32), so a given seed walks the same
/// sequence and a profile keeps the same per-cylinder trims.
#[derive(Clone, Debug)]
pub struct Rng {
    s: u32,
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        Rng { s: if seed == 0 { 1 } else { seed } }
    }

    /// Seed from an integer that may be wider than 32 bits (JS `x >>> 0`).
    pub fn from_u64(seed: u64) -> Self {
        Self::new(seed as u32)
    }

    #[inline(always)]
    pub fn next_u32(&mut self) -> u32 {
        let mut s = self.s;
        s ^= s << 13;
        s ^= ((s as i32) >> 17) as u32;
        s ^= s << 5;
        self.s = s;
        s
    }

    /// Uniform in [0, 1).
    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        self.next_u32() as f64 / 4_294_967_296.0
    }

    /// Uniform in [-1, 1).
    #[inline(always)]
    pub fn bipolar(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }

    /// Irwin-Hall approximation of a unit Gaussian: cheap and bounded (±3σ).
    #[inline(always)]
    pub fn gauss(&mut self) -> f64 {
        (self.next_f64() + self.next_f64() + self.next_f64() + self.next_f64() - 2.0) * 1.732
    }
}

/// `Math.round` for the non-negative values the seeds use.
#[inline]
pub fn js_round(x: f64) -> f64 {
    (x + 0.5).floor()
}

/// `exp(-x)` for small non-negative x, to ~x⁴/24. Used to step per-pulse
/// exponentials sample by sample without calling `exp` for every pulse.
#[inline(always)]
pub fn exp_neg_small(x: f64) -> f64 {
    if x < 0.15 {
        1.0 - x * (1.0 - x * (0.5 - x * (1.0 / 6.0 - x * (1.0 / 24.0))))
    } else {
        (-x).exp()
    }
}

/// dB → linear amplitude.
#[inline]
pub fn db_to_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// log2 for positive normal x, ~1e-6 absolute error. For gain
/// computers, where a libm log per sample per band is most of the cost.
#[inline(always)]
pub fn fast_log2(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000); // [1,2)
    // atanh series: ln m = 2(t + t³/3 + t⁵/5 + t⁷/7 + …), t = (m-1)/(m+1) ≤ 1/3.
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let ln = 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 * (0.2 + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0)))));
    e as f64 + ln * std::f64::consts::LOG2_E
}

/// 2^x, ~2e-5 relative error.
#[inline(always)]
pub fn fast_exp2(x: f64) -> f64 {
    let x = x.clamp(-1000.0, 1000.0);
    let i = x.floor();
    let f = x - i;
    let p = 1.0 + f * (0.693_147_18 + f * (0.240_226_51 + f * (0.055_504_11 + f * (0.009_618_13 + f * 0.001_333_55))));
    p * f64::from_bits(((i as i64 + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fast_log_exp_accuracy() {
        let mut worst_l: f64 = 0.0;
        let mut worst_e: f64 = 0.0;
        let mut x = 1e-5;
        while x < 100.0 {
            worst_l = worst_l.max((fast_log2(x) - x.log2()).abs());
            x *= 1.013;
        }
        let mut y = -20.0;
        while y < 5.0 {
            worst_e = worst_e.max((fast_exp2(y) / y.exp2() - 1.0).abs());
            y += 0.0137;
        }
        assert!(worst_l < 1e-5, "log2 err {worst_l}");
        assert!(worst_e < 1e-4, "exp2 err {worst_e}");
    }
}
