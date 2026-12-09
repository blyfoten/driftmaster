//! Feed-forward compressor in the shape of Web Audio's DynamicsCompressorNode,
//! WITHOUT its hidden automatic makeup gain.
//!
//! The original divided that makeup back out of every compressor it used
//! (`compressorMakeupDb`), so the net behaviour it was tuned for is "unity below
//! threshold" — which is simply what a compressor with no makeup does.
//!
//! Knee: Web Audio's knee is the range ABOVE the threshold over which the curve
//! bends, so this is a centred soft knee at `threshold + knee/2`. Detection is
//! peak, linked across channels (the browser takes the max over channels).

use crate::util::{clamp, fast_exp2, fast_log2};

#[derive(Clone, Debug)]
pub struct Compressor {
    pub threshold: f64,
    pub ratio: f64,
    pub knee: f64,
    att: f64,
    rel: f64,
    /// Smoothed gain reduction, dB (≤ 0).
    env: f64,
}

impl Compressor {
    pub fn new(sr: f64, threshold: f64, ratio: f64, knee: f64, attack: f64, release: f64) -> Self {
        Compressor {
            threshold,
            ratio: ratio.max(1.0),
            knee: knee.max(0.0),
            att: 1.0 - (-1.0 / (attack.max(1e-4) * sr)).exp(),
            rel: 1.0 - (-1.0 / (release.max(1e-3) * sr)).exp(),
            env: 0.0,
        }
    }

    /// Static curve: gain change in dB for an input level in dB.
    #[inline(always)]
    pub fn curve_db(&self, x: f64) -> f64 {
        let w = self.knee;
        let t = self.threshold + 0.5 * w;
        let slope = 1.0 / self.ratio - 1.0;
        let over = x - t;
        if 2.0 * over < -w {
            0.0
        } else if w > 0.0 && 2.0 * over.abs() <= w {
            let d = over + 0.5 * w;
            slope * d * d / (2.0 * w)
        } else {
            slope * over
        }
    }

    /// Feed the detector one (linked) peak level; returns the linear gain.
    #[inline(always)]
    pub fn process(&mut self, peak: f64) -> f64 {
        // Below -100 dBFS nothing can be over any threshold we use.
        let target = if peak > 1e-5 {
            self.curve_db(6.020_599_913 * fast_log2(peak))
        } else {
            0.0
        };
        let k = if target < self.env { self.att } else { self.rel };
        self.env += (target - self.env) * k;
        if self.env > -1e-6 {
            1.0
        } else {
            fast_exp2(self.env * 0.166_096_404_7)
        }
    }

    /// Current reduction in dB (≤ 0), for meters.
    pub fn reduction(&self) -> f64 {
        clamp(self.env, -100.0, 0.0)
    }
}
