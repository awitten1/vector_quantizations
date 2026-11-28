//! Estimating distances from a [`Code`] and a [`QuantizedQuery`].
//!
//! ## From distance to one inner product (Lesson 1)
//!
//! With `o = (o_r − c)/‖o_r − c‖` and `q = (q_r − c)/‖q_r − c‖`:
//!
//! ```text
//!   ‖o_r − q_r‖² = ‖o_r − c‖² + ‖q_r − c‖² − 2·‖o_r − c‖·‖q_r − c‖·⟨o, q⟩
//! ```
//!
//! Both norms are stored exactly, so only `⟨o, q⟩` needs estimating.
//!
//! ## The estimator (Lesson 3)
//!
//! ```text
//!   ⟨o, q⟩  ≈  ⟨ō, q⟩ / ⟨ō, o⟩
//! ```
//!
//! The obvious estimate `⟨ō, q⟩` (pretend the codeword *is* the vector) is
//! biased. It comes out about 0.8× too small, because `ō` only lines up with
//! `o` to about 0.8. Dividing by the stored `⟨ō, o⟩` fixes that. The paper
//! proves that, over the random rotation, this estimate is **unbiased**.
//!
//! Intuition: split `q` into a part along `o` and a part perpendicular to it,
//! `q = ⟨o,q⟩·o + e`. Then `⟨ō, q⟩ = ⟨o,q⟩·⟨ō,o⟩ + ⟨ō, e⟩`. The first term is
//! what we want, times the known factor `⟨ō,o⟩`. The second term is noise: the
//! random rotation makes `ō`'s leftover direction look random relative to `e`,
//! so `⟨ō,e⟩` averages to zero and is about `1/√D` in size.
//!
//! ## The error bound (Lesson 4)
//!
//! With high probability (paper Theorem 3.2):
//!
//! ```text
//!   | ⟨ō,q⟩/⟨ō,o⟩ − ⟨o,q⟩ |  ≤  √((1 − ⟨ō,o⟩²) / ⟨ō,o⟩²) · ε₀ / √(D − 1)
//! ```
//!
//! The chance of breaking the bound falls off like `exp(−c₀·ε₀²)`. In practice
//! the error is about `bound(ε₀=1) · √(1 − ⟨o,q⟩²) · N(0,1)`, so ε₀ is roughly
//! "how many standard deviations". The paper uses ε₀ = 1.9. That covers ~94% of
//! *unrelated* pairs but nearly all pairs where q is close to o, which are the
//! ones that matter in a search (Lesson 4). The error shrinks like `1/√D`, so
//! more dimensions give better accuracy per bit.
//!
//! ## Computing ⟨x̄, q̄⟩ with bit operations (Lesson 5)
//!
//! In rotated space `⟨ō, q⟩ = ⟨x̄, q'⟩ ≈ ⟨x̄, q̄⟩`. Substitute
//! `x̄_i = (2·x_b[i] − 1)/√D` and `q̄_i = v_l + Δ·q̄_u[i]` and expand:
//!
//! ```text
//!   ⟨x̄, q̄⟩ = (2Δ/√D)·⟨x_b, q̄_u⟩  +  (2·v_l/√D)·Σx_b  −  (Δ/√D)·Σq̄_u  −  √D·v_l
//!             └──── popcounts ───┘    └ per code ─┘      └──── per query ────┘
//! ```
//!
//! Only `⟨x_b, q̄_u⟩` depends on both code and query, and it is
//! `Σ_j 2^j · popcount(x_b AND plane_j)`. For D = 128 and B_q = 4 that is
//! 8 ANDs and 8 popcounts, compared with 128 float multiply-adds.

use crate::bits::and_popcount;
use crate::linalg::dot;
use crate::quantizer::{Code, RaBitQ};
use crate::query::QuantizedQuery;

/// Confidence parameter for the error bound. The paper's choice.
pub const EPSILON_0: f32 = 1.9;

/// Half-width of the confidence interval around the inner-product estimate.
pub fn error_bound(o_dot_obar: f32, padded_dim: usize, epsilon_0: f32) -> f32 {
    let x = o_dot_obar;
    ((1.0 - x * x) / (x * x)).max(0.0).sqrt() * epsilon_0 / ((padded_dim - 1) as f32).sqrt()
}

/// Everything the estimator tells you about one (data, query) pair.
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    /// Estimated `⟨o, q⟩` (unit vectors).
    pub ip: f32,
    /// `⟨o, q⟩` lies within `ip ± ip_error_bound` with high probability.
    pub ip_error_bound: f32,
    /// Estimated `‖o_r − q_r‖²`.
    pub dist_sq: f32,
    /// With high probability `‖o_r − q_r‖² ≥ dist_sq_lower_bound`.
    pub dist_sq_lower_bound: f32,
}

impl RaBitQ {
    /// `⟨x̄, v⟩` for any vector `v` in rotated space, the slow float way.
    /// This is the reference that [`RaBitQ::ip_bitwise`] must match.
    pub fn ip_float(&self, code: &Code, v_rotated: &[f32]) -> f32 {
        dot(&self.decode_rotated(code), v_rotated)
    }

    /// `⟨x̄, q̄⟩` using only AND, popcount, and a few per-code/per-query constants.
    pub fn ip_bitwise(&self, code: &Code, q: &QuantizedQuery) -> f32 {
        // ⟨x_b, q̄_u⟩ = Σ_j 2^j · popcount(x_b AND plane_j)
        let xb_dot_qu: u32 = q
            .planes
            .iter()
            .enumerate()
            .map(|(j, plane)| and_popcount(&code.bits, plane) << j)
            .sum();

        let sqrt_d = (self.padded_dim() as f32).sqrt();
        (2.0 * q.delta / sqrt_d) * xb_dot_qu as f32
            + (2.0 * q.lower / sqrt_d) * code.popcount as f32
            - (q.delta / sqrt_d) * q.sum_levels as f32
            - sqrt_d * q.lower
    }

    /// The full RaBitQ estimate: inner product, distance, and bounds.
    pub fn estimate(&self, code: &Code, q: &QuantizedQuery) -> Estimate {
        let ip = self.ip_bitwise(code, q) / code.o_dot_obar;
        self.finish_estimate(code, q.norm, ip)
    }

    /// Same, but with an unquantized query. Lessons 3–4 use this to look at
    /// the 1-bit data quantization on its own.
    pub fn estimate_float_query(&self, code: &Code, q_rotated: &[f32], q_norm: f32) -> Estimate {
        let ip = self.ip_float(code, q_rotated) / code.o_dot_obar;
        self.finish_estimate(code, q_norm, ip)
    }

    fn finish_estimate(&self, code: &Code, q_norm: f32, ip: f32) -> Estimate {
        let ip_error_bound = error_bound(code.o_dot_obar, self.padded_dim(), EPSILON_0);
        let a = code.norm * code.norm + q_norm * q_norm;
        let b = 2.0 * code.norm * q_norm;
        Estimate {
            ip,
            ip_error_bound,
            dist_sq: a - b * ip,
            // Largest plausible inner product ⇒ smallest plausible distance.
            dist_sq_lower_bound: a - b * (ip + ip_error_bound),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{dot, normalized};
    use crate::rng::Rng;
    use crate::stats::Stats;

    #[test]
    fn bitwise_matches_float_on_dequantized_query() {
        let mut rng = Rng::new(3);
        let quant = RaBitQ::new(128, vec![0.0; 128], 4);
        for _ in 0..50 {
            let code = quant.encode(&rng.gaussian_vec(128));
            let qq = quant.quantize_query(&rng.gaussian_vec(128), 4, &mut rng);
            let fast = quant.ip_bitwise(&code, &qq);
            let slow = quant.ip_float(&code, &qq.dequantized());
            assert!((fast - slow).abs() < 1e-4, "{fast} vs {slow}");
        }
    }

    #[test]
    fn estimator_is_unbiased_and_naive_is_not() {
        let mut rng = Rng::new(5);
        let quant = RaBitQ::new(128, vec![0.0; 128], 6);
        let (mut corrected, mut naive) = (Stats::new(), Stats::new());
        for _ in 0..4000 {
            let o = rng.unit_vec(128);
            let q = normalized(&crate::linalg::lerp(&o, 0.8, &rng.unit_vec(128), 0.6));
            let truth = dot(&o, &q);
            let code = quant.encode(&o);
            let raw = quant.ip_float(&code, &quant.rotate(&q));
            naive.push(raw - truth);
            corrected.push(raw / code.o_dot_obar - truth);
        }
        assert!(corrected.mean().abs() < 4.0 * corrected.std_err());
        assert!(naive.mean() < -0.1); // shrunk toward 0 by ⟨ō,o⟩ ≈ 0.8
    }
}
