//! The query side of RaBitQ: preparing a query so it can be compared against
//! millions of 1-bit codes using only integer bit operations.
//!
//! ```text
//!   q_r ──(subtract c, normalize)─────────▶ q              unit vector
//!   q   ──(same rotation R as the data)───▶ q' = R·q       D floats
//!   q'  ──(B_q-bit scalar quantization)───▶ q̄_u ∈ {0..2^B_q−1}^D
//!   q̄_u ──(split into bit planes)─────────▶ B_q bit vectors of length D
//! ```
//!
//! ## Why quantize the query at all?
//!
//! The estimator needs `⟨x̄, q'⟩` where `x̄` has entries `±1/√D`. With a float
//! `q'` that's D multiply-adds. With an *integer* query we can use
//! popcount instead (see [`crate::estimator`]). The query is quantized
//! **once** and then compared against every code, so this costs almost nothing.
//!
//! ## Scalar quantization with B_q bits (paper default: B_q = 4)
//!
//! Let `v_l = min_i q'_i`, `v_r = max_i q'_i`, `Δ = (v_r − v_l) / (2^B_q − 1)`.
//! Each coordinate becomes an integer level `q̄_u[i]` with
//! `q'_i ≈ v_l + Δ · q̄_u[i]`.
//!
//! ## Randomized rounding
//!
//! Rather than rounding to the nearest level, we round **up with probability
//! equal to the fractional part**: `q̄_u[i] = ⌊(q'_i − v_l)/Δ + u_i⌋` with
//! `u_i ~ Uniform[0,1)`. Then `E[v_l + Δ·q̄_u[i]] = q'_i` exactly, so the query
//! quantization adds noise but **no bias**, and the estimator stays unbiased.
//! The paper shows `B_q = 4` makes this extra noise negligible next to the
//! 1-bit data quantization error (Lesson 5 checks this).
//!
//! ## Bit planes
//!
//! A 4-bit integer is `b0 + 2·b1 + 4·b2 + 8·b3`. Plane `j` collects bit `j` of
//! every coordinate into one packed D-bit vector. Then for a 0/1 vector `x_b`:
//!
//! ```text
//!   ⟨x_b, q̄_u⟩ = Σ_j 2^j · popcount(x_b AND plane_j)
//! ```

use crate::bits::{num_words, set};
use crate::quantizer::RaBitQ;
use crate::rng::Rng;

/// A query ready to be compared against [`crate::Code`]s.
pub struct QuantizedQuery {
    /// `‖q_r − c‖`.
    pub norm: f32,
    /// `q' = R·q` in full precision. Kept so lessons can compare against it;
    /// the fast estimator does not read it.
    pub rotated: Vec<f32>,
    /// Bits per query coordinate, `B_q`.
    pub bq: u32,
    /// `v_l`: the value that level 0 stands for.
    pub lower: f32,
    /// `Δ`: the gap between neighboring levels.
    pub delta: f32,
    /// `q̄_u[i]`: the integer level of each coordinate (for the lessons).
    pub levels: Vec<u8>,
    /// `planes[j]` = bit `j` of every `q̄_u[i]`, packed. Used by the estimator.
    pub planes: Vec<Vec<u64>>,
    /// `Σ_i q̄_u[i]`. A per-query constant the estimator needs.
    pub sum_levels: u32,
}

impl QuantizedQuery {
    /// `q̄ = v_l + Δ·q̄_u`: the float vector the integer levels stand for.
    pub fn dequantized(&self) -> Vec<f32> {
        self.levels.iter().map(|&l| self.lower + self.delta * l as f32).collect()
    }
}

impl RaBitQ {
    /// Normalize, rotate, and quantize a query to `bq` bits per coordinate.
    pub fn quantize_query(&self, q_r: &[f32], bq: u32, rng: &mut Rng) -> QuantizedQuery {
        assert!((1..=8).contains(&bq), "B_q must be between 1 and 8");
        let (unit, norm) = self.normalize(q_r);
        let rotated = self.rotate(&unit);

        let lower = rotated.iter().copied().fold(f32::INFINITY, f32::min);
        let upper = rotated.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let max_level = (1u32 << bq) - 1;
        let delta = (upper - lower) / max_level as f32;

        let levels: Vec<u8> = rotated
            .iter()
            .map(|&x| {
                if delta == 0.0 {
                    return 0; // all coordinates equal (e.g. q == centroid)
                }
                let u = rng.uniform() as f32; // randomized rounding
                ((x - lower) / delta + u).floor().clamp(0.0, max_level as f32) as u8
            })
            .collect();

        let d = self.padded_dim();
        let mut planes = vec![vec![0u64; num_words(d)]; bq as usize];
        for (i, &level) in levels.iter().enumerate() {
            for (j, plane) in planes.iter_mut().enumerate() {
                if (level >> j) & 1 == 1 {
                    set(plane, i);
                }
            }
        }

        let sum_levels = levels.iter().map(|&l| l as u32).sum();
        QuantizedQuery { norm, rotated, bq, lower, delta, levels, planes, sum_levels }
    }
}
