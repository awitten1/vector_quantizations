//! The index side of RaBitQ: turning a data vector into a [`Code`].
//!
//! ```text
//!   o_r ──(subtract centroid c, divide by length)──▶ o      unit vector       (Lesson 1)
//!   o   ──(random rotation R)──────────────────────▶ R·o    still a unit vector (Lesson 2)
//!   R·o ──(keep the sign of each coordinate)───────▶ x_b    D bits              (Lesson 2)
//! ```
//!
//! ## The codebook
//!
//! A quantizer picks, for each vector, the nearest entry of a fixed *codebook*
//! and stores only which entry it picked. RaBitQ's codebook is the corners of a
//! hypercube, scaled so they sit on the unit sphere:
//!
//! ```text
//!   C = { (±1, ±1, …, ±1) / √D }        2^D codewords, each of length 1
//! ```
//!
//! The paper rotates this codebook randomly (`P·C`). Rotating the *codebook* by
//! `P` and rotating the *data* by `Pᵀ` give the same inner products, so we
//! rotate the data and keep the plain hypercube. In this crate `R = Pᵀ`.
//!
//! ## Why "keep the sign" is the best possible quantization
//!
//! For unit vectors, nearest in L2 means largest inner product. With
//! `v = R·o` we want the codeword `x` maximizing `⟨x, v⟩ = Σ_i x_i·v_i`, where
//! each `x_i` is `+1/√D` or `−1/√D`. Each term is maximized on its own by
//! choosing `x_i = sign(v_i)/√D`. So the "nearest of 2^D codewords" search is
//! just reading off D signs, in O(D) time.
//!
//! ## Notation used everywhere in this crate
//!
//! | symbol | meaning |
//! |--------|---------|
//! | `o`    | the normalized data vector, `(o_r − c) / ‖o_r − c‖` |
//! | `x_b`  | the code, D bits; bit `i` = 1 iff `(R·o)_i > 0` |
//! | `x̄`    | the codeword in rotated space, `x̄_i = (2·x_b[i] − 1) / √D` |
//! | `ō`    | the codeword back in original space, `ō = Rᵀ·x̄` (never computed) |
//! | `⟨ō,o⟩`| how well the codeword lines up with the vector, `= ⟨x̄, R·o⟩` |

use crate::bits::{pack_signs, popcount};
use crate::linalg::{Matrix, norm, sub};
use crate::rng::Rng;

/// What RaBitQ stores for one data vector.
#[derive(Clone, Debug)]
pub struct Code {
    /// `x_b`: one bit per (padded) dimension. 1 = positive, 0 = negative.
    pub bits: Vec<u64>,
    /// `‖o_r − c‖`, the distance from the vector to the centroid. Stored as an
    /// exact float so the normalization can be undone (Lesson 1).
    pub norm: f32,
    /// `⟨ō, o⟩`, the cosine between the vector and its codeword. Dividing by
    /// this is what makes the estimator unbiased (Lesson 3). For the random
    /// rotation it is ≈ 0.8 for almost every vector.
    pub o_dot_obar: f32,
    /// Number of 1 bits in `bits`. A per-vector constant that the bitwise
    /// inner-product formula needs (Lesson 5).
    pub popcount: u32,
}

impl Code {
    /// Bytes this code takes: D/8 for the bits, plus three 4-byte scalars.
    pub fn size_bytes(&self) -> usize {
        self.bits.len() * 8 + 3 * 4
    }
}

/// A RaBitQ quantizer: a centroid plus a random rotation, shared by every
/// vector in the index and by every query.
pub struct RaBitQ {
    dim: usize,
    /// The dimension rounded up to a multiple of 64, so codes fill whole `u64`
    /// words. Vectors are zero-padded before rotating. The rotation spreads
    /// them over all `padded_dim` coordinates, so the padding bits are used too.
    padded_dim: usize,
    centroid: Vec<f32>,
    rotation: Matrix,
}

impl RaBitQ {
    /// Quantizer with a uniformly random rotation drawn from `seed`.
    pub fn new(dim: usize, centroid: Vec<f32>, seed: u64) -> Self {
        let padded_dim = dim.div_ceil(64) * 64;
        let mut rng = Rng::new(seed);
        let rotation = Matrix::random_orthogonal(padded_dim, &mut rng);
        Self::with_rotation(dim, centroid, rotation)
    }

    /// Quantizer with a rotation you choose. Pass `Matrix::identity` to see
    /// what goes wrong *without* a random rotation (Lesson 2).
    pub fn with_rotation(dim: usize, centroid: Vec<f32>, rotation: Matrix) -> Self {
        let padded_dim = dim.div_ceil(64) * 64;
        assert_eq!(centroid.len(), dim);
        assert_eq!(rotation.dim(), padded_dim);
        Self { dim, padded_dim, centroid, rotation }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }
    /// `D` in all the formulas: the number of bits per code.
    pub fn padded_dim(&self) -> usize {
        self.padded_dim
    }
    pub fn centroid(&self) -> &[f32] {
        &self.centroid
    }

    /// Step 1: `v ↦ ((v − c) / ‖v − c‖, ‖v − c‖)`.
    pub fn normalize(&self, v: &[f32]) -> (Vec<f32>, f32) {
        let residual = sub(v, &self.centroid);
        let len = norm(&residual);
        let unit = if len > 0.0 { residual.iter().map(|x| x / len).collect() } else { residual };
        (unit, len)
    }

    /// Step 2: zero-pad to `padded_dim` and apply the rotation `R`.
    pub fn rotate(&self, unit: &[f32]) -> Vec<f32> {
        let mut padded = unit.to_vec();
        padded.resize(self.padded_dim, 0.0);
        self.rotation.mul_vec(&padded)
    }

    /// Steps 1–3: encode a data vector.
    pub fn encode(&self, v: &[f32]) -> Code {
        let (unit, len) = self.normalize(v);
        let rotated = self.rotate(&unit);

        // Step 3: keep the signs. That is the nearest codeword (see module docs).
        let bits = pack_signs(&rotated);

        // ⟨ō, o⟩ = ⟨x̄, R·o⟩ = Σ_i sign(r_i)/√D · r_i = Σ_i |r_i| / √D.
        //
        // If v equals the centroid there's no direction to encode. The distance
        // is then just ‖q − c‖ and the inner product gets multiplied by 0
        // anyway, so 1.0 is a harmless placeholder that avoids dividing by 0.
        let o_dot_obar = if len > 0.0 {
            rotated.iter().map(|r| r.abs()).sum::<f32>() / (self.padded_dim as f32).sqrt()
        } else {
            1.0
        };

        Code { popcount: popcount(&bits), bits, norm: len, o_dot_obar }
    }

    /// `x̄ ∈ {±1/√D}^D`, the codeword in rotated space, as floats.
    /// Only the lessons and tests use this: the fast path never builds it.
    pub fn decode_rotated(&self, code: &Code) -> Vec<f32> {
        let s = 1.0 / (self.padded_dim as f32).sqrt();
        (0..self.padded_dim).map(|i| if crate::bits::get(&code.bits, i) { s } else { -s }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dot;

    #[test]
    fn sign_code_is_nearest_codeword_and_o_dot_obar_matches() {
        let mut rng = Rng::new(1);
        let q = RaBitQ::new(100, vec![0.0; 100], 2); // D=100 pads to 128
        assert_eq!(q.padded_dim(), 128);
        let v = rng.gaussian_vec(100);
        let code = q.encode(&v);
        let (unit, _) = q.normalize(&v);
        let rotated = q.rotate(&unit);
        let xbar = q.decode_rotated(&code);
        assert!((dot(&xbar, &rotated) - code.o_dot_obar).abs() < 1e-5);
        // Flipping any single bit makes the codeword worse.
        for i in 0..128 {
            let mut other = xbar.clone();
            other[i] = -other[i];
            assert!(dot(&other, &rotated) <= code.o_dot_obar + 1e-6);
        }
    }
}
