//! Random numbers, via the `rand` and `rand_distr` crates.
//!
//! RaBitQ uses randomness in two places:
//!
//! 1. the **random orthogonal rotation** applied to every vector (built from
//!    Gaussian samples, see [`crate::linalg::Matrix::random_orthogonal`]), and
//! 2. **randomized rounding** when the query is scalar-quantized
//!    (see [`crate::query`]).
//!
//! [`Rng`] is a thin wrapper around [`rand::rngs::StdRng`], seeded explicitly
//! so every lesson is reproducible. It adds the few vector-shaped helpers the
//! lessons need (`gaussian_vec`, `unit_vec`). `StdRng`'s algorithm can change
//! between `rand` releases, so exact numbers are reproducible for the version
//! pinned in `Cargo.lock`.

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::StandardNormal;

pub struct Rng(StdRng);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(StdRng::seed_from_u64(seed))
    }

    /// Uniform sample in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.0.random()
    }

    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        self.0.random_range(0..n)
    }

    /// Standard normal sample (mean 0, variance 1).
    pub fn gaussian(&mut self) -> f64 {
        self.0.sample(StandardNormal)
    }

    /// A vector of `n` independent standard normal samples.
    pub fn gaussian_vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.0.sample::<f32, _>(StandardNormal)).collect()
    }

    /// A vector drawn uniformly from the unit sphere in `n` dimensions.
    ///
    /// A standard Gaussian vector looks the same in every direction, so
    /// normalizing it gives a uniformly random direction.
    pub fn unit_vec(&mut self, n: usize) -> Vec<f32> {
        crate::linalg::normalized(&self.gaussian_vec(n))
    }
}
