//! A tiny, dependency-free random number generator.
//!
//! RaBitQ uses randomness in two places:
//!
//! 1. the **random orthogonal rotation** applied to every vector (built from
//!    Gaussian samples, see [`crate::linalg::Matrix::random_orthogonal`]), and
//! 2. **randomized rounding** when the query is scalar-quantized
//!    (see [`crate::query`]).
//!
//! We write our own generator (SplitMix64 for bits, Box–Muller for Gaussians)
//! so the crate needs no dependencies and every lesson can be reproduced from
//! its seed. This is not a cryptographic RNG, and it doesn't need to be.

pub struct Rng {
    state: u64,
    /// Box–Muller produces Gaussians in pairs; we keep the second one here.
    spare_gaussian: Option<f64>,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed, spare_gaussian: None }
    }

    /// SplitMix64: a fast, well-mixed 64-bit generator.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        // Use the top 53 bits so every value is exactly representable as f64.
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform integer in `0..n`.
    pub fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }

    /// Standard normal sample (mean 0, variance 1) via the Box–Muller transform.
    pub fn gaussian(&mut self) -> f64 {
        if let Some(z) = self.spare_gaussian.take() {
            return z;
        }
        let u1 = 1.0 - self.uniform(); // in (0, 1], so ln(u1) is finite
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_gaussian = Some(r * theta.sin());
        r * theta.cos()
    }

    /// A vector of `n` independent standard normal samples.
    pub fn gaussian_vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.gaussian() as f32).collect()
    }

    /// A vector drawn uniformly from the unit sphere in `n` dimensions.
    ///
    /// A standard Gaussian vector looks the same in every direction, so
    /// normalizing it gives a uniformly random direction.
    pub fn unit_vec(&mut self, n: usize) -> Vec<f32> {
        crate::linalg::normalized(&self.gaussian_vec(n))
    }
}
