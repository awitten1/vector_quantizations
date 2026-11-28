//! Synthetic datasets for the lessons.

use crate::rng::Rng;

/// Gaussian clusters with *anisotropic* scales. Earlier coordinates vary much
/// more than later ones, which is roughly what real embedding datasets look
/// like (a few dominant directions, a long tail). Data like this is where
/// naive per-coordinate binarization does badly and RaBitQ's rotation helps.
pub struct ClusteredData {
    centers: Vec<Vec<f32>>,
    scales: Vec<f32>,
    spread: f32,
}

impl ClusteredData {
    pub fn new(dim: usize, n_clusters: usize, rng: &mut Rng) -> Self {
        let scales: Vec<f32> = (0..dim).map(|i| 1.0 / (1.0 + i as f32 / 8.0)).collect();
        let centers = (0..n_clusters)
            .map(|_| rng.gaussian_vec(dim).iter().zip(&scales).map(|(g, s)| g * s).collect())
            .collect();
        Self { centers, scales, spread: 0.6 }
    }

    pub fn sample(&self, rng: &mut Rng) -> Vec<f32> {
        let c = &self.centers[rng.below(self.centers.len())];
        c.iter()
            .zip(&self.scales)
            .map(|(m, s)| m + self.spread * s * rng.gaussian() as f32)
            .collect()
    }

    pub fn sample_many(&self, n: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
        (0..n).map(|_| self.sample(rng)).collect()
    }
}
