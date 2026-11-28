//! A flat (brute-force-over-codes) k-NN index built on RaBitQ.
//!
//! Two ways to search:
//!
//! * [`FlatIndex::search_estimated`]: rank every vector by its *estimated*
//!   distance and return the top k. Fast, but estimation noise means some true
//!   neighbors get pushed out.
//!
//! * [`FlatIndex::search_reranked`]: use the **error bound** to decide which
//!   vectors might still be in the top k, and compute exact distances only for
//!   those. This is how RaBitQ gets near-perfect recall while touching the
//!   full-precision vectors for only a small fraction of the dataset.
//!
//! Real systems put RaBitQ inside an IVF index (cluster the data, use each
//! cluster's centroid as `c`, scan only a few clusters). The quantizer and
//! estimator are the same as here. See [`crate::ivf`] and Lesson 7.

use crate::linalg::{l2_sq, mean};
use crate::quantizer::{Code, RaBitQ};
use crate::rng::Rng;

/// Bits per query coordinate used for searching (paper default).
pub const QUERY_BITS: u32 = 4;

#[derive(Clone, Copy, Debug)]
pub struct Neighbor {
    pub id: usize,
    pub dist_sq: f32,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct SearchStats {
    /// How many RaBitQ codes were compared against the query.
    pub codes_scanned: usize,
    /// How many full-precision distances we had to compute.
    pub exact_distances: usize,
}

pub struct FlatIndex {
    pub quantizer: RaBitQ,
    pub codes: Vec<Code>,
    /// Full-precision vectors, used only for re-ranking. In a real system
    /// these often live on disk or in slower memory.
    pub raw: Vec<Vec<f32>>,
}

impl FlatIndex {
    /// Build an index using the dataset mean as the centroid.
    pub fn build(raw: Vec<Vec<f32>>, seed: u64) -> Self {
        let centroid = mean(&raw);
        let quantizer = RaBitQ::new(raw[0].len(), centroid, seed);
        Self::build_with(quantizer, raw)
    }

    pub fn build_with(quantizer: RaBitQ, raw: Vec<Vec<f32>>) -> Self {
        let codes = raw.iter().map(|v| quantizer.encode(v)).collect();
        Self { quantizer, codes, raw }
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// Top-k by estimated distance only. No full-precision vectors touched.
    pub fn search_estimated(&self, q: &[f32], k: usize, rng: &mut Rng) -> Vec<Neighbor> {
        let qq = self.quantizer.quantize_query(q, QUERY_BITS, rng);
        let mut all: Vec<Neighbor> = self
            .codes
            .iter()
            .enumerate()
            .map(|(id, c)| Neighbor { id, dist_sq: self.quantizer.estimate(c, &qq).dist_sq })
            .collect();
        all.sort_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));
        all.truncate(k);
        all
    }

    /// Top-k using error-bound-driven re-ranking.
    ///
    /// 1. Estimate every vector's distance **lower bound** from its code.
    /// 2. Visit vectors in increasing order of lower bound. Keep the best k
    ///    *exact* distances seen so far. Call the worst of them `τ`.
    /// 3. If a vector's lower bound is ≥ τ it can't beat what we have (with
    ///    high probability). Since we visit in lower-bound order, nothing after
    ///    it can either, so **stop**.
    pub fn search_reranked(
        &self,
        q: &[f32],
        k: usize,
        rng: &mut Rng,
    ) -> (Vec<Neighbor>, SearchStats) {
        let qq = self.quantizer.quantize_query(q, QUERY_BITS, rng);
        let candidates: Vec<(usize, f32)> = self
            .codes
            .iter()
            .enumerate()
            .map(|(id, c)| (id, self.quantizer.estimate(c, &qq).dist_sq_lower_bound))
            .collect();
        let mut stats = SearchStats { codes_scanned: candidates.len(), ..Default::default() };
        let top = rerank_by_lower_bound(candidates, &self.raw, q, k, &mut stats);
        (top, stats)
    }
}

/// The re-ranking loop, shared by [`FlatIndex`] and [`crate::ivf::IvfIndex`].
///
/// `candidates` are `(id, distance lower bound)` pairs. Visit them in order of
/// lower bound, computing exact distances, and stop once the next lower bound
/// can't beat the current k-th best exact distance.
pub fn rerank_by_lower_bound(
    mut candidates: Vec<(usize, f32)>,
    raw: &[Vec<f32>],
    q: &[f32],
    k: usize,
    stats: &mut SearchStats,
) -> Vec<Neighbor> {
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut top: Vec<Neighbor> = Vec::with_capacity(k + 1); // sorted ascending
    for (id, lower_bound) in candidates {
        if top.len() == k && lower_bound >= top[k - 1].dist_sq {
            break; // every remaining candidate has an even larger lower bound
        }
        stats.exact_distances += 1;
        insert_top_k(&mut top, Neighbor { id, dist_sq: l2_sq(&raw[id], q) }, k);
    }
    top
}

/// Keep `top` sorted ascending and at most `k` long.
pub fn insert_top_k(top: &mut Vec<Neighbor>, n: Neighbor, k: usize) {
    let pos = top.partition_point(|x| x.dist_sq <= n.dist_sq);
    if pos < k {
        top.insert(pos, n);
        top.truncate(k);
    }
}

/// Exact top-k by scanning every full-precision vector: the ground truth.
pub fn brute_force(raw: &[Vec<f32>], q: &[f32], k: usize) -> Vec<Neighbor> {
    let mut top = Vec::with_capacity(k + 1);
    for (id, v) in raw.iter().enumerate() {
        insert_top_k(&mut top, Neighbor { id, dist_sq: l2_sq(v, q) }, k);
    }
    top
}

/// Fraction of the true neighbors that were found.
pub fn recall(found: &[Neighbor], truth: &[Neighbor]) -> f32 {
    let hits = truth.iter().filter(|t| found.iter().any(|f| f.id == t.id)).count();
    hits as f32 / truth.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ClusteredData;

    #[test]
    fn reranked_search_has_high_recall() {
        let mut rng = Rng::new(11);
        let source = ClusteredData::new(64, 20, &mut rng);
        let data = source.sample_many(3000, &mut rng);
        let index = FlatIndex::build(data.clone(), 12);
        let mut total = 0.0;
        for _ in 0..20 {
            let q = source.sample(&mut rng);
            let truth = brute_force(&data, &q, 10);
            let (found, _) = index.search_reranked(&q, 10, &mut rng);
            total += recall(&found, &truth);
        }
        assert!(total / 20.0 > 0.97, "recall {}", total / 20.0);
    }
}
