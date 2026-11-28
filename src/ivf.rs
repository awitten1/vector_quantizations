//! IVF + RaBitQ: how RaBitQ is usually deployed.
//!
//! An IVF ("inverted file") index clusters the data with k-means and stores
//! each vector in the list of its nearest centroid. RaBitQ fits in neatly:
//! **each cluster's centroid is the `c` used to normalize its vectors.**
//!
//! This helps in two ways:
//!
//! 1. **Fewer vectors scanned.** A query only scans the `nprobe` clusters whose
//!    centroids are nearest to it.
//! 2. **More accurate estimates.** The distance error is
//!    `2·‖o_r − c‖·‖q_r − c‖ · (inner-product error)`. Vectors are much closer to
//!    their own cluster's centroid than to the global mean, so the same
//!    inner-product error becomes a much smaller distance error.
//!
//! Every cluster shares one random rotation. (A production version would
//! rotate the query once and use `R·(q − c) = R·q − R·c` with `R·c`
//! precomputed per cluster. We call `quantize_query` per cluster to keep the
//! code obvious.)

use crate::linalg::{Matrix, l2_sq, mean};
use crate::quantizer::{Code, RaBitQ};
use crate::rng::Rng;
use crate::search::{Neighbor, QUERY_BITS, SearchStats, rerank_by_lower_bound};

pub struct Cluster {
    pub quantizer: RaBitQ,
    /// Global ids (indices into `IvfIndex::raw`) of the vectors in this cluster.
    pub ids: Vec<usize>,
    pub codes: Vec<Code>,
}

pub struct IvfIndex {
    pub clusters: Vec<Cluster>,
    pub raw: Vec<Vec<f32>>,
}

impl IvfIndex {
    pub fn build(raw: Vec<Vec<f32>>, n_lists: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let dim = raw[0].len();
        let centroids = kmeans(&raw, n_lists, 10, &mut rng);
        let rotation = Matrix::random_orthogonal(dim.div_ceil(64) * 64, &mut rng);

        let mut members: Vec<Vec<usize>> = vec![Vec::new(); centroids.len()];
        for (i, v) in raw.iter().enumerate() {
            members[nearest(&centroids, v)].push(i);
        }

        let clusters = centroids
            .into_iter()
            .zip(members)
            .map(|(centroid, ids)| {
                let quantizer = RaBitQ::with_rotation(dim, centroid, rotation.clone());
                let codes = ids.iter().map(|&i| quantizer.encode(&raw[i])).collect();
                Cluster { quantizer, ids, codes }
            })
            .collect();
        Self { clusters, raw }
    }

    /// Average `‖o_r − c‖` over all vectors, with `c` = each vector's own centroid.
    pub fn mean_residual_norm(&self) -> f32 {
        let total: f32 = self.clusters.iter().flat_map(|c| c.codes.iter().map(|x| x.norm)).sum();
        total / self.raw.len() as f32
    }

    /// Indices of the `nprobe` clusters whose centroids are closest to `q`.
    fn probe(&self, q: &[f32], nprobe: usize) -> Vec<usize> {
        let mut order: Vec<(usize, f32)> = self
            .clusters
            .iter()
            .enumerate()
            .map(|(i, c)| (i, l2_sq(c.quantizer.centroid(), q)))
            .collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        order.into_iter().take(nprobe).map(|(i, _)| i).collect()
    }

    /// Estimate every vector in the probed clusters and return
    /// `(global id, estimate)` pairs.
    fn scan(
        &self,
        q: &[f32],
        nprobe: usize,
        rng: &mut Rng,
    ) -> Vec<(usize, crate::Estimate)> {
        let mut out = Vec::new();
        for ci in self.probe(q, nprobe) {
            let cluster = &self.clusters[ci];
            // The query is normalized against *this* cluster's centroid.
            let qq = cluster.quantizer.quantize_query(q, QUERY_BITS, rng);
            for (&id, code) in cluster.ids.iter().zip(&cluster.codes) {
                out.push((id, cluster.quantizer.estimate(code, &qq)));
            }
        }
        out
    }

    pub fn search_estimated(
        &self,
        q: &[f32],
        k: usize,
        nprobe: usize,
        rng: &mut Rng,
    ) -> (Vec<Neighbor>, SearchStats) {
        let scanned = self.scan(q, nprobe, rng);
        let stats = SearchStats { codes_scanned: scanned.len(), exact_distances: 0 };
        let mut all: Vec<Neighbor> =
            scanned.into_iter().map(|(id, e)| Neighbor { id, dist_sq: e.dist_sq }).collect();
        all.sort_by(|a, b| a.dist_sq.total_cmp(&b.dist_sq));
        all.truncate(k);
        (all, stats)
    }

    pub fn search_reranked(
        &self,
        q: &[f32],
        k: usize,
        nprobe: usize,
        rng: &mut Rng,
    ) -> (Vec<Neighbor>, SearchStats) {
        let scanned = self.scan(q, nprobe, rng);
        let mut stats = SearchStats { codes_scanned: scanned.len(), exact_distances: 0 };
        let candidates = scanned.into_iter().map(|(id, e)| (id, e.dist_sq_lower_bound)).collect();
        let top = rerank_by_lower_bound(candidates, &self.raw, q, k, &mut stats);
        (top, stats)
    }
}

fn nearest(centroids: &[Vec<f32>], v: &[f32]) -> usize {
    (0..centroids.len())
        .min_by(|&a, &b| l2_sq(&centroids[a], v).total_cmp(&l2_sq(&centroids[b], v)))
        .unwrap()
}

/// Plain Lloyd's k-means: start from `k` random data points, then alternate
/// "assign each point to its nearest centroid" and "move each centroid to the
/// mean of its points".
pub fn kmeans(data: &[Vec<f32>], k: usize, iters: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let mut centroids: Vec<Vec<f32>> = (0..k).map(|_| data[rng.below(data.len())].clone()).collect();
    for _ in 0..iters {
        let mut groups: Vec<Vec<Vec<f32>>> = vec![Vec::new(); k];
        for v in data {
            groups[nearest(&centroids, v)].push(v.clone());
        }
        for (c, g) in centroids.iter_mut().zip(&groups) {
            if !g.is_empty() {
                *c = mean(g); // an empty cluster keeps its old centroid
            }
        }
    }
    centroids
}
