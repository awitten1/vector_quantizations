//! # Lesson 6: k-nearest-neighbor search with error-bound re-ranking
//!
//! Run: `cargo run --release --example 06_knn_search`
//!
//! Everything comes together in a flat index:
//!
//! * every data vector is stored as a RaBitQ code (D bits + 3 scalars),
//! * the full-precision vectors are kept to one side for re-ranking,
//! * a query is quantized once, then compared against every code with popcounts.
//!
//! We compare two strategies against exact brute-force ground truth:
//!
//! 1. **Estimate only:** return the k smallest *estimated* distances.
//! 2. **Bound-based re-ranking:** visit vectors in order of their distance
//!    *lower bound* and compute exact distances until the next lower bound is
//!    larger than the current k-th best exact distance.

use rabitq_tutorial::data::ClusteredData;
use rabitq_tutorial::search::{FlatIndex, brute_force, recall};
use rabitq_tutorial::Rng;

fn main() {
    let (n, dim, n_queries, k) = (20_000, 128, 200, 10);
    let mut rng = Rng::new(6);
    let source = ClusteredData::new(dim, 50, &mut rng);
    let data = source.sample_many(n, &mut rng);
    let queries = source.sample_many(n_queries, &mut rng);

    println!("LESSON 6: k-NN search, N = {n}, D = {dim}, k = {k}, {n_queries} queries\n");
    let index = FlatIndex::build(data.clone(), 66);

    let raw_bytes = n * dim * 4;
    let code_bytes: usize = index.codes.iter().map(|c| c.size_bytes()).sum();
    println!("  memory: float vectors {:>8} KiB", raw_bytes / 1024);
    println!(
        "          RaBitQ codes  {:>8} KiB  ({:.1}× smaller: {} bits + 12 bytes of scalars each)\n",
        code_bytes / 1024,
        raw_bytes as f64 / code_bytes as f64,
        index.quantizer.padded_dim()
    );

    let (mut r_est, mut r_rerank, mut exact) = (0.0, 0.0, 0usize);
    for q in &queries {
        let truth = brute_force(&data, q, k);
        r_est += recall(&index.search_estimated(q, k, &mut rng), &truth);
        let (found, stats) = index.search_reranked(q, k, &mut rng);
        r_rerank += recall(&found, &truth);
        exact += stats.exact_distances;
    }
    let nq = n_queries as f32;
    let avg_exact = exact as f32 / nq;

    println!("  {:<34} {:>10} {:>26}", "strategy", "recall@10", "exact distances / query");
    println!("  {:<34} {:>10.3} {:>26}", "brute force (ground truth)", 1.0, n);
    println!("  {:<34} {:>10.3} {:>26}", "RaBitQ estimate only", r_est / nq, 0);
    println!(
        "  {:<34} {:>10.3} {:>17.0} ({:.2}%)",
        "RaBitQ + bound-based re-ranking",
        r_rerank / nq,
        avg_exact,
        100.0 * avg_exact / n as f32
    );

    println!(
        "\nTAKEAWAY\n\
         Estimates alone are not enough here. Neighbors in this dataset are close\n\
         together, and the estimation noise reshuffles them. But true neighbors\n\
         almost always land *near* the top, and the error bound says how near is\n\
         near enough. Re-ranking only the vectors whose lower bound beats the\n\
         current k-th best gives near-perfect recall while computing full-precision\n\
         distances for about 1% of the data. No tuning knob like\n\
         \"re-rank the top 100\" is needed.\n\n\
         One weakness: one global centroid means ‖o_r − c‖ is large for every\n\
         vector, and the distance error grows with ‖o_r − c‖·‖q_r − c‖. Lesson 7\n\
         uses per-cluster centroids (IVF) to shrink those norms."
    );
}
