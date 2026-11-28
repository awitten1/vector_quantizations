//! # Lesson 7: IVF, one centroid per cluster
//!
//! Run: `cargo run --release --example 07_ivf`
//!
//! Lesson 6 used one global centroid. Recall the distance formula:
//!
//! ```text
//!   ‖o_r − q_r‖² = ‖o_r − c‖² + ‖q_r − c‖² − 2·‖o_r − c‖·‖q_r − c‖·⟨o, q⟩
//! ```
//!
//! An error of δ in ⟨o, q⟩ becomes a distance error of `2·‖o_r−c‖·‖q_r−c‖·δ`.
//! If c is far from both vectors, a small inner-product error becomes a large
//! distance error. The fix is to pick a c *close to* o_r: cluster the data with
//! k-means and normalize each vector against its own cluster's centroid.
//!
//! As a bonus, a query then only needs to scan the few clusters nearest to it
//! (`nprobe`), instead of every code.

use rabitq_tutorial::data::ClusteredData;
use rabitq_tutorial::ivf::IvfIndex;
use rabitq_tutorial::search::{FlatIndex, SearchStats, brute_force, recall};
use rabitq_tutorial::{Rng, search::Neighbor};

const K: usize = 10;

fn main() {
    let (n, dim, n_queries, n_lists) = (20_000, 128, 200, 64);
    let mut rng = Rng::new(7);
    let source = ClusteredData::new(dim, 50, &mut rng);
    let data = source.sample_many(n, &mut rng);
    let queries = source.sample_many(n_queries, &mut rng);
    let truth: Vec<Vec<Neighbor>> = queries.iter().map(|q| brute_force(&data, q, K)).collect();

    println!("LESSON 7: global centroid vs per-cluster centroids (IVF, {n_lists} lists)");
    println!("  N = {n}, D = {dim}, k = {K}, {n_queries} queries\n");

    let flat = FlatIndex::build(data.clone(), 77);
    let ivf = IvfIndex::build(data.clone(), n_lists, 78);

    let flat_norm: f32 = flat.codes.iter().map(|c| c.norm).sum::<f32>() / n as f32;
    println!("  mean ‖o_r − c‖ with the global centroid  : {flat_norm:.3}");
    println!("  mean ‖o_r − c‖ with its cluster centroid : {:.3}\n", ivf.mean_residual_norm());

    println!(
        "  {:<26} │ {:>9} {:>9} │ {:>12} {:>14}",
        "index", "recall@10", "recall@10", "codes", "exact dists"
    );
    println!(
        "  {:<26} │ {:>9} {:>9} │ {:>12} {:>14}",
        "", "estimate", "reranked", "scanned", "(reranked)"
    );
    println!("  {}", "─".repeat(78));

    // Flat index with the global centroid (Lesson 6).
    let (mut re, mut rr, mut st) = (0.0, 0.0, SearchStats::default());
    for (q, t) in queries.iter().zip(&truth) {
        re += recall(&flat.search_estimated(q, K, &mut rng), t);
        let (found, s) = flat.search_reranked(q, K, &mut rng);
        rr += recall(&found, t);
        st.codes_scanned += s.codes_scanned;
        st.exact_distances += s.exact_distances;
    }
    row("flat, global centroid", re, rr, st, n_queries);

    for nprobe in [n_lists, 16, 8, 4] {
        let (mut re, mut rr, mut st) = (0.0, 0.0, SearchStats::default());
        for (q, t) in queries.iter().zip(&truth) {
            re += recall(&ivf.search_estimated(q, K, nprobe, &mut rng).0, t);
            let (found, s) = ivf.search_reranked(q, K, nprobe, &mut rng);
            rr += recall(&found, t);
            st.codes_scanned += s.codes_scanned;
            st.exact_distances += s.exact_distances;
        }
        let label = if nprobe == n_lists {
            format!("IVF, nprobe = {nprobe} (all)")
        } else {
            format!("IVF, nprobe = {nprobe}")
        };
        row(&label, re, rr, st, n_queries);
    }

    println!(
        "\nHOW TO READ THIS\n\
         • \"flat\" vs \"IVF, nprobe = all\" scan the same codes. The only difference is\n  \
           the centroid. Smaller ‖o_r − c‖ means a smaller distance error, so\n  \
           estimate-only recall rises and far fewer exact distances are needed.\n\
         • Reranked recall dips slightly, which is Lesson 4 in action. Seen from a\n  \
           nearby centroid, a query and its neighbors no longer point in almost the\n  \
           same direction, so ⟨o,q⟩ is smaller and the ε₀ = 1.9 bound is breached a\n  \
           bit more often. Setting EPSILON_0 = 2.5 in src/estimator.rs wins it back\n  \
           (≈0.999 recall for under 70 exact distances, still far fewer than flat).\n\
         • Lowering nprobe scans fewer codes. Recall can now drop for a different\n  \
           reason: a true neighbor sitting in a cluster we didn't probe. That is an\n  \
           IVF effect, not a RaBitQ one.\n\n\
         TAKEAWAY\n\
         RaBitQ supplies the compressed codes, the unbiased estimate, and the bound.\n\
         IVF supplies a good centroid and lets the search skip most clusters."
    );
}

fn row(label: &str, est: f32, rerank: f32, s: SearchStats, nq: usize) {
    let nqf = nq as f32;
    println!(
        "  {label:<26} │ {:>9.3} {:>9.3} │ {:>12.0} {:>14.0}",
        est / nqf,
        rerank / nqf,
        s.codes_scanned as f32 / nqf,
        s.exact_distances as f32 / nqf
    );
}
