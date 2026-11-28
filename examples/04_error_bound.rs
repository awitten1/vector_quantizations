//! # Lesson 4: the error bound
//!
//! Run: `cargo run --release --example 04_error_bound`
//!
//! The RaBitQ paper (Theorem 3.2) proves that, with probability at least
//! `1 − 2·exp(−c₀·ε₀²)`,
//!
//! ```text
//!   | est − ⟨o,q⟩ |  ≤  √((1 − ⟨ō,o⟩²) / ⟨ō,o⟩²) · ε₀ / √(D − 1)
//! ```
//!
//! ## Where the formula comes from
//!
//! From Lesson 3, the error is `⟨ō, e⟩ / ⟨ō,o⟩`, where `e` is the part of q
//! perpendicular to o (`‖e‖ = √(1 − ⟨o,q⟩²)`). Split ō the same way: it has
//! `⟨ō,o⟩` along o and `√(1 − ⟨ō,o⟩²)` in some direction perpendicular to o.
//! Thanks to the rotation that direction is uniformly random, and its inner
//! product with `e` is about `‖e‖ · N(0,1) / √(D − 1)`. Putting it together:
//!
//! ```text
//!   error ≈ √((1 − ⟨ō,o⟩²) / ⟨ō,o⟩²) / √(D − 1)  ·  ‖e‖  ·  N(0, 1)
//!           └──────── the bound's "unit" ────────┘
//! ```
//!
//! So ε₀ is basically **how many standard deviations** the interval spans,
//! and the interval is tighter for vectors with larger ⟨ō,o⟩.
//!
//! ## The catch, and why it doesn't hurt search
//!
//! For an *unrelated* query (⟨o,q⟩ ≈ 0, so ‖e‖ ≈ 1), ε₀ = 1.9 is ≈ 1.9 standard
//! deviations and covers only ~94% of pairs. Search, though, only cares about
//! the vectors **near** the query, and for those ⟨o,q⟩ is large, ‖e‖ is small,
//! and the same interval spans many more standard deviations. Also, re-ranking
//! only fails if we *underestimate* the inner product, which is one side of the
//! interval. This lesson measures both effects.

use rabitq_tutorial::linalg::{dot, lerp, normalized};
use rabitq_tutorial::stats::Stats;
use rabitq_tutorial::{Code, EPSILON_0, RaBitQ, Rng, error_bound};

/// (signed error = est − truth, ⟨ō,o⟩) for every pair.
type Pairs = Vec<(f32, f32)>;

fn main() {
    let mut rng = Rng::new(4);
    let dim = 128;
    let quant = RaBitQ::new(dim, vec![0.0; dim], 44);

    let data: Vec<Vec<f32>> = (0..2000).map(|_| rng.unit_vec(dim)).collect();
    let codes: Vec<Code> = data.iter().map(|o| quant.encode(o)).collect();

    // Population 1: unrelated queries, true ⟨o,q⟩ ≈ 0.
    let mut unrelated = Pairs::new();
    for _ in 0..100 {
        let q = rng.unit_vec(dim);
        let q_rot = quant.rotate(&q);
        for (o, code) in data.iter().zip(&codes) {
            let est = quant.estimate_float_query(code, &q_rot, 1.0).ip;
            unrelated.push((est - dot(o, &q), code.o_dot_obar));
        }
    }
    // Population 2: near pairs, true ⟨o,q⟩ ≈ 0.8, like a query and its neighbors.
    let mut near = Pairs::new();
    for _ in 0..100 {
        for (o, code) in data.iter().zip(&codes) {
            let q = normalized(&lerp(o, 0.8, &rng.unit_vec(dim), 0.6));
            let est = quant.estimate_float_query(code, &quant.rotate(&q), 1.0).ip;
            near.push((est - dot(o, &q), code.o_dot_obar));
        }
    }

    let d = quant.padded_dim();
    let unit = |odo: f32| error_bound(odo, d, 1.0);
    let mut z = Stats::new();
    for &(err, odo) in &unrelated {
        z.push(err / unit(odo));
    }
    println!("LESSON 4: does the truth land inside est ± bound?  (D = {dim})\n");
    println!(
        "  For unrelated pairs, error ÷ (bound at ε₀=1): mean {:+.3}, std {:.3}.\n  \
         So it really is ≈ N(0,1), and ε₀ counts standard deviations.\n",
        z.mean(),
        z.std()
    );

    println!("  {:>6}  {:>10} │ {:>22} │ {:>22}", "", "mean", "unrelated (⟨o,q⟩≈0)", "near (⟨o,q⟩≈0.8)");
    println!("  {:>6}  {:>10} │ {:>10} {:>11} │ {:>10} {:>11}", "ε₀", "width", "two-sided", "one-sided", "two-sided", "one-sided");
    println!("  {}", "─".repeat(70));
    for &eps in &[1.0f32, 1.5, EPSILON_0, 2.5, 3.0] {
        let width: f32 =
            unrelated.iter().map(|&(_, odo)| unit(odo) * eps).sum::<f32>() / unrelated.len() as f32;
        let (u2, u1) = coverage(&unrelated, d, eps);
        let (n2, n1) = coverage(&near, d, eps);
        let marker = if eps == EPSILON_0 { "  ← paper" } else { "" };
        println!(
            "  {eps:>6.1}  {width:>10.4} │ {u2:>9.2}% {u1:>10.2}% │ {n2:>9.2}% {n1:>10.2}%{marker}"
        );
    }
    println!(
        "\n  one-sided = the true ⟨o,q⟩ is at most est + bound. That's the side search\n  \
         relies on: it means the distance lower bound really is a lower bound."
    );

    println!("\nA few individual near-pair estimates (ε₀ = {EPSILON_0}):\n");
    println!("  {:>8}  {:>9}  {:>9}  {:>22}", "⟨ō,o⟩", "truth", "estimate", "interval");
    for i in 0..6 {
        let q = normalized(&lerp(&data[i], 0.8, &rng.unit_vec(dim), 0.6));
        let e = quant.estimate_float_query(&codes[i], &quant.rotate(&q), 1.0);
        println!(
            "  {:>8.4}  {:>+9.4}  {:>+9.4}  [{:>+8.4}, {:>+8.4}]",
            codes[i].o_dot_obar,
            dot(&data[i], &q),
            e.ip,
            e.ip - e.ip_error_bound,
            e.ip + e.ip_error_bound
        );
    }

    println!(
        "\nTAKEAWAY\n\
         The bound gives every vector a confidence interval from information stored in\n\
         its code (⟨ō,o⟩). For the vectors that matter in a search (near the query),\n\
         the one-sided guarantee at ε₀ = 1.9 almost never fails. So a distance lower\n\
         bound built from it lets us skip vectors safely. Lesson 6 does exactly this."
    );
}

/// (% within ±bound, % with truth ≤ est + bound).
fn coverage(pairs: &Pairs, d: usize, eps: f32) -> (f64, f64) {
    let (mut two, mut one) = (0usize, 0usize);
    for &(err, odo) in pairs {
        let b = error_bound(odo, d, eps);
        two += (err.abs() <= b) as usize;
        one += (-err <= b) as usize; // truth − est ≤ b
    }
    let n = pairs.len() as f64;
    (100.0 * two as f64 / n, 100.0 * one as f64 / n)
}
