//! # Lesson 5: quantizing the query, and inner products by popcount
//!
//! Run: `cargo run --release --example 05_query_quantization`
//!
//! So far ⟨x̄, q'⟩ was a float dot product, D multiply-adds per code. RaBitQ
//! makes it a few integer bit operations instead:
//!
//! 1. Quantize the rotated query q' to B_q = 4 bits per coordinate:
//!    `q'_i ≈ v_l + Δ·q̄_u[i]`, with `q̄_u[i] ∈ {0, …, 15}`.
//! 2. Split the 4-bit integers into 4 **bit planes** (bit 0 of every
//!    coordinate, bit 1 of every coordinate, …).
//! 3. `⟨x_b, q̄_u⟩ = Σ_j 2^j · popcount(x_b AND plane_j)`.
//! 4. Plug into a closed-form formula with per-code and per-query constants.

use rabitq_tutorial::bits::to_bit_string;
use rabitq_tutorial::linalg::{dot, lerp, normalized};
use rabitq_tutorial::stats::Stats;
use rabitq_tutorial::{RaBitQ, Rng};

fn main() {
    let mut rng = Rng::new(5);
    part_a_walkthrough(&mut rng);
    part_b_identity(&mut rng);
    part_c_how_many_bits(&mut rng);
}

fn part_a_walkthrough(rng: &mut Rng) {
    println!("PART A: one query, step by step (D = 64, showing the first 12 coordinates)\n");
    let dim = 64;
    let quant = RaBitQ::new(dim, vec![0.0; dim], 55);
    let qq = quant.quantize_query(&rng.gaussian_vec(dim), 4, rng);
    let n = 12;

    println!("  q' = R·q        : {}", fmt(&qq.rotated[..n]));
    println!("  v_l = {:+.4}   v_r = {:+.4}   Δ = (v_r − v_l)/15 = {:.4}",
        qq.lower, qq.lower + 15.0 * qq.delta, qq.delta);
    println!("  (q' − v_l)/Δ    : {}",
        fmt(&qq.rotated[..n].iter().map(|x| (x - qq.lower) / qq.delta).collect::<Vec<_>>()));
    println!("  q̄_u (rand. rnd) : {}",
        qq.levels[..n].iter().map(|l| format!("{l:>6}")).collect::<Vec<_>>().join(" "));
    println!("  q̄ = v_l + Δ·q̄_u : {}", fmt(&qq.dequantized()[..n]));

    println!("\n  Bit planes (coordinate i is column i; level = Σ_j 2^j · plane_j[i]):");
    for (j, plane) in qq.planes.iter().enumerate().rev() {
        println!("    plane {j} (×{:>2}) : {}", 1 << j, spaced(&to_bit_string(plane, n)));
    }

    let code = quant.encode(&rng.gaussian_vec(dim));
    println!("\n  A data code x_b : {}", spaced(&to_bit_string(&code.bits, n)));
    println!(
        "\n  Randomized rounding: 7.3 becomes 8 with probability 0.3 and 7 with\n  \
         probability 0.7, so on average it is exactly 7.3. Quantizing the query\n  \
         adds noise but no bias.\n"
    );
}

fn part_b_identity(rng: &mut Rng) {
    println!("PART B: the bitwise formula gives exactly the float dot product ⟨x̄, q̄⟩\n");
    println!(
        "  ⟨x̄,q̄⟩ = (2Δ/√D)·⟨x_b,q̄_u⟩ + (2v_l/√D)·Σx_b − (Δ/√D)·Σq̄_u − √D·v_l\n"
    );
    let dim = 128;
    let quant = RaBitQ::new(dim, vec![0.0; dim], 56);
    let qq = quant.quantize_query(&rng.gaussian_vec(dim), 4, rng);
    println!("  {:>14}  {:>14}  {:>14}", "bitwise", "float ⟨x̄,q̄⟩", "float ⟨x̄,q'⟩");
    for _ in 0..5 {
        let code = quant.encode(&rng.gaussian_vec(dim));
        println!(
            "  {:>+14.6}  {:>+14.6}  {:>+14.6}",
            quant.ip_bitwise(&code, &qq),
            quant.ip_float(&code, &qq.dequantized()),
            quant.ip_float(&code, &qq.rotated),
        );
    }
    println!(
        "\n  Columns 1 and 2 match: the algebra is exact. Column 3 (unquantized query)\n  \
         differs a little: that's the error from using 4-bit query values.\n"
    );
}

fn part_c_how_many_bits(rng: &mut Rng) {
    println!("PART C: how many query bits do we need? (D = 128, 3000 pairs)\n");
    let dim = 128;
    let quant = RaBitQ::new(dim, vec![0.0; dim], 57);
    let pairs: Vec<(Vec<f32>, Vec<f32>)> = (0..3000)
        .map(|_| {
            let o = rng.unit_vec(dim);
            let t = rng.uniform() as f32;
            let q = normalized(&lerp(&o, t, &rng.unit_vec(dim), 1.0 - t));
            (o, q)
        })
        .collect();
    let codes: Vec<_> = pairs.iter().map(|(o, _)| quant.encode(o)).collect();

    println!("  {:>10}  {:>12}  {:>12}", "B_q", "mean err", "std err");
    let mut float = Stats::new();
    for ((o, q), code) in pairs.iter().zip(&codes) {
        let est = quant.estimate_float_query(code, &quant.rotate(q), 1.0).ip;
        float.push(est - dot(o, q));
    }
    for bq in [1u32, 2, 3, 4, 6, 8] {
        let mut s = Stats::new();
        for ((o, q), code) in pairs.iter().zip(&codes) {
            let qq = quant.quantize_query(q, bq, rng);
            s.push(quant.estimate(code, &qq).ip - dot(o, q));
        }
        let marker = if bq == 4 { "  ← paper default" } else { "" };
        println!("  {bq:>10}  {:>+12.4}  {:>12.4}{marker}", s.mean(), s.std());
    }
    println!("  {:>10}  {:>+12.4}  {:>12.4}", "float", float.mean(), float.std());

    println!(
        "\nTAKEAWAY\n\
         By B_q = 4 the error is almost the same as with a full-precision query. The\n\
         1-bit data code is the main source of error, and 4-bit query noise barely adds\n\
         to it. Comparing a query to a D = 128 code now costs 8 ANDs + 8 popcounts\n\
         (2 words × 4 planes) plus a handful of float operations."
    );
}

fn fmt(v: &[f32]) -> String {
    v.iter().map(|x| format!("{x:>+6.2}")).collect::<Vec<_>>().join(" ")
}

fn spaced(bits: &str) -> String {
    bits.chars().map(|c| format!("{c:>6}")).collect::<Vec<_>>().join(" ")
}
