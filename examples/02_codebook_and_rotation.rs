//! # Lesson 2: the codebook, sign quantization, and why the rotation matters
//!
//! Run: `cargo run --release --example 02_codebook_and_rotation`
//!
//! RaBitQ's codebook is the 2^D corners of a hypercube, scaled to the unit
//! sphere: every coordinate is ±1/√D. To encode a unit vector `o` we
//!
//! 1. rotate it by a random orthogonal matrix R, and
//! 2. keep the **sign** of each coordinate of R·o: that's D bits.
//!
//! Part A checks that "keep the sign" really picks the nearest codeword.
//! Part B shows why sign alone, without the rotation, can be terrible.
//! Part C shows that after rotating, *every* vector lines up with its
//! codeword to about 0.8, whatever the data looks like.

use rabitq_tutorial::linalg::{Matrix, dot, normalized};
use rabitq_tutorial::stats::Stats;
use rabitq_tutorial::{RaBitQ, Rng};

fn main() {
    let mut rng = Rng::new(2);
    part_a(&mut rng);
    part_b();
    part_c(&mut rng);
}

/// Brute force all 2^4 codewords in D = 4 and confirm the winner is sign(v).
fn part_a(rng: &mut Rng) {
    println!("PART A: the nearest codeword is just the sign pattern\n");
    let d = 4;
    let v = rng.unit_vec(d);
    println!("  v = {:?}  (a unit vector in D = {d})\n", fmt(&v));
    println!("  codeword (×1/√D)      ⟨x, v⟩");

    let s = 1.0 / (d as f32).sqrt();
    let mut best = (f32::NEG_INFINITY, 0usize);
    for mask in 0..(1usize << d) {
        let x: Vec<f32> = (0..d).map(|i| if mask >> i & 1 == 1 { s } else { -s }).collect();
        let ip = dot(&x, &v);
        if ip > best.0 {
            best = (ip, mask);
        }
        let signs: String = (0..d).map(|i| if mask >> i & 1 == 1 { " +" } else { " −" }).collect();
        println!("  [{signs} ]          {ip:+.4}");
    }
    let sign_pattern: String = v.iter().map(|&x| if x > 0.0 { " +" } else { " −" }).collect();
    let best_pattern: String =
        (0..d).map(|i| if best.1 >> i & 1 == 1 { " +" } else { " −" }).collect();
    println!("\n  best codeword: [{best_pattern} ]   sign(v): [{sign_pattern} ]   same!");
    println!(
        "  Why: ⟨x, v⟩ = Σ x_i·v_i and each term is largest when x_i has the same\n  \
         sign as v_i. No search over 2^D codewords is needed.\n"
    );
}

/// An axis-aligned vector is the worst case for plain sign quantization.
fn part_b() {
    println!("PART B: without a rotation, sign quantization can fail badly\n");
    let d = 128;
    let mut e1 = vec![0.0f32; d];
    e1[0] = 1.0; // all of the vector's energy is in one coordinate

    let no_rotation = RaBitQ::with_rotation(d, vec![0.0; d], Matrix::identity(d));
    let rotated = RaBitQ::new(d, vec![0.0; d], 42);

    let a = no_rotation.encode(&e1).o_dot_obar;
    let b = rotated.encode(&e1).o_dot_obar;
    println!("  o = e₁ = (1, 0, 0, …, 0) in D = {d}");
    println!("  ⟨ō, o⟩ without rotation = {a:.4}   (= 1/√{d}: the codeword is nearly perpendicular!)");
    println!("  ⟨ō, o⟩ with rotation    = {b:.4}");
    println!(
        "\n  Without rotation, the codeword gives every coordinate weight ±1/√D, but\n  \
         the vector only has energy in one of them. The rotation spreads that\n  \
         energy over all D coordinates, so every sign bit carries information.\n"
    );
}

/// Compare the distribution of ⟨ō, o⟩ with and without rotation on awkward data.
fn part_c(rng: &mut Rng) {
    println!("PART C: after rotating, ⟨ō, o⟩ ≈ 0.80 for every vector\n");
    let d = 128;
    let no_rotation = RaBitQ::with_rotation(d, vec![0.0; d], Matrix::identity(d));
    let rotated = RaBitQ::new(d, vec![0.0; d], 43);

    // Three kinds of data: random directions, sparse vectors (4 non-zeros),
    // and heavily anisotropic vectors (coordinate i scaled by 1/(1+i)).
    type Gen = fn(&mut Rng, usize) -> Vec<f32>;
    let kinds: [(&str, Gen); 3] = [
        ("random direction", |r, d| r.unit_vec(d)),
        ("sparse (4 nnz)", |r, d| {
            let mut v = vec![0.0; d];
            for _ in 0..4 {
                v[r.below(d)] = r.gaussian() as f32;
            }
            normalized(&v)
        }),
        ("anisotropic", |r, d| {
            normalized(&(0..d).map(|i| r.gaussian() as f32 / (1.0 + i as f32)).collect::<Vec<_>>())
        }),
    ];

    println!("  {:<18} {:>26}   {:>26}", "", "no rotation", "random rotation");
    println!("  {:<18} {:>8} {:>8} {:>8}   {:>8} {:>8} {:>8}", "data", "mean", "min", "max", "mean", "min", "max");
    for (name, make) in kinds {
        let (mut plain, mut rot) = (Stats::new(), Stats::new());
        for _ in 0..5000 {
            let v = make(rng, d);
            plain.push(no_rotation.encode(&v).o_dot_obar);
            rot.push(rotated.encode(&v).o_dot_obar);
        }
        println!(
            "  {name:<18} {:>8.3} {:>8.3} {:>8.3}   {:>8.3} {:>8.3} {:>8.3}",
            plain.mean(), plain.min(), plain.max(), rot.mean(), rot.min(), rot.max()
        );
    }

    println!(
        "\n  √(2/π) = {:.4}. After rotation R·o behaves like a Gaussian vector g/√D, and\n  \
         ⟨ō, o⟩ = Σ|r_i|/√D ≈ E|g| = √(2/π). So it no longer depends on the data.\n",
        (2.0 / std::f64::consts::PI).sqrt()
    );
    println!(
        "TAKEAWAY\n\
         D bits + a random rotation give a codeword with cosine ≈ 0.8 to the original\n\
         vector, for any input. That data-independence is what lets RaBitQ give\n\
         error guarantees that hold for any dataset. Lesson 3 uses ⟨ō, o⟩ to estimate\n\
         inner products."
    );
}

fn fmt(v: &[f32]) -> Vec<String> {
    v.iter().map(|x| format!("{x:+.3}")).collect()
}
