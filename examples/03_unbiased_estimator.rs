//! # Lesson 3: the unbiased estimator ⟨ō,q⟩ / ⟨ō,o⟩
//!
//! Run: `cargo run --release --example 03_unbiased_estimator`
//!
//! We have a code for `o` (D bits → codeword ō) and a query `q`. How do we
//! estimate ⟨o, q⟩?
//!
//! * **Naive:** pretend ō *is* o, and use ⟨ō, q⟩.
//! * **RaBitQ:** use ⟨ō, q⟩ / ⟨ō, o⟩, dividing by the per-vector factor we stored.
//!
//! Why divide? Split q into the part along o and the rest:
//!
//! ```text
//!   q = ⟨o,q⟩·o + e        (e ⟂ o)
//!   ⟨ō,q⟩ = ⟨o,q⟩·⟨ō,o⟩ + ⟨ō,e⟩
//!            └ signal ┘    └ noise: mean 0, size ~1/√D (thanks to the rotation)
//! ```
//!
//! The naive estimate is the signal *shrunk by ⟨ō,o⟩ ≈ 0.8* plus noise. Dividing
//! by ⟨ō,o⟩ undoes the shrinking. The paper proves the result is unbiased.
//!
//! In this lesson the query stays in full precision so we see only the effect
//! of the 1-bit data codes. Lesson 5 quantizes the query too.

use rabitq_tutorial::linalg::{dot, lerp, normalized};
use rabitq_tutorial::stats::Stats;
use rabitq_tutorial::{RaBitQ, Rng};

const PAIRS: usize = 10_000;

fn main() {
    let mut rng = Rng::new(3);
    println!("LESSON 3: naive ⟨ō,q⟩ vs RaBitQ ⟨ō,q⟩/⟨ō,o⟩, over {PAIRS} (o, q) pairs per row\n");
    println!("  True ⟨o,q⟩ spans [0, 1]. error = estimate − truth.\n");
    println!(
        "  {:>5} │ {:>16} {:>9} │ {:>18} {:>9} │ {:>12}",
        "D", "naive mean err", "std", "RaBitQ mean err", "std", "std × √D"
    );
    println!("  {}", "─".repeat(84));

    for &dim in &[64usize, 128, 256, 512] {
        // Centroid at the origin: we're feeding in unit vectors directly.
        let quant = RaBitQ::new(dim, vec![0.0; dim], 100 + dim as u64);
        let (mut naive, mut rabitq) = (Stats::new(), Stats::new());

        for _ in 0..PAIRS {
            let o = rng.unit_vec(dim);
            // A query whose true inner product with o varies from pair to pair.
            let t = rng.uniform() as f32;
            let q = normalized(&lerp(&o, t, &rng.unit_vec(dim), 1.0 - t));
            let truth = dot(&o, &q);

            let code = quant.encode(&o);
            let q_rot = quant.rotate(&q);
            let obar_dot_q = quant.ip_float(&code, &q_rot); // ⟨ō, q⟩ = ⟨x̄, R·q⟩

            naive.push(obar_dot_q - truth);
            rabitq.push(obar_dot_q / code.o_dot_obar - truth);
        }

        println!(
            "  {dim:>5} │ {:>+16.4} {:>9.4} │ {:>+11.4} ±{:.4} {:>9.4} │ {:>12.3}",
            naive.mean(),
            naive.std(),
            rabitq.mean(),
            rabitq.std_err(),
            rabitq.std(),
            rabitq.std() * (dim as f64).sqrt()
        );
    }

    println!(
        "\nHOW TO READ THIS\n\
         • naive mean err is clearly negative: ⟨ō,q⟩ ≈ 0.8·⟨o,q⟩ underestimates every\n  \
           inner product. Its size does not shrink as D grows. That's bias.\n\
         • RaBitQ mean err is zero to within a couple of its ± standard errors: unbiased.\n\
         • RaBitQ std falls like 1/√D (the last column stays about constant).\n  \
           Doubling D doubles the bits but cuts the error by √2, so more dimensions\n  \
           mean more accuracy per vector.\n\n\
         TAKEAWAY\n\
         Store one extra float per vector, ⟨ō,o⟩, and divide by it. That removes the\n\
         bias. Lesson 4 turns the 1/√D noise into a usable confidence interval."
    );
}
