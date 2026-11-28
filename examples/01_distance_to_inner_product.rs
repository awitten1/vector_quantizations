//! # Lesson 1: turn a distance into an inner product between unit vectors
//!
//! Run: `cargo run --release --example 01_distance_to_inner_product`
//!
//! RaBitQ never quantizes your raw vectors directly. It first rewrites the
//! distance so that the only hard part is an inner product between two
//! **unit** vectors. Everything else is a couple of exactly stored floats.

use rabitq_tutorial::linalg::{dot, l2_sq, norm, normalized, sub};
use rabitq_tutorial::Rng;

fn show(name: &str, v: &[f32]) {
    let parts: Vec<String> = v.iter().map(|x| format!("{x:+.3}")).collect();
    println!("  {name:<4} = [{}]", parts.join(", "));
}

fn main() {
    let mut rng = Rng::new(1);
    let dim = 6;

    let o_r = rng.gaussian_vec(dim); // a raw data vector
    let q_r = rng.gaussian_vec(dim); // a raw query vector
    let c = rng.gaussian_vec(dim); // a centroid (normally the mean of the data)

    println!("LESSON 1: distance = norms + one inner product of unit vectors\n");
    show("o_r", &o_r);
    show("q_r", &q_r);
    show("c", &c);

    // Center on c and split each residual into a length and a direction.
    let o = normalized(&sub(&o_r, &c));
    let q = normalized(&sub(&q_r, &c));
    let o_len = norm(&sub(&o_r, &c));
    let q_len = norm(&sub(&q_r, &c));

    println!("\nSplit each residual into length × direction:");
    println!("  ‖o_r − c‖ = {o_len:.4}   (stored exactly, 1 float per vector)");
    println!("  ‖q_r − c‖ = {q_len:.4}   (computed once per query)");
    show("o", &o);
    show("q", &q);
    println!("  ‖o‖ = {:.4}, ‖q‖ = {:.4}   (unit vectors)", norm(&o), norm(&q));

    // Law of cosines: ‖a − b‖² = ‖a‖² + ‖b‖² − 2⟨a, b⟩ with a = o_r − c, b = q_r − c.
    let ip = dot(&o, &q);
    let via_formula = o_len * o_len + q_len * q_len - 2.0 * o_len * q_len * ip;
    let direct = l2_sq(&o_r, &q_r);

    println!("\n  ‖o_r − q_r‖²                                   = {direct:.6}");
    println!("  ‖o_r−c‖² + ‖q_r−c‖² − 2‖o_r−c‖‖q_r−c‖·⟨o,q⟩    = {via_formula:.6}");
    println!("  where ⟨o, q⟩ = {ip:.6}");

    println!(
        "\nTAKEAWAY\n\
         The two lengths are cheap to store exactly. The only thing that needs\n\
         approximating is ⟨o, q⟩, an inner product between two points on the\n\
         unit sphere. So RaBitQ is really a quantizer for unit vectors: it\n\
         stores each o in a way that lets ⟨o, q⟩ be estimated well.\n\n\
         Why subtract a centroid first? If the data sits far from the origin,\n\
         every o_r points in nearly the same direction and the inner products\n\
         all look alike. Centering on c spreads the directions out. (IVF indexes\n\
         use one centroid per cluster for exactly this reason. See Lesson 7.)"
    );
}
