//! # RaBitQ, from scratch
//!
//! A teaching implementation of **RaBitQ** (Jianyang Gao & Cheng Long,
//! *"RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound
//! for Approximate Nearest Neighbor Search"*, SIGMOD 2024).
//!
//! RaBitQ compresses a `D`-dimensional `f32` vector (32·D bits) down to **D bits
//! plus a couple of floats**, and still lets you estimate distances
//!
//! * **without bias** (the estimate is right on average), and
//! * **with a provable error bound** (so you know when to double-check).
//!
//! ## Reading order
//!
//! Each module builds on the previous one:
//!
//! 1. [`rng`], [`linalg`], [`bits`], [`stats`]: small helpers
//!    (randomness comes from the `rand` crate).
//! 2. [`quantizer`]: the *index side*. Normalize, randomly rotate, keep the signs.
//! 3. [`query`]: the *query side*. Rotate the same way, then quantize to 4 bits.
//! 4. [`estimator`]: put the two together to get an unbiased distance estimate
//!    and its error bound, using only AND + popcount.
//! 5. [`search`]: a flat k-NN index that uses the bound to decide which
//!    candidates need an exact distance computation.
//! 6. [`ivf`]: per-cluster centroids (IVF), the way RaBitQ is usually deployed.
//! 7. [`data`]: synthetic datasets for the lessons.
//!
//! The `examples/` directory holds runnable lessons (`cargo run --release
//! --example 01_distance_to_inner_product`, ...) that walk through the same
//! ideas with printed numbers.

pub mod bits;
pub mod data;
pub mod estimator;
pub mod ivf;
pub mod linalg;
pub mod quantizer;
pub mod query;
pub mod rng;
pub mod search;
pub mod stats;

pub use estimator::{Estimate, EPSILON_0, error_bound};
pub use quantizer::{Code, RaBitQ};
pub use query::QuantizedQuery;
pub use rng::Rng;
