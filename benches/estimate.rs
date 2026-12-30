//! How much faster is the bitwise estimator than the float one?
//!
//! ```sh
//! cargo bench --bench estimate
//! ```
//!
//! Each iteration estimates the distance from one query to `N_CODES` codes, so
//! the reported throughput is codes per second. Preparing the query (rotating,
//! quantizing) happens once per query and is not timed.
//!
//! * `bitwise`: [`RaBitQ::estimate`], AND + popcount on a 4-bit query.
//! * `float`: [`RaBitQ::estimate_float_query`]. It unpacks each code into a
//!   freshly allocated `Vec<f32>` before the dot product, and that is timed too.
//! * `float_dot_only`: just the dot product, on codes unpacked ahead of time.
//!   The gap between this and `float` is the cost of unpacking.
//! * `float_dot_strict`: the same with a plain `.sum()`, which can't use SIMD.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rabitq_tutorial::linalg::dot;
use rabitq_tutorial::search::QUERY_BITS;
use rabitq_tutorial::{Code, RaBitQ, Rng};
use std::hint::black_box;
use std::time::Duration;

const N_CODES: usize = 1000;

/// `dot` without permission to reorder the additions.
fn dot_strict(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn bench_estimate(c: &mut Criterion) {
    let mut group = c.benchmark_group("estimate");
    group.throughput(Throughput::Elements(N_CODES as u64));
    // Shorter than criterion's defaults (3 s + 5 s); plenty for µs-scale loops.
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(50);

    for dim in [128, 512, 1024] {
        let mut rng = Rng::new(1);
        let quantizer = RaBitQ::new(dim, vec![0.0; dim], 2);
        let codes: Vec<Code> =
            (0..N_CODES).map(|_| quantizer.encode(&rng.gaussian_vec(dim))).collect();
        let unpacked: Vec<Vec<f32>> = codes.iter().map(|c| quantizer.decode_rotated(c)).collect();
        let query = quantizer.quantize_query(&rng.gaussian_vec(dim), QUERY_BITS, &mut rng);

        group.bench_function(BenchmarkId::new("bitwise", dim), |b| {
            b.iter(|| {
                for code in &codes {
                    black_box(quantizer.estimate(black_box(code), black_box(&query)));
                }
            })
        });
        group.bench_function(BenchmarkId::new("float", dim), |b| {
            b.iter(|| {
                for code in &codes {
                    black_box(quantizer.estimate_float_query(
                        black_box(code),
                        black_box(&query.rotated),
                        query.norm,
                    ));
                }
            })
        });
        group.bench_function(BenchmarkId::new("float_dot_only", dim), |b| {
            b.iter(|| {
                for x in &unpacked {
                    black_box(dot(black_box(x), black_box(&query.rotated)));
                }
            })
        });
        group.bench_function(BenchmarkId::new("float_dot_strict", dim), |b| {
            b.iter(|| {
                for x in &unpacked {
                    black_box(dot_strict(black_box(x), black_box(&query.rotated)));
                }
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench_estimate);
criterion_main!(benches);
