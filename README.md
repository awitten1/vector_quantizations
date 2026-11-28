# Learning RaBitQ in Rust

A from-scratch, heavily commented implementation of **RaBitQ** (Gao & Long,
SIGMOD 2024) built for learning. The only dependencies are `rand` and
`rand_distr` for random numbers. Everything RaBitQ-specific (the random rotation,
the codes, the estimator, the bit tricks) is in `src/` for you to read.

RaBitQ compresses a `D`-dimensional float vector to **D bits plus 3 scalars**
(~18× smaller at D = 128) and still estimates distances **without bias** and
**with an error bound**. The bound tells a search exactly which candidates need
an exact check.

## How to use this repo

Run the lessons in order and read each one's source next to its output.
Always use `--release`: the random rotations are O(D³) to build.

```sh
cargo run --release --example 01_distance_to_inner_product
cargo run --release --example 02_codebook_and_rotation
cargo run --release --example 03_unbiased_estimator
cargo run --release --example 04_error_bound
cargo run --release --example 05_query_quantization
cargo run --release --example 06_knn_search
cargo run --release --example 07_ivf
cargo test --release
```

| # | Lesson | The idea | Library code |
|---|--------|----------|--------------|
| 1 | distance → inner product | `‖o_r−q_r‖²` = two stored norms + `⟨o,q⟩` of **unit** vectors | `estimator.rs` |
| 2 | codebook & rotation | codebook = hypercube corners `±1/√D`; nearest codeword = **sign bits**; a **random rotation** makes this work for any data (`⟨ō,o⟩ ≈ 0.8` always) | `quantizer.rs`, `linalg.rs` |
| 3 | unbiased estimator | `⟨o,q⟩ ≈ ⟨ō,q⟩ / ⟨ō,o⟩`; dividing removes the 0.8× shrinkage; error ∝ `1/√D` | `estimator.rs` |
| 4 | error bound | `|err| ≤ √((1−⟨ō,o⟩²)/⟨ō,o⟩²)·ε₀/√(D−1)`; ε₀ ≈ number of standard deviations | `estimator.rs` |
| 5 | query quantization | 4-bit query + bit planes ⇒ `⟨x̄,q̄⟩` from AND + popcount, exactly | `query.rs`, `estimator.rs`, `bits.rs` |
| 6 | k-NN search | rank by distance **lower bound**, compute exact distances until the bound can't win | `search.rs` |
| 7 | IVF | per-cluster centroids shrink `‖o_r−c‖`, so the same estimation error costs less | `ivf.rs` |

## The whole algorithm on one page

**Index time**, for each data vector `o_r` (centroid `c`, random orthogonal `R`):

```text
o      = (o_r − c) / ‖o_r − c‖              normalize                      store ‖o_r − c‖
x_b[i] = 1 if (R·o)_i > 0 else 0            sign bits = nearest codeword    store D bits
⟨ō,o⟩  = Σ_i |(R·o)_i| / √D                 codeword/vector alignment ≈0.8  store 1 float
```

**Query time**, once per query:

```text
q'     = R · (q_r − c) / ‖q_r − c‖
q̄_u[i] = ⌊(q'_i − v_l)/Δ + rand[0,1)⌋       4-bit levels, randomized rounding (unbiased)
plane_j = bit j of every q̄_u[i]             4 packed bit vectors
```

**Per (code, query) pair**, all integer ops except a few multiplies:

```text
⟨x_b, q̄_u⟩ = Σ_j 2^j · popcount(x_b AND plane_j)
⟨x̄, q̄⟩     = (2Δ/√D)·⟨x_b,q̄_u⟩ + (2v_l/√D)·Σx_b − (Δ/√D)·Σq̄_u − √D·v_l
⟨o,q⟩ est  = ⟨x̄, q̄⟩ / ⟨ō,o⟩
dist² est  = ‖o_r−c‖² + ‖q_r−c‖² − 2‖o_r−c‖‖q_r−c‖ · est
dist² ≥      … same with (est + bound) in place of est
```

## Notation

| symbol | meaning |
|---|---|
| `o`, `q` | data / query vector after subtracting the centroid and normalizing |
| `R` | random orthogonal matrix (the paper's `P⁻¹ = Pᵀ`) |
| `x_b` | the code: D bits |
| `x̄` | codeword in rotated space, `(2·x_b − 1)/√D` |
| `ō` | codeword in original space, `Rᵀ·x̄` (never materialized) |
| `q'`, `q̄`, `q̄_u` | rotated query, its 4-bit approximation, the integer levels |
| `D` | dimension rounded up to a multiple of 64 (bits per code) |

## Where to go next

* The paper: <https://arxiv.org/abs/2405.12497>. Its Section 3 covers the
  quantizer and estimator (lessons 2–5) and Section 4 covers search (lessons 6–7).
* **Extended RaBitQ** (Gao et al., SIGMOD 2025) generalizes from 1 bit to
  B bits per dimension for higher accuracy.
* Speed: production versions use SIMD "fast scan" (lookup tables over 4-bit
  chunks of codes in batches of 32). This repo optimizes for readability, not speed.
