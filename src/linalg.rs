//! Minimal linear algebra: dot products, norms, and a random rotation matrix.

use crate::rng::Rng;

/// Inner product `⟨a, b⟩`.
///
/// A plain `.sum()` must add strictly left to right, because float addition is
/// not associative, and that prevents SIMD. The `algebraic_*` operations let the
/// compiler reorder just these additions (like C++'s `-fassociative-math`, but
/// only here), so the last few bits of the result can vary.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0f32, |sum, (x, y)| sum.algebraic_add(x.algebraic_mul(*y)))
}

pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

/// Squared Euclidean distance `‖a − b‖²`.
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

pub fn sub(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<f32>>()
}

/// `a·s + b·t`, handy for building vectors with a chosen correlation.
pub fn lerp(a: &[f32], s: f32, b: &[f32], t: f32) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * s + y * t).collect()
}

/// `a / ‖a‖`. The zero vector stays zero.
pub fn normalized(a: &[f32]) -> Vec<f32> {
    let n = norm(a);
    if n == 0.0 { a.to_vec() } else { a.iter().map(|x| x / n).collect() }
}

/// Coordinate-wise mean of a set of vectors (the "centroid").
pub fn mean(rows: &[Vec<f32>]) -> Vec<f32> {
    let dim = rows[0].len();
    let mut m = vec![0.0f64; dim];
    for r in rows {
        for (acc, &x) in m.iter_mut().zip(r) {
            *acc += x as f64;
        }
    }
    m.iter().map(|&x| (x / rows.len() as f64) as f32).collect()
}

/// A square, row-major `n × n` matrix.
#[derive(Clone)]
pub struct Matrix {
    n: usize,
    data: Vec<f32>,
}

impl Matrix {
    pub fn identity(n: usize) -> Self {
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Self { n, data }
    }

    /// A uniformly random orthogonal matrix (a "random rotation").
    ///
    /// Recipe: fill an `n × n` matrix with independent Gaussians, then
    /// orthonormalize its rows with Gram–Schmidt. A Gaussian matrix has no
    /// preferred direction, so the orthonormal basis we get is a uniformly
    /// random one. (This is the QR decomposition of a Gaussian matrix written
    /// out by hand.)
    ///
    /// Why RaBitQ wants this: an orthogonal `R` preserves lengths and inner
    /// products (`⟨Ra, Rb⟩ = ⟨a, b⟩`), so rotating both data and query costs
    /// no accuracy. What it changes is which coordinates the energy sits in:
    /// after a random rotation every vector "looks random", with its energy
    /// spread evenly over all coordinates. Lesson 2 shows why that matters.
    ///
    /// Cost is O(n³), done once when the index is built.
    pub fn random_orthogonal(n: usize, rng: &mut Rng) -> Self {
        let mut rows: Vec<Vec<f64>> =
            (0..n).map(|_| (0..n).map(|_| rng.gaussian()).collect()).collect();

        for i in 0..n {
            let (done, rest) = rows.split_at_mut(i);
            let row = &mut rest[0];
            // Remove the components along every earlier (already orthonormal) row.
            // Doing it twice ("re-orthogonalization") keeps rounding errors tiny.
            for _ in 0..2 {
                for prev in done.iter() {
                    let proj: f64 = row.iter().zip(prev).map(|(a, b)| a * b).sum();
                    for (a, b) in row.iter_mut().zip(prev) {
                        *a -= proj * b;
                    }
                }
            }
            let len = row.iter().map(|a| a * a).sum::<f64>().sqrt();
            for a in row.iter_mut() {
                *a /= len;
            }
        }

        let data = rows.into_iter().flatten().map(|x| x as f32).collect();
        Self { n, data }
    }

    pub fn dim(&self) -> usize {
        self.n
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.n..(i + 1) * self.n]
    }

    /// Matrix–vector product `M · v`.
    pub fn mul_vec(&self, v: &[f32]) -> Vec<f32> {
        assert_eq!(v.len(), self.n);
        (0..self.n).map(|i| dot(self.row(i), v)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_rotation_is_orthogonal() {
        let mut rng = Rng::new(7);
        let m = Matrix::random_orthogonal(64, &mut rng);
        for i in 0..64 {
            for j in 0..64 {
                let d = dot(m.row(i), m.row(j));
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((d - want).abs() < 1e-5, "row {i}·row {j} = {d}");
            }
        }
    }

    #[test]
    fn rotation_preserves_inner_products() {
        let mut rng = Rng::new(8);
        let m = Matrix::random_orthogonal(32, &mut rng);
        let a = rng.gaussian_vec(32);
        let b = rng.gaussian_vec(32);
        let before = dot(&a, &b);
        let after = dot(&m.mul_vec(&a), &m.mul_vec(&b));
        assert!((before - after).abs() < 1e-4);
    }
}
