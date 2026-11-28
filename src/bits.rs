//! Packed bit vectors: `D` bits stored in `⌈D/64⌉` `u64` words.
//!
//! Bit `i` lives in word `i / 64` at position `i % 64`. This is the storage
//! format of a RaBitQ code, and the reason RaBitQ is fast: an inner product
//! between two packed bit vectors is just `popcount(a AND b)`, which a CPU
//! does 64 coordinates at a time.

pub fn num_words(dim: usize) -> usize {
    dim.div_ceil(64)
}

/// Bit `i` is 1 iff `v[i] > 0`. This is the whole RaBitQ encoder once the
/// vector has been rotated.
pub fn pack_signs(v: &[f32]) -> Vec<u64> {
    let mut words = vec![0u64; num_words(v.len())];
    for (i, &x) in v.iter().enumerate() {
        if x > 0.0 {
            words[i / 64] |= 1u64 << (i % 64);
        }
    }
    words
}

pub fn get(words: &[u64], i: usize) -> bool {
    (words[i / 64] >> (i % 64)) & 1 == 1
}

pub fn set(words: &mut [u64], i: usize) {
    words[i / 64] |= 1u64 << (i % 64);
}

/// Number of 1 bits.
pub fn popcount(words: &[u64]) -> u32 {
    words.iter().map(|w| w.count_ones()).sum()
}

/// `Σ_i a_i · b_i` for two 0/1 vectors: the binary inner product.
pub fn and_popcount(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x & y).count_ones()).sum()
}

/// First `n` bits as a string like `"0110…"`, for printing in the lessons.
pub fn to_bit_string(words: &[u64], n: usize) -> String {
    (0..n).map(|i| if get(words, i) { '1' } else { '0' }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn and_popcount_is_binary_inner_product() {
        let a = [1.0, -1.0, 2.0, 3.0, -0.5];
        let b = [1.0, 1.0, -2.0, 3.0, 0.5];
        let (pa, pb) = (pack_signs(&a), pack_signs(&b));
        assert_eq!(to_bit_string(&pa, 5), "10110");
        assert_eq!(to_bit_string(&pb, 5), "11011");
        assert_eq!(and_popcount(&pa, &pb), 2); // positions 0 and 3
    }
}
