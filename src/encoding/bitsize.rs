//! Foundational size model (phase 1):
//! - Ordinary positional occurrence  → 1 bit
//! - Two-digit integer marker (11)   → 2 bits
//! - Table identifiers + structural metadata counted separately
//!
//! Position indices must NOT be stored as multi-byte integers per occurrence.
//! The semantic unit is the bit.

use crate::positional::PositionalTables;
use crate::encoding::EncodedTables;

#[derive(Debug, Clone)]
pub struct FoundationalSize {
    pub ordinary_occurrences: usize,
    pub two_digit_markers: usize,
    pub foundational_bits: usize,
    pub table_count: usize,
    pub metadata_bytes: usize,
}

impl FoundationalSize {
    pub fn from_tables(tables: &PositionalTables) -> Self {
        let mut ordinary = 0usize;
        let mut two = 0usize;
        for ps in tables.tables.values() {
            let markers = ps.two_digit_markers.len();
            let total = ps.positions.len();
            ordinary += total.saturating_sub(markers);
            two += markers;
        }
        let foundational_bits = ordinary + two * 2;
        let table_count = tables.tables.len();
        let metadata_bytes = table_count * 16 + 32;
        Self {
            ordinary_occurrences: ordinary,
            two_digit_markers: two,
            foundational_bits,
            table_count,
            metadata_bytes,
        }
    }

    pub fn foundational_bytes(&self) -> usize {
        (self.foundational_bits + 7) / 8 + self.metadata_bytes
    }

    pub fn ratio_vs(&self, original_bytes: usize) -> f64 {
        original_bytes as f64 / self.foundational_bytes().max(1) as f64
    }
}

pub fn compare_encodings(tables: &PositionalTables, original_bytes: usize) -> String {
    let fund = FoundationalSize::from_tables(tables);
    let dense = EncodedTables::encode(tables);
    let dense_bytes = dense.payload_bytes();
    format!(
        "original={}B | foundational={}B ({:.2}x) [ord={} two={} bits={}] | dense_bitmap={}B ({:.2}x)",
        original_bytes,
        fund.foundational_bytes(),
        fund.ratio_vs(original_bytes),
        fund.ordinary_occurrences,
        fund.two_digit_markers,
        fund.foundational_bits,
        dense_bytes,
        original_bytes as f64 / dense_bytes.max(1) as f64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positional::decompose;
    use crate::tensor::{Shape, Tensor, TensorId};

    #[test]
    fn ordinary_is_one_bit_each() {
        let t = Tensor::from_slice(
            TensorId::new("t"),
            Shape::new(vec![3]),
            &[1.0, 2.0, 3.0],
        );
        let tables = decompose(&t, 1);
        let f = FoundationalSize::from_tables(&tables);
        assert_eq!(f.ordinary_occurrences, 3);
        assert_eq!(f.two_digit_markers, 0);
        assert_eq!(f.foundational_bits, 3);
    }

    #[test]
    fn two_digit_costs_two_bits() {
        let t = Tensor::from_slice(TensorId::new("t"), Shape::new(vec![1]), &[15.0]);
        let tables = decompose(&t, 2);
        let f = FoundationalSize::from_tables(&tables);
        assert!(f.two_digit_markers >= 1, "expected two-digit marker");
        assert!(f.foundational_bits >= 3);
    }
}
