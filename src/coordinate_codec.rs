//! Exact FP16/BF16 coordinate tables.
//!
//! Each selected value owns a full-length bitmap over the original coordinate
//! domain. A set bit means that exact u16 value occurs at that coordinate.
//! Coordinates not covered by any table are stored as raw u16 residuals in
//! coordinate order. Tables are selected only when their bitmap plus metadata
//! costs less than the raw 16-bit occurrences they replace.

use std::collections::{BTreeMap, HashMap};

const MAGIC: &[u8; 8] = b"MRC16\0\x01\0";
const FIXED_HEADER_LEN: usize = 8 + 8 + 4 + 8;
const TABLE_META_LEN: usize = 2 + 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinateCodecError {
    Truncated,
    BadMagic,
    InvalidHeader,
    InvalidTable,
    OverlappingTables,
    InvalidResidualCount,
}
impl std::fmt::Display for CoordinateCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for CoordinateCodecError {}

/// Encodes exact IEEE FP16 words using shared-coordinate value bitmaps.
pub fn encode_coordinate_fp16_bits(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    encode_words(values)
}

/// Encodes exact BF16 words using shared-coordinate value bitmaps.
pub fn encode_coordinate_bf16_bits(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    encode_words(values)
}

fn encode_words(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    let count = values.len();
    let bitmap_len = count.checked_add(7).ok_or(CoordinateCodecError::InvalidHeader)? / 8;

    let mut frequencies = BTreeMap::<u16, u64>::new();
    for &value in values {
        let entry = frequencies.entry(value).or_default();
        *entry = entry.checked_add(1).ok_or(CoordinateCodecError::InvalidHeader)?;
    }

    // A table costs one bit per coordinate plus its exact u16 value and
    // frequency metadata. It must beat storing all of its occurrences as u16.
    let mut tables: Vec<(u16, u64)> = frequencies
        .into_iter()
        .filter(|(_, frequency)| {
            *frequency > 10
                && frequency.saturating_mul(2) > (bitmap_len as u64).saturating_add(TABLE_META_LEN as u64)
        })
        .collect();

    let mut total_saving = 0u64;
    for (_, frequency) in &tables {
        let raw_cost = frequency.saturating_mul(2);
        let table_cost = (bitmap_len as u64).saturating_add(TABLE_META_LEN as u64);
        total_saving = total_saving.saturating_add(raw_cost.saturating_sub(table_cost));
    }

    // Account for the fixed container header too. If no table pays for the
    // header, emit a valid raw-only artifact instead of forcing a bad table.
    if tables.is_empty() || total_saving <= FIXED_HEADER_LEN as u64 {
        tables.clear();
    }

    let table_index: HashMap<u16, usize> = tables.iter().enumerate()
        .map(|(index, (value, _))| (*value, index))
        .collect();
    let residual_count = values.iter().filter(|v| !table_index.contains_key(v)).count();
    let mut bitmaps = vec![vec![0u8; bitmap_len]; tables.len()];
    for (coordinate, value) in values.iter().enumerate() {
        if let Some(&table) = table_index.get(value) {
            bitmaps[table][coordinate / 8] |= 1u8 << (coordinate % 8);
        }
    }

    let table_count = u32::try_from(tables.len()).map_err(|_| CoordinateCodecError::InvalidHeader)?;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(count as u64).to_le_bytes());
    out.extend_from_slice(&table_count.to_le_bytes());
    out.extend_from_slice(&(residual_count as u64).to_le_bytes());

    for (index, (value, frequency)) in tables.iter().enumerate() {
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&frequency.to_le_bytes());
        out.extend_from_slice(&bitmaps[index]);
    }

    for &word in values {
        if !table_index.contains_key(&word) {
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    Ok(out)
}

/// Decodes a shared-coordinate FP16/BF16 artifact into exact original u16 words.
pub fn decode_coordinate_fp16_bits(
    artifact: &[u8],
) -> Result<Vec<u16>, CoordinateCodecError> {
    decode_words(artifact)
}

/// Decodes a shared-coordinate FP16/BF16 artifact into exact original u16 words.
pub fn decode_coordinate_bf16_bits(
    artifact: &[u8],
) -> Result<Vec<u16>, CoordinateCodecError> {
    decode_words(artifact)
}

fn decode_words(artifact: &[u8]) -> Result<Vec<u16>, CoordinateCodecError> {
    if artifact.len() < FIXED_HEADER_LEN {
        return Err(CoordinateCodecError::Truncated);
    }
    if &artifact[..8] != MAGIC {
        return Err(CoordinateCodecError::BadMagic);
    }

    let read_u32 = |p: usize| u32::from_le_bytes(artifact[p..p + 4].try_into().unwrap());
    let read_u64 = |p: usize| u64::from_le_bytes(artifact[p..p + 8].try_into().unwrap());
    let count = usize::try_from(read_u64(8)).map_err(|_| CoordinateCodecError::InvalidHeader)?;
    let table_count = read_u32(16) as usize;
    let residual_count =
        usize::try_from(read_u64(20)).map_err(|_| CoordinateCodecError::InvalidHeader)?;
    if table_count > 65536 || residual_count > count {
        return Err(CoordinateCodecError::InvalidHeader);
    }

    let bitmap_len = count.checked_add(7).ok_or(CoordinateCodecError::InvalidHeader)? / 8;
    let per_table = TABLE_META_LEN
        .checked_add(bitmap_len)
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    let tables_bytes = table_count
        .checked_mul(per_table)
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    let residual_bytes = residual_count
        .checked_mul(2)
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    let expected_len = FIXED_HEADER_LEN
        .checked_add(tables_bytes)
        .and_then(|n| n.checked_add(residual_bytes))
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    if artifact.len() != expected_len {
        return Err(CoordinateCodecError::Truncated);
    }

    let mut covered = vec![0u8; bitmap_len];
    let mut output = vec![0u16; count];
    let mut total_covered = 0usize;
    let mut previous_value = None;
    let mut offset = FIXED_HEADER_LEN;

    for _ in 0..table_count {
        let value = u16::from_le_bytes(artifact[offset..offset + 2].try_into().unwrap());
        let frequency = usize::try_from(u64::from_le_bytes(
            artifact[offset + 2..offset + 10].try_into().unwrap(),
        ))
        .map_err(|_| CoordinateCodecError::InvalidTable)?;
        offset += TABLE_META_LEN;

        if frequency <= 10 || previous_value.is_some_and(|previous| previous >= value) {
            return Err(CoordinateCodecError::InvalidTable);
        }
        previous_value = Some(value);
        let bitmap = &artifact[offset..offset + bitmap_len];
        offset += bitmap_len;

        if count % 8 != 0
            && bitmap.last().is_some_and(|last| {
                last & !((1u8 << (count % 8)) - 1) != 0
            })
        {
            return Err(CoordinateCodecError::InvalidTable);
        }

        let actual_frequency: usize = bitmap.iter().map(|byte| byte.count_ones() as usize).sum();
        if actual_frequency != frequency {
            return Err(CoordinateCodecError::InvalidTable);
        }
        if (frequency as u64).saturating_mul(2)
            <= (bitmap_len as u64).saturating_add(TABLE_META_LEN as u64)
        {
            return Err(CoordinateCodecError::InvalidTable);
        }

        for (byte_index, &byte) in bitmap.iter().enumerate() {
            let mut bits = byte;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let coordinate = byte_index * 8 + bit;
                let mask = 1u8 << bit;
                if covered[byte_index] & mask != 0 {
                    return Err(CoordinateCodecError::OverlappingTables);
                }
                covered[byte_index] |= mask;
                output[coordinate] = value;
                total_covered += 1;
                bits &= bits - 1;
            }
        }
    }

    if total_covered.checked_add(residual_count) != Some(count) {
        return Err(CoordinateCodecError::InvalidResidualCount);
    }

    for coordinate in 0..count {
        if covered[coordinate / 8] & (1u8 << (coordinate % 8)) == 0 {
            if offset + 2 > artifact.len() {
                return Err(CoordinateCodecError::Truncated);
            }
            output[coordinate] =
                u16::from_le_bytes(artifact[offset..offset + 2].try_into().unwrap());
            offset += 2;
        }
    }
    if offset != artifact.len() {
        return Err(CoordinateCodecError::InvalidResidualCount);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_original_coordinate_bitmaps_and_roundtrips_exactly() {
        let mut values = Vec::new();
        values.extend(std::iter::repeat(0x3c00u16).take(3000));
        values.extend(std::iter::repeat(0x4000u16).take(2000));
        values.extend((0u16..1000).map(|v| 0x5000 | v));
        let encoded = encode_coordinate_fp16_bits(&values).unwrap();
        assert_eq!(decode_coordinate_fp16_bits(&encoded).unwrap(), values);
        let count = u32::from_le_bytes(encoded[16..20].try_into().unwrap());
        assert_eq!(count, 2);
        let bitmap_len = (values.len() + 7) / 8;
        let first_bitmap = &encoded[FIXED_HEADER_LEN + TABLE_META_LEN
            ..FIXED_HEADER_LEN + TABLE_META_LEN + bitmap_len];
        assert_eq!(first_bitmap[0] & 1, 1);
        assert_eq!(first_bitmap[0] & 2, 0);
    }

    #[test]
    fn rejects_unprofitable_tables_and_preserves_all_raw_values() {
        let values: Vec<u16> = (0..1000).map(|v| v as u16).collect();
        let encoded = encode_coordinate_bf16_bits(&values).unwrap();
        assert_eq!(u32::from_le_bytes(encoded[16..20].try_into().unwrap()), 0);
        assert_eq!(decode_coordinate_bf16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn preserves_signed_zero_nan_payloads_and_residual_order() {
        let mut values = vec![0x0000, 0x8000, 0x7fc1, 0xffc2];
        values.extend(std::iter::repeat(0x3f80).take(1000));
        values.extend(std::iter::repeat(0x0000).take(20));
        let encoded = encode_coordinate_bf16_bits(&values).unwrap();
        assert_eq!(decode_coordinate_bf16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn rejects_overlapping_table_bitmaps() {
        let mut values = Vec::new();
        values.extend(std::iter::repeat(0x3c00u16).take(1000));
        values.extend(std::iter::repeat(0x4000u16).take(1000));
        let mut encoded = encode_coordinate_fp16_bits(&values).unwrap();
        let bitmap_len = (values.len() + 7) / 8;
        let second_bitmap = FIXED_HEADER_LEN + (TABLE_META_LEN + bitmap_len) + TABLE_META_LEN;
        // Move one second-table bit onto coordinate zero, already owned by table one.
        encoded[second_bitmap] |= 1;
        encoded[second_bitmap + 125] &= !1;
        assert!(matches!(
            decode_coordinate_fp16_bits(&encoded),
            Err(CoordinateCodecError::OverlappingTables)
        ));
    }
}
