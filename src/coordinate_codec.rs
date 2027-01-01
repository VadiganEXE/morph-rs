//! Exact FP16/BF16 aligned coordinate graphs.
//!
//! Each profitable nonzero u16 pattern owns a graph on the original tensor
//! coordinate axis. The graph stores the inclusive span from its first to last
//! occurrence, with one membership bit per coordinate inside that span.
//! Coordinates not covered by a value graph are residuals or implicit +0.
//! If a tensor contains no +0, residual coordinates are the complement of all
//! value graphs and need no position map. If +0 exists, a single residual
//! presence bitmap distinguishes residual values from implicit zeroes.
//! The complete artifact is compared with dense raw u16 storage.

use std::collections::BTreeMap;

const MAGIC: &[u8; 8] = b"MRC16\0\x02\0";
const HEADER_LEN: usize = 8 + 8 + 1 + 4 + 8 + 1;
const TABLE_META_LEN: usize = 2 + 8 + 8;
const MODE_RAW: u8 = 0;
const MODE_GRAPHS: u8 = 1;
const RESIDUAL_COMPLEMENT: u8 = 0;
const RESIDUAL_BITMAP: u8 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinateCodecError {
    Truncated,
    BadMagic,
    InvalidHeader,
    InvalidTable,
    OverlappingTables,
    InvalidResiduals,
}
impl std::fmt::Display for CoordinateCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for CoordinateCodecError {}

/// Encodes exact IEEE FP16 words as aligned value graphs where profitable.
pub fn encode_coordinate_fp16_bits(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    encode_words(values)
}

/// Encodes exact BF16 words as aligned value graphs where profitable.
pub fn encode_coordinate_bf16_bits(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    encode_words(values)
}

#[derive(Debug)]
struct Candidate {
    value: u16,
    start: usize,
    span: usize,
    positions: Vec<usize>,
}

fn bitset_len(count: usize) -> usize {
    count / 8 + if count % 8 == 0 { 0 } else { 1 }
}

fn put_u64(out: &mut Vec<u8>, value: usize) -> Result<(), CoordinateCodecError> {
    let value = u64::try_from(value).map_err(|_| CoordinateCodecError::InvalidHeader)?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn encode_words(values: &[u16]) -> Result<Vec<u8>, CoordinateCodecError> {
    let mut occurrences = BTreeMap::<u16, Vec<usize>>::new();
    for (coordinate, &value) in values.iter().enumerate() {
        // Positive zero is represented by the absence of every graph.
        if value != 0 {
            occurrences.entry(value).or_default().push(coordinate);
        }
    }

    let mut candidates = Vec::<Candidate>::new();
    for (value, positions) in occurrences {
        if positions.len() <= 10 {
            continue;
        }
        let start = positions[0];
        let span = positions[positions.len() - 1] - start + 1;
        let graph_cost = bitset_len(span) + TABLE_META_LEN;
        let raw_cost = positions.len().saturating_mul(2);
        if graph_cost < raw_cost {
            candidates.push(Candidate { value, start, span, positions });
        }
    }

    // A shared ownership bitset avoids a bool-per-coordinate allocation.
    let mut owned = vec![0u8; bitset_len(values.len())];
    let mut table_covered = 0usize;
    for candidate in &candidates {
        table_covered += candidate.positions.len();
        for &coordinate in &candidate.positions {
            owned[coordinate / 8] |= 1u8 << (coordinate % 8);
        }
    }
    let residual_count = values.iter().enumerate()
        .filter(|(coordinate, value)| {
            **value != 0 && owned[*coordinate / 8] & (1u8 << (*coordinate % 8)) == 0
        })
        .count();
    let zero_count = values.len()
        .checked_sub(table_covered)
        .and_then(|n| n.checked_sub(residual_count))
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    let residual_mode = if zero_count == 0 {
        RESIDUAL_COMPLEMENT
    } else {
        RESIDUAL_BITMAP
    };

    let mut graph_artifact = Vec::new();
    graph_artifact.extend_from_slice(MAGIC);
    put_u64(&mut graph_artifact, values.len())?;
    graph_artifact.push(MODE_GRAPHS);
    graph_artifact.extend_from_slice(
        &u32::try_from(candidates.len()).map_err(|_| CoordinateCodecError::InvalidHeader)?.to_le_bytes()
    );
    put_u64(&mut graph_artifact, residual_count)?;
    graph_artifact.push(residual_mode);

    for candidate in &candidates {
        graph_artifact.extend_from_slice(&candidate.value.to_le_bytes());
        put_u64(&mut graph_artifact, candidate.start)?;
        put_u64(&mut graph_artifact, candidate.span)?;
        let mut bitmap = vec![0u8; bitset_len(candidate.span)];
        for &coordinate in &candidate.positions {
            let local = coordinate - candidate.start;
            bitmap[local / 8] |= 1u8 << (local % 8);
        }
        graph_artifact.extend_from_slice(&bitmap);
    }

    // When zeros exist, mark only residual coordinates. Otherwise every
    // coordinate not owned by a value graph is necessarily a residual.
    if residual_mode == RESIDUAL_BITMAP {
        let mut residual_bitmap = vec![0u8; bitset_len(values.len())];
        for (coordinate, &value) in values.iter().enumerate() {
            if value != 0 && owned[coordinate / 8] & (1u8 << (coordinate % 8)) == 0 {
                residual_bitmap[coordinate / 8] |= 1u8 << (coordinate % 8);
            }
        }
        graph_artifact.extend_from_slice(&residual_bitmap);
    }

    // Residual values stay in original coordinate order; no per-weight symbol
    // IDs or coordinate integers are emitted.
    for (coordinate, &value) in values.iter().enumerate() {
        let is_owned = owned[coordinate / 8] & (1u8 << (coordinate % 8)) != 0;
        if value != 0 && !is_owned {
            graph_artifact.extend_from_slice(&value.to_le_bytes());
        }
    }

    let raw_len = HEADER_LEN.checked_add(values.len().checked_mul(2)
        .ok_or(CoordinateCodecError::InvalidHeader)?)
        .ok_or(CoordinateCodecError::InvalidHeader)?;
    if graph_artifact.len() < raw_len {
        return Ok(graph_artifact);
    }

    let mut raw = Vec::with_capacity(raw_len);
    raw.extend_from_slice(MAGIC);
    put_u64(&mut raw, values.len())?;
    raw.push(MODE_RAW);
    raw.extend_from_slice(&0u32.to_le_bytes());
    put_u64(&mut raw, 0)?;
    raw.push(RESIDUAL_COMPLEMENT);
    for &value in values {
        raw.extend_from_slice(&value.to_le_bytes());
    }
    Ok(raw)
}

/// Decodes an aligned FP16 value-graph artifact into exact original u16 words.
pub fn decode_coordinate_fp16_bits(
    artifact: &[u8],
) -> Result<Vec<u16>, CoordinateCodecError> {
    decode_words(artifact)
}

/// Decodes an aligned BF16 value-graph artifact into exact original u16 words.
pub fn decode_coordinate_bf16_bits(
    artifact: &[u8],
) -> Result<Vec<u16>, CoordinateCodecError> {
    decode_words(artifact)
}

fn decode_words(artifact: &[u8]) -> Result<Vec<u16>, CoordinateCodecError> {
    if artifact.len() < HEADER_LEN {
        return Err(CoordinateCodecError::Truncated);
    }
    if &artifact[..8] != MAGIC {
        return Err(CoordinateCodecError::BadMagic);
    }
    let count = usize::try_from(u64::from_le_bytes(artifact[8..16].try_into().unwrap()))
        .map_err(|_| CoordinateCodecError::InvalidHeader)?;
    let mode = artifact[16];
    let table_count = u32::from_le_bytes(artifact[17..21].try_into().unwrap()) as usize;
    let residual_count = usize::try_from(u64::from_le_bytes(artifact[21..29].try_into().unwrap()))
        .map_err(|_| CoordinateCodecError::InvalidHeader)?;
    let residual_mode = artifact[29];

    if mode == MODE_RAW {
        if table_count != 0 || residual_count != 0 || residual_mode != RESIDUAL_COMPLEMENT {
            return Err(CoordinateCodecError::InvalidHeader);
        }
        let expected = HEADER_LEN.checked_add(count.checked_mul(2)
            .ok_or(CoordinateCodecError::InvalidHeader)?)
            .ok_or(CoordinateCodecError::InvalidHeader)?;
        if artifact.len() != expected {
            return Err(CoordinateCodecError::Truncated);
        }
        let mut output = Vec::with_capacity(count);
        for pair in artifact[HEADER_LEN..].chunks_exact(2) {
            output.push(u16::from_le_bytes([pair[0], pair[1]]));
        }
        return Ok(output);
    }
    if mode != MODE_GRAPHS || table_count > 65536 || residual_count > count
        || residual_mode > RESIDUAL_BITMAP
    {
        return Err(CoordinateCodecError::InvalidHeader);
    }

    let mut output = vec![0u16; count];
    let mut covered = vec![0u8; bitset_len(count)];
    let mut total_covered = 0usize;
    let mut offset = HEADER_LEN;
    let mut previous_value: Option<u16> = None;

    for _ in 0..table_count {
        let meta_end = offset.checked_add(TABLE_META_LEN).ok_or(CoordinateCodecError::InvalidHeader)?;
        if meta_end > artifact.len() {
            return Err(CoordinateCodecError::Truncated);
        }
        let value = u16::from_le_bytes([artifact[offset], artifact[offset + 1]]);
        let start = usize::try_from(u64::from_le_bytes(artifact[offset + 2..offset + 10].try_into().unwrap()))
            .map_err(|_| CoordinateCodecError::InvalidTable)?;
        let span = usize::try_from(u64::from_le_bytes(artifact[offset + 10..offset + 18].try_into().unwrap()))
            .map_err(|_| CoordinateCodecError::InvalidTable)?;
        offset = meta_end;
        if value == 0 || span == 0 || previous_value.map_or(false, |v| v >= value) {
            return Err(CoordinateCodecError::InvalidTable);
        }
        previous_value = Some(value);
        let end = start.checked_add(span).ok_or(CoordinateCodecError::InvalidTable)?;
        if end > count {
            return Err(CoordinateCodecError::InvalidTable);
        }
        let bitmap_len = bitset_len(span);
        let bitmap_end = offset.checked_add(bitmap_len).ok_or(CoordinateCodecError::InvalidTable)?;
        if bitmap_end > artifact.len() {
            return Err(CoordinateCodecError::Truncated);
        }
        let bitmap = &artifact[offset..bitmap_end];
        offset = bitmap_end;
        if span % 8 != 0 && bitmap.last().map_or(false, |last| {
            last & !((1u8 << (span % 8)) - 1) != 0
        }) {
            return Err(CoordinateCodecError::InvalidTable);
        }
        let frequency: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
        if frequency <= 10 || bitmap.first().map_or(true, |b| b & 1 == 0) {
            return Err(CoordinateCodecError::InvalidTable);
        }
        let last_local = span - 1;
        if bitmap[last_local / 8] & (1u8 << (last_local % 8)) == 0 {
            return Err(CoordinateCodecError::InvalidTable);
        }
        for (byte_index, &byte) in bitmap.iter().enumerate() {
            let mut bits = byte;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let coordinate = start + byte_index * 8 + bit;
                if coordinate >= end {
                    return Err(CoordinateCodecError::InvalidTable);
                }
                let mask = 1u8 << (coordinate % 8);
                if covered[coordinate / 8] & mask != 0 {
                    return Err(CoordinateCodecError::OverlappingTables);
                }
                covered[coordinate / 8] |= mask;
                output[coordinate] = value;
                total_covered += 1;
                bits &= bits - 1;
            }
        }
    }

    let residual_bitmap = if residual_mode == RESIDUAL_BITMAP {
        let bitmap_len = bitset_len(count);
        let bitmap_end = offset.checked_add(bitmap_len).ok_or(CoordinateCodecError::InvalidResiduals)?;
        if bitmap_end > artifact.len() {
            return Err(CoordinateCodecError::Truncated);
        }
        let bitmap = &artifact[offset..bitmap_end];
        offset = bitmap_end;
        if count % 8 != 0 && bitmap.last().map_or(false, |last| {
            last & !((1u8 << (count % 8)) - 1) != 0
        }) {
            return Err(CoordinateCodecError::InvalidResiduals);
        }
        let actual: usize = bitmap.iter().map(|b| b.count_ones() as usize).sum();
        if actual != residual_count {
            return Err(CoordinateCodecError::InvalidResiduals);
        }
        for (byte_index, &byte) in bitmap.iter().enumerate() {
            if byte & covered[byte_index] != 0 {
                return Err(CoordinateCodecError::OverlappingTables);
            }
        }
        Some(bitmap)
    } else {
        if count.checked_sub(total_covered) != Some(residual_count) {
            return Err(CoordinateCodecError::InvalidResiduals);
        }
        None
    };

    let mut values_read = 0usize;
    for coordinate in 0..count {
        let is_residual = match residual_bitmap {
            Some(bitmap) => bitmap[coordinate / 8] & (1u8 << (coordinate % 8)) != 0,
            None => covered[coordinate / 8] & (1u8 << (coordinate % 8)) == 0,
        };
        if is_residual {
            let end = offset.checked_add(2).ok_or(CoordinateCodecError::Truncated)?;
            if end > artifact.len() {
                return Err(CoordinateCodecError::Truncated);
            }
            let value = u16::from_le_bytes([artifact[offset], artifact[offset + 1]]);
            offset = end;
            if value == 0 {
                return Err(CoordinateCodecError::InvalidResiduals);
            }
            output[coordinate] = value;
            values_read += 1;
        }
    }
    if values_read != residual_count || offset != artifact.len() {
        return Err(CoordinateCodecError::InvalidResiduals);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_graphs_preserve_shared_original_coordinates() {
        let mut values = vec![0u16; 4096];
        for i in 0..100 {
            values[i] = 0x3c00;
            values[100 + i] = 0x4000;
        }
        let encoded = encode_coordinate_fp16_bits(&values).unwrap();
        let decoded = decode_coordinate_fp16_bits(&encoded).unwrap();
        assert_eq!(decoded, values);
        assert_eq!(encoded[16], MODE_GRAPHS);
        assert_eq!(u32::from_le_bytes(encoded[17..21].try_into().unwrap()), 2);
    }

    #[test]
    fn no_zero_tensor_uses_table_complement_for_residual_coordinates() {
        let mut values: Vec<u16> = (0..4096).map(|i| (0x5000 + i) as u16).collect();
        for value in &mut values[..100] {
            *value = 0x3c00;
        }
        let encoded = encode_coordinate_bf16_bits(&values).unwrap();
        assert_eq!(encoded[16], MODE_GRAPHS);
        assert_eq!(encoded[29], RESIDUAL_COMPLEMENT);
        assert!(encoded.len() < HEADER_LEN + values.len() * 2);
        assert_eq!(decode_coordinate_bf16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn raw_fallback_wins_when_graphs_and_residuals_cost_more() {
        let values: Vec<u16> = (0..4096).map(|i| (i + 1) as u16).collect();
        let encoded = encode_coordinate_bf16_bits(&values).unwrap();
        assert_eq!(encoded[16], MODE_RAW);
        assert_eq!(decode_coordinate_bf16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn zero_is_implicit_and_residuals_keep_exact_coordinates() {
        let mut values = vec![0u16; 8192];
        values[0] = 0x8000; // preserve negative zero as a nonzero bit pattern
        values[7] = 0x7fc1; // NaN payload
        for i in 100..3000 {
            values[i * 2] = 0x3c00;
        }
        let encoded = encode_coordinate_bf16_bits(&values).unwrap();
        assert_eq!(encoded[29], RESIDUAL_BITMAP);
        assert_eq!(decode_coordinate_bf16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn rejects_corrupt_graph_spans() {
        let mut values = vec![0u16; 4096];
        for i in 0..100 {
            values[i] = 0x3c00;
        }
        let mut encoded = encode_coordinate_fp16_bits(&values).unwrap();
        assert_eq!(encoded[16], MODE_GRAPHS);
        // First table span starts at byte 30; make its start exceed the tensor.
        encoded[32..40].fill(0xff);
        assert!(decode_coordinate_fp16_bits(&encoded).is_err());
    }
}
