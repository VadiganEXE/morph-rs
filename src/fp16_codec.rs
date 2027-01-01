//! Exact 16-bit floating-point bit-pattern tables (IEEE FP16 and BF16).
//!
//! A value receives a shared global table only when it occurs more than
//! MIN_TABLE_FREQUENCY times. Values occurring 10 times or fewer are stored
//! as exact 16-bit residuals at their original coordinates. FP16 and BF16
//! use the same codec because both source formats are represented by u16
//! words; the codec never converts through f32 or decimal text.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

const MAGIC: &[u8; 8] = b"MRF16\0\x01\0";
pub const MIN_TABLE_FREQUENCY: u64 = 10;
const FIXED_HEADER_LEN: usize = 8 + 8 + 4 + 8 + 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fp16CodecError {
    Truncated,
    BadMagic,
    InvalidHeader,
    InvalidTable,
    InvalidCodebook,
    InvalidBitLength,
    InvalidPadding,
    CodeTooLong,
}
impl std::fmt::Display for Fp16CodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for Fp16CodecError {}

#[derive(Clone, Copy)]
struct Node { left: Option<usize>, right: Option<usize>, symbol: Option<usize> }

fn make_lengths(freq: &[u64]) -> Result<Vec<u8>, Fp16CodecError> {
    let mut lengths = vec![0u8; freq.len()];
    let mut nodes = Vec::<Node>::new();
    let mut heap = BinaryHeap::<Reverse<(u64, usize)>>::new();
    for (symbol, &f) in freq.iter().enumerate() {
        if f != 0 {
            let id = nodes.len();
            nodes.push(Node { left: None, right: None, symbol: Some(symbol) });
            heap.push(Reverse((f, id)));
        }
    }
    if heap.is_empty() { return Ok(lengths); }
    if heap.len() == 1 {
        let Reverse((_, id)) = heap.pop().unwrap();
        lengths[nodes[id].symbol.unwrap()] = 1;
        return Ok(lengths);
    }
    while heap.len() > 1 {
        let Reverse((fa, a)) = heap.pop().unwrap();
        let Reverse((fb, b)) = heap.pop().unwrap();
        let id = nodes.len();
        nodes.push(Node { left: Some(a), right: Some(b), symbol: None });
        heap.push(Reverse((fa.checked_add(fb).ok_or(Fp16CodecError::InvalidHeader)?, id)));
    }
    let Reverse((_, root)) = heap.pop().unwrap();
    let mut stack = vec![(root, 0u16)];
    while let Some((id, depth)) = stack.pop() {
        let node = nodes[id];
        if let Some(symbol) = node.symbol {
            if depth > 32 { return Err(Fp16CodecError::CodeTooLong); }
            lengths[symbol] = depth.max(1) as u8;
        } else {
            let next = depth + 1;
            stack.push((node.left.unwrap(), next));
            stack.push((node.right.unwrap(), next));
        }
    }
    Ok(lengths)
}

fn canonical_codes(lengths: &[u8]) -> Result<Vec<(u32, u8)>, Fp16CodecError> {
    let mut order: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] != 0).collect();
    order.sort_by_key(|&i| (lengths[i], i));
    let mut result = vec![(0u32, 0u8); lengths.len()];
    let mut code = 0u64;
    let mut previous = 0u8;
    for symbol in order {
        let len = lengths[symbol];
        if len > 32 { return Err(Fp16CodecError::CodeTooLong); }
        code = code.checked_shl((len - previous) as u32).ok_or(Fp16CodecError::CodeTooLong)?;
        if code >= (1u64 << len) { return Err(Fp16CodecError::InvalidCodebook); }
        result[symbol] = (code as u32, len);
        code += 1;
        previous = len;
    }
    Ok(result)
}

fn write_bits(out: &mut Vec<u8>, current: &mut u8, used: &mut u8, value: u32, len: u8) {
    for shift in (0..len).rev() {
        *current = (*current << 1) | ((value >> shift) as u8 & 1);
        *used += 1;
        if *used == 8 { out.push(*current); *current = 0; *used = 0; }
    }
}
fn finish_bits(out: &mut Vec<u8>, current: u8, used: u8) {
    if used != 0 { out.push(current << (8 - used)); }
}

/// Encodes exact IEEE FP16 storage words. No float conversion is performed.
pub fn encode_global_fp16_bits(values: &[u16]) -> Result<Vec<u8>, Fp16CodecError> {
    encode_words(values)
}

/// Encodes exact BF16 storage words. No float conversion is performed.
pub fn encode_global_bf16_bits(values: &[u16]) -> Result<Vec<u8>, Fp16CodecError> {
    encode_words(values)
}

fn encode_words(values: &[u16]) -> Result<Vec<u8>, Fp16CodecError> {
    let mut counts = BTreeMap::<u16, u64>::new();
    for &value in values {
        *counts.entry(value).or_default() += 1;
    }
    // Only values actually present and occurring at least 11 times get tables.
    let tables: Vec<(u16, u64)> = counts.into_iter()
        .filter(|(_, count)| *count > MIN_TABLE_FREQUENCY).collect();
    let table_index: HashMap<u16, usize> = tables.iter().enumerate()
        .map(|(i, (value, _))| (*value, i)).collect();
    let residual_count = values.iter().filter(|v| !table_index.contains_key(v)).count();
    let mut frequencies: Vec<u64> = tables.iter().map(|(_, count)| *count).collect();
    frequencies.push(residual_count as u64); // final symbol is ESC + raw u16

    let lengths = make_lengths(&frequencies)?;
    let codes = canonical_codes(&lengths)?;
    let mut stream = Vec::new();
    let mut current = 0u8;
    let mut used = 0u8;
    let mut bit_len = 0u64;
    for value in values {
        let symbol = table_index.get(value).copied().unwrap_or(tables.len());
        let (code, len) = codes[symbol];
        write_bits(&mut stream, &mut current, &mut used, code, len);
        bit_len += len as u64;
        if symbol == tables.len() {
            write_bits(&mut stream, &mut current, &mut used, *value as u32, 16);
            bit_len += 16;
        }
    }
    finish_bits(&mut stream, current, used);

    let table_count = u32::try_from(tables.len()).map_err(|_| Fp16CodecError::InvalidHeader)?;
    let mut out = Vec::with_capacity(FIXED_HEADER_LEN + tables.len() * 10 + stream.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(values.len() as u64).to_le_bytes());
    out.extend_from_slice(&table_count.to_le_bytes());
    out.extend_from_slice(&(residual_count as u64).to_le_bytes());
    out.extend_from_slice(&bit_len.to_le_bytes());
    for (value, count) in tables {
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
    }
    out.extend_from_slice(&stream);
    Ok(out)
}

/// Decodes either FP16 or BF16 words exactly. The caller retains the source
/// dtype from tensor metadata; this function returns the original u16 words.
pub fn decode_global_fp16_bits(artifact: &[u8]) -> Result<Vec<u16>, Fp16CodecError> {
    decode_words(artifact)
}
pub fn decode_global_bf16_bits(artifact: &[u8]) -> Result<Vec<u16>, Fp16CodecError> {
    decode_words(artifact)
}

fn decode_words(artifact: &[u8]) -> Result<Vec<u16>, Fp16CodecError> {
    if artifact.len() < FIXED_HEADER_LEN { return Err(Fp16CodecError::Truncated); }
    if &artifact[..8] != MAGIC { return Err(Fp16CodecError::BadMagic); }
    let u32_at = |p: usize| u32::from_le_bytes(artifact[p..p + 4].try_into().unwrap());
    let u64_at = |p: usize| u64::from_le_bytes(artifact[p..p + 8].try_into().unwrap());
    let count = usize::try_from(u64_at(8)).map_err(|_| Fp16CodecError::InvalidHeader)?;
    let table_count = u32_at(16) as usize;
    let residual_count = usize::try_from(u64_at(20)).map_err(|_| Fp16CodecError::InvalidHeader)?;
    let bit_len = usize::try_from(u64_at(28)).map_err(|_| Fp16CodecError::InvalidBitLength)?;
    if residual_count > count || table_count > 65536 { return Err(Fp16CodecError::InvalidHeader); }
    let table_bytes = table_count.checked_mul(10).ok_or(Fp16CodecError::InvalidHeader)?;
    let stream_start = FIXED_HEADER_LEN.checked_add(table_bytes).ok_or(Fp16CodecError::InvalidHeader)?;
    if stream_start > artifact.len() { return Err(Fp16CodecError::Truncated); }

    let mut table_values = Vec::with_capacity(table_count);
    let mut frequencies = Vec::with_capacity(table_count + 1);
    let mut previous = None;
    let mut table_total = 0u64;
    for i in 0..table_count {
        let p = FIXED_HEADER_LEN + i * 10;
        let value = u16::from_le_bytes(artifact[p..p + 2].try_into().unwrap());
        let frequency = u64::from_le_bytes(artifact[p + 2..p + 10].try_into().unwrap());
        if frequency <= MIN_TABLE_FREQUENCY || previous.is_some_and(|v| v >= value) {
            return Err(Fp16CodecError::InvalidTable);
        }
        previous = Some(value);
        table_total = table_total.checked_add(frequency).ok_or(Fp16CodecError::InvalidHeader)?;
        table_values.push(value);
        frequencies.push(frequency);
    }
    frequencies.push(residual_count as u64);
    if table_total.checked_add(residual_count as u64) != Some(count as u64) {
        return Err(Fp16CodecError::InvalidHeader);
    }
    let stream_len = bit_len.checked_add(7).ok_or(Fp16CodecError::InvalidBitLength)? / 8;
    let expected_len = stream_start.checked_add(stream_len).ok_or(Fp16CodecError::InvalidBitLength)?;
    if artifact.len() != expected_len { return Err(Fp16CodecError::Truncated); }
    let stream = &artifact[stream_start..];
    if bit_len % 8 != 0 && stream.last().is_some_and(|b| b & ((1u8 << (8 - bit_len % 8)) - 1) != 0) {
        return Err(Fp16CodecError::InvalidPadding);
    }

    let lengths = make_lengths(&frequencies)?;
    let codes = canonical_codes(&lengths)?;
    let mut lookup = HashMap::<(u8, u32), usize>::new();
    for (symbol, &(code, len)) in codes.iter().enumerate() {
        if len != 0 { lookup.insert((len, code), symbol); }
    }

    let mut out = Vec::with_capacity(count);
    let mut actual_frequencies = vec![0u64; table_count + 1];
    let mut bit_pos = 0usize;
    for _ in 0..count {
        let mut code = 0u32;
        let mut decoded = None;
        for len in 1..=32u8 {
            if bit_pos >= bit_len { return Err(Fp16CodecError::Truncated); }
            let bit = (stream[bit_pos / 8] >> (7 - bit_pos % 8)) & 1;
            bit_pos += 1;
            code = (code << 1) | bit as u32;
            if let Some(&symbol) = lookup.get(&(len, code)) {
                decoded = Some(symbol);
                break;
            }
        }
        let symbol = decoded.ok_or(Fp16CodecError::InvalidCodebook)?;
        actual_frequencies[symbol] += 1;
        if symbol == table_count {
            if bit_pos.checked_add(16).filter(|&end| end <= bit_len).is_none() {
                return Err(Fp16CodecError::Truncated);
            }
            let mut raw = 0u16;
            for _ in 0..16 {
                let bit = (stream[bit_pos / 8] >> (7 - bit_pos % 8)) & 1;
                bit_pos += 1;
                raw = (raw << 1) | bit as u16;
            }
            out.push(raw);
        } else {
            out.push(table_values[symbol]);
        }
    }
    if bit_pos != bit_len { return Err(Fp16CodecError::InvalidBitLength); }
    if actual_frequencies != frequencies { return Err(Fp16CodecError::InvalidCodebook); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_values_occurring_more_than_ten_times_get_tables() {
        let mut values = Vec::new();
        values.extend(std::iter::repeat(0x3c00u16).take(100)); // FP16 1.0
        values.extend(std::iter::repeat(0x3f80u16).take(11));  // BF16 1.0 bit pattern
        values.extend(std::iter::repeat(0x3555u16).take(10));  // residual at threshold
        values.extend(std::iter::repeat(0x3556u16).take(1));   // singleton residual
        values.extend(std::iter::repeat(0x8000u16).take(3));   // preserve negative zero bits
        let encoded = encode_global_fp16_bits(&values).unwrap();
        assert_eq!(decode_global_fp16_bits(&encoded).unwrap(), values);
        let table_count = u32::from_le_bytes(encoded[16..20].try_into().unwrap());
        let residual_count = u64::from_le_bytes(encoded[20..28].try_into().unwrap());
        assert_eq!(table_count, 2);
        assert_eq!(residual_count, 14);
    }

    #[test]
    fn all_values_can_be_residuals_and_empty_stream_roundtrips() {
        let values = [0x0001u16, 0x7c00, 0xfc00, 0x7e01, 0x8000];
        let encoded = encode_global_bf16_bits(&values).unwrap();
        assert_eq!(decode_global_bf16_bits(&encoded).unwrap(), values);
        let empty = encode_global_fp16_bits(&[]).unwrap();
        assert!(decode_global_fp16_bits(&empty).unwrap().is_empty());
    }

    #[test]
    fn repeated_table_values_roundtrip_exactly() {
        let values: Vec<u16> = (0..=255).flat_map(|i| std::iter::repeat(i as u16).take(32)).collect();
        let encoded = encode_global_fp16_bits(&values).unwrap();
        assert_eq!(decode_global_fp16_bits(&encoded).unwrap(), values);
    }

    #[test]
    fn rejects_corrupt_header_and_padding() {
        let values = vec![0x3c00u16; 100];
        let mut encoded = encode_global_fp16_bits(&values).unwrap();
        let last = encoded.len() - 1;
        encoded[last] |= 1;
        assert!(matches!(decode_global_fp16_bits(&encoded), Err(Fp16CodecError::InvalidPadding)));
        let mut bad = encode_global_fp16_bits(&values).unwrap();
        bad[0] = b'X';
        assert!(matches!(decode_global_fp16_bits(&bad), Err(Fp16CodecError::BadMagic)));
    }
}
