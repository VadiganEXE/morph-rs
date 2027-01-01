//! Global numerical-table codec for value-exact FP4 E2M1 streams.
//!
//! All tensors encoded into one stream share one 15-symbol numerical alphabet:
//! zero plus the fourteen nonzero E2M1 values. Both signed-zero nibbles are
//! normalized to the single zero symbol (value-exact mode). Frequencies and
//! one canonical Huffman codebook are global to the stream, never per tensor.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

const MAGIC: &[u8; 4] = b"MRF1";
const SYMBOLS: usize = 15;
const HEADER_LEN: usize = 4 + 8 + 8 + SYMBOLS * 8;
const CODE_TO_SYMBOL: [u8; 16] = [
    0, 8, 9, 10, 11, 12, 13, 14,
    0, 1, 2, 3, 4, 5, 6, 7,
];
const SYMBOL_TO_CODE: [u8; SYMBOLS] = [
    0, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TableCodecError {
    Truncated,
    BadMagic,
    InvalidCode(u8),
    InvalidCodebook,
    InvalidBitLength,
    InvalidPadding,
}
impl std::fmt::Display for TableCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for TableCodecError {}

#[derive(Clone, Copy)]
struct Node { left: Option<usize>, right: Option<usize>, symbol: Option<usize> }

fn code_lengths(freq: &[u64; SYMBOLS]) -> [u8; SYMBOLS] {
    let mut nodes = Vec::<Node>::new();
    let mut heap = BinaryHeap::<Reverse<(u64, usize)>>::new();
    for (s, &f) in freq.iter().enumerate() {
        if f != 0 {
            let id = nodes.len();
            nodes.push(Node { left: None, right: None, symbol: Some(s) });
            heap.push(Reverse((f, id)));
        }
    }
    if heap.len() == 1 {
        let Reverse((_, id)) = heap.pop().unwrap();
        let mut out = [0; SYMBOLS];
        out[nodes[id].symbol.unwrap()] = 1;
        return out;
    }
    while heap.len() > 1 {
        let Reverse((fa, a)) = heap.pop().unwrap();
        let Reverse((fb, b)) = heap.pop().unwrap();
        let id = nodes.len();
        nodes.push(Node { left: Some(a), right: Some(b), symbol: None });
        heap.push(Reverse((fa.saturating_add(fb), id)));
    }
    let root = heap.pop().map(|x| x.0.1);
    let mut out = [0u8; SYMBOLS];
    if let Some(root) = root {
        let mut stack = vec![(root, 0u8)];
        while let Some((id, depth)) = stack.pop() {
            let n = nodes[id];
            if let Some(s) = n.symbol {
                out[s] = depth.max(1);
            } else {
                stack.push((n.left.unwrap(), depth + 1));
                stack.push((n.right.unwrap(), depth + 1));
            }
        }
    }
    out
}

fn canonical_codes(lengths: &[u8; SYMBOLS]) -> [(u32, u8); SYMBOLS] {
    let mut order: Vec<usize> = (0..SYMBOLS).filter(|&s| lengths[s] != 0).collect();
    order.sort_by_key(|&s| (lengths[s], s));
    let mut result = [(0u32, 0u8); SYMBOLS];
    let mut code = 0u32;
    let mut previous = 0u8;
    for s in order {
        let len = lengths[s];
        code <<= (len - previous) as u32;
        result[s] = (code, len);
        code += 1;
        previous = len;
    }
    result
}

/// Encodes packed FP4 nibbles using one global value table and canonical
/// Huffman membership stream. Tensor boundaries belong in the outer manifest.
pub fn encode_global_fp4(packed_nibbles: &[u8], element_count: usize) -> Result<Vec<u8>, TableCodecError> {
    if packed_nibbles.len() != (element_count + 1) / 2 {
        return Err(TableCodecError::Truncated);
    }
    if element_count % 2 == 1 && packed_nibbles.last().is_some_and(|b| b & 0xf0 != 0) {
        return Err(TableCodecError::InvalidPadding);
    }
    let mut symbols = Vec::with_capacity(element_count);
    let mut freq = [0u64; SYMBOLS];
    for i in 0..element_count {
        let byte = packed_nibbles[i / 2];
        let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
        let symbol = CODE_TO_SYMBOL[code as usize] as usize;
        symbols.push(symbol);
        freq[symbol] += 1;
    }
    let lengths = code_lengths(&freq);
    let codes = canonical_codes(&lengths);
    let mut bits = Vec::<u8>::new();
    let mut current = 0u8;
    let mut used = 0u8;
    let mut bit_len = 0u64;
    for symbol in symbols {
        let (code, len) = codes[symbol];
        for shift in (0..len).rev() {
            current = (current << 1) | ((code >> shift) as u8 & 1);
            used += 1;
            bit_len += 1;
            if used == 8 {
                bits.push(current);
                current = 0;
                used = 0;
            }
        }
    }
    if used != 0 { bits.push(current << (8 - used)); }

    let mut out = Vec::with_capacity(HEADER_LEN + bits.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(element_count as u64).to_le_bytes());
    out.extend_from_slice(&bit_len.to_le_bytes());
    for f in freq { out.extend_from_slice(&f.to_le_bytes()); }
    out.extend_from_slice(&bits);
    Ok(out)
}

/// Decodes the entire global stream back to conventional packed FP4 nibbles.
pub fn decode_global_fp4(artifact: &[u8]) -> Result<Vec<u8>, TableCodecError> {
    if artifact.len() < HEADER_LEN { return Err(TableCodecError::Truncated); }
    if &artifact[..4] != MAGIC { return Err(TableCodecError::BadMagic); }
    let count = u64::from_le_bytes(artifact[4..12].try_into().unwrap()) as usize;
    let bit_len = u64::from_le_bytes(artifact[12..20].try_into().unwrap()) as usize;
    let mut freq = [0u64; SYMBOLS];
    for (i, f) in freq.iter_mut().enumerate() {
        let p = 20 + i * 8;
        *f = u64::from_le_bytes(artifact[p..p + 8].try_into().unwrap());
    }
    if freq.iter().sum::<u64>() != count { return Err(TableCodecError::InvalidCodebook); }
    let payload = &artifact[HEADER_LEN..];
    if payload.len() != (bit_len + 7) / 8 { return Err(TableCodecError::Truncated); }
    if bit_len % 8 != 0 && payload.last().is_some_and(|b| b & ((1u8 << (8 - bit_len % 8)) - 1) != 0) {
        return Err(TableCodecError::InvalidPadding);
    }
    let lengths = code_lengths(&freq);
    let codes = canonical_codes(&lengths);
    let mut lookup = vec![None; 16 * 32768];
    for (s, &(code, len)) in codes.iter().enumerate() {
        if len != 0 {
            // Decode by accumulating at most 16 bits; this E2M1 alphabet's
            // Huffman tree depth is bounded by 14 for 15 symbols.
            lookup[(len as usize) * 32768 + code as usize] = Some(s);
        }
    }
    let mut out = vec![0u8; (count + 1) / 2];
    let mut symbol_index = 0usize;
    let mut code = 0u32;
    let mut len = 0u8;
    for bit_index in 0..bit_len {
        let bit = (payload[bit_index / 8] >> (7 - bit_index % 8)) & 1;
        code = (code << 1) | bit as u32;
        len += 1;
        let key = (len as usize) * 32768 + code as usize;
        if key < lookup.len() {
            if let Some(symbol) = lookup[key] {
                let nibble = SYMBOL_TO_CODE[symbol];
                if symbol_index % 2 == 0 { out[symbol_index / 2] = nibble; }
                else { out[symbol_index / 2] |= nibble << 4; }
                symbol_index += 1;
                code = 0;
                len = 0;
                if symbol_index == count { break; }
            }
        }
        if len > 15 { return Err(TableCodecError::InvalidCodebook); }
    }
    if symbol_index != count { return Err(TableCodecError::Truncated); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_fp4_values_roundtrip_and_artifact_is_smaller_on_skewed_data() {
        let mut codes = Vec::new();
        for i in 0..16 { codes.extend(std::iter::repeat(i as u8).take(100)); }
        // Include a strongly skewed section resembling zero-heavy FP4 tensors.
        codes.extend(std::iter::repeat(0u8).take(20_000));
        let normalized: Vec<u8> = codes.iter().map(|&c| if c == 8 { 0 } else { c }).collect();
        let packed = super::super::pack_fp4_codes(&normalized).unwrap();
        let artifact = encode_global_fp4(&packed, codes.len()).unwrap();
        let rebuilt = decode_global_fp4(&artifact).unwrap();
        assert_eq!(rebuilt, packed);
        assert!(artifact.len() < packed.len(), "artifact {} >= source {}", artifact.len(), packed.len());
    }

    #[test]
    fn rejects_bad_lengths_and_padding() {
        assert!(matches!(encode_global_fp4(&[0], 3), Err(TableCodecError::Truncated)));
        assert!(matches!(encode_global_fp4(&[0xf0], 1), Err(TableCodecError::InvalidPadding)));
        assert!(matches!(decode_global_fp4(b"bad"), Err(TableCodecError::Truncated)));
    }

    #[test]
    fn handles_single_symbol_stream() {
        let packed = vec![0u8; 500];
        let encoded = encode_global_fp4(&packed, 1000).unwrap();
        assert_eq!(decode_global_fp4(&encoded).unwrap(), packed);
    }
}
