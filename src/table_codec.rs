//! Global FP4 numerical tables with a shared coordinate domain.
//!
//! A coordinate's presence bit is zero for numerical zero (zero has no table)
//! and one for a nonzero value. Present coordinates are assigned to exactly
//! one of fourteen global E2M1 value tables. The ordered table-membership
//! stream is Huffman-coded using one codebook shared by the entire artifact.
//! Both signed-zero nibbles normalize to absence in value-exact mode.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

const MAGIC: &[u8; 4] = b"MRF2";
const TABLES: usize = 14;
const HEADER_LEN: usize = 4 + 8 * 4 + TABLES * 8;
// Table order: -6, -4, -3, -2, -1.5, -1, -0.5, +0.5, +1, +1.5, +2, +3, +4, +6.
const CODE_TO_TABLE: [i8; 16] = [
    -1, 7, 8, 9, 10, 11, 12, 13,
    -1, 6, 5, 4, 3, 2, 1, 0,
];
const TABLE_TO_CODE: [u8; TABLES] = [15, 14, 13, 12, 11, 10, 9, 1, 2, 3, 4, 5, 6, 7];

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
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "{self:?}") }
}
impl std::error::Error for TableCodecError {}

#[derive(Clone, Copy)]
struct Node { left: Option<usize>, right: Option<usize>, symbol: Option<usize> }

fn code_lengths(freq: &[u64; TABLES]) -> [u8; TABLES] {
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
        let mut out = [0; TABLES];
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
    let mut out = [0u8; TABLES];
    if let Some(Reverse((_, root))) = heap.pop() {
        let mut stack = vec![(root, 0u8)];
        while let Some((id, depth)) = stack.pop() {
            let n = nodes[id];
            if let Some(s) = n.symbol { out[s] = depth.max(1); }
            else {
                stack.push((n.left.unwrap(), depth + 1));
                stack.push((n.right.unwrap(), depth + 1));
            }
        }
    }
    out
}

fn canonical_codes(lengths: &[u8; TABLES]) -> [(u32, u8); TABLES] {
    let mut order: Vec<usize> = (0..TABLES).filter(|&s| lengths[s] != 0).collect();
    order.sort_by_key(|&s| (lengths[s], s));
    let mut result = [(0u32, 0u8); TABLES];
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

fn append_bits(out: &mut Vec<u8>, current: &mut u8, used: &mut u8, value: u32, len: u8) {
    for shift in (0..len).rev() {
        *current = (*current << 1) | ((value >> shift) as u8 & 1);
        *used += 1;
        if *used == 8 {
            out.push(*current);
            *current = 0;
            *used = 0;
        }
    }
}
fn finish_bits(out: &mut Vec<u8>, current: u8, used: u8) {
    if used != 0 { out.push(current << (8 - used)); }
}

/// Encodes packed FP4 E2M1 nibbles into a global 14-table representation.
/// The presence bitmap spans all coordinates; zero coordinates have no table
/// membership. Nonzero coordinates belong to exactly one shared value table.
pub fn encode_global_fp4(packed_nibbles: &[u8], element_count: usize) -> Result<Vec<u8>, TableCodecError> {
    if packed_nibbles.len() != (element_count + 1) / 2 { return Err(TableCodecError::Truncated); }
    if element_count % 2 == 1 && packed_nibbles.last().is_some_and(|b| b & 0xf0 != 0) {
        return Err(TableCodecError::InvalidPadding);
    }

    let mut presence = Vec::with_capacity((element_count + 7) / 8);
    let mut presence_byte = 0u8;
    let mut presence_used = 0u8;
    let mut members = Vec::<usize>::new();
    let mut freq = [0u64; TABLES];
    for i in 0..element_count {
        let byte = packed_nibbles[i / 2];
        let code = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
        let table = CODE_TO_TABLE[code as usize];
        let present = table >= 0;
        presence_byte = (presence_byte << 1) | u8::from(present);
        presence_used += 1;
        if presence_used == 8 {
            presence.push(presence_byte);
            presence_byte = 0;
            presence_used = 0;
        }
        if present {
            let t = table as usize;
            members.push(t);
            freq[t] += 1;
        }
    }
    finish_bits(&mut presence, presence_byte, presence_used);

    let lengths = code_lengths(&freq);
    let codes = canonical_codes(&lengths);
    let mut membership = Vec::new();
    let mut current = 0u8;
    let mut used = 0u8;
    let mut membership_bit_len = 0u64;
    for table in members {
        let (code, len) = codes[table];
        append_bits(&mut membership, &mut current, &mut used, code, len);
        membership_bit_len += len as u64;
    }
    finish_bits(&mut membership, current, used);

    let mut out = Vec::with_capacity(HEADER_LEN + presence.len() + membership.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(element_count as u64).to_le_bytes());
    out.extend_from_slice(&(freq.iter().sum::<u64>()).to_le_bytes());
    out.extend_from_slice(&(element_count as u64).to_le_bytes());
    out.extend_from_slice(&membership_bit_len.to_le_bytes());
    for f in freq { out.extend_from_slice(&f.to_le_bytes()); }
    out.extend_from_slice(&presence);
    out.extend_from_slice(&membership);
    Ok(out)
}

/// Rebuilds conventional packed FP4 E2M1 nibbles from a global table artifact.
pub fn decode_global_fp4(artifact: &[u8]) -> Result<Vec<u8>, TableCodecError> {
    if artifact.len() < HEADER_LEN { return Err(TableCodecError::Truncated); }
    if &artifact[..4] != MAGIC { return Err(TableCodecError::BadMagic); }
    let read_u64 = |p: usize| u64::from_le_bytes(artifact[p..p + 8].try_into().unwrap());
    let count = usize::try_from(read_u64(4)).map_err(|_| TableCodecError::InvalidBitLength)?;
    let nonzero = usize::try_from(read_u64(12)).map_err(|_| TableCodecError::InvalidBitLength)?;
    let presence_bit_len = usize::try_from(read_u64(20)).map_err(|_| TableCodecError::InvalidBitLength)?;
    let membership_bit_len = usize::try_from(read_u64(28)).map_err(|_| TableCodecError::InvalidBitLength)?;
    if presence_bit_len != count || nonzero > count { return Err(TableCodecError::InvalidBitLength); }
    let mut freq = [0u64; TABLES];
    for (i, f) in freq.iter_mut().enumerate() { *f = read_u64(36 + i * 8); }
    if freq.iter().try_fold(0u64, |a, &b| a.checked_add(b)) != Some(nonzero as u64) {
        return Err(TableCodecError::InvalidCodebook);
    }

    let presence_len = (count + 7) / 8;
    let membership_len = (membership_bit_len + 7) / 8;
    if artifact.len() != HEADER_LEN + presence_len + membership_len { return Err(TableCodecError::Truncated); }
    let presence = &artifact[HEADER_LEN..HEADER_LEN + presence_len];
    let membership = &artifact[HEADER_LEN + presence_len..];
    if count % 8 != 0 && presence.last().is_some_and(|b| b & ((1u8 << (8 - count % 8)) - 1) != 0) {
        return Err(TableCodecError::InvalidPadding);
    }
    if membership_bit_len % 8 != 0 && membership.last().is_some_and(|b| b & ((1u8 << (8 - membership_bit_len % 8)) - 1) != 0) {
        return Err(TableCodecError::InvalidPadding);
    }
    let presence_count: usize = (0..count).filter(|&i| (presence[i / 8] >> (7 - i % 8)) & 1 != 0).count();
    if presence_count != nonzero { return Err(TableCodecError::InvalidCodebook); }

    let lengths = code_lengths(&freq);
    let codes = canonical_codes(&lengths);
    let mut lookup = vec![None; 16 * 32768];
    for (table, &(code, len)) in codes.iter().enumerate() {
        if len != 0 { lookup[len as usize * 32768 + code as usize] = Some(table); }
    }

    let mut out = vec![0u8; (count + 1) / 2];
    let mut coord = 0usize;
    let mut code = 0u32;
    let mut len = 0u8;
    let mut decoded_members = 0usize;
    for bit_index in 0..membership_bit_len {
        let bit = (membership[bit_index / 8] >> (7 - bit_index % 8)) & 1;
        code = (code << 1) | bit as u32;
        len += 1;
        let key = len as usize * 32768 + code as usize;
        if key < lookup.len() {
            if let Some(table) = lookup[key] {
                while coord < count && (presence[coord / 8] >> (7 - coord % 8)) & 1 == 0 { coord += 1; }
                if coord >= count { return Err(TableCodecError::InvalidCodebook); }
                let nibble = TABLE_TO_CODE[table];
                if coord % 2 == 0 { out[coord / 2] = nibble; } else { out[coord / 2] |= nibble << 4; }
                coord += 1;
                decoded_members += 1;
                code = 0;
                len = 0;
            }
        }
        if len > 15 { return Err(TableCodecError::InvalidCodebook); }
    }
    if decoded_members != nonzero { return Err(TableCodecError::Truncated); }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack_fp4_codes;

    #[test]
    fn fourteen_global_tables_roundtrip_and_zero_has_no_membership() {
        let mut codes = Vec::new();
        for i in 0..16 { codes.extend(std::iter::repeat(i as u8).take(100)); }
        codes.extend(std::iter::repeat(0u8).take(20_000));
        let normalized: Vec<u8> = codes.iter().map(|&c| if c == 8 { 0 } else { c }).collect();
        let packed = pack_fp4_codes(&normalized).unwrap();
        let artifact = encode_global_fp4(&packed, normalized.len()).unwrap();
        let rebuilt = decode_global_fp4(&artifact).unwrap();
        assert_eq!(rebuilt, packed);
        assert!(artifact.len() < packed.len(), "artifact {} >= source {}", artifact.len(), packed.len());
        assert_eq!(&artifact[..4], MAGIC);
    }

    #[test]
    fn rejects_bad_lengths_and_padding() {
        assert!(matches!(encode_global_fp4(&[0], 3), Err(TableCodecError::Truncated)));
        assert!(matches!(encode_global_fp4(&[0xf0], 1), Err(TableCodecError::InvalidPadding)));
        assert!(matches!(decode_global_fp4(b"bad"), Err(TableCodecError::Truncated)));
    }

    #[test]
    fn handles_all_zero_and_single_nonzero_table() {
        let zeros = vec![0u8; 500];
        let encoded = encode_global_fp4(&zeros, 1000).unwrap();
        assert_eq!(decode_global_fp4(&encoded).unwrap(), zeros);

        let values = vec![0x11u8; 500];
        let encoded = encode_global_fp4(&values, 1000).unwrap();
        assert_eq!(decode_global_fp4(&encoded).unwrap(), values);
    }
}
