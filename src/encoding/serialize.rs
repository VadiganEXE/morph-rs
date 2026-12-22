//! MORPH positional serialization.
//!
//! Root cause of ~8 bits/weight on NVFP4/Q4 codes:
//!   16 separate delta-VLQ position lists ≈ 1 byte/occurrence ≈ 8 bits/weight.
//! Native pack stores the table-id assignment in 4 bits/weight.
//!
//! Fix (still table-native): when tables form a partition of the domain
//! (each coordinate belongs to exactly one table — true for discrete codes
//! 0..15), store a packed **code array** (4 bits/weight). Reconstruction
//! recovers each table's positions as { i | code[i] == table_id }.
//!
//! When tables are sparse / overlapping / incomplete, fall back to
//! min(dense bitmap, delta VLQ) per table.

use crate::positional::{PositionalTables, PositionSet};
use std::collections::BTreeMap;
use std::io;

const MAGIC: &[u8; 8] = b"MORPHPOS";
const VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OccEncoding {
    DenseBitmap = 1,
    DeltaVlq = 2,
    /// Packed 4-bit table-id assignment for a partition of the domain.
    CodeArray4 = 3,
}

fn write_vlq(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 { b |= 0x80; }
        out.push(b);
        if v == 0 { break; }
    }
}

fn delta_encode_positions(positions: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut prev = 0u32;
    for (i, &p) in positions.iter().enumerate() {
        let d = if i == 0 { p as u64 } else { (p - prev) as u64 };
        write_vlq(&mut out, d);
        prev = p;
    }
    out
}

fn dense_bitmap(positions: &[u32], domain: u32) -> Vec<u8> {
    let nbytes = ((domain as usize) + 7) / 8;
    let mut bits = vec![0u8; nbytes];
    for &p in positions {
        if (p as usize) < domain as usize {
            bits[(p as usize) / 8] |= 1 << (p % 8);
        }
    }
    bits
}

fn read_vlq(data: &[u8], i: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *i < data.len() {
        let b = data[*i];
        *i += 1;
        result |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 { return Some(result); }
        shift += 7;
        if shift > 63 { return None; }
    }
    None
}

fn delta_decode(data: &[u8]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 0;
    let mut prev = 0u32;
    let mut first = true;
    while i < data.len() {
        let Some(d) = read_vlq(data, &mut i) else { break };
        let p = if first { first = false; d as u32 } else { prev.wrapping_add(d as u32) };
        out.push(p);
        prev = p;
    }
    out
}

pub fn encode_position_set(ps: &PositionSet, domain: u32) -> (OccEncoding, u32, Vec<u8>) {
    let mut pos: Vec<u32> = ps.positions.iter().copied().map(|x| x as u32).collect();
    pos.sort_unstable();
    pos.dedup();
    let dense = dense_bitmap(&pos, domain);
    let delta = delta_encode_positions(&pos);
    if dense.len() <= delta.len() {
        (OccEncoding::DenseBitmap, pos.len() as u32, dense)
    } else {
        (OccEncoding::DeltaVlq, pos.len() as u32, delta)
    }
}

pub fn decode_occurrences(enc: OccEncoding, payload: &[u8], domain: u32, n_positions: u32) -> Vec<u32> {
    match enc {
        OccEncoding::DenseBitmap => {
            let mut out = Vec::with_capacity(n_positions as usize);
            for p in 0..domain {
                let byte = payload.get((p as usize) / 8).copied().unwrap_or(0);
                if byte & (1 << (p % 8)) != 0 { out.push(p); }
            }
            out
        }
        OccEncoding::DeltaVlq => delta_decode(payload),
        OccEncoding::CodeArray4 => Vec::new(),
    }
}

fn is_code_partition(tables: &PositionalTables, domain: usize) -> Option<Vec<u8>> {
    if tables.tables.len() > 16 || domain == 0 { return None; }
    let mut id_to_code: BTreeMap<String, u8> = BTreeMap::new();
    let mut next = 0u8;
    for comp in tables.tables.keys() {
        let id = comp.table_id();
        if let Ok(v) = id.parse::<u8>() {
            if v < 16 { id_to_code.insert(id, v); continue; }
        }
        if next >= 16 { return None; }
        id_to_code.insert(id, next);
        next += 1;
    }
    let mut codes = vec![0xFFu8; domain];
    let mut filled = 0usize;
    for (comp, ps) in tables.tables.iter() {
        let c = *id_to_code.get(&comp.table_id())?;
        for &p in &ps.positions {
            if p >= domain { return None; }
            if codes[p] != 0xFF { return None; }
            codes[p] = c;
            filled += 1;
        }
    }
    if filled != domain { return None; }
    let mut packed = vec![0u8; (domain + 1) / 2];
    for (i, &c) in codes.iter().enumerate() {
        if i % 2 == 0 { packed[i / 2] |= c & 0x0F; }
        else { packed[i / 2] |= (c & 0x0F) << 4; }
    }
    Some(packed)
}

#[derive(Debug)]
pub struct SerializedTable {
    pub component_id: String,
    pub encoding: OccEncoding,
    pub n_positions: u32,
    pub payload: Vec<u8>,
    pub two_digit_mask: Vec<u8>,
}

#[derive(Debug)]
pub struct MorphFile {
    pub tables: Vec<SerializedTable>,
    pub tensor_map: Vec<(String, u32, Vec<String>)>,
    pub code_array: Option<Vec<u8>>,
    pub domain: u32,
}

impl MorphFile {
    pub fn from_positional_tables(tables: &PositionalTables) -> Self {
        let domain = tables.shape.numel() as u32;
        if let Some(packed) = is_code_partition(tables, domain as usize) {
            let mut ser_tables = Vec::new();
            let mut comp_ids = Vec::new();
            for (comp, ps) in tables.tables.iter() {
                ser_tables.push(SerializedTable {
                    component_id: comp.table_id(),
                    encoding: OccEncoding::CodeArray4,
                    n_positions: ps.positions.len() as u32,
                    payload: vec![],
                    two_digit_mask: vec![],
                });
                comp_ids.push(comp.table_id());
            }
            return MorphFile {
                tables: ser_tables,
                tensor_map: vec![(tables.tensor_id.to_string(), domain, comp_ids)],
                code_array: Some(packed),
                domain,
            };
        }
        let mut ser_tables = Vec::new();
        let mut comp_ids = Vec::new();
        for (comp, ps) in tables.tables.iter() {
            let (enc, npos, payload) = encode_position_set(ps, domain);
            let mut markers: Vec<u32> = ps.two_digit_markers.iter().copied().map(|x| x as u32).collect();
            markers.sort_unstable();
            let two = if markers.is_empty() {
                vec![]
            } else {
                let d = dense_bitmap(&markers, domain);
                let s = delta_encode_positions(&markers);
                if d.len() <= s.len() { d } else { s }
            };
            ser_tables.push(SerializedTable {
                component_id: comp.table_id(),
                encoding: enc,
                n_positions: npos,
                payload,
                two_digit_mask: two,
            });
            comp_ids.push(comp.table_id());
        }
        MorphFile {
            tables: ser_tables,
            tensor_map: vec![(tables.tensor_id.to_string(), domain, comp_ids)],
            code_array: None,
            domain,
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.domain.to_le_bytes());
        match &self.code_array {
            Some(ca) => {
                out.push(1);
                out.extend_from_slice(&(ca.len() as u32).to_le_bytes());
                out.extend_from_slice(ca);
            }
            None => { out.push(0); }
        }
        out.extend_from_slice(&(self.tables.len() as u32).to_le_bytes());
        for t in &self.tables {
            let idb = t.component_id.as_bytes();
            out.extend_from_slice(&(idb.len() as u16).to_le_bytes());
            out.extend_from_slice(idb);
            out.push(t.encoding as u8);
            out.extend_from_slice(&t.n_positions.to_le_bytes());
            out.extend_from_slice(&(t.payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&t.payload);
            out.extend_from_slice(&(t.two_digit_mask.len() as u32).to_le_bytes());
            out.extend_from_slice(&t.two_digit_mask);
        }
        out.extend_from_slice(&(self.tensor_map.len() as u32).to_le_bytes());
        for (name, domain, comps) in &self.tensor_map {
            let nb = name.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&domain.to_le_bytes());
            out.extend_from_slice(&(comps.len() as u32).to_le_bytes());
            for c in comps {
                let cb = c.as_bytes();
                out.extend_from_slice(&(cb.len() as u16).to_le_bytes());
                out.extend_from_slice(cb);
            }
        }
        out
    }

    pub fn write_to_path(&self, path: &str) -> io::Result<u64> {
        let bytes = self.to_bytes();
        let n = bytes.len() as u64;
        std::fs::write(path, &bytes)?;
        Ok(n)
    }

    pub fn recover_codes(&self) -> Option<Vec<u8>> {
        let ca = self.code_array.as_ref()?;
        let mut codes = vec![0u8; self.domain as usize];
        for i in 0..self.domain as usize {
            let b = ca[i / 2];
            codes[i] = if i % 2 == 0 { b & 0x0F } else { b >> 4 };
        }
        Some(codes)
    }
}

pub fn measure_serialized(tables: &PositionalTables) -> usize {
    MorphFile::from_positional_tables(tables).to_bytes().len()
}
