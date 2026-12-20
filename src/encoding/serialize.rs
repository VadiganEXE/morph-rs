//! Serialize positional tables to disk. This IS the MORPH payload.
//! Chooses per-table the smaller of: dense bitmap vs delta-coded positions.
//! Never writes original weight values as the main payload.

use crate::positional::{PositionalTables, PositionSet};
use std::io::{self, Write};

const MAGIC: &[u8; 8] = b"MORPHPOS";
const VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum OccEncoding {
    DenseBitmap = 1,
    DeltaVlq = 2,
}

#[derive(Debug)]
pub struct SerializedTable {
    pub component_id: String,
    pub encoding: OccEncoding,
    pub n_positions: u32,
    pub payload: Vec<u8>,
    pub two_digit_mask: Vec<u8>,
}

fn write_vlq(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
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

pub fn encode_position_set(ps: &PositionSet, domain: u32) -> SerializedTable {
    let mut pos: Vec<u32> = ps.positions.iter().copied().map(|x| x as u32).collect();
    pos.sort_unstable();
    pos.dedup();

    let dense = dense_bitmap(&pos, domain);
    let delta = delta_encode_positions(&pos);

    let (encoding, payload) = if dense.len() <= delta.len() {
        (OccEncoding::DenseBitmap, dense)
    } else {
        (OccEncoding::DeltaVlq, delta)
    };

    let mut markers: Vec<u32> = ps.two_digit_markers.iter().copied().map(|x| x as u32).collect();
    markers.sort_unstable();
    let two_digit_mask = if markers.is_empty() {
        vec![]
    } else {
        let d = dense_bitmap(&markers, domain);
        let s = delta_encode_positions(&markers);
        if d.len() <= s.len() { d } else { s }
    };

    SerializedTable {
        component_id: String::new(),
        encoding,
        n_positions: pos.len() as u32,
        payload,
        two_digit_mask,
    }
}

#[derive(Debug)]
pub struct MorphFile {
    pub tables: Vec<SerializedTable>,
    pub tensor_map: Vec<(String, u32, Vec<String>)>,
}

impl MorphFile {
    pub fn from_positional_tables(tables: &PositionalTables) -> Self {
        let domain = tables.shape.numel() as u32;
        let mut ser_tables = Vec::new();
        let mut comp_ids = Vec::new();
        for (comp, ps) in tables.tables.iter() {
            let mut st = encode_position_set(ps, domain);
            st.component_id = comp.table_id();
            comp_ids.push(comp.table_id());
            ser_tables.push(st);
        }
        MorphFile {
            tables: ser_tables,
            tensor_map: vec![(tables.tensor_id.to_string(), domain, comp_ids)],
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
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
}

pub fn measure_serialized(tables: &PositionalTables) -> usize {
    MorphFile::from_positional_tables(tables).to_bytes().len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::positional::decompose;
    use crate::tensor::{Shape, Tensor, TensorId};

    #[test]
    fn serialize_roundtrip_size_positive() {
        let data: Vec<f32> = (0..64).map(|i| (i % 10) as f32 + 0.1 * ((i % 7) as f32)).collect();
        let t = Tensor::from_slice(TensorId::new("w"), Shape::new(vec![64]), &data);
        let tables = decompose(&t, 2);
        let bytes = MorphFile::from_positional_tables(&tables).to_bytes();
        assert!(bytes.starts_with(MAGIC));
        let raw = data.len() * 4;
        assert!(bytes.len() < raw * 2);
    }

    #[test]
    fn chooses_encoding() {
        let t = Tensor::from_slice(TensorId::new("w"), Shape::new(vec![1000]), &{
            let mut v = vec![0.0f32; 1000];
            v[0] = 1.0; v[500] = 1.0; v[999] = 1.0; v
        });
        let tables = decompose(&t, 1);
        let mf = MorphFile::from_positional_tables(&tables);
        assert!(!mf.tables.is_empty());
        let sz = mf.to_bytes().len();
        assert!(sz < 1000 * 4 / 2);
    }
}
