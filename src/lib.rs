use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MorphError {
    DuplicateTensor(String),
    UnknownTensor(String),
    InvalidShape(String),
    InvalidLength { tensor: String, expected: usize, actual: usize },
    OutOfRange { offset: usize, length: usize, total: usize },
    InvalidCode(u8),
}
impl fmt::Display for MorphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateTensor(n) => write!(f, "duplicate tensor: {n}"),
            Self::UnknownTensor(n) => write!(f, "unknown tensor: {n}"),
            Self::InvalidShape(n) => write!(f, "invalid tensor shape: {n}"),
            Self::InvalidLength { tensor, expected, actual } => write!(f, "tensor {tensor}: expected {expected} bytes, got {actual}"),
            Self::OutOfRange { offset, length, total } => write!(f, "read range {offset}..{} exceeds {total}", offset.saturating_add(*length)),
            Self::InvalidCode(c) => write!(f, "invalid FP4 code {c}"),
        }
    }
}
impl std::error::Error for MorphError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub format: WeightFormat,
    pub byte_len: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat { PackedFp4E2M1, PackedSignedInt4 }

/// Engine-facing contract. Implementations may use disk, a MORPH container,
/// remote storage, or a decompression/cache layer.
pub trait WeightProvider: Send + Sync {
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, MorphError>;
    /// Reads ordinary packed representation bytes; offset is tensor-relative.
    fn read_tensor(&self, name: &str, offset: usize, dst: &mut [u8]) -> Result<usize, MorphError>;
}

#[derive(Debug, Clone)]
struct TensorRecord { info: TensorInfo, packed: Vec<u8> }

/// Minimal architecture-neutral backing store. Tensor names and shapes are
/// metadata; the inference engine chooses which tensors and ranges to request.
#[derive(Debug, Default, Clone)]
pub struct MorphStore { tensors: BTreeMap<String, TensorRecord> }
impl MorphStore {
    pub fn new() -> Self { Self::default() }

    pub fn insert_packed(&mut self, name: impl Into<String>, shape: Vec<usize>,
        format: WeightFormat, packed: Vec<u8>) -> Result<(), MorphError> {
        let name = name.into();
        if self.tensors.contains_key(&name) { return Err(MorphError::DuplicateTensor(name)); }
        if shape.is_empty() || shape.iter().any(|&d| d == 0) { return Err(MorphError::InvalidShape(name)); }
        let elements = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| MorphError::InvalidShape(name.clone()))?;
        let expected = (elements + 1) / 2;
        if packed.len() != expected {
            return Err(MorphError::InvalidLength { tensor: name, expected, actual: packed.len() });
        }
        let info = TensorInfo { name: name.clone(), shape, format, byte_len: packed.len() };
        self.tensors.insert(name, TensorRecord { info, packed });
        Ok(())
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}
impl WeightProvider for MorphStore {
    fn tensor_info(&self, name: &str) -> Result<TensorInfo, MorphError> {
        self.tensors.get(name).map(|r| r.info.clone())
            .ok_or_else(|| MorphError::UnknownTensor(name.to_owned()))
    }
    fn read_tensor(&self, name: &str, offset: usize, dst: &mut [u8]) -> Result<usize, MorphError> {
        let r = self.tensors.get(name).ok_or_else(|| MorphError::UnknownTensor(name.to_owned()))?;
        if offset > r.packed.len() {
            return Err(MorphError::OutOfRange { offset, length: dst.len(), total: r.packed.len() });
        }
        let count = dst.len().min(r.packed.len() - offset);
        dst[..count].copy_from_slice(&r.packed[offset..offset + count]);
        Ok(count)
    }
}

/// Standard sign-magnitude FP4 E2M1 decode table indexed by stored nibble.
pub const FP4_E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
pub fn decode_fp4_code(code: u8) -> Result<f32, MorphError> {
    FP4_E2M1.get(code as usize).copied().ok_or(MorphError::InvalidCode(code))
}

/// Rebuild conventional packed FP4 bytes from nibble codes.
pub fn pack_fp4_codes(codes: &[u8]) -> Result<Vec<u8>, MorphError> {
    let mut out = vec![0u8; (codes.len() + 1) / 2];
    for (i, &code) in codes.iter().enumerate() {
        if code > 15 { return Err(MorphError::InvalidCode(code)); }
        if i % 2 == 0 { out[i / 2] = code; } else { out[i / 2] |= code << 4; }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp4_codebook_contains_all_sixteen_codes() {
        let expected = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0];
        for (i, value) in expected.iter().enumerate() { assert_eq!(decode_fp4_code(i as u8).unwrap(), *value); }
    }

    #[test]
    fn pack_and_virtual_read_preserve_all_fp4_codes() {
        let codes: Vec<u8> = (0..16).collect();
        let packed = pack_fp4_codes(&codes).unwrap();
        assert_eq!(packed, vec![0x10,0x32,0x54,0x76,0x98,0xBA,0xDC,0xFE]);
        let mut store = MorphStore::new();
        store.insert_packed("layers.0.proj.weight", vec![4,4], WeightFormat::PackedFp4E2M1, packed).unwrap();
        let info = store.tensor_info("layers.0.proj.weight").unwrap();
        assert_eq!(info.shape, vec![4,4]);
        assert_eq!(info.byte_len, 8);
        let mut first = [0u8; 3];
        assert_eq!(store.read_tensor("layers.0.proj.weight", 2, &mut first).unwrap(), 3);
        assert_eq!(first, [0x54,0x76,0x98]);
        let mut tail = [0u8; 8];
        assert_eq!(store.read_tensor("layers.0.proj.weight", 6, &mut tail).unwrap(), 2);
        assert_eq!(&tail[..2], &[0xDC,0xFE]);
    }

    #[test]
    fn validates_shape_length_and_duplicate_names() {
        let mut store = MorphStore::new();
        assert!(store.insert_packed("bad", vec![0,4], WeightFormat::PackedFp4E2M1, vec![]).is_err());
        assert!(store.insert_packed("bad", vec![2,2], WeightFormat::PackedFp4E2M1, vec![0]).is_err());
        store.insert_packed("ok", vec![2,2], WeightFormat::PackedFp4E2M1, vec![0;2]).unwrap();
        assert!(matches!(store.insert_packed("ok", vec![2,2], WeightFormat::PackedFp4E2M1, vec![0;2]), Err(MorphError::DuplicateTensor(_))));
    }

    #[test]
    fn reads_are_bounded_and_unknown_tensors_fail() {
        let mut store = MorphStore::new();
        store.insert_packed("w", vec![2], WeightFormat::PackedSignedInt4, vec![0x21]).unwrap();
        let mut buf = [0u8; 2];
        assert_eq!(store.read_tensor("w", 1, &mut buf).unwrap(), 0);
        assert!(store.read_tensor("w", 3, &mut buf).is_err());
        assert!(store.tensor_info("missing").is_err());
    }
}


pub mod table_codec;
pub use table_codec::{decode_global_fp4, encode_global_fp4, TableCodecError};


pub mod fp16_codec;
pub use fp16_codec::{
    decode_global_bf16_bits, decode_global_fp16_bits,
    encode_global_bf16_bits, encode_global_fp16_bits,
    Fp16CodecError, MIN_TABLE_FREQUENCY,
};


pub mod coordinate_codec;
pub use coordinate_codec::{
    decode_coordinate_bf16_bits, decode_coordinate_fp16_bits,
    encode_coordinate_bf16_bits, encode_coordinate_fp16_bits,
    CoordinateCodecError,
};
