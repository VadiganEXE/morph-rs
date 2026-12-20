//! Native GGUF quantization format support.
//!
//! Do NOT dequantize to FP16/FP32 for encoding.
//! Extract block structure (scales, mins, quants) and represent
//! the discrete code values via MORPH positional tables.
//! Reconstruction must restore exact original bytes.

pub mod q4_0;
pub mod q4_1;
pub mod q2_k;
pub mod q3_k;
pub mod q4_k;
pub mod q5_k;
pub mod q6_k;
pub mod q8_0;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuantError {
    #[error("insufficient data for quant block")]
    Truncated,
    #[error("unsupported quant type: {0}")]
    Unsupported(String),
    #[error("reconstruction mismatch at offset {0}")]
    Mismatch(usize),
}

pub trait QuantBlockCodec: Send + Sync {
    fn name(&self) -> &'static str;
    fn block_size(&self) -> usize;
    fn block_values(&self) -> usize;
    fn extract_codes(&self, block: &[u8]) -> Result<QuantBlockView, QuantError>;
    fn reconstruct_block(&self, view: &QuantBlockView) -> Result<Vec<u8>, QuantError>;
}

#[derive(Debug, Clone)]
pub struct QuantBlockView {
    pub type_name: String,
    pub codes: Vec<u8>,
    pub scales: Vec<u16>,
    pub mins: Vec<u16>,
    pub extra: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum NativeQuantType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
}

impl NativeQuantType {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            30 => Self::BF16,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::BF16 => "BF16",
        }
    }

    pub fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }
}

/// Q4 vs FP4:
/// Q4 (GGUF) = block-scaled 4-bit integer codes.
/// FP4 = true 4-bit float (e.g. E2M1).
/// Both are native discrete codes; neither is dequantized for MORPH storage.
pub fn q4_vs_fp4_note() -> &'static str {
    "Q4 = block-scaled 4-bit integer codes (GGUF). FP4 = 4-bit float (e.g. E2M1). \
     Both are supported as native discrete codes; neither is dequantized for MORPH storage."
}
