//! Q4_0 native layout (GGML).
//! Block: 32 values, 18 bytes = f16 scale + 16 bytes of packed 4-bit codes.

use super::{QuantBlockCodec, QuantBlockView, QuantError};

pub const QK4_0: usize = 32;
pub const BLOCK_SIZE: usize = 18; // 2 + 16

pub struct Q4_0;

impl QuantBlockCodec for Q4_0 {
    fn name(&self) -> &'static str { "Q4_0" }
    fn block_size(&self) -> usize { BLOCK_SIZE }
    fn block_values(&self) -> usize { QK4_0 }

    fn extract_codes(&self, block: &[u8]) -> Result<QuantBlockView, QuantError> {
        if block.len() < BLOCK_SIZE {
            return Err(QuantError::Truncated);
        }
        let scale = u16::from_le_bytes([block[0], block[1]]);
        let mut codes = Vec::with_capacity(QK4_0);
        for i in 0..16 {
            let b = block[2 + i];
            codes.push(b & 0x0F);
            codes.push(b >> 4);
        }
        Ok(QuantBlockView {
            type_name: "Q4_0".into(),
            codes,
            scales: vec![scale],
            mins: vec![],
            extra: vec![],
        })
    }

    fn reconstruct_block(&self, view: &QuantBlockView) -> Result<Vec<u8>, QuantError> {
        if view.codes.len() != QK4_0 || view.scales.is_empty() {
            return Err(QuantError::Truncated);
        }
        let mut out = Vec::with_capacity(BLOCK_SIZE);
        let s = view.scales[0].to_le_bytes();
        out.extend_from_slice(&s);
        for i in 0..16 {
            let lo = view.codes[i * 2] & 0x0F;
            let hi = view.codes[i * 2 + 1] & 0x0F;
            out.push(lo | (hi << 4));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_roundtrip_bytes() {
        let mut block = vec![0u8; BLOCK_SIZE];
        block[0] = 0x00; block[1] = 0x3C;
        for i in 0..16 {
            block[2 + i] = ((i as u8) << 4) | (15 - i as u8);
        }
        let codec = Q4_0;
        let view = codec.extract_codes(&block).unwrap();
        assert_eq!(view.codes.len(), 32);
        let recon = codec.reconstruct_block(&view).unwrap();
        assert_eq!(recon, block);
    }
}
