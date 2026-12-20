//! Format adapters: safetensors, GGUF, and native quant blocks.

pub mod safetensors_adapter;
pub mod gguf_adapter;
pub mod quant;

pub use safetensors_adapter::{
    SafetensorsAdapter, load_safetensors, load_safetensors_from_bytes,
    save_safetensors, save_safetensors_to_bytes,
};
pub use gguf_adapter::{GgufAdapter, load_gguf, load_gguf_from_bytes, GgufType};
pub use quant::{
    NativeQuantType, QuantBlockCodec, QuantBlockView, QuantError, q4_vs_fp4_note,
};
pub use quant::q4_0::Q4_0;
pub use quant::q4_1::Q4_1;
pub use quant::q8_0::Q8_0;
pub use quant::q2_k::Q2_K;
pub use quant::q3_k::Q3_K;
pub use quant::q4_k::Q4_K;
pub use quant::q5_k::Q5_K;
pub use quant::q6_k::Q6_K;
