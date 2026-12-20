//! MORPH — Model-Agnostic Positional Weight Representation and Execution Engine
//!
//! Core principle: no weight values are stored. Only positions of numerical
//! components, markers, and minimal metadata for exact reconstruction.
//!
//! Numeric formats (FP32/16/BF16, FP8, FP4, INT*) are handled via modular
//! adapters. Scales are first-class and use the same positional tables.
//! GGUF and safetensors are containers only — not numeric formats.
//! Q-format-specific architecture has been removed.

pub mod tensor;
pub mod positional;
pub mod equations;
pub mod reconstruction;
pub mod encoding;
pub mod tables;
pub mod formats;
pub mod execution;
pub mod validation;
pub mod benchmark;

pub use positional::{Component, PositionalTables, decompose};
pub use equations::reconstruct;
pub use reconstruction::{
    round_trip, reconstruct_with_block_scale, reconstruct_with_block_and_tensor_scale,
};
pub use encoding::{DenseBitMap, EncodedTables, EncodedPositionSet, SparseEncodedTables};
pub use tables::UnifiedTables;
pub use formats::{
    SafetensorsAdapter, load_safetensors, load_safetensors_from_bytes,
    save_safetensors, save_safetensors_to_bytes,
    GgufAdapter, load_gguf, load_gguf_from_bytes, GgufType,
    NumericFormat, NumericValue, FormatAdapter, ScaleAssociation,
    Fp32, Fp16, Bf16, Fp8E4M3, Fp8E5M2, Fp4E2M1, Int8, Int4, Int16, Int32,
};
pub use benchmark::{measure_tensor, measure_unified, TensorSizeReport, ModelSizeReport};
