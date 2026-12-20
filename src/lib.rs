//! MORPH — Model-Agnostic Positional Weight Representation and Execution Engine
//!
//! Core principle: no weight values are stored. Only positions of numerical
//! components, markers, and minimal metadata for exact reconstruction.
//! Native Q-formats (Q2_K…Q8_0, Q4_0, Q4_1, …) are handled without dequantization.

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
pub use reconstruction::round_trip;
pub use encoding::{DenseBitMap, EncodedTables, EncodedPositionSet, SparseEncodedTables};
pub use tables::UnifiedTables;
pub use formats::{
    SafetensorsAdapter, load_safetensors, load_safetensors_from_bytes,
    save_safetensors, save_safetensors_to_bytes,
    GgufAdapter, load_gguf, load_gguf_from_bytes, GgufType,
    NativeQuantType, QuantBlockCodec, QuantBlockView, q4_vs_fp4_note,
    Q4_0, Q4_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
};
pub use benchmark::{measure_tensor, measure_unified, TensorSizeReport, ModelSizeReport};
