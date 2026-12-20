# morph-rs

**MORPH** — Model-Agnostic Positional Weight Representation and Execution Engine (Rust).

## Principle

No weight *values* are stored. Values live only in **table identifiers**. Occurrences are **positional bits**. Empty regions cost nothing.

## Native quantization

Supported without dequantizing to FP16/FP32:

| Format | Status |
|--------|--------|
| Q4_0, Q4_1 | Exact block extract / reconstruct |
| Q8_0 | Exact block extract / reconstruct |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | Exact byte-preserving path (field split ongoing) |
| F32 / F16 / BF16 | Positional digit tables |

**Q4 vs FP4:** Q4 (GGUF) uses block-scaled 4-bit integer codes. FP4 is a true 4-bit float (e.g. E2M1). Both are treated as native discrete codes.

## Build & test

```bash
cargo test
```

## License

MIT
