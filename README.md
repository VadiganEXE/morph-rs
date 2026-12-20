# morph-rs

**MORPH** — Model-Agnostic Positional Weight Representation and Execution Engine (Rust).

## Principle

No weight *values* are stored. Values live only in **table identifiers**. Occurrences are **positional bits**. Empty regions cost nothing.

## Numeric formats (not Q-format)

MORPH uses modular **numeric format adapters**. GGUF / safetensors are containers only.

| Family | Formats |
|--------|---------|
| Float | FP32, FP16, BF16, FP8 E4M3, FP8 E5M2, FP4 E2M1 |
| Integer | INT8, INT4, INT16, INT32 |
| Planned via same API | MXFP8, MXFP4, NVFP4 |

**Q-format-specific architecture has been removed.** Block-scaled integer codes are not treated as a separate “Q” subsystem; native integer + scale tables cover that role.

## Scales

Scales are numerical values and use the **same positional table system** as weights:

```
W_i = P_W(i) × P_S(g(i))
```

## Build & test

```bash
cargo test
```

## License

MIT
