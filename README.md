# morph-rs

**MORPH** — positional weight representation (Rust).

## Storage rule (phase 1)

- Ordinary occurrence → **1 bit**
- Two-digit integer marker `11` → **2 bits**
- Value lives only in the **table id**, not in the bit payload
- Zeros emit nothing

For native 4-bit codes (Q4 / INT4 / FP4): each weight is one code in `0..15`.
Packed as 4 bits/weight + scales → theoretical **8× vs FP32** (32 bits → 4 bits).
Scales add a little overhead; measured ~**7.1× vs FP32** on Qwen2-1.5B Q4_0 before scale positional optimization.

**Important baseline:**  
7.8×–8× is **vs FP32-equivalent size**, not vs an already-quantized Q4 GGUF.
A Q4 file is already ~4–4.5 bits/weight; re-encoding the same codes cannot be 8× smaller than that Q4 file without phase-2 (<1 bit/occurrence) pattern coding.

## Measured (Qwen2-1.5B Q4_0)

| Item | Bytes |
|------|------:|
| FP32 equivalent | ~5.08 GB |
| Q4_0 GGUF on disk | ~938 MB |
| MORPH (4-bit codes + scales) | ~714 MB |
| **FP32 / MORPH** | **~7.1×** |
| Q4 GGUF / MORPH | ~1.3× |

## Numeric formats

FP32, FP16, BF16, FP8 E4M3/E5M2, FP4 E2M1, INT8/4/16/32.  
GGUF / safetensors are **containers**, not formats.  
Q-format-specific architecture was removed.

## Build

```bash
cargo test
```

## License

MIT
