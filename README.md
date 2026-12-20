# morph-rs

MORPH — shared positional tables + occurrence encoding (Rust).

## What MORPH is

Numerical **values** live in table identifiers. Table **payloads** store only *where* that component occurs.

- Ordinary occurrence → 1-bit presence (or compact sparse positions when smaller)
- Two-digit integer case → structural marker `11` (2 bits)
- Zeros emit nothing
- Scales use the same positional system
- Encoder picks **min(dense bitmap, delta VLQ)** per table by measured size

## What MORPH is not

Packing native 4-bit codes into nibbles is **conventional quant storage**, not MORPH.
That path was a mistake in earlier experiments and is not the serialization target.

## Honest size notes

For nearly-uniform 4-bit code streams, information theory requires ~4 bits/weight.
Separate per-code positional tables with dense bitmaps cost up to 16 bits/weight.
Delta lists cost ~1 byte/occurrence × occurrences ≈ 8 bits/weight on uniform data.
**Phase-1 positional encoding does not beat Q4 packing on uniform codes.**
Gains require:

1. Non-uniform / structured weights (digit decomposition of FP16/BF16/FP32)
2. Cross-table / cross-tensor pattern sharing (phase 2, <1 bit per occurrence)

Report always includes:

| Metric | Meaning |
|--------|---------|
| Original file size | Exact bytes of source model |
| MORPH file size | Exact serialized positional output |
| Ratio | Original / MORPH |

Do not compare only to FP32 while ignoring the actual source file.

## Build

```bash
cargo test
```

32 tests covering positional round-trip, two-digit markers, serialize encoding choice, numeric adapters.

## License

MIT
