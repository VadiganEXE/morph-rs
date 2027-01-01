# MORPH — architecture-agnostic weight representation

MORPH stores numerical weight membership independently of model architecture. Tensor names, shapes, offsets, source-format metadata, and model configuration belong to the outer manifest/adapter. The inference engine remains responsible for architecture, tensor selection, routing, kernels, and execution.

## Implemented

- Rust WeightProvider contract for tensor metadata and bounded tensor-relative reads.
- FP4 E2M1 nibble decoding and packed-byte reconstruction.

- Exact 16-bit FP16 and BF16 bit-pattern codec in src/fp16_codec.rs. It creates global value tables only for exact 16-bit patterns occurring more than 10 times; patterns occurring 10 times or fewer remain exact per-coordinate residuals. The codec preserves signed zero, infinities, NaN payload bits, and subnormals because it stores/returns raw u16 words without converting through f32. FP16 and BF16 share the codec but retain their dtype in outer tensor metadata.
- Global FP4 numerical-table codec in src/table_codec.rs: a single global coordinate-presence bitmap plus fourteen shared nonzero E2M1 value tables. Zero coordinates are absent from every value table; each present coordinate belongs to exactly one table. The ordered table-membership stream uses one global canonical Huffman codebook, not independent per-tensor tables.
- Value-exact mode normalizes +0 and -0 into the one zero symbol; zero has no separate nonzero-value table. A bit-exact signed-zero mode is not implemented yet.
- Codec rejects malformed lengths, invalid padding, bad headers, and inconsistent symbol counts.
- Synthetic three-layer full-alphabet FP4 network test. The test rebuilds tensors through the adapter and compares PyTorch inference outputs exactly.
- Synthetic INT4 hello proof for the deliberately binary {-1,+1} alphabet.

## Important boundaries

The global table codec is an actual zero-free fourteen-table representation, not the earlier raw packed-FP4 pass-through. A presence bit marks whether a coordinate is nonzero; zero has no value-table entry. Every nonzero coordinate is assigned to exactly one of the fourteen global tables. The table-membership stream is Huffman-coded using one codebook for the whole stream. The encoded size therefore depends on both zero density and the measured distribution across the fourteen values. This is not a claim of one bit per arbitrary FP4 weight. The skewed-distribution unit test measures a case where the artifact is smaller; the real-model 4x target still requires corpus measurements and an end-to-end artifact including tensor metadata and scales.

The current codec API encodes one flat FP4 stream. It does not yet define the complete multi-tensor on-disk container, tensor-to-global-coordinate manifest, scalable random-access checkpoints, scale-tensor representation, or OS-level virtual filesystem. The existing WeightProvider is the engine-facing seam, not a completed filesystem implementation. The synthetic PyTorch tests are correctness tests, not tests against a production inference engine.

The codec currently covers the E2M1 numerical alphabet only. Universal FP4 support additionally needs source-format adapters for MXFP4, NVFP4, their scale encodings/layouts, and each container's packing conventions. These adapters must normalize source data into the common MORPH numerical representation; they must not make the MORPH core architecture-specific.

## Run

    cargo test --all-targets
    python -m pip install -r requirements.txt
    python -m unittest -v test_morph_demo.py
    python morph_demo.py --output synthetic_hello.morph
    python synthetic_fp4_adapter.py

GitHub Actions runs the Rust codec tests, Python corruption tests, and both synthetic inference tests on every push and pull request.


## Shared-coordinate FP16/BF16 experiment

- `src/coordinate_codec.rs` implements the literal shared-coordinate interpretation: each selected exact u16 value owns a full-length bitmap, where bit i refers to original coordinate i. Coordinates absent from all selected tables are stored as raw u16 residuals in coordinate order. There are no per-weight table IDs or Huffman symbols.
- A value gets a table only when its raw occurrences (2 bytes each) exceed the full bitmap plus its value/frequency metadata. The fixed artifact header is also accounted for before retaining any tables. Signed zero, infinities, NaN payloads, and all other u16 patterns are preserved exactly.
- This representation is intentionally a literal bitmap baseline. Its cost is one full coordinate bitmap per selected value; it is not a compressed sparse bitmap. Real-model measurements must include every bitmap and all metadata.
