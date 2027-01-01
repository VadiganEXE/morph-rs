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


## Shared-coordinate FP16/BF16 value graphs

- `src/coordinate_codec.rs` implements aligned per-value graphs. Each exact nonzero u16 pattern gets a separate graph only when it occurs more than 10 times and its local-span bitmap plus metadata costs less than storing its occurrences as raw u16 values.
- A graph records its original-coordinate start and span, then one membership bit per coordinate inside that span. A set bit means the graph's exact value owns that original coordinate; a clear bit means another value or zero owns it. Graph spans can overlap, but set bits cannot.
- Positive zero is implicit. Residual values are stored as exact u16 words in original coordinate order. If the tensor has no positive-zero positions, residual coordinates are inferred as the complement of all value graphs and no residual-position map is needed. If positive zero exists, one shared residual-presence bitmap distinguishes residual values from implicit zeroes. The encoder compares the complete graph+residual artifact against dense raw u16 storage and falls back to raw mode whenever the graph artifact is not smaller.
- Signed zero, infinities, NaN payloads, and subnormals are preserved as exact u16 bit patterns. The graph format is lossless and tensor-local; tensor names, shapes, and dtype remain outer manifest metadata.
- This is a coordinate-graph baseline, not pattern mining. It does not claim that arbitrary BF16 tensors compress: scattered exact values can make their aligned spans too large, in which case the encoder correctly retains raw mode.
