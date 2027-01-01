# MORPH — architecture-agnostic weight representation

MORPH stores numerical weight membership independently of model architecture. Tensor names, shapes, offsets, source-format metadata, and model configuration belong to the outer manifest/adapter. The inference engine remains responsible for architecture, tensor selection, routing, kernels, and execution.

## Implemented

- Rust WeightProvider contract for tensor metadata and bounded tensor-relative reads.
- FP4 E2M1 nibble decoding and packed-byte reconstruction.
- Global FP4 numerical-table codec in src/table_codec.rs: one shared alphabet for an entire encoded stream (zero plus the fourteen nonzero E2M1 values), with a single global canonical Huffman membership stream. It does not create independent per-tensor tables.
- Value-exact mode normalizes +0 and -0 into the one zero symbol; zero has no separate nonzero-value table. A bit-exact signed-zero mode is not implemented yet.
- Codec rejects malformed lengths, invalid padding, bad headers, and inconsistent symbol counts.
- Synthetic three-layer full-alphabet FP4 network test. The test rebuilds tensors through the adapter and compares PyTorch inference outputs exactly.
- Synthetic INT4 hello proof for the deliberately binary {-1,+1} alphabet.

## Important boundaries

The global table codec is an actual compressed 15-symbol membership stream, not the earlier raw packed-FP4 pass-through. It uses Huffman coding, so the encoded size depends on the measured symbol distribution. It does not promise one bit per arbitrary FP4 weight: a 15-symbol alphabet cannot be represented losslessly by one bit without additional structural information. The skewed-distribution unit test measures a case where the artifact is smaller; the real-model 4x target still requires corpus measurements and an end-to-end artifact including tensor metadata and scales.

The current codec API encodes one flat FP4 stream. It does not yet define the complete multi-tensor on-disk container, tensor-to-global-coordinate manifest, scalable random-access checkpoints, scale-tensor representation, or OS-level virtual filesystem. The existing WeightProvider is the engine-facing seam, not a completed filesystem implementation. The synthetic PyTorch tests are correctness tests, not tests against a production inference engine.

The codec currently covers the E2M1 numerical alphabet only. Universal FP4 support additionally needs source-format adapters for MXFP4, NVFP4, their scale encodings/layouts, and each container's packing conventions. These adapters must normalize source data into the common MORPH numerical representation; they must not make the MORPH core architecture-specific.

## Run

    cargo test --all-targets
    python -m pip install -r requirements.txt
    python -m unittest -v test_morph_demo.py
    python morph_demo.py --output synthetic_hello.morph
    python synthetic_fp4_adapter.py

GitHub Actions runs the Rust codec tests, Python corruption tests, and both synthetic inference tests on every push and pull request.
