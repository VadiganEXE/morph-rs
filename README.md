# MORPH synthetic INT4 inference proof

This is an end-to-end executable proof of the MORPH adapter path using a synthetic neural transition model and PyTorch CPU inference.

## What it proves

- A real neural network computes next-token logits.
- Reference weights are stored as signed packed INT4 nibbles.
- A MORPH artifact stores the same dense weights at one bit per weight for this deliberately two-value alphabet (`-1`, `+1`).
- MORPH decodes values exactly into ordinary tensors.
- Both the INT4 reference and MORPH-backed model run through PyTorch `Linear` kernels and independently generate `hello`.
- The complete MORPH artifact size, including header and JSON manifest, is measured against the packed INT4 weight payload.

## Scope boundary

This synthetic network uses only two of the sixteen signed INT4 code points: `-1` and `+1`. One bit per weight is sufficient for this two-symbol alphabet. This proves a 4x payload reduction for a two-value dense tensor, not that arbitrary 16-value INT4/FP4 tensors can be represented at one bit per weight. The test makes no such claim.

The runtime tensor dtype is float32 after exact decoding because PyTorch's ordinary `Linear` path is the inference engine. The serialized reference is packed signed INT4; the MORPH artifact is the alternate one-bit representation.

## Run

```bash
python -m pip install -r requirements.txt
python morph_demo.py
```

GitHub Actions runs the same exact-reconstruction, storage-ratio, and inference test on every push and pull request.

## Architecture-neutral tensor adapter (Rust)

The Rust library exposes a WeightProvider interface. An inference-engine bridge asks for tensor metadata and reads ordinary packed weight bytes by tensor name and byte range. The bridge does not need to know the model's layer layout, attention type, expert routing, or network architecture; those remain the engine's responsibility. A concrete disk-backed MORPH container and OS-level virtual-file bridge are subsequent layers, not claimed as implemented here.

The current Rust MVP includes the complete 16-code FP4 E2M1 nibble mapping, packed-byte reconstruction, shape/length validation, and bounded random-access reads. It is a correctness/adapter foundation, not yet a compressed 14-table MORPH encoder and does not establish the 4x storage target.
