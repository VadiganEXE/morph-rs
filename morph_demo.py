#!/usr/bin/env python3
"""Synthetic INT4-subset MORPH inference proof using PyTorch CPU."""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import torch
from torch import nn

MAGIC = b"MRPH"
VERSION = 1
TOKENS = ["<bos>", "h", "e", "l", "l", "o", "<eos>"]
# Distinct state IDs let the two rendered 'l' tokens occupy different states.
NEXT_STATE = [1, 2, 3, 4, 5, 6, 0]
EOS_ID = 6


def pack_int4(values: torch.Tensor) -> bytes:
    """Pack signed -1/+1 values as ordinary two's-complement INT4 nibbles."""
    raw = values.reshape(-1).cpu().tolist()
    flat = []
    for i, value in enumerate(raw):
        integer = int(value)
        if float(integer) != float(value) or not -8 <= integer <= 7:
            raise ValueError(f"value at index {i} is not a signed INT4 integer: {value}")
        flat.append(integer)
    out = bytearray((len(flat) + 1) // 2)
    for i, value in enumerate(flat):
        nibble = int(value) & 0x0F
        if i & 1:
            out[i // 2] |= nibble << 4
        else:
            out[i // 2] |= nibble
    return bytes(out)


def unpack_int4(data: bytes, count: int) -> torch.Tensor:
    if count < 0:
        raise ValueError("INT4 element count cannot be negative")
    expected = (count + 1) // 2
    if len(data) != expected:
        raise ValueError(f"INT4 payload length mismatch: expected {expected}, got {len(data)}")
    if count & 1 and data and (data[-1] & 0xF0):
        raise ValueError("nonzero padding nibble in INT4 payload")
    values = []
    for i in range(count):
        byte = data[i // 2]
        nibble = (byte >> 4) & 0x0F if i & 1 else byte & 0x0F
        values.append(nibble - 16 if nibble & 0x08 else nibble)
    return torch.tensor(values, dtype=torch.float32)


def pack_morph(values: torch.Tensor, metadata: dict) -> bytes:
    """One bit per dense weight for the declared two-value {-1,+1} alphabet."""
    flat = values.reshape(-1).cpu()
    bits = bytearray((flat.numel() + 7) // 8)
    for i, value in enumerate(flat.tolist()):
        if value not in (-1.0, 1.0):
            raise ValueError(f"weight {i} outside demo alphabet: {value}")
        if value == 1.0:
            bits[i // 8] |= 1 << (i & 7)
    manifest = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    if len(manifest) > 0xFFFF:
        raise ValueError("MORPH manifest exceeds the v1 header limit")
    if flat.numel() > 0xFFFFFFFF or len(bits) > 0xFFFFFFFF:
        raise ValueError("MORPH payload exceeds the v1 header limit")
    header = struct.pack("<4sBBHII", MAGIC, VERSION, 1, len(manifest),
                         flat.numel(), len(bits))
    return header + manifest + bytes(bits)


def unpack_morph(blob: bytes) -> tuple[torch.Tensor, dict]:
    header_size = struct.calcsize("<4sBBHII")
    if len(blob) < header_size:
        raise ValueError("truncated MORPH header")
    magic, version, alphabet_id, manifest_len, count, payload_len = struct.unpack(
        "<4sBBHII", blob[:header_size]
    )
    if magic != MAGIC or version != VERSION or alphabet_id != 1:
        raise ValueError("unsupported MORPH demo artifact")
    manifest_start = header_size
    payload_start = manifest_start + manifest_len
    expected_payload_len = (count + 7) // 8
    if payload_len != expected_payload_len:
        raise ValueError("MORPH payload length does not match element count")
    expected_total = payload_start + payload_len
    if len(blob) != expected_total:
        raise ValueError(
            f"MORPH artifact length mismatch: expected {expected_total}, got {len(blob)}"
        )
    try:
        manifest = json.loads(blob[manifest_start:payload_start])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid MORPH manifest") from exc
    if not isinstance(manifest, dict):
        raise ValueError("MORPH manifest must be a JSON object")
    payload = blob[payload_start:expected_total]
    if count & 7 and payload and (payload[-1] >> (count & 7)):
        raise ValueError("nonzero padding bits in MORPH payload")
    values = torch.empty(count, dtype=torch.float32)
    for i in range(count):
        values[i] = 1.0 if (payload[i // 8] >> (i & 7)) & 1 else -1.0
    return values, manifest


def make_network(repeats: int = 1024):
    """Build a two-layer neural transition network whose learned mapping emits hello."""
    vocab = len(TOKENS)
    hidden = vocab * repeats

    # Each input state activates one repeated hidden group.
    w1 = torch.empty((hidden, vocab), dtype=torch.float32)
    for group in range(vocab):
        block = w1[group * repeats:(group + 1) * repeats]
        block.fill_(-1.0)
        block[:, group] = 1.0

    # Each output state scores the hidden group that transitions to it.
    w2 = torch.full((vocab, hidden), -1.0, dtype=torch.float32)
    for state_id, next_id in enumerate(NEXT_STATE):
        w2[next_id, state_id * repeats:(state_id + 1) * repeats] = 1.0

    metadata = {
        "format": "MORPH-SYNTHETIC-INT4-SUBSET",
        "version": VERSION,
        "alphabet": {"0": -1.0, "1": 1.0},
        "tensor_order": ["transition_in.weight", "transition_out.weight"],
        "shapes": [[hidden, vocab], [vocab, hidden]],
        "source_dtype": "signed INT4 two's-complement nibble",
        "runtime_dtype": "float32 exact decoded values",
        "tokenizer": TOKENS,
        "next_state_fixture": NEXT_STATE,
        "repeats": repeats,
    }
    return w1, w2, metadata


class SyntheticLanguageNet(nn.Module):
    def __init__(self, w1: torch.Tensor, w2: torch.Tensor):
        super().__init__()
        self.in_proj = nn.Linear(w1.shape[1], w1.shape[0], bias=False)
        self.out_proj = nn.Linear(w2.shape[1], w2.shape[0], bias=False)
        with torch.no_grad():
            self.in_proj.weight.copy_(w1)
            self.out_proj.weight.copy_(w2)

    def forward(self, token_id: int) -> torch.Tensor:
        x = torch.zeros((1, self.in_proj.in_features), dtype=torch.float32)
        x[0, token_id] = 1.0
        return self.out_proj(self.in_proj(x))[0]


def generate(model: SyntheticLanguageNet, max_new_tokens: int = 8) -> str:
    state = 0
    pieces = []
    for _ in range(max_new_tokens):
        state = int(torch.argmax(model(state)).item())
        if state == EOS_ID:
            break
        pieces.append(TOKENS[state])
    return "".join(pieces)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="synthetic_hello.morph")
    parser.add_argument("--repeats", type=int, default=1024)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    torch.set_num_threads(1)
    w1, w2, metadata = make_network(args.repeats)
    original = torch.cat((w1.reshape(-1), w2.reshape(-1)))

    # Packed INT4 reference representation.
    int4_payload = pack_int4(original)
    int4_decoded = unpack_int4(int4_payload, original.numel())
    if not torch.equal(int4_decoded, original):
        raise AssertionError("INT4 reference round-trip failed")

    # MORPH representation and exact reconstruction.
    morph_blob = pack_morph(original, metadata)
    restored, _ = unpack_morph(morph_blob)
    if not torch.equal(restored, original):
        raise AssertionError("MORPH reconstruction is not exact")

    split = w1.numel()
    reference = SyntheticLanguageNet(
        int4_decoded[:split].reshape_as(w1),
        int4_decoded[split:].reshape_as(w2),
    ).eval()
    morph_model = SyntheticLanguageNet(
        restored[:split].reshape_as(w1),
        restored[split:].reshape_as(w2),
    ).eval()

    reference_text = generate(reference)
    morph_text = generate(morph_model)
    if reference_text != "hello" or morph_text != reference_text:
        raise AssertionError(
            f"inference mismatch: INT4={reference_text!r}, MORPH={morph_text!r}"
        )

    baseline_bytes = len(int4_payload)
    morph_bytes = len(morph_blob)
    ratio = baseline_bytes / morph_bytes
    if ratio < 3.8:
        raise AssertionError(f"complete artifact ratio below 3.8x: {ratio:.4f}x")

    output = Path(args.output)
    output.write_bytes(morph_blob)
    print("MORPH synthetic inference: PASS")
    print(f"Engine: PyTorch {torch.__version__} CPU")
    print(f"Weights: {original.numel():,}")
    print(f"INT4 packed weight payload: {baseline_bytes:,} bytes")
    print(f"MORPH complete artifact: {morph_bytes:,} bytes")
    print(f"Storage reduction: {ratio:.4f}x")
    print("Exact weight reconstruction: PASS")
    print(f"INT4 reference generation: {reference_text}")
    print(f"MORPH generation: {morph_text}")
    print(f"Artifact: {output.resolve()}")


if __name__ == "__main__":
    main()
