#!/usr/bin/env python3
"""Three-layer synthetic FP4 network exercising architecture-neutral tensor rebuild."""
from __future__ import annotations

import torch
from torch import nn

FP4_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def pack_codes(codes: torch.Tensor) -> bytes:
    flat = codes.to(torch.uint8).reshape(-1).cpu()
    out = bytearray((flat.numel() + 1) // 2)
    for i, code in enumerate(flat.tolist()):
        if code > 15:
            raise ValueError(f"invalid FP4 code {code} at {i}")
        if i & 1:
            out[i // 2] |= code << 4
        else:
            out[i // 2] = code
    return bytes(out)


def unpack_codes(payload: bytes, count: int) -> torch.Tensor:
    if count < 0 or len(payload) != (count + 1) // 2:
        raise ValueError("FP4 payload length mismatch")
    if count & 1 and payload and payload[-1] & 0xF0:
        raise ValueError("nonzero FP4 padding nibble")
    codes = torch.empty(count, dtype=torch.uint8)
    for i in range(count):
        byte = payload[i // 2]
        codes[i] = (byte >> 4) & 15 if i & 1 else byte & 15
    return codes


class VirtualWeightFile:
    """Architecture-neutral name/shape/range adapter for packed tensor bytes."""
    def __init__(self, tensors: dict[str, tuple[tuple[int, ...], bytes]]):
        self.tensors = tensors

    def read(self, name: str, offset: int, length: int) -> bytes:
        if name not in self.tensors:
            raise KeyError(name)
        _, payload = self.tensors[name]
        if offset < 0 or length < 0 or offset > len(payload):
            raise ValueError("invalid virtual-file read range")
        return payload[offset:offset + length]


def main() -> None:
    torch.set_num_threads(1)
    # Three differently shaped layers. Each uses the full E2M1 code alphabet.
    specs = {
        "block.0.proj.weight": (64, 32),
        "block.1.proj.weight": (48, 64),
        "head.weight": (16, 48),
    }
    tensors: dict[str, torch.Tensor] = {}
    virtual_records: dict[str, tuple[tuple[int, ...], bytes]] = {}
    for tensor_index, (name, shape) in enumerate(specs.items()):
        count = shape[0] * shape[1]
        # Deterministic coverage of every code, including both signed zero codes.
        codes = (torch.arange(count, dtype=torch.int64) * 7 + tensor_index * 3) % 16
        codes = codes.to(torch.uint8)
        values = FP4_E2M1[codes.long()].reshape(shape)
        payload = pack_codes(codes)
        restored_codes = unpack_codes(payload, count)
        if not torch.equal(restored_codes, codes):
            raise AssertionError(f"code round-trip failed for {name}")
        tensors[name] = values
        virtual_records[name] = (shape, payload)

    virtual_file = VirtualWeightFile(virtual_records)
    rebuilt: dict[str, torch.Tensor] = {}
    for name, shape in specs.items():
        byte_count = (shape[0] * shape[1] + 1) // 2
        # Read in uneven chunks to exercise random-access range reconstruction.
        payload = virtual_file.read(name, 0, 3) + virtual_file.read(name, 3, byte_count)
        codes = unpack_codes(payload, shape[0] * shape[1])
        rebuilt[name] = FP4_E2M1[codes.long()].reshape(shape)
        if not torch.equal(rebuilt[name], tensors[name]):
            raise AssertionError(f"virtual rebuild mismatch for {name}")

    reference = nn.Sequential(
        nn.Linear(32, 64, bias=False),
        nn.Tanh(),
        nn.Linear(64, 48, bias=False),
        nn.Tanh(),
        nn.Linear(48, 16, bias=False),
    ).eval()
    adapter_model = nn.Sequential(
        nn.Linear(32, 64, bias=False),
        nn.Tanh(),
        nn.Linear(64, 48, bias=False),
        nn.Tanh(),
        nn.Linear(48, 16, bias=False),
    ).eval()
    ordered = list(specs)
    with torch.no_grad():
        for layer, name in zip((reference[0], reference[2], reference[4]), ordered):
            layer.weight.copy_(tensors[name])
        for layer, name in zip((adapter_model[0], adapter_model[2], adapter_model[4]), ordered):
            layer.weight.copy_(rebuilt[name])
        x = torch.linspace(-1.0, 1.0, 32).reshape(1, 32)
        expected = reference(x)
        actual = adapter_model(x)

    if not torch.equal(expected, actual):
        raise AssertionError("three-layer inference differs after virtual tensor rebuild")

    total_weights = sum(t.numel() for t in tensors.values())
    print("Synthetic three-layer FP4 adapter: PASS")
    print(f"Engine: PyTorch {torch.__version__} CPU")
    print(f"Tensor count: {len(specs)}")
    print(f"FP4 weights: {total_weights:,}")
    print("All 16 FP4 codes exercised: PASS")
    print("Random-access virtual tensor reads: PASS")
    print("Exact tensor reconstruction: PASS")
    print("Three-layer inference equivalence: PASS")
    print(f"Output shape: {tuple(actual.shape)}")


if __name__ == "__main__":
    main()
