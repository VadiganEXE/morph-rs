import struct
import unittest

import torch

import morph_demo


class Int4CodecTests(unittest.TestCase):
    def test_all_signed_int4_values_round_trip(self):
        values = torch.tensor(list(range(-8, 8)), dtype=torch.float32)
        packed = morph_demo.pack_int4(values)
        restored = morph_demo.unpack_int4(packed, values.numel())
        self.assertTrue(torch.equal(restored, values))

    def test_odd_element_count_round_trip(self):
        values = torch.tensor([-8, -1, 0, 7, 3], dtype=torch.float32)
        packed = morph_demo.pack_int4(values)
        self.assertEqual(packed[-1] >> 4, 0)
        self.assertTrue(torch.equal(morph_demo.unpack_int4(packed, 5), values))

    def test_rejects_values_outside_signed_int4(self):
        with self.assertRaises(ValueError):
            morph_demo.pack_int4(torch.tensor([-9.0]))
        with self.assertRaises(ValueError):
            morph_demo.pack_int4(torch.tensor([1.5]))

    def test_rejects_bad_length_and_padding(self):
        with self.assertRaises(ValueError):
            morph_demo.unpack_int4(b"\\x00", 3)
        with self.assertRaises(ValueError):
            morph_demo.unpack_int4(b"\\xF0", 1)


class MorphArtifactTests(unittest.TestCase):
    def make_artifact(self):
        values = torch.tensor([-1.0, 1.0, -1.0, 1.0, 1.0], dtype=torch.float32)
        metadata = {"format": "test", "shape": [5]}
        return values, morph_demo.pack_morph(values, metadata), metadata

    def test_round_trip_and_manifest(self):
        values, blob, metadata = self.make_artifact()
        restored, decoded_metadata = morph_demo.unpack_morph(blob)
        self.assertTrue(torch.equal(restored, values))
        self.assertEqual(decoded_metadata, metadata)

    def test_rejects_truncation_and_trailing_data(self):
        _, blob, _ = self.make_artifact()
        with self.assertRaises(ValueError):
            morph_demo.unpack_morph(blob[:-1])
        with self.assertRaises(ValueError):
            morph_demo.unpack_morph(blob + b"\\x00")

    def test_rejects_nonzero_padding_bits(self):
        _, blob, _ = self.make_artifact()
        damaged = bytearray(blob)
        damaged[-1] |= 0x80
        with self.assertRaises(ValueError):
            morph_demo.unpack_morph(bytes(damaged))

    def test_rejects_payload_length_mismatch(self):
        _, blob, _ = self.make_artifact()
        damaged = bytearray(blob)
        struct.pack_into("<I", damaged, 12, 2)
        with self.assertRaises(ValueError):
            morph_demo.unpack_morph(bytes(damaged))

    def test_rejects_unsupported_alphabet(self):
        with self.assertRaises(ValueError):
            morph_demo.pack_morph(torch.tensor([0.0, 1.0]), {})


if __name__ == "__main__":
    unittest.main()
