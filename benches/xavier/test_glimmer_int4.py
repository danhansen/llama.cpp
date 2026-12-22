"""Check the INT4 audit with synthetic blocks and no model files."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from check_glimmer_int4 import bf16, compare, tensor_index, trained_blocks


@unittest.skipIf(np is None, "INT4 audit requires NumPy")
class GlimmerINT4(unittest.TestCase):
    def test_rotary_rows_across_shards(self):
        # Two four-row heads, two quantization blocks per row.
        ids = np.arange(16, dtype=np.uint8).reshape(8, 2)
        packed = np.repeat(ids | ((15-ids) << 4), 128, axis=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, (name, data) in enumerate((("packed", packed), ("offset", -ids.astype("<f2")),
                                               ("scale", (ids+1).astype("<f2")))):
                spec = {"dtype": "U8" if i == 0 else "F16", "shape": data.shape, "data_offsets": [0, data.nbytes]}
                header = json.dumps({"q.weight_"+name: spec}).encode()
                header += b" " * (-len(header) % 8)
                (root/f"model-{i}.safetensors").write_bytes(struct.pack("<Q", len(header))+header+data.tobytes())
            get = tensor_index(root)
            tensors = [get("q.weight_"+key) for key in ("packed", "scale", "offset")]
            self.assertTrue(all(not t.flags.writeable for t in tensors))
            codes, d, z = trained_blocks(*tensors, heads=2, count=15)
            del tensors
        order = ids[[0, 2, 1, 3, 4, 6, 5, 7]].ravel()[:15]
        np.testing.assert_array_equal(codes[:, 0], order)
        np.testing.assert_array_equal(codes[:, 255], 15-order)
        np.testing.assert_array_equal(d[:, 0], order+1)
        np.testing.assert_array_equal(z[:, 0], -order.astype(float))

    def test_subgroups_and_nibbles(self):
        codes = np.repeat(np.arange(8, dtype=np.uint8), 32)[None, :]
        raw = np.zeros((1, 144), dtype=np.uint8)
        raw[0, :4] = np.array([1., 0.125], dtype="<f2").view("u1")
        raw[0, 4:8], raw[0, 8:12], raw[0, 12:16] = 1, 8, 0x81
        raw[0, 16:] = np.repeat([0x10, 0x32, 0x54, 0x76], 32)
        source = codes, np.ones((1, 1)), -np.ones((1, 1))
        self.assertEqual(compare(source, raw)["relative_rms_pct"], 0)
        raw[0, 16] ^= 1
        raw[0, 9] += 1
        scores = compare(source, raw)
        self.assertEqual(scores["code_differences"], 1)
        self.assertEqual(scores["scale_differences"], 0)
        self.assertEqual(scores["suboptimal_offsets"], 1)
        self.assertEqual(scores["bf16_differences"], 33)

    def test_finite_endpoints(self):
        for sign in (-1, 1):
            raw = np.zeros((1, 144), dtype=np.uint8)
            raw[0, :4] = np.array([65504., sign*65504.], dtype="<f2").view("u1")
            # All eight six-bit minima are 63 except the first, which is 62.
            raw[0, 4:8], raw[0, 8:12], raw[0, 12:16] = 1, 0xff, 0xf1
            raw[0, 8] -= 1
            source = np.zeros((1, 256), dtype=np.uint8), np.array([[65504.]]), np.array([[-sign*100.]])
            with np.errstate(over="raise"):
                self.assertEqual(compare(source, raw)["suboptimal_offsets"], 1)

    def test_bf16_ties(self):
        bits = np.array([0x3f808000, 0x3f818000, 0xbf808000, 0xbf818000], dtype="<u4")
        np.testing.assert_array_equal(bf16(bits.view("<f4")), [0x3f80, 0x3f82, 0xbf80, 0xbf82])
