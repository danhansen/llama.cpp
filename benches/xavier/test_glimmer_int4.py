"""Check the INT4 audit with synthetic blocks and no model files."""
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from check_glimmer_int4 import bf16, compare, measure, summarize, tensor_index, trained_blocks
    from audit_glimmer_text import reference_norm, schema, validate_metadata
    from check_glimmer_int4 import logical_shape
    from compare_glimmer_metadata import compare as compare_metadata


@unittest.skipIf(np is None, "INT4 audit requires NumPy")
class GlimmerINT4(unittest.TestCase):
    def test_explicit_trailing_axes(self):
        for dims, expected in [([6], (6,)), ([6, 1, 1, 1], (6,)), ([6, 2, 1, 1], (6, 2)),
                               ([6, 1, 2, 1], (6, 1, 2)), ([1, 3], (1, 3))]:
            self.assertEqual(logical_shape(SimpleNamespace(shape=dims)), expected)
        for dims in ([], [1, 0], [1, 1, 1, 1, 1]):
            with self.assertRaises(ValueError):
                logical_shape(SimpleNamespace(shape=dims))

    def test_metadata_differences(self):
        ref = ({"template": b"a"}, {"token_embd.weight": (6, 9)})
        compare_metadata(ref, ref)
        for bad in (({}, ref[1]), ({"template": b"b"}, ref[1]), (ref[0], {"token_embd.weight": (9, 6)})):
            with self.assertRaises(ValueError):
                compare_metadata(ref, bad)

    def test_effective_sliding_widths(self):
        cfg = dict(layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[10000, 0],
                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                   hidden_size=64, intermediate_size=128, sliding_window=32, output_multiplier=1,
                   final_logit_softcapping=30, rms_norm_eps=1e-6, post_norm_eps=1e-8, vocab_size=8)
        fields = {
            "attention.sliding_window_pattern": [True, False], "attention.sliding_window": 32,
            "rope.freq_base": 10000, "block_count": 2, "embedding_length": 64,
            "attention.head_count": 4, "attention.head_count_kv": 2, "attention.key_length": 16,
            "attention.value_length": 16, "feed_forward_length": 128, "logit_scale": 1,
            "final_logit_softcapping": 30, "attention.layer_norm_rms_epsilon": float(np.float32(1e-6)),
        }

        def get_field(name):
            if name == "tokenizer.ggml.tokens":
                return SimpleNamespace(data=range(8))
            key = name.removeprefix("muse-glimmer.")
            if key in fields:
                return SimpleNamespace(contents=lambda: fields[key])

        reader = SimpleNamespace(get_field=get_field)
        validate_metadata(reader, cfg)
        for key in ("rope.dimension_count_swa", "attention.key_length_swa", "attention.value_length_swa"):
            fields[key] = 8
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_metadata(reader, cfg)
            fields[key] = 16
            validate_metadata(reader, cfg)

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
            for start, count in ((0, 5), (5, 9), (14, 1)):
                for actual, full in zip(trained_blocks(*tensors, 2, count, start), (codes, d, z)):
                    np.testing.assert_array_equal(actual, full[start:start+count])
            for start, count in ((-1, 1), (16, 1), (2, 15), (0, 0)):
                with self.assertRaises(ValueError):
                    trained_blocks(*tensors, 2, count, start)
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

    def test_merge_rms_weights_by_energy(self):
        from collections import Counter
        q = np.arange(256, dtype=np.uint8)[None, :] % 16
        src = np.repeat(q, 3, axis=0), np.array([[1.0], [2.0], [0.25]]), np.zeros((3, 1))
        data = np.zeros((3, 144), dtype=np.uint8)
        data[:, :2] = np.array([1.0, 2.0, 0.5], dtype="<f2").view("u1").reshape(3, 2)
        data[:, 4:8] = data[:, 12:16] = 1
        data[:, 16:] = q[:, :128]*17
        stats = Counter()
        for bounds in (slice(0, 2), slice(2, 3)):
            stats.update(measure(tuple(v[bounds] for v in src), data[bounds]))
        self.assertEqual(summarize(stats), compare(src, data))
        self.assertEqual(stats["codes"], 768)
        self.assertEqual(stats["code_differences"], 0)
        self.assertEqual(stats["scale_differences"], 8)

    def test_synthesized_and_shifted_norms(self):
        cfg = dict(num_hidden_layers=52, num_attention_heads=32, num_key_value_heads=2,
                   qk_scale_factor=3.87, hidden_size=3, head_dim=2)
        mapping = {name: (module, heads, shift) for name, module, heads, shift in schema(cfg)}
        self.assertEqual(len(mapping), 731)
        self.assertEqual(sum(t is None for _, _, t in mapping.values()), 418)
        self.assertEqual(mapping["blk.51.attn_k"][1], 2)
        words = np.array([0x3f80, 0xbf00, 0x4000], dtype="<u2")
        def read(name):
            module, _, shift = mapping[name]
            return reference_norm(lambda key: words, module, shift, cfg)
        np.testing.assert_array_equal(read("output_norm"), [1, -0.5, 2])
        np.testing.assert_array_equal(read("blk.12.post_ffw_norm"), [2, 0.5, 3])
        np.testing.assert_array_equal(read("blk.0.attn_q_norm"), np.full(2, 3.87, dtype="<f4"))
        np.testing.assert_array_equal(read("blk.2.attn_k_norm"), [1, 1])
