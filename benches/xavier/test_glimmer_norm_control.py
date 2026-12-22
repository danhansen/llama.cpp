"""Small-file checks for an isolated normalization control."""
import hashlib
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from glimmer_norm_control import expanded_bf16, summarize, write_control


@unittest.skipIf(np is None, "NumPy required")
class NormControl(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        self.dst = self.root / "control"
        # Two BF16 midpoint ties round toward opposite neighbors.
        self.after = np.array([1 + 1 / 256, 1 + 3 / 256, -1], dtype="<f4")
        self.before = expanded_bf16(self.after)
        self.original = b"header" + self.before.tobytes() + b"other weights"
        self.src.write_bytes(self.original)
        self.sha = hashlib.sha256(self.original).hexdigest()
        self.rows = [(6, self.before, self.after)]

    def test_exclusive_copy(self):
        np.testing.assert_array_equal(self.before, [1, 1 + 1 / 64, -1])
        stats = summarize(self.rows)
        self.assertEqual((stats["differ_fp32"], stats["differ_bf16"]), (2, 0))
        out = write_control(self.src, self.dst, self.rows, self.sha)
        self.assertEqual(self.dst.read_bytes(), b"header" + self.after.tobytes() + b"other weights")
        self.assertEqual(out, hashlib.sha256(self.dst.read_bytes()).hexdigest())
        for path in (self.src, self.dst):
            with self.assertRaises(FileExistsError):
                write_control(self.src, path, self.rows, self.sha)
        self.assertEqual(self.src.read_bytes(), self.original)

    def test_invalid_source_is_never_published(self):
        for rows, sha in ((self.rows, "0" * 64), (self.rows * 2, self.sha),
                          ([(5, self.before, self.after)], self.sha),
                          ([(100, self.before, self.after)], self.sha)):
            with self.assertRaises(ValueError):
                write_control(self.src, self.dst, rows, sha)
            self.assertEqual(list(self.root.iterdir()), [self.src])
            self.assertEqual(self.src.read_bytes(), self.original)


if __name__ == "__main__":
    unittest.main()
