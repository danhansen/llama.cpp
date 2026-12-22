"""Small fixed-history scoring checks without model weights."""
from copy import deepcopy
import math
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None
else:
    import verification_scores as scores


@unittest.skipIf(np is None, "paired score statistics require NumPy")
class VerificationScores(unittest.TestCase):
    def setUp(self):
        self.ref = {i: [
            dict(doc=i, pos=1024 + j, top=7, label=7, rank=1, nll=-math.log(.95),
                 p_top=.95, token_hash=f"{i:016x}")
            for j in range(scores.LENGTH)
        ] for i in range(2)}
        self.alt = deepcopy(self.ref)

    def test_identity(self):
        r = scores.compare(self.ref, self.alt, [0, 1])
        self.assertEqual((r["agreement_pct"], r["ppl_delta_pct"], r["top1_pp"]), (100, 0, 0))
        self.assertEqual((r["ppl_lo"], r["ppl_hi"]), (0, 0))

    def test_document_resampling(self):
        # All predictions in one document change. The other document is identical.
        for t in self.alt[0]:
            t.update(top=10, rank=2, p_top=.5, nll=-math.log(.475))
        r = scores.compare(self.ref, self.alt, [0, 1])
        self.assertAlmostEqual(r["ppl_delta_pct"], 100 * (math.sqrt(2) - 1), places=5)
        self.assertEqual((r["ppl_lo"], r["ppl_hi"]), (0, 100))
        self.assertEqual((r["top1_lo"], r["top1_pp"], r["top1_hi"]), (-100, -50, 0))
        self.assertEqual((r["top5_pp"], r["agreement_pct"]), (0, 50))
        self.assertEqual(r["ref_confident_changes"], scores.LENGTH)
        self.assertEqual(r["alt_confident_changes"], 0)
        self.assertEqual(r["ref_only_correct"], scores.LENGTH)
        self.assertEqual(r["alt_only_correct"], 0)

    def test_history_mismatch(self):
        for key in ("pos", "label", "token_hash"):
            alt = deepcopy(self.ref)
            alt[1][-1][key] = 4
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "input IDs"):
                scores.compare(self.ref, alt, [0, 1])

    def test_empty_or_duplicate_ids(self):
        for ids in ([], [1, 1]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "distinct"):
                scores.compare(self.ref, self.alt, ids)

    def test_document_manifest(self):
        rows = [dict(r, doc=i, token_hash=f"{i:016x}") for i in range(96) for r in self.ref[0]]
        with patch.object(scores, "read", return_value=rows):
            docs = scores.read_set(["full"])
            self.assertEqual(len(docs), 96)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                scores.read_set(["full", "full"])
            rows[1]["pos"] += 1
            with self.assertRaisesRegex(ValueError, "out-of-order"):
                scores.read_set(["full"])


if __name__ == "__main__":
    unittest.main()
