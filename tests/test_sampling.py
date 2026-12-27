"""Tests for deterministic paper sampling in the validation baseline."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_bm25_validation import choose

class SamplingTests(unittest.TestCase):
    def test_sampling_is_repeatable_and_respects_count(self):
        values = list(range(100))
        self.assertEqual(choose(values, 10, 7), choose(values, 10, 7))
        self.assertEqual(len(choose(values, 10, 7)), 10)

    def test_sampling_rejects_oversized_request(self):
        with self.assertRaises(ValueError):
            choose([1, 2], 3, 7)
