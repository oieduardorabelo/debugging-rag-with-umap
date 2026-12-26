"""Small examples with known answers. No model downloads needed."""
import unittest

import numpy as np
import pandas as pd

from rag_demo.challenges import coverage
from rag_demo.retrieval import first_rank, fuse, summarize, top


class RetrievalTests(unittest.TestCase):
    def test_ties_keep_original_chunk_order(self):
        self.assertEqual(top(np.array([0.5, 0.7, 0.7])), [1, 2, 0])

    def test_repeated_match_gets_two_votes(self):
        scores = fuse([[0, 1], [2, 1]], 3)
        self.assertAlmostEqual(scores[1], 2 / 62)
        self.assertEqual(top(scores)[0], 1)

    def test_any_valid_source_counts(self):
        self.assertEqual(first_rank([7, 2, 3], [3, 2]), 2)

    def test_miss_gets_zero_credit(self):
        miss = first_rank([1, 2], [9])
        ranks = pd.DataFrame([[2, miss]], index=["Semantic"])
        row = summarize(ranks).loc["Semantic"]
        self.assertEqual(row["Hit@5"], 0.5)
        self.assertEqual(row["MRR@20"], 0.25)

    def test_require_both_facts_and_skip_unanswered(self):
        groups = {"comparison": [{1, 2}, {5}], "unanswered": []}
        orders = {"comparison": {"method": [1, 2, 5]}}
        self.assertFalse(coverage(orders, groups, 2).at["method", "comparison"])
        self.assertTrue(coverage(orders, groups, 3).at["method", "comparison"])
        self.assertNotIn("unanswered", coverage(orders, groups).columns)


if __name__ == "__main__":
    unittest.main()
