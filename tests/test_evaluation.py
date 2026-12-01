import math
import unittest

import numpy as np

from contra.evaluation import compute_metrics, rank_scores


class RankScoresTests(unittest.TestCase):
    def test_descending_scores_keep_input_order_at_cutoff(self):
        scores = np.array([0.1, 0.9, 0.5, 0.9, 0.5])
        np.testing.assert_array_equal(rank_scores(scores, 3), [1, 3, 2])

    def test_cutoff_larger_than_corpus_and_empty_scores(self):
        np.testing.assert_array_equal(rank_scores(np.array([1, 5], dtype=np.uint8), 10), [1, 0])
        self.assertEqual(rank_scores(np.array([]), 10).size, 0)

    def test_invalid_scores_or_cutoff(self):
        with self.assertRaises(ValueError):
            rank_scores(np.array([[0.1]]), 1)
        with self.assertRaises(ValueError):
            rank_scores(np.array([float("nan")]), 1)
        with self.assertRaises(ValueError):
            rank_scores(np.array(["bad score"]), 1)
        with self.assertRaises(ValueError):
            rank_scores(np.array([0.1]), 0)


class ComputeMetricsTests(unittest.TestCase):
    def test_macro_average_multiple_relevant_chunks_and_missed_queries(self):
        metrics = compute_metrics(
            [["irrelevant", "relevant", "other-relevant"], ["wrong"]],
            [{"relevant", "other-relevant"}, {"expected"}],
            2,
        )
        discount = 1 / math.log2(3)
        self.assertAlmostEqual(metrics["recall@2"], 0.25)
        self.assertAlmostEqual(metrics["ndcg@2"], discount / (1 + discount) / 2)

    def test_perfect_at_cutoff_can_leave_relevant_chunks_unretrieved(self):
        metrics = compute_metrics([["a", "b"]], [{"a", "b", "c"}], 2)
        self.assertAlmostEqual(metrics["recall@2"], 2 / 3)
        self.assertAlmostEqual(metrics["ndcg@2"], 1.0)

    def test_duplicate_hits_are_counted_once_and_queries_without_gold_are_excluded(self):
        metrics = compute_metrics([["a", "a", "b"], ["c"]], [{"a", "b"}, set()], 3)
        self.assertAlmostEqual(metrics["recall@3"], 1.0)
        self.assertAlmostEqual(metrics["ndcg@3"], (1 + 0.5) / (1 + 1 / math.log2(3)))

    def test_invalid_metric_inputs(self):
        with self.assertRaises(ValueError):
            compute_metrics([["a"]], [], 2)
        with self.assertRaises(ValueError):
            compute_metrics([["a"]], [{"a"}], 0)
        with self.assertRaises(ValueError):
            compute_metrics([["a"]], [set()], 2)


if __name__ == "__main__":
    unittest.main()
