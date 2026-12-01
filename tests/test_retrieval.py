import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from contra.retrieval import Retriever


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.transformers = SimpleNamespace(SentenceTransformer=Mock(), CrossEncoder=Mock())
        modules = patch.dict(sys.modules, {"sentence_transformers": self.transformers})
        modules.start()
        self.addCleanup(modules.stop)
        self.retriever = Retriever("encoder", "reranker", "cpu", 4)

    def test_dense_retrieval_preserves_ties_and_skips_load_for_disabled_reranker(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        encoder = self.transformers.SentenceTransformer.return_value
        encoder.encode.return_value = vectors
        texts = ["first", "second", "third"]

        encoded = self.retriever.encode(texts)
        indices, scores = self.retriever.search("query", vectors[0], texts, encoded, 2, 0)

        encoder.encode.assert_called_once_with(
            texts, batch_size=4, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        )
        np.testing.assert_array_equal(indices, [0, 2])
        np.testing.assert_array_equal(scores, [1.0, 1.0])
        self.transformers.CrossEncoder.assert_not_called()

    def test_reranker_receives_index_text_in_dense_rank_order(self):
        vectors = np.array([[0.0, 1.0], [1.0, 0.0], [0.6, 0.8]])
        texts = ["excluded text", "prefix A\n\nchunk A", "prefix B\n\nchunk B"]
        reranker = self.transformers.CrossEncoder.return_value
        reranker.predict.return_value = np.array([[-1.0], [2.0]])

        indices, scores = self.retriever.search("query", vectors[1], texts, vectors, 2, 2)

        reranker.predict.assert_called_once_with(
            [("query", texts[1]), ("query", texts[2])], batch_size=4,
            convert_to_numpy=True, show_progress_bar=False,
        )
        np.testing.assert_array_equal(indices, [2, 1])
        np.testing.assert_array_equal(scores, [2.0, -1.0])
