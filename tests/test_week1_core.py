"""Tests for evidence mapping, retrieval ordering, and hand-computed metrics."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from citecheck.metrics import evaluate_retrieval, ndcg_at_k, recall_at_k, reciprocal_rank
from citecheck.qasper import parse_paper
from citecheck.models import Paragraph
from citecheck.retrieval import BM25Index, reciprocal_rank_fusion, rank_dense


class WeekOneCoreTests(unittest.TestCase):
    def test_qasper_evidence_maps_to_paragraph_id_after_whitespace_normalization(self):
        raw = {
            "title": "A paper",
            "full_text": [{"section_name": "Results", "paragraphs": ["Evidence  is here.", "Other text."]}],
            "qas": [{"question_id": "q1", "question": "What?", "answers": [{"answer": {"unanswerable": False, "evidence": ["Evidence is here."]}}]}],
        }
        paper = parse_paper("p1", raw)
        self.assertEqual(paper.questions[0].evidence_chunk_ids, frozenset({"p1_s0_p0"}))
        self.assertTrue(paper.paragraphs[0].is_gold_evidence)
        self.assertFalse(paper.paragraphs[1].is_gold_evidence)

    def test_unanswerable_question_is_not_marked_answerable(self):
        paper = parse_paper("p2", {"full_text": [], "qas": [{"question": "Unknown?", "answers": [{"answer": {"unanswerable": True, "evidence": []}}]}]})
        self.assertFalse(paper.questions[0].answerable)
        self.assertFalse(paper.questions[0].evidence_chunk_ids)

    def test_bm25_prefers_exact_rare_term_match(self):
        docs = [Paragraph("a", "p", 0, 0, "", "quantum evidence retrieval"), Paragraph("b", "p", 0, 1, "", "ordinary text retrieval"), Paragraph("c", "p", 0, 2, "", "a different result")]
        self.assertEqual(BM25Index(docs).search("quantum evidence", 2)[0][0], "a")

    def test_rrf_expected_order_and_score(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=1)
        self.assertEqual(fused, [("a", 1 / 2 + 1 / 3), ("b", 1 / 3 + 1 / 2)])

    def test_dense_ranking_uses_cosine_similarity(self):
        ranked = rank_dense([1.0, 0.0], {"orthogonal": [0.0, 1.0], "aligned": [2.0, 0.0]})
        self.assertEqual(ranked[0][0], "aligned")

    def test_metrics_match_hand_computed_example(self):
        self.assertEqual(recall_at_k(["a", "x", "b"], {"a", "b"}, 2), 0.5)
        self.assertEqual(reciprocal_rank(["x", "b"], {"a", "b"}), 0.5)
        expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k(["x", "b", "a"], {"a", "b"}, 2), expected)
        metrics = evaluate_retrieval({"q1": ["x", "b", "a"]}, {"q1": {"a", "b"}}, k=2)
        self.assertEqual(metrics["questions"], 1)
        self.assertEqual(metrics["recall@2"], 0.5)
        self.assertEqual(metrics["mrr"], 0.5)


if __name__ == "__main__":
    unittest.main()



