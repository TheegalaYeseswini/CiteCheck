"""Evidence-based retrieval metrics for QASPER questions."""
import math
from typing import Iterable, Mapping, Sequence


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("recall is undefined when no gold evidence is provided")
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: Iterable[str]) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("MRR is undefined when no gold evidence is provided")
    return next((1.0 / rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in relevant), 0.0)


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: Iterable[str], k: int) -> float:
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("nDCG is undefined when no gold evidence is provided")
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, chunk_id in enumerate(ranked_ids[:k], 1) if chunk_id in relevant)
    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_retrieval(results: Mapping[str, Sequence[str]], evidence: Mapping[str, Iterable[str]], k: int = 10) -> dict[str, float | int]:
    """Average metrics over answerable questions that have mapped gold paragraphs."""
    eligible = [(qid, set(ids)) for qid, ids in evidence.items() if set(ids) and qid in results]
    if not eligible:
        raise ValueError("no evaluated questions have mapped evidence")
    recalls = [recall_at_k(results[qid], ids, k) for qid, ids in eligible]
    mrrs = [reciprocal_rank(results[qid], ids) for qid, ids in eligible]
    ndcgs = [ndcg_at_k(results[qid], ids, k) for qid, ids in eligible]
    return {f"recall@{k}": sum(recalls) / len(recalls), "mrr": sum(mrrs) / len(mrrs), f"ndcg@{k}": sum(ndcgs) / len(ndcgs), "questions": len(eligible)}
