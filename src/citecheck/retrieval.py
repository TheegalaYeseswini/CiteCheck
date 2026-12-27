"""Transparent lexical retrieval and reciprocal rank fusion."""
import math
import re
from collections import Counter
from typing import Iterable, Mapping, Sequence

from .models import Paragraph

_TOKEN = re.compile(r"[\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


class BM25Index:
    """A compact Okapi BM25 index for paragraph-sized documents."""
    def __init__(self, paragraphs: Sequence[Paragraph], k1: float = 1.5, b: float = 0.75):
        if not paragraphs:
            raise ValueError("BM25 requires at least one paragraph")
        self.paragraphs = tuple(paragraphs)
        self.k1 = k1
        self.b = b
        self.tokens = tuple(tokenize(p.text) for p in paragraphs)
        self.lengths = tuple(len(tokens) for tokens in self.tokens)
        self.avgdl = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        self.df = Counter(token for doc in self.tokens for token in set(doc))
        self.n = len(self.tokens)

    def scores(self, query: str) -> list[float]:
        query_terms = Counter(tokenize(query))
        result: list[float] = []
        for tokens, length in zip(self.tokens, self.lengths):
            tf = Counter(tokens)
            score = 0.0
            for term, query_tf in query_terms.items():
                frequency = tf.get(term, 0)
                if not frequency:
                    continue
                doc_frequency = self.df[term]
                idf = math.log(1.0 + (self.n - doc_frequency + 0.5) / (doc_frequency + 0.5))
                norm = frequency + self.k1 * (1.0 - self.b + self.b * length / max(self.avgdl, 1e-12))
                score += query_tf * idf * frequency * (self.k1 + 1.0) / norm
            result.append(score)
        return result

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        if k < 0:
            raise ValueError("k must be non-negative")
        scores = self.scores(query)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [(self.paragraphs[i].chunk_id, scores[i]) for i in order]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("embedding dimensions must match")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def rank_dense(query_vector: Sequence[float], chunk_vectors: Mapping[str, Sequence[float]], k: int = 10) -> list[tuple[str, float]]:
    """Rank supplied dense vectors; embedding generation is intentionally separate."""
    if k < 0:
        raise ValueError("k must be non-negative")
    scored = [(chunk_id, cosine_similarity(query_vector, vector)) for chunk_id, vector in chunk_vectors.items()]
    return sorted(scored, key=lambda item: (-item[1], item[0]))[:k]


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ordered ID lists using RRF; ranks are one-based."""
    if k <= 0:
        raise ValueError("RRF k must be positive")
    fused: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
