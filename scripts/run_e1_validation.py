"""Compare BM25, BGE dense retrieval, and RRF on the same validation sample."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from citecheck.metrics import evaluate_retrieval
from citecheck.qasper import corpus_from_papers, load_qasper_json
from citecheck.retrieval import BM25Index, reciprocal_rank_fusion
from run_bm25_validation import choose

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def fingerprint(model_name, model_revision, seed, paragraphs, questions):
    digest = hashlib.sha256()
    digest.update(f"{model_name}\0{model_revision}\0{seed}\n".encode("utf-8"))
    for paragraph in paragraphs:
        digest.update(paragraph.chunk_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(paragraph.text.encode("utf-8"))
        digest.update(b"\n")
    for question in questions:
        digest.update(question.question_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(question.text.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_or_encode(model, model_name, model_revision, seed, paragraphs, questions, cache_path, batch_size, force_reencode=False):
    expected = fingerprint(model_name, model_revision, seed, paragraphs, questions)
    if cache_path.exists() and not force_reencode:
        with np.load(cache_path, allow_pickle=False) as cached:
            if str(cached["fingerprint"].item()) == expected:
                return cached["document_vectors"], cached["query_vectors"], True, None

    document_texts = [paragraph.text for paragraph in paragraphs]
    query_texts = [QUERY_INSTRUCTION + question.text for question in questions]
    encoding_started = time.perf_counter()
    document_vectors = model.encode(
        document_texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    query_vectors = model.encode(
        query_texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=True,
    )
    encoding_seconds = time.perf_counter() - encoding_started
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, fingerprint=np.asarray(expected),
        document_vectors=document_vectors.astype(np.float32),
        query_vectors=query_vectors.astype(np.float32),
    )
    return document_vectors, query_vectors, False, encoding_seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/raw/qasper-train-v0.3.json")
    parser.add_argument("--validation", default="data/raw/qasper-dev-v0.3.json")
    parser.add_argument("--train-papers", type=int, default=20)
    parser.add_argument("--validation-papers", type=int, default=50)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--model-revision", default="21761068410549f68530088eff9e528c8ef0d0b3")
    parser.add_argument("--force-reencode", action="store_true")
    parser.add_argument("--cache", default="data/cache/week01-bge-seed2026.npz")
    parser.add_argument("--output", default="reports/week-01-e1-validation.json")
    args = parser.parse_args()

    train = choose(load_qasper_json(args.train), args.train_papers, args.seed)
    validation = choose(load_qasper_json(args.validation), args.validation_papers, args.seed + 1)
    corpus = corpus_from_papers([*train, *validation])
    questions = [q for paper in validation for q in paper.questions if q.answerable and q.evidence_chunk_ids]
    evidence = {q.question_id: q.evidence_chunk_ids for q in questions}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_started = time.perf_counter()
    model = SentenceTransformer(args.model, revision=args.model_revision, device=device)
    model_load_seconds = time.perf_counter() - model_started
    document_vectors, query_vectors, cache_hit, encoding_seconds = load_or_encode(
        model, args.model, args.model_revision, args.seed, corpus, questions,
        Path(args.cache), args.batch_size, args.force_reencode,
    )

    bm25 = BM25Index(corpus)
    candidate_k = max(args.k, 100)
    bm25_results = {}
    dense_results = {}
    rrf_results = {}
    for row, question in enumerate(questions):
        bm25_ids = [chunk_id for chunk_id, _ in bm25.search(question.text, candidate_k)]
        scores = document_vectors @ query_vectors[row]
        dense_order = np.argsort(-scores, kind="stable")[:candidate_k]
        dense_ids = [corpus[int(i)].chunk_id for i in dense_order]
        bm25_results[question.question_id] = bm25_ids
        dense_results[question.question_id] = dense_ids
        fused = reciprocal_rank_fusion([bm25_ids, dense_ids], k=args.rrf_k)
        rrf_results[question.question_id] = [chunk_id for chunk_id, _ in fused[:candidate_k]]

    metrics = {
        "bm25": evaluate_retrieval(bm25_results, evidence, args.k),
        "dense_bge": evaluate_retrieval(dense_results, evidence, args.k),
        "rrf_bm25_dense": evaluate_retrieval(rrf_results, evidence, args.k),
    }
    report = {
        "experiment": "E1: BM25 vs BGE dense vs reciprocal rank fusion",
        "model": args.model,
        "model_revision": args.model_revision,
        "device": device,
        "seed": args.seed,
        "train_papers": len(train),
        "validation_papers": len(validation),
        "corpus_paragraphs": len(corpus),
        "questions": len(questions),
        "k": args.k,
        "rrf_constant": args.rrf_k,
        "embedding_cache_hit": cache_hit,
        "model_load_seconds": round(model_load_seconds, 3),
        "embedding_seconds": round(encoding_seconds, 3) if encoding_seconds is not None else None,
        "texts_per_second": round((len(corpus) + len(questions)) / encoding_seconds, 3) if encoding_seconds else None,
        "metrics": metrics,
        "notes": "Validation only. QASPER test split was not loaded or evaluated. MRR uses the first relevant item in the top 100 candidates.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

