"""Run a deterministic BM25 baseline on 20 train + 50 validation papers."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from citecheck.metrics import evaluate_retrieval
from citecheck.qasper import corpus_from_papers, load_qasper_json
from citecheck.retrieval import BM25Index


def choose(papers, count: int, seed: int):
    if count > len(papers):
        raise ValueError(f"requested {count} papers but split has {len(papers)}")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(papers)), count))
    return [papers[i] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/raw/qasper-train-v0.3.json")
    parser.add_argument("--validation", default="data/raw/qasper-dev-v0.3.json")
    parser.add_argument("--train-papers", type=int, default=20)
    parser.add_argument("--validation-papers", type=int, default=50)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="reports/week-01-validation-bm25.json")
    args = parser.parse_args()

    train = choose(load_qasper_json(args.train), args.train_papers, args.seed)
    validation = choose(load_qasper_json(args.validation), args.validation_papers, args.seed + 1)
    corpus = corpus_from_papers([*train, *validation])
    index = BM25Index(corpus)
    results = {}
    evidence = {}
    answerable_count = 0
    for paper in validation:
        for question in paper.questions:
            if not question.answerable:
                continue
            answerable_count += 1
            if not question.evidence_chunk_ids:
                continue
            evidence[question.question_id] = question.evidence_chunk_ids
            results[question.question_id] = [chunk_id for chunk_id, _ in index.search(question.text, max(args.k, 100))]
    metrics = evaluate_retrieval(results, evidence, args.k)
    mapped_fraction = len(evidence) / answerable_count if answerable_count else 0.0
    report = {
        "experiment": "BM25 baseline; validation only",
        "seed": args.seed,
        "train_papers": len(train),
        "validation_papers": len(validation),
        "corpus_paragraphs": len(corpus),
        "validation_answerable_questions": answerable_count,
        "validation_questions_with_mapped_evidence": len(evidence),
        "evidence_mapping_coverage": mapped_fraction,
        "metrics": metrics,
        "notes": "The test split was not loaded or evaluated. This is the BM25-only reference run; compare it with the matched E1 report for dense and RRF results.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()




