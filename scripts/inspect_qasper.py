"""Inspect QASPER split sizes and gold evidence mapping coverage."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from citecheck.qasper import load_qasper_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("splits", nargs="+", help="one or more split JSON files")
    args = parser.parse_args()
    for filename in args.splits:
        papers = load_qasper_json(filename)
        questions = [q for paper in papers for q in paper.questions]
        answerable = [q for q in questions if q.answerable]
        mapped = [q for q in answerable if q.evidence_chunk_ids]
        paragraphs = sum(len(p.paragraphs) for p in papers)
        print(f"{Path(filename).name}: papers={len(papers)} paragraphs={paragraphs} questions={len(questions)} answerable={len(answerable)} mapped={len(mapped)}")
        if answerable:
            print(f"  gold evidence mapping coverage: {len(mapped) / len(answerable):.4f}")


if __name__ == "__main__":
    main()
