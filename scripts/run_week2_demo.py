"""Run the Week 2 local generation and citation experiment on QASPER dev."""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from citecheck.generation import build_prompt, parse_cited_answer
from citecheck.llama_client import LlamaCppClient
from citecheck.qasper import load_qasper_json
from citecheck.retrieval import BM25Index, reciprocal_rank_fusion
from run_bm25_validation import choose

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_PATH = ROOT / "data/cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/21761068410549f68530088eff9e528c8ef0d0b3"
MODEL_REVISION = "21761068410549f68530088eff9e528c8ef0d0b3"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def wait_until_ready(base_url: str, process: subprocess.Popen, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited early with status {process.returncode}")
        try:
            with urlopen(f"{base_url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise TimeoutError("llama-server did not become ready within 180 seconds")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", default="data/raw/qasper-dev-v0.3.json")
    parser.add_argument("--model", default="data/models/Qwen3-8B-Q4_K_M.gguf")
    parser.add_argument("--server", default="tools/llama-cpp/bin/llama-server.exe")
    parser.add_argument("--questions", type=int, default=8)
    parser.add_argument("--passages", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--output", default="reports/week-02-generation-citations.json")
    args = parser.parse_args()

    papers = choose(load_qasper_json((ROOT / args.validation).resolve()), 50, 2027)
    eligible = [(paper, question) for paper in papers for question in paper.questions
                if question.answerable and question.evidence_chunk_ids]
    if args.questions > len(eligible):
        raise ValueError(f"requested {args.questions} questions but only {len(eligible)} are eligible")
    rng = random.Random(args.seed)
    selected = rng.sample(eligible, args.questions)
    selected_papers = {paper.paper_id: paper for paper, _ in selected}
    paragraph_by_id = {p.chunk_id: p for paper in selected_papers.values() for p in paper.paragraphs}
    paragraphs = list(paragraph_by_id.values())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedder = SentenceTransformer(str(MODEL_PATH), device=device, local_files_only=True)
    document_vectors = embedder.encode(
        [p.text for p in paragraphs], batch_size=32, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )
    query_vectors = embedder.encode(
        [QUERY_PREFIX + question.text for _, question in selected], batch_size=32,
        normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
    )
    vector_by_id = {p.chunk_id: document_vectors[i] for i, p in enumerate(paragraphs)}
    del embedder, document_vectors
    if device == "cuda":
        torch.cuda.empty_cache()

    prepared = []
    retrieved_gold = total_gold = retrieved_questions_hit = 0
    for row, (paper, question) in enumerate(selected):
        bm25 = BM25Index(paper.paragraphs)
        candidate_k = min(len(paper.paragraphs), 100)
        bm25_ids = [cid for cid, _ in bm25.search(question.text, candidate_k)]
        dense_scores = [(p.chunk_id, float(np.dot(query_vectors[row], vector_by_id[p.chunk_id])))
                        for p in paper.paragraphs]
        dense_ids = [cid for cid, _ in sorted(dense_scores, key=lambda item: (-item[1], item[0]))[:candidate_k]]
        fused_ids = [cid for cid, _ in reciprocal_rank_fusion([bm25_ids, dense_ids], k=args.rrf_k)]
        retrieved_ids = fused_ids[:args.passages]
        hits = len(set(retrieved_ids) & question.evidence_chunk_ids)
        retrieved_gold += hits
        total_gold += len(question.evidence_chunk_ids)
        retrieved_questions_hit += int(hits > 0)
        prepared.append((paper, question, retrieved_ids, hits))
    del query_vectors

    server_url = f"http://127.0.0.1:{args.port}"
    model_path = (ROOT / args.model).resolve()
    server_path = (ROOT / args.server).resolve()
    if not model_path.is_file() or not server_path.is_file():
        raise FileNotFoundError(f"model or llama-server binary missing: {model_path}, {server_path}")

    log_path = ROOT / "data/cache/week02-llama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    total_citations = matching_citations = matching_questions = 0
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log:
        command = [str(server_path), "-m", str(model_path), "-ngl", "99", "-c", "8192",
                   "--host", "127.0.0.1", "--port", str(args.port), "--no-webui"]
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            wait_until_ready(server_url, process)
            client = LlamaCppClient(server_url)
            for paper, question, retrieved_ids, retrieval_hits in prepared:
                by_id = {paragraph.chunk_id: paragraph for paragraph in paper.paragraphs}
                retrieved = [by_id[cid] for cid in retrieved_ids]
                prompt = build_prompt(question.text, retrieved)
                raw, timings = client.complete(prompt, max_tokens=768)
                answer = parse_cited_answer(raw, set(retrieved_ids))
                cited = [cid for claim in answer.claims for cid in claim.citations]
                hits = sum(cid in question.evidence_chunk_ids for cid in cited)
                total_citations += len(cited)
                matching_citations += hits
                matching_questions += int(bool(cited) and hits > 0)
                results.append({
                    "question_id": question.question_id,
                    "paper_id": paper.paper_id,
                    "question": question.text,
                    "gold_evidence_ids": sorted(question.evidence_chunk_ids),
                    "retrieved_ids": retrieved_ids,
                    "retrieval_gold_hits": retrieval_hits,
                    "answer": answer.text,
                    "abstained": answer.abstained,
                    "reason": answer.reason,
                    "cited_ids": cited,
                    "citation_hits": hits,
                    "generation_tokens_per_second": timings.get("predicted_per_second"),
                    "generation_tokens": timings.get("predicted_n"),
                })
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    report = {
        "experiment": "Week 2: local Qwen generation with hybrid-retrieved QASPER evidence citations",
        "generator": "Qwen/Qwen3-8B-GGUF Q4_K_M",
        "runtime": "llama.cpp local server; CUDA GPU layers requested: 99",
        "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "embedding_model": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
        "embedding_device": device,
        "split": "QASPER dev; seeded 50-paper sample",
        "seed": args.seed,
        "questions": len(results),
        "retrieval": f"BM25 + BGE reciprocal rank fusion (k={args.rrf_k}) top {args.passages}, within each question's paper",
        "retrieval_gold_paragraph_recall": retrieved_gold / total_gold if total_gold else 0.0,
        "retrieval_question_hit_rate": retrieved_questions_hit / len(results) if results else 0.0,
        "citation_precision_exact_paragraph": matching_citations / total_citations if total_citations else 0.0,
        "questions_with_at_least_one_gold_citation": matching_questions / len(results) if results else 0.0,
        "total_gold_paragraphs": total_gold,
        "retrieved_gold_paragraphs": retrieved_gold,
        "total_citations": total_citations,
        "gold_matching_citations": matching_citations,
        "elapsed_seconds_including_qwen_server_start_and_generation": round(time.perf_counter() - started, 3),
        "results": results,
        "notes": "Citation precision uses exact QASPER paragraph IDs. QASPER annotations can point to tables/headings or use partial evidence text, so exact-match scores are conservative. Validation only; QASPER test was not loaded.",
    }
    output_path = (ROOT / args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()




