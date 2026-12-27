"""Run the Week 3 three-layer verification pass on Week 2 outputs."""
import json, subprocess, sys, time
from pathlib import Path
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from citecheck.qasper import load_qasper_json
from citecheck.llama_client import LlamaCppClient
from citecheck.verification import ClaimCheck, answer_gate, build_support_prompt, citation_integrity, parse_support

def main():
    source = json.loads((ROOT / "reports/week-02-generation-citations.json").read_text(encoding="utf-8"))
    papers = load_qasper_json(ROOT / "data/raw/qasper-dev-v0.3.json")
    by_paper = {p.paper_id: p for p in papers}
    server = ROOT / "tools/llama-cpp/bin/llama-server.exe"
    model = ROOT / "data/models/Qwen3-8B-Q4_K_M.gguf"
    port = 18081
    log_path = ROOT / "data/cache/week03-llama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    all_checks, results = [], []
    supported_total = valid_total = claim_total = gated_total = 0
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([str(server), "-m", str(model), "-ngl", "99", "-c", "8192", "--host", "127.0.0.1", "--port", str(port), "--no-webui"], stdout=log, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None: raise RuntimeError(f"llama-server exited: {proc.returncode}")
                try:
                    with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                        if resp.status == 200: break
                except Exception: time.sleep(1)
            else: raise TimeoutError("Week 3 verifier server did not start")
            client = LlamaCppClient(f"http://127.0.0.1:{port}")
            for row in source["results"]:
                paper = by_paper[row["paper_id"]]
                paragraphs = {p.chunk_id: p.text for p in paper.paragraphs}
                ids = set(row["retrieved_ids"])
                citations = row["cited_ids"]
                claim = row["answer"].replace("".join(f" [{cid}]" for cid in citations), "").strip()
                claim = claim or row["answer"]
                claim_info = {"text": claim, "citations": citations}
                valid = citation_integrity([claim_info], ids)[0]
                evidence_text = {cid: paragraphs[cid] for cid in citations if cid in paragraphs}
                support_prompt = build_support_prompt(claim, citations, evidence_text)
                raw, _ = client.complete(support_prompt, max_tokens=100)
                try:
                    supported, reason = parse_support(raw)
                except ValueError as exc:
                    supported, reason = False, f"invalid verifier response: {exc}"
                check = ClaimCheck(claim, tuple(citations), valid, supported, reason)
                passed, gate_reason = answer_gate([check], bool(row["abstained"]))
                valid_total += int(valid); supported_total += int(supported); claim_total += 1; gated_total += int(passed)
                all_checks.append(check)
                results.append({"question_id": row["question_id"], "claim": claim, "citations": citations, "citation_ids_exist": valid, "evidence_supported": supported, "evidence_reason": reason, "answer_released": passed, "gate_reason": gate_reason})
        finally:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait(timeout=5)
    report = {"experiment": "Week 3 three-layer verification", "layers": ["citation ID integrity", "LLM direct evidence support", "answer release gate"], "source": "Week 2 seeded 8-question QASPER dev sample", "generator_and_verifier": "Qwen3-8B Q4_K_M via llama.cpp on local RTX 4060", "claims": claim_total, "valid_citation_rate": valid_total / claim_total if claim_total else 0, "supported_claim_rate": supported_total / claim_total if claim_total else 0, "released_answers": gated_total, "results": results, "notes": "The verifier is the same model as the generator, so it is a useful screening layer rather than independent proof. QASPER test was not loaded."}
    out = ROOT / "reports/week-03-verification.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "results"}, indent=2)); print(f"Saved {out}")
if __name__ == "__main__": main()


