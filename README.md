# CiteCheck

**Evidence-grounded question answering for research papers.** CiteCheck retrieves passages from a paper, generates an answer with paragraph citations, and checks whether the cited evidence supports the answer.

## Research objective

This project studies how retrieval and evidence checks affect the reliability of question answering over scientific papers. The prototype uses QASPER, a dataset of questions and annotated evidence from NLP research papers. It combines lexical retrieval (BM25) and semantic retrieval (BGE), generates with Qwen3-8B, and applies citation-integrity and evidence-support checks.

## System overview

1. Extract PDF text and page locations for an uploaded paper.
2. Rank passages with BM25 and BGE embeddings; combine rankings with reciprocal rank fusion (RRF).
3. Ask Qwen3-8B to return concise claims citing retrieved passage IDs.
4. Reject citations that were not present in the retrieved context.
5. Ask the model to check whether each cited passage supports its claim; show the evidence passages with the answer.

The browser app is in `apps/web/`. Its local launcher uses the RTX 4060, BGE embeddings, and the Qwen GGUF model. The Render free service uses BM25 passage ranking to keep memory use within the free instance limit; Qwen inference still runs on your PC through the protected tunnel.

## Evaluation snapshot

| Evaluation | Sample | Result |
| --- | --- | --- |
| Development retrieval, BM25 + BGE RRF-20 | 888 mapped questions | Recall@10 0.7011; MRR 0.4629; nDCG@10 0.4725 |
| Full QASPER test retrieval, BM25 + BGE RRF-20 | 1,309 mapped questions | Recall@10 0.6978; MRR 0.5059; nDCG@10 0.4967 |
| Test-sample generated citations | 8 questions | 6 of 15 citations matched an exact gold paragraph (40.0%) |

RRF-20 produced the highest Recall@10 among the compared test settings; BGE alone had slightly higher MRR and nDCG. The generated-citation result comes from eight questions and is not a full test-set generation estimate. Exact paragraph matching can miss QASPER evidence that refers to tables or headings. The generator and evidence judge use the same model, so the judge is a screening layer rather than independent proof.

Detailed reports are in `reports/`. The full development and test retrieval comparisons are `reports/week-05-dev-retrieval.json` and `reports/week-05-full-test-retrieval.json`.

## Run locally

Requirements: Windows, Python 3.10+, the pinned BGE model cache, the Qwen3-8B Q4_K_M GGUF file, and the llama.cpp CUDA build. Local data and model files are kept under ignored `data/`.

Install the web dependencies and start the app:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\apps\web\run_local.ps1
```

Open `http://127.0.0.1:8000`, upload a text-based PDF (up to 30 MB), and ask a question. Scanned PDFs without selectable text need OCR, which is not included.

To reproduce the full retrieval evaluation:

```powershell
.venv\Scripts\python.exe scripts\evaluate_retrieval_split.py --split dev
.venv\Scripts\python.exe scripts\evaluate_retrieval_split.py --split test --output reports\week-05-full-test-retrieval.json
```

## Deployment status

`render.yaml` and `apps/web/Dockerfile` prepare the web service for Render. Render does not run the local Qwen model in this setup. For the selected setup, Render serves the website and your PC serves Qwen through a Cloudflare Tunnel. Follow the local-only [Render deployment notes](local-guides/render-deployment.md); `scripts/run_render_inference.ps1` starts the protected model endpoint. The quick tunnel requires your PC to remain on and its URL can change. Add authentication and request throttling before inviting broad public use. The current paper store is in memory and the service runs one worker.

## Repository layout

- `apps/web/` — browser application, API, Dockerfile, local launcher
- `src/citecheck/` — retrieval, generation, citation, and verification components
- `scripts/` — reproducible evaluation and inspection entry points
- `reports/` — tracked aggregate experiment results
- `configs/` — experiment settings
- `tests/` — focused project checks
- `data/` — local datasets, model files, and caches; ignored by Git
- `local-guides/` — personal weekly and setup guides; ignored by Git

Public model and data references: [QASPER](https://huggingface.co/datasets/allenai/qasper), [BGE small English](https://huggingface.co/BAAI/bge-small-en-v1.5), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), and [llama.cpp](https://github.com/ggml-org/llama.cpp).
