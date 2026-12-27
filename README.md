# CiteCheck

**Evidence-grounded question answering for research papers**

**Live demo:** [Open CiteCheck](https://citecheck-nwjp.onrender.com) · **Source code:** [TheegalaYeseswini/CiteCheck](https://github.com/TheegalaYeseswini/CiteCheck)

CiteCheck lets a user upload a research-paper PDF, ask a question, and review an answer alongside the passages used to support it. It is an academic prototype for inspecting evidence, not a substitute for reading the source paper.

> **Deployment note:** The Render website uses BM25 retrieval to fit the free web-service memory limit. Qwen answer generation runs on the project owner's PC through a protected tunnel, so generated answers may be unavailable when that PC or tunnel is offline. Do not upload confidential or unpublished papers to this prototype.

## How it works

```mermaid
flowchart LR
    A[Research paper PDF] --> B[Extract text and page locations]
    B --> C[Retrieve passages: BM25 and BGE]
    C --> D[Combine rankings with RRF]
    D --> E[Qwen generates claims with passage IDs]
    E --> F[Check citation IDs and screen evidence support]
    F --> G[Answer with passages for review]
```

1. Extract selectable text and page locations from the uploaded PDF.
2. Rank paper passages with lexical BM25 and semantic BGE retrieval; combine the rankings with reciprocal rank fusion (RRF).
3. Ask Qwen3-8B to produce concise claims with passage IDs from the retrieved context.
4. Reject citation IDs that were not retrieved and ask the model to screen whether each cited passage supports its claim.
5. Show the answer and source passages so the reader can check them.

The web app is in `apps/web/`; retrieval and generation components are in `src/citecheck/`. Uploads are held temporarily in process memory and are not added to the project dataset. The app accepts text-based PDFs up to 30 MB. Scanned image PDFs need OCR, which is not included.

## Evaluation

The retrieval comparison below is from the held-out QASPER test split. Search is performed within each question's known paper, using 1,309 questions with mapped evidence.

| Retrieval method | Recall@10 | MRR | nDCG@10 |
| --- | ---: | ---: | ---: |
| BM25 | 0.6020 | 0.4122 | 0.4073 |
| BGE dense | 0.6806 | **0.5174** | **0.4976** |
| BM25 + BGE RRF-20 | **0.6978** | 0.5059 | 0.4967 |

RRF-20 has the highest Recall@10 in this comparison; BGE alone has slightly higher MRR and nDCG@10. These figures measure retrieval within the correct paper, not finding the correct paper in a full collection.

A separate generation diagnostic used eight seeded QASPER test questions. Six of 15 generated citations exactly matched a gold paragraph (40%). This is a small diagnostic sample, not a full test-set estimate. Exact paragraph matching can miss evidence annotated as a table or heading. The generator and evidence judge use the same model, so the judge is a screening layer rather than independent proof.

The tracked result files are in [`reports/`](reports/), including [full test retrieval](reports/week-05-full-test-retrieval.json) and [sampled generation results](reports/week-05-final-evaluation.json).

## Run locally

### Requirements

- Windows and Python 3.10 or later
- The Qwen3-8B Q4_K_M GGUF model and a compatible llama.cpp `llama-server` build
- An NVIDIA GPU is recommended for practical local inference; CPU inference may be slower

The model and local runtime are large and are not stored in Git. Download the official [Qwen3-8B-GGUF model](https://huggingface.co/Qwen/Qwen3-8B-GGUF) and choose `Q4_K_M`. Install a compatible Windows build from [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). Place the files at:

- `data/models/Qwen3-8B-Q4_K_M.gguf`
- `tools/llama-cpp/bin/llama-server.exe`

Then install web dependencies and launch CiteCheck from the repository root:

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\apps\web\run_local.ps1
```

Open `http://127.0.0.1:8000`. The launcher starts llama.cpp and the web app; keep its PowerShell window open while using the app.

To enable local BGE hybrid retrieval, install the pinned embedding dependency from `requirements-gpu.txt` and make the BGE model snapshot available in the local cache path configured by `apps/web/run_local.ps1`. The default Render deployment uses BM25 only.

## Reproduce retrieval evaluation

The evaluation scripts expect the QASPER files under the ignored local `data/` directory. See the official [QASPER dataset](https://huggingface.co/datasets/allenai/qasper) for access and terms.

```powershell
.venv\Scripts\python.exe scripts\evaluate_retrieval_split.py --split dev
.venv\Scripts\python.exe scripts\evaluate_retrieval_split.py --split test --output reports\week-05-full-test-retrieval.json
```

## Repository layout

| Path | Contents |
| --- | --- |
| `apps/web/` | Browser interface, FastAPI service, and local launcher |
| `src/citecheck/` | PDF, retrieval, generation, and verification components |
| `scripts/` | Evaluation and inspection entry points |
| `configs/` | Experiment settings |
| `reports/` | Tracked aggregate evaluation results |
| `tests/` | Project checks |
| `data/` | Local datasets, models, and caches; ignored by Git |
| `local-guides/` | Personal notes and submission drafts; ignored by Git |

## Data and model references

- [QASPER](https://huggingface.co/datasets/allenai/qasper)
- [BGE small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [Qwen3-8B-GGUF](https://huggingface.co/Qwen/Qwen3-8B-GGUF)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
