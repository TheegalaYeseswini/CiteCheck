"""Deployable single-user-per-document CiteCheck web app."""
import os
import sys
import time
import uuid
import urllib.parse
from pathlib import Path
from threading import Lock

import fitz
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from citecheck.models import Paragraph
from citecheck.retrieval import BM25Index, reciprocal_rank_fusion
from citecheck.generation import build_prompt, parse_cited_answer
from citecheck.llama_client import LlamaCppClient
from citecheck.verification import build_support_prompt, parse_support

MAX_BYTES = 30 * 1024 * 1024
MAX_PAGES = 2500
TTL = 3600
USE_EMBEDDINGS = os.getenv("CITECHECK_USE_EMBEDDINGS", "false").casefold() == "true"
MODEL_PATH = os.getenv(
    "BGE_MODEL_PATH",
    str(ROOT / "data/cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/21761068410549f68530088eff9e528c8ef0d0b3"),
)
LLAMA_URL = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:18080")
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY")

app = FastAPI(title="CiteCheck", docs_url=None, redoc_url=None)
docs = {}
docs_lock = Lock()
embedder = None
embed_lock = Lock()


class AskBody(BaseModel):
    document_id: str
    question: str


def get_embedder():
    global embedder
    if not USE_EMBEDDINGS:
        return None
    if embedder is None:
        with embed_lock:
            if embedder is None:
                import torch
                from sentence_transformers import SentenceTransformer

                embedder = SentenceTransformer(
                    MODEL_PATH,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    local_files_only=Path(MODEL_PATH).exists(),
                )
    return embedder


def chunk_pdf(data: bytes, filename: str):
    try:
        pdf = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise HTTPException(400, "CiteCheck could not read this PDF.") from exc
    if len(pdf) > MAX_PAGES:
        raise HTTPException(413, "This paper has too many pages (limit 2,500).")
    chunks = []
    title = filename
    metadata = pdf.metadata or {}
    if metadata.get("title"):
        title = metadata["title"].strip()[:180]
    for page_num, page in enumerate(pdf, 1):
        blocks = sorted(page.get_text("blocks"), key=lambda block: (round(block[1], 1), block[0]))
        for block in blocks:
            text = " ".join(str(block[4]).split())
            if not text:
                continue
            pieces = [text[index:index + 1800] for index in range(0, len(text), 1800)]
            for part_num, part in enumerate(pieces):
                chunks.append(
                    Paragraph(
                        f"upload_p{page_num}_c{len(chunks)}",
                        "uploaded-paper",
                        page_num - 1,
                        part_num,
                        f"Page {page_num}",
                        part,
                    )
                )
    pdf.close()
    if not chunks:
        raise HTTPException(422, "No selectable text was found. This may be a scanned PDF; OCR support is not enabled yet.")
    return title, chunks


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/api/upload")
async def upload(request: Request):
    size = int(request.headers.get("content-length", "0"))
    if size > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds the 30 MB limit.")
    data = await request.body()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "PDF exceeds the 30 MB limit.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(415, "Upload a valid PDF file.")
    filename = urllib.parse.unquote(request.headers.get("x-filename", "research-paper.pdf"))[:180]
    title, chunks = chunk_pdf(data, filename)
    vectors = None
    if USE_EMBEDDINGS:
        vectors = get_embedder().encode(
            [paragraph.text for paragraph in chunks],
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype("float32")
    document_id = uuid.uuid4().hex
    now = time.time()
    with docs_lock:
        expired = [key for key, value in docs.items() if now - value["created"] > TTL]
        for key in expired:
            docs.pop(key, None)
        docs[document_id] = {
            "created": now,
            "title": title,
            "chunks": chunks,
            "vectors": vectors,
        }
    return {
        "document_id": document_id,
        "title": title,
        "pages": max(paragraph.section_index for paragraph in chunks) + 1,
        "paragraphs": len(chunks),
    }


@app.post("/api/ask")
def ask(body: AskBody):
    if not body.question.strip():
        raise HTTPException(400, "Enter a question.")
    with docs_lock:
        document = docs.get(body.document_id)
    if not document or time.time() - document["created"] > TTL:
        raise HTTPException(404, "Upload the paper again; this session has expired.")

    chunks = document["chunks"]
    bm25 = [chunk_id for chunk_id, _ in BM25Index(chunks).search(body.question, min(100, len(chunks)))]
    if document["vectors"] is not None:
        query_vector = get_embedder().encode(
            ["Represent this sentence for searching relevant passages: " + body.question],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        import numpy as np

        scores = document["vectors"] @ query_vector
        dense = [chunks[int(index)].chunk_id for index in np.argsort(-scores, kind="stable")[:min(100, len(chunks))]]
        ranked = [chunk_id for chunk_id, _ in reciprocal_rank_fusion([bm25, dense], k=20)[:5]]
    else:
        ranked = bm25[:5]
    by_id = {paragraph.chunk_id: paragraph for paragraph in chunks}
    passages = [by_id[chunk_id] for chunk_id in ranked]

    try:
        raw, _ = LlamaCppClient(LLAMA_URL, timeout=300, api_key=LLAMA_API_KEY).complete(
            build_prompt(body.question, passages), max_tokens=512
        )
        answer = parse_cited_answer(raw, set(ranked))
    except Exception as exc:
        raise HTTPException(503, f"Local answer service could not complete this request: {exc}") from exc

    source_by_id = {paragraph.chunk_id: paragraph for paragraph in passages}
    checks = []
    for claim in answer.claims:
        evidence = {chunk_id: source_by_id[chunk_id].text for chunk_id in claim.citations if chunk_id in source_by_id}
        try:
            raw, _ = LlamaCppClient(LLAMA_URL, timeout=180, api_key=LLAMA_API_KEY).complete(
                build_support_prompt(claim.text, list(claim.citations), evidence), max_tokens=100
            )
            supported, reason = parse_support(raw)
        except Exception as exc:
            supported, reason = False, f"Support check unavailable: {type(exc).__name__}"
        checks.append({"text": claim.text, "citations": list(claim.citations), "supported": supported, "reason": reason})

    verified = bool(checks) and all(check["supported"] for check in checks)
    text = answer.text if verified else (
        "I found possible evidence, but I could not verify that every claim is fully supported. "
        "Please review the cited passages below before relying on an answer."
    )
    cited_ids = list(dict.fromkeys(chunk_id for claim in answer.claims for chunk_id in claim.citations))
    sources = [
        {
            "citation": chunk_id,
            "page": source_by_id[chunk_id].section_index + 1,
            "text": source_by_id[chunk_id].text,
        }
        for chunk_id in cited_ids
        if chunk_id in source_by_id
    ]
    return {"answer": text, "verified": verified, "checks": checks, "sources": sources}


@app.get("/health")
def health():
    return {"status": "ok"}