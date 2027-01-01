"""Vercel FastAPI app for 02-rag-from-scratch (Hybrid TF-IDF + BM25 + RRF)."""

from __future__ import annotations

import pathlib
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import HybridRetriever, build_grounded_prompt, chunk_document, evaluate_retriever

BASE_DIR = pathlib.Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "public" / "index.html"

DEFAULT_DOCS = [
    {
        "source": "aeropulse",
        "text": "AeroPulse-X is a real-time AI digital twin for Rotax 914 turbo UAV aero-piston engines with RUL prognostics and NASA ACES validation.",
    },
    {
        "source": "ocean",
        "text": "Satellite-Embedding reconstructs 15 depth layers of North Indian Ocean temperature from 7 surface satellite predictors using Conv2D-GRU.",
    },
    {
        "source": "wildfire",
        "text": "major-forest-fire forecasts 24-hour wildfire persistence across India using NASA FIRMS VIIRS, ERA5-Land, and NOAA ETOPO DEM data.",
    },
    {
        "source": "signature",
        "text": "SIGNATURE VMAKE performs writer-independent banking signature verification and fraud risk scoring on CEDAR cohorts.",
    },
]

DEFAULT_BENCH = [
    {"query": "Rotax 914 UAV digital twin RUL", "relevant_ids": ["aeropulse#0"]},
    {"query": "Conv2D-GRU ocean temperature reconstruction", "relevant_ids": ["ocean#0"]},
    {"query": "wildfire persistence FIRMS VIIRS", "relevant_ids": ["wildfire#0"]},
    {"query": "banking signature verification CEDAR", "relevant_ids": ["signature#0"]},
]

app = FastAPI(title="Hybrid RAG Playground", version="1.0.0")


class DocItem(BaseModel):
    source: str = Field(..., min_length=1, max_length=60)
    text: str = Field(..., min_length=1, max_length=10000)


class RetrieveRequest(BaseModel):
    documents: list[DocItem] = Field(default_factory=lambda: [DocItem(**d) for d in DEFAULT_DOCS])
    query: str = Field(..., min_length=1, max_length=500)
    chunk_size: int = Field(default=30, ge=5, le=300)
    overlap: int = Field(default=6, ge=0, le=100)
    top_k: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1, le=200)
    mode: Literal["hybrid", "tfidf", "bm25"] = "hybrid"


class BenchQuery(BaseModel):
    query: str = Field(..., min_length=1)
    relevant_ids: list[str] = Field(..., min_length=1)


class BenchmarkRequest(BaseModel):
    documents: list[DocItem] = Field(default_factory=lambda: [DocItem(**d) for d in DEFAULT_DOCS])
    queries: list[BenchQuery] = Field(default_factory=lambda: [BenchQuery(**q) for q in DEFAULT_BENCH])
    chunk_size: int = Field(default=30, ge=5, le=300)
    overlap: int = Field(default=6, ge=0, le=100)
    k: int = Field(default=2, ge=1, le=10)


def _build_chunks(documents: list[DocItem], chunk_size: int, overlap: int):
    if overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be strictly less than chunk_size.")
    if len(documents) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 documents per request.")
    chunks = []
    for doc in documents:
        chunks.extend(chunk_document(doc.source.strip(), doc.text, chunk_size=chunk_size, overlap=overlap))
    return chunks


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "hybrid-rag"}


@app.get("/api/defaults")
def defaults() -> dict[str, object]:
    return {
        "documents": DEFAULT_DOCS,
        "benchmark_queries": DEFAULT_BENCH,
        "default_query": "Which project predicts wildfire persistence using FIRMS VIIRS?",
    }


@app.post("/api/retrieve")
def retrieve(req: RetrieveRequest) -> dict[str, object]:
    chunks = _build_chunks(req.documents, req.chunk_size, req.overlap)
    retriever = HybridRetriever(chunks)
    selected = retriever.retrieve(req.query, top_k=req.top_k, rrf_k=req.rrf_k, mode=req.mode)
    prompt = build_grounded_prompt(req.query, selected)

    comparison = {}
    for m in ("tfidf", "bm25", "hybrid"):
        res = retriever.retrieve(req.query, top_k=req.top_k, rrf_k=req.rrf_k, mode=m)
        comparison[m] = [
            {
                "chunk_id": c.chunk_id,
                "source": c.source,
                "score": round(s, 5),
                "text": c.text,
            }
            for c, s in res
        ]

    return {
        "chunk_count": len(chunks),
        "mode": req.mode,
        "results": comparison[req.mode],
        "comparison": comparison,
        "grounded_prompt": prompt,
    }


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest) -> dict[str, object]:
    chunks = _build_chunks(req.documents, req.chunk_size, req.overlap)
    retriever = HybridRetriever(chunks)
    eval_pairs = [(q.query, set(q.relevant_ids)) for q in req.queries]
    metrics = {}
    for m in ("tfidf", "bm25", "hybrid"):
        res = evaluate_retriever(retriever, eval_pairs, k=req.k, mode=m)
        metrics[m] = {
            "recall_at_k": round(res["recall_at_k"], 4),
            "mrr": round(res["mrr"], 4),
        }
    return {
        "k": req.k,
        "chunk_count": len(chunks),
        "available_chunk_ids": [c.chunk_id for c in chunks],
        "metrics": metrics,
    }


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
