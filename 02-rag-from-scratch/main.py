"""Vercel FastAPI app for 02-rag-from-scratch — Hybrid RAG Evaluation & Retrieval Studio."""

from __future__ import annotations

from collections import Counter
import math
import pathlib
import re
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag import HybridRetriever, build_grounded_prompt, chunk_document, evaluate_retriever, tokenize

BASE_DIR = pathlib.Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "public" / "index.html"

DEFAULT_DOCS = [
    {
        "source": "aeropulse",
        "text": "AeroPulse-X is a real-time AI digital twin for Rotax 914 turbo UAV aero-piston engines. It performs remaining useful life (RUL) prognostics, anomaly detection under sensor drift, and NASA ACES validation achieving AUROC 0.960 with 99.81% synthetic accuracy.",
    },
    {
        "source": "ocean",
        "text": "Satellite-Embedding reconstructs 15 subsurface depth layers of North Indian Ocean temperature from 7 surface satellite predictors (SST, SSS, SLA, wind stress) using a spatio-temporal Conv2D-GRU architecture validated against Argo float profiles.",
    },
    {
        "source": "wildfire",
        "text": "major-forest-fire forecasts 24-hour wildfire persistence across India by fusing NASA FIRMS VIIRS active fire detections, ERA5-Land meteorological reanalysis, and NOAA ETOPO elevation DEM tensors with strict spatial-temporal validation splits.",
    },
    {
        "source": "signature",
        "text": "SIGNATURE VMAKE performs writer-independent banking signature verification and calibrated fraud risk scoring on CEDAR and GPDS cohorts using Siamese metric learning, FAR/FRR threshold sweeps, and audit-ready decision logs.",
    },
    {
        "source": "evals",
        "text": "The LLM evaluation harness replaces vague vibes with deterministic checks (no PII leaks, no system prompt leaks, strict JSON schema keys, max length) paired with Cohen's Kappa judge agreement and automated regression detection.",
    },
]

DEFAULT_BENCH = [
    {"query": "Rotax 914 UAV digital twin RUL prognostics", "relevant_ids": ["aeropulse#0"]},
    {"query": "Conv2D-GRU ocean temperature reconstruction Argo", "relevant_ids": ["ocean#0"]},
    {"query": "wildfire persistence FIRMS VIIRS ERA5-Land", "relevant_ids": ["wildfire#0"]},
    {"query": "banking signature verification CEDAR fraud", "relevant_ids": ["signature#0"]},
    {"query": "Cohen kappa LLM judge regression detection PII", "relevant_ids": ["evals#0"]},
]

app = FastAPI(title="Hybrid RAG Studio", version="2.0.0")


class DocItem(BaseModel):
    source: str = Field(..., min_length=1, max_length=60)
    text: str = Field(..., min_length=1, max_length=20000)


class RetrieveRequest(BaseModel):
    documents: list[DocItem] = Field(default_factory=lambda: [DocItem(**d) for d in DEFAULT_DOCS])
    query: str = Field(..., min_length=1, max_length=500)
    chunk_size: int = Field(default=32, ge=5, le=300)
    overlap: int = Field(default=8, ge=0, le=100)
    top_k: int = Field(default=3, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1, le=200)
    bm25_k1: float = Field(default=1.5, ge=0.1, le=3.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    mode: Literal["hybrid", "tfidf", "bm25"] = "hybrid"


class BenchQuery(BaseModel):
    query: str = Field(..., min_length=1)
    relevant_ids: list[str] = Field(..., min_length=1)


class BenchmarkRequest(BaseModel):
    documents: list[DocItem] = Field(default_factory=lambda: [DocItem(**d) for d in DEFAULT_DOCS])
    queries: list[BenchQuery] = Field(default_factory=lambda: [BenchQuery(**q) for q in DEFAULT_BENCH])
    chunk_size: int = Field(default=32, ge=5, le=300)
    overlap: int = Field(default=8, ge=0, le=100)
    rrf_k: int = Field(default=60, ge=1, le=200)
    bm25_k1: float = Field(default=1.5, ge=0.1, le=3.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    k: int = Field(default=3, ge=1, le=10)


def _build_chunks(documents: list[DocItem], chunk_size: int, overlap: int):
    if overlap >= chunk_size:
        raise HTTPException(status_code=400, detail="overlap must be strictly less than chunk_size.")
    if len(documents) > 50:
        raise HTTPException(status_code=400, detail="Maximum 50 documents per request.")
    chunks = []
    for doc in documents:
        chunks.extend(chunk_document(doc.source.strip(), doc.text, chunk_size=chunk_size, overlap=overlap))
    return chunks


def _ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    dcg = sum(
        (1.0 / math.log2(rank + 1))
        for rank, cid in enumerate(retrieved_ids[:k], start=1)
        if cid in relevant_ids
    )
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _term_attribution(retriever: HybridRetriever, query_tokens: list[str], chunk_text: str) -> list[dict[str, object]]:
    tf = Counter(tokenize(chunk_text))
    seen: list[str] = []
    out = []
    dl = sum(tf.values()) or 1
    for t in query_tokens:
        if t in seen:
            continue
        seen.append(t)
        cnt = tf.get(t, 0)
        if cnt > 0:
            idf = retriever._bm25_idf.get(t, 0.0)
            denom = cnt + retriever.k1 * (1.0 - retriever.b + retriever.b * dl / retriever._avgdl)
            bm25_w = idf * (cnt * (retriever.k1 + 1.0) / denom)
            out.append({"term": t, "tf": cnt, "idf": round(idf, 3), "bm25_contrib": round(bm25_w, 3)})
    out.sort(key=lambda x: x["bm25_contrib"], reverse=True)
    return out


def _extractive_synthesis(query: str, results: list[tuple[object, float]]) -> dict[str, object]:
    """Build a zero-LLM grounded extractive answer with inline [chunk_id] citations."""
    q_tokens = set(tokenize(query))
    scored_sents = []
    for chunk, score in results:
        for sent in re.split(r"(?<=[.!?])\s+", chunk.text.strip()):
            if not sent:
                continue
            s_tokens = set(tokenize(sent))
            overlap = len(q_tokens & s_tokens)
            if overlap > 0:
                scored_sents.append((overlap + score * 10, sent, chunk.chunk_id))
    scored_sents.sort(key=lambda x: x[0], reverse=True)
    chosen = scored_sents[:2]
    if not chosen and results:
        c0 = results[0][0]
        return {
            "answer": f"Insufficient direct lexical match. Closest context: {c0.text} [{c0.chunk_id}].",
            "cited_ids": [c0.chunk_id],
            "lexical_coverage": 0.0,
        }
    answer = " ".join(f"{s} [{cid}]" for _, s, cid in chosen)
    covered = set(tokenize(" ".join(s for _, s, _ in chosen))) & q_tokens
    cov = len(covered) / len(q_tokens) if q_tokens else 0.0
    return {
        "answer": answer,
        "cited_ids": list(dict.fromkeys(cid for _, _, cid in chosen)),
        "lexical_coverage": round(cov, 3),
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "hybrid-rag-studio"}


@app.get("/api/defaults")
def defaults() -> dict[str, object]:
    return {
        "documents": DEFAULT_DOCS,
        "benchmark_queries": DEFAULT_BENCH,
        "default_query": "Which project forecasts wildfire persistence using FIRMS VIIRS and ERA5-Land?",
    }


@app.post("/api/retrieve")
def retrieve(req: RetrieveRequest) -> dict[str, object]:
    chunks = _build_chunks(req.documents, req.chunk_size, req.overlap)
    retriever = HybridRetriever(chunks, k1=req.bm25_k1, b=req.bm25_b)
    q_tokens = tokenize(req.query)

    all_modes: dict[str, list[tuple[object, float]]] = {}
    rank_maps: dict[str, dict[str, int]] = {}
    for m in ("tfidf", "bm25", "hybrid"):
        res = retriever.retrieve(req.query, top_k=len(chunks), rrf_k=req.rrf_k, mode=m)
        all_modes[m] = res
        rank_maps[m] = {c.chunk_id: idx for idx, (c, _) in enumerate(res, start=1)}

    comparison: dict[str, list[dict[str, object]]] = {}
    for m in ("tfidf", "bm25", "hybrid"):
        items = []
        for rank, (c, s) in enumerate(all_modes[m][: req.top_k], start=1):
            t_rank = rank_maps["tfidf"].get(c.chunk_id)
            b_rank = rank_maps["bm25"].get(c.chunk_id)
            items.append(
                {
                    "rank": rank,
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "score": round(s, 5),
                    "text": c.text,
                    "tfidf_rank": t_rank,
                    "bm25_rank": b_rank,
                    "attribution": _term_attribution(retriever, q_tokens, c.text),
                }
            )
        comparison[m] = items

    selected = all_modes[req.mode][: req.top_k]
    prompt = build_grounded_prompt(req.query, selected)
    synthesis = _extractive_synthesis(req.query, selected)

    return {
        "chunk_count": len(chunks),
        "query_tokens": q_tokens,
        "mode": req.mode,
        "results": comparison[req.mode],
        "comparison": comparison,
        "chunks_preview": [
            {"chunk_id": c.chunk_id, "source": c.source, "words": len(c.text.split()), "text": c.text}
            for c in chunks[:24]
        ],
        "grounded_prompt": prompt,
        "synthesis": synthesis,
    }


@app.post("/api/benchmark")
def benchmark(req: BenchmarkRequest) -> dict[str, object]:
    chunks = _build_chunks(req.documents, req.chunk_size, req.overlap)
    retriever = HybridRetriever(chunks, k1=req.bm25_k1, b=req.bm25_b)
    eval_pairs = [(q.query, set(q.relevant_ids)) for q in req.queries]

    metrics: dict[str, dict[str, float]] = {}
    per_query: list[dict[str, object]] = []
    for m in ("tfidf", "bm25", "hybrid"):
        base = evaluate_retriever(retriever, eval_pairs, k=req.k, mode=m)
        ndcgs = []
        hits = []
        for q, rel in eval_pairs:
            ids = [c.chunk_id for c, _ in retriever.retrieve(q, top_k=req.k, rrf_k=req.rrf_k, mode=m)]
            ndcgs.append(_ndcg_at_k(ids, rel, req.k))
            hits.append(1.0 if any(cid in rel for cid in ids) else 0.0)
        metrics[m] = {
            "recall_at_k": round(base["recall_at_k"], 4),
            "mrr": round(base["mrr"], 4),
            "ndcg_at_k": round(sum(ndcgs) / max(1, len(ndcgs)), 4),
            "hit_rate": round(sum(hits) / max(1, len(hits)), 4),
        }

    for q, rel in eval_pairs:
        row: dict[str, object] = {"query": q, "relevant_ids": sorted(rel)}
        for m in ("tfidf", "bm25", "hybrid"):
            ids = [c.chunk_id for c, _ in retriever.retrieve(q, top_k=req.k, rrf_k=req.rrf_k, mode=m)]
            row[m] = {
                "top_ids": ids,
                "hit": any(cid in rel for cid in ids),
                "ndcg": round(_ndcg_at_k(ids, rel, req.k), 3),
            }
        per_query.append(row)

    return {
        "k": req.k,
        "chunk_count": len(chunks),
        "available_chunk_ids": [c.chunk_id for c in chunks],
        "metrics": metrics,
        "per_query": per_query,
    }


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
