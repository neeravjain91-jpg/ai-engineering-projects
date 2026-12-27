"""Hybrid RAG pipeline from scratch (stdlib only, zero paid API keys).

Features:
- Load TXT/Markdown folders or in-memory documents
- Overlapping chunking
- Hybrid TF-IDF cosine + BM25 retrieval fused via Reciprocal Rank Fusion (RRF)
- Grounded prompt builder with inline [chunk_id] citations
- Built-in retrieval benchmark (Recall@K & MRR)

Usage:
    python rag.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
import pathlib
import re


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str


def load_directory(directory: pathlib.Path, extensions: tuple[str, ...] = (".md", ".txt")) -> dict[str, str]:
    docs: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            docs[path.stem] = path.read_text(encoding="utf-8", errors="ignore")
    return docs


def chunk_document(
    source: str, text: str, chunk_size: int = 80, overlap: int = 16
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")
    words = text.split()
    if not words:
        return []
    step = chunk_size - overlap
    chunks: list[Chunk] = []
    idx = 0
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size])
        chunks.append(Chunk(chunk_id=f"{source}#{idx}", source=source, text=piece))
        idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks


class HybridRetriever:
    """In-memory hybrid retriever combining TF-IDF cosine and BM25 via RRF."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._docs = [tokenize(c.text) for c in chunks]
        self._tfs = [Counter(d) for d in self._docs]
        self._doc_lens = [len(d) for d in self._docs]
        self._avgdl = sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        n = len(self._docs)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            for term in tf:
                df[term] += 1
        self._idf = {t: math.log((n + 1) / (f + 1)) + 1.0 for t, f in df.items()}
        self._bm25_idf = {
            t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()
        }
        self._tfidf_norms = [
            math.sqrt(sum((cnt * self._idf[t]) ** 2 for t, cnt in tf.items())) or 1.0
            for tf in self._tfs
        ]

    def _cosine_rank(self, q_tokens: list[str]) -> list[int]:
        q_tf = Counter(q_tokens)
        q_vec = {t: c * self._idf[t] for t, c in q_tf.items() if t in self._idf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        scores = []
        for i, tf in enumerate(self._tfs):
            dot = sum(w * tf[t] * self._idf[t] for t, w in q_vec.items() if t in tf)
            scores.append((dot / (q_norm * self._tfidf_norms[i]), i))
        scores.sort(reverse=True)
        return [i for score, i in scores if score > 0]

    def _bm25_rank(self, q_tokens: list[str]) -> list[int]:
        scores = []
        for i, tf in enumerate(self._tfs):
            dl = self._doc_lens[i]
            s = 0.0
            for t in q_tokens:
                if t not in tf:
                    continue
                f = tf[t]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                s += self._bm25_idf[t] * (f * (self.k1 + 1.0) / denom)
            scores.append((s, i))
        scores.sort(reverse=True)
        return [i for score, i in scores if score > 0]

    def retrieve(
        self, query: str, top_k: int = 3, rrf_k: int = 60, mode: str = "hybrid"
    ) -> list[tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        if mode == "tfidf":
            ranked = self._cosine_rank(q_tokens)[:top_k]
            return [(self.chunks[idx], 1.0 / (r + 1)) for r, idx in enumerate(ranked)]
        if mode == "bm25":
            ranked = self._bm25_rank(q_tokens)[:top_k]
            return [(self.chunks[idx], 1.0 / (r + 1)) for r, idx in enumerate(ranked)]
        if mode != "hybrid":
            raise ValueError(f"Unknown mode: {mode}")

        rankings = [self._cosine_rank(q_tokens), self._bm25_rank(q_tokens)]
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, doc_idx in enumerate(ranking, start=1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.chunks[idx], score) for idx, score in ordered]


def build_grounded_prompt(query: str, results: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(
        f"[{chunk.chunk_id}] (source={chunk.source}, score={score:.4f})\n{chunk.text}"
        for chunk, score in results
    )
    return (
        "Answer the question strictly using the context below. "
        "Cite sources inline as [chunk_id]. If insufficient information is present, say so.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hits / len(relevant_ids)


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: HybridRetriever,
    eval_queries: list[tuple[str, set[str]]],
    k: int = 3,
    mode: str = "hybrid",
) -> dict[str, float]:
    recalls, mrrs = [], []
    for query, rel in eval_queries:
        ids = [c.chunk_id for c, _ in retriever.retrieve(query, top_k=k, mode=mode)]
        recalls.append(recall_at_k(ids, rel, k))
        mrrs.append(mrr(ids, rel))
    n = max(1, len(eval_queries))
    return {"recall_at_k": sum(recalls) / n, "mrr": sum(mrrs) / n}


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG demo and retrieval benchmark")
    parser.add_argument("--docs", type=pathlib.Path, default=None, help="Directory of .md/.txt files")
    parser.add_argument("--query", type=str, default="Which project predicts wildfire persistence using FIRMS VIIRS?")
    args = parser.parse_args()

    if args.docs:
        docs = load_directory(args.docs)
    else:
        docs = {
            "aeropulse": "AeroPulse-X is a real-time AI digital twin for Rotax 914 turbo UAV aero-piston engines with RUL prognostics and NASA ACES validation.",
            "ocean": "Satellite-Embedding reconstructs 15 depth layers of North Indian Ocean temperature from 7 surface satellite predictors using Conv2D-GRU.",
            "wildfire": "major-forest-fire forecasts 24-hour wildfire persistence across India using NASA FIRMS VIIRS, ERA5-Land, and NOAA ETOPO DEM data.",
            "signature": "SIGNATURE VMAKE performs writer-independent banking signature verification and fraud risk scoring on CEDAR cohorts.",
        }
    chunks = [c for src, txt in docs.items() for c in chunk_document(src, txt, chunk_size=30, overlap=6)]
    ret = HybridRetriever(chunks)
    if not args.docs:
        bench = [
            ("Rotax 914 UAV digital twin RUL", {"aeropulse#0"}),
            ("Conv2D-GRU ocean temperature reconstruction", {"ocean#0"}),
            ("wildfire persistence FIRMS VIIRS", {"wildfire#0"}),
            ("banking signature verification CEDAR", {"signature#0"}),
        ]
        for mode in ("tfidf", "bm25", "hybrid"):
            m = evaluate_retriever(ret, bench, k=2, mode=mode)
            print(f"{mode:6s} | Recall@2={m['recall_at_k']:.2f} | MRR={m['mrr']:.2f}")
        print()
    print(build_grounded_prompt(args.query, ret.retrieve(args.query, top_k=2)))


if __name__ == "__main__":
    main()
