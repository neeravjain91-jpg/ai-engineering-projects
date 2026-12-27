from rag import (
    HybridRetriever,
    build_grounded_prompt,
    chunk_document,
    evaluate_retriever,
    mrr,
    recall_at_k,
)


def test_chunk_document_overlap():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_document("doc", text, chunk_size=10, overlap=2)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "doc#0"
    assert chunks[1].text.startswith("w8 w9")


def test_hybrid_retriever_modes_and_benchmark():
    docs = {
        "aeropulse": "AeroPulse-X is a digital twin for Rotax 914 turbo UAV engines with RUL prognostics.",
        "ocean": "Satellite-Embedding reconstructs 15 depths of North Indian Ocean temperature.",
        "wildfire": "major-forest-fire forecasts 24h wildfire persistence using NASA FIRMS VIIRS and ERA5-Land.",
    }
    chunks = [c for src, t in docs.items() for c in chunk_document(src, t, chunk_size=30, overlap=5)]
    ret = HybridRetriever(chunks)
    for mode in ("tfidf", "bm25", "hybrid"):
        metrics = evaluate_retriever(
            ret,
            [("Rotax 914 UAV digital twin RUL", {"aeropulse#0"}), ("wildfire FIRMS VIIRS", {"wildfire#0"})],
            k=2,
            mode=mode,
        )
        assert metrics["recall_at_k"] == 1.0
        assert metrics["mrr"] == 1.0

    hits = ret.retrieve("Rotax 914 UAV", top_k=2)
    assert recall_at_k([c.chunk_id for c, _ in hits], {"aeropulse#0"}, k=1) == 1.0
    assert mrr([c.chunk_id for c, _ in hits], {"aeropulse#0"}) == 1.0
    assert "[aeropulse#0]" in build_grounded_prompt("What is AeroPulse-X?", hits)
