"""Vercel FastAPI app for 01-mini-gpt — MiniGPT Mechanistic Interpretability Lab."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from inference import generate_text, inspect_attention

BASE_DIR = pathlib.Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "model_weights.json"
INDEX_PATH = BASE_DIR / "public" / "index.html"

with WEIGHTS_PATH.open("r", encoding="utf-8") as fh:
    MODEL_PAYLOAD = json.load(fh)

PRESETS = [
    {"label": "Opening thesis", "prompt": "Measure before "},
    {"label": "Leakage rule", "prompt": "Eliminate data "},
    {"label": "Eval protocol", "prompt": "Every reported "},
    {"label": "Error analysis", "prompt": "Analyze where "},
    {"label": "Production", "prompt": "Build beyond "},
]

app = FastAPI(title="MiniGPT Interpretability Lab", version="2.0.0")


class GenerateRequest(BaseModel):
    prompt: str = Field(default="Measure before ", max_length=200)
    max_new_tokens: int = Field(default=48, ge=1, le=120)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0, le=34)
    top_p: float = Field(default=0.95, ge=0.05, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=2.0)
    model_type: Literal["gpt", "bigram", "both"] = "both"
    seed: int | None = None


class AttentionRequest(BaseModel):
    prompt: str = Field(default="Measure before claiming", min_length=1, max_length=64)


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "model": "minigpt-interpretability-lab",
        "params": MODEL_PAYLOAD["stats"]["params"],
    }


@app.get("/api/info")
def info() -> dict[str, object]:
    return {
        "config": MODEL_PAYLOAD["config"],
        "stats": MODEL_PAYLOAD["stats"],
        "history": MODEL_PAYLOAD["history"],
        "corpus_sample": MODEL_PAYLOAD["corpus_sample"],
        "presets": PRESETS,
        "vocab": "".join(
            MODEL_PAYLOAD["tokenizer"]["itos"][str(i)]
            for i in range(MODEL_PAYLOAD["config"]["vocab_size"])
        ),
    }


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict[str, object]:
    if not req.prompt:
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    t0 = time.perf_counter()
    results: dict[str, object] = {}
    if req.model_type in ("gpt", "both"):
        results["gpt"] = generate_text(
            MODEL_PAYLOAD,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            model_type="gpt",
            seed=req.seed,
        )
    if req.model_type in ("bigram", "both"):
        results["bigram"] = generate_text(
            MODEL_PAYLOAD,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            model_type="bigram",
            seed=req.seed,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {"elapsed_ms": elapsed_ms, "results": results}


@app.post("/api/attention")
def attention(req: AttentionRequest) -> dict[str, object]:
    t0 = time.perf_counter()
    data = inspect_attention(MODEL_PAYLOAD, req.prompt)
    data["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return data


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
