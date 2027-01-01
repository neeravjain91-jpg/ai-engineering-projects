"""Vercel FastAPI app for 01-mini-gpt (pure-Python Transformer inference)."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from inference import generate_text

BASE_DIR = pathlib.Path(__file__).resolve().parent
WEIGHTS_PATH = BASE_DIR / "model_weights.json"
INDEX_PATH = BASE_DIR / "public" / "index.html"

with WEIGHTS_PATH.open("r", encoding="utf-8") as fh:
    MODEL_PAYLOAD = json.load(fh)

app = FastAPI(title="MiniGPT Playground", version="1.0.0")


class GenerateRequest(BaseModel):
    prompt: str = Field(default="Measure ", max_length=200)
    max_new_tokens: int = Field(default=60, ge=1, le=160)
    temperature: float = Field(default=0.8, ge=0.05, le=2.0)
    model_type: Literal["gpt", "bigram", "both"] = "both"
    seed: int | None = None


@app.get("/api/health")
def health() -> dict[str, object]:
    return {"status": "ok", "model": "minigpt-pure-python", "params": MODEL_PAYLOAD["stats"]["params"]}


@app.get("/api/info")
def info() -> dict[str, object]:
    return {
        "config": MODEL_PAYLOAD["config"],
        "stats": MODEL_PAYLOAD["stats"],
        "history": MODEL_PAYLOAD["history"],
        "corpus_sample": MODEL_PAYLOAD["corpus_sample"],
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
            model_type="gpt",
            seed=req.seed,
        )
    if req.model_type in ("bigram", "both"):
        results["bigram"] = generate_text(
            MODEL_PAYLOAD,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            model_type="bigram",
            seed=req.seed,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {"elapsed_ms": elapsed_ms, "results": results}


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
