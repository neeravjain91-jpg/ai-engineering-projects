"""Fast pure-Python inference engine matching 01-mini-gpt/gpt.py exactly.

Uses causal KV caching and C-level operator.mul dot products (Python stdlib only)
so generation runs in sub-second time on Vercel serverless functions with zero PyTorch.
"""

from __future__ import annotations

import math
import operator
import random
from typing import Any

_MUL = operator.mul
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x * _INV_SQRT2))


def _layer_norm(
    x: list[float], weight: list[float], bias: list[float], eps: float = 1e-5
) -> list[float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) * (v - mean) for v in x) / n
    inv_std = 1.0 / math.sqrt(var + eps)
    return [(x[i] - mean) * inv_std * weight[i] + bias[i] for i in range(n)]


def _linear(
    x: list[float], weight: list[list[float]], bias: list[float] | None = None
) -> list[float]:
    if bias is None:
        return [sum(map(_MUL, row, x)) for row in weight]
    return [sum(map(_MUL, row, x)) + b_i for row, b_i in zip(weight, bias)]


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def _sample_from_probs(probs: list[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


def _step_token(
    token_id: int,
    pos: int,
    cfg: dict[str, Any],
    weights: dict[str, Any],
    k_cache: list[list[list[float]]],
    v_cache: list[list[list[float]]],
) -> list[float]:
    """Advance one token at position `pos` with causal KV caching, returning logits."""
    n_embd = int(cfg["n_embd"])
    n_head = int(cfg["n_head"])
    n_layer = int(cfg["n_layer"])
    head_dim = n_embd // n_head
    scale = head_dim ** -0.5

    tok_emb = weights["tok_emb.weight"][token_id]
    pos_emb = weights["pos_emb.weight"][pos]
    x = [a + b for a, b in zip(tok_emb, pos_emb)]

    for layer in range(n_layer):
        p = f"blocks.{layer}"
        xn = _layer_norm(x, weights[f"{p}.ln1.weight"], weights[f"{p}.ln1.bias"])
        qkv = _linear(xn, weights[f"{p}.attn.qkv.weight"], None)
        q = qkv[:n_embd]
        k = qkv[n_embd : 2 * n_embd]
        v = qkv[2 * n_embd :]

        kc = k_cache[layer]
        vc = v_cache[layer]
        kc.append(k)
        vc.append(v)

        seq_len = len(kc)
        concat = [0.0] * n_embd
        for h in range(n_head):
            hs = h * head_dim
            he = hs + head_dim
            qh = q[hs:he]
            scores = [
                sum(map(_MUL, qh, kc[s][hs:he])) * scale
                for s in range(seq_len)
            ]
            probs = _softmax(scores)
            for d in range(head_dim):
                idx = hs + d
                concat[idx] = sum(probs[s] * vc[s][idx] for s in range(seq_len))

        attn_proj = _linear(concat, weights[f"{p}.attn.proj.weight"], weights[f"{p}.attn.proj.bias"])
        x = [a + b for a, b in zip(x, attn_proj)]

        xn2 = _layer_norm(x, weights[f"{p}.ln2.weight"], weights[f"{p}.ln2.bias"])
        h1 = [_gelu(val) for val in _linear(xn2, weights[f"{p}.ffn.net.0.weight"], weights[f"{p}.ffn.net.0.bias"])]
        h2 = _linear(h1, weights[f"{p}.ffn.net.2.weight"], weights[f"{p}.ffn.net.2.bias"])
        x = [a + b for a, b in zip(x, h2)]

    last = _layer_norm(x, weights["ln_f.weight"], weights["ln_f.bias"])
    return _linear(last, weights["lm_head.weight"], weights["lm_head.bias"])


def forward_gpt_last_logits(
    ids: list[int], cfg: dict[str, Any], weights: dict[str, Any]
) -> list[float]:
    """Compute next-token logits for sequence `ids` using exported MiniGPT weights."""
    block_size = int(cfg["block_size"])
    n_layer = int(cfg["n_layer"])
    cond = ids[-block_size:]
    k_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    v_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    logits: list[float] = []
    for pos, tok_id in enumerate(cond):
        logits = _step_token(tok_id, pos, cfg, weights, k_cache, v_cache)
    return logits


def generate_text(
    payload: dict[str, Any],
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    model_type: str = "gpt",
    seed: int | None = None,
) -> dict[str, Any]:
    tok_state = payload["tokenizer"]
    stoi: dict[str, int] = tok_state["stoi"]
    itos: dict[int, str] = {int(k): v for k, v in tok_state["itos"].items()}
    cfg = payload["config"]
    block_size = int(cfg["block_size"])
    n_layer = int(cfg["n_layer"])

    encoded = [stoi[c] for c in prompt if c in stoi]
    dropped = [c for c in prompt if c not in stoi]
    ids = encoded[:] if encoded else [0]

    rng = random.Random(seed)
    temp = max(float(temperature), 0.05)
    top_next: list[dict[str, Any]] = []

    if model_type == "bigram":
        table = payload["bigram_weights"]["table.weight"]
        for step in range(max_new_tokens):
            logits = table[ids[-1]]
            probs = _softmax([v / temp for v in logits])
            if step == 0:
                ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)[:8]
                top_next = [{"token": itos[i], "prob": round(p, 4)} for i, p in ranked]
            ids.append(_sample_from_probs(probs, rng))
    else:
        weights = payload["gpt_weights"]
        # Prefill with sliding window up to block_size
        k_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
        v_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
        cond = ids[-block_size:]
        logits: list[float] = []
        for pos, tok_id in enumerate(cond):
            logits = _step_token(tok_id, pos, cfg, weights, k_cache, v_cache)

        for step in range(max_new_tokens):
            probs = _softmax([v / temp for v in logits])
            if step == 0:
                ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)[:8]
                top_next = [{"token": itos[i], "prob": round(p, 4)} for i, p in ranked]
            nxt = _sample_from_probs(probs, rng)
            ids.append(nxt)
            if step + 1 < max_new_tokens:
                # Re-anchor sliding window when reaching block_size
                if len(k_cache[0]) >= block_size:
                    k_cache = [[] for _ in range(n_layer)]
                    v_cache = [[] for _ in range(n_layer)]
                    cond = ids[-block_size:]
                    for pos, tok_id in enumerate(cond):
                        logits = _step_token(tok_id, pos, cfg, weights, k_cache, v_cache)
                else:
                    logits = _step_token(nxt, len(k_cache[0]), cfg, weights, k_cache, v_cache)

    full_text = "".join(itos[i] for i in ids)
    gen_only = "".join(itos[i] for i in ids[len(encoded) if encoded else 1 :])
    return {
        "model": model_type,
        "prompt": prompt,
        "dropped_chars": "".join(sorted(set(dropped))),
        "generated": gen_only,
        "full_text": full_text,
        "top_first_tokens": top_next,
    }
