"""Advanced pure-Python inference & interpretability engine matching 01-mini-gpt/gpt.py.

Supports:
- Causal KV caching + operator.mul dot products (stdlib only, zero PyTorch on Vercel)
- Attention weight extraction for every layer & head (mechanistic interpretability)
- Greedy, temperature, top-k, top-p (nucleus), and repetition-penalty decoding
- Per-step token probability, Shannon entropy (bits), perplexity, and top-5 candidates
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


def _entropy_bits(probs: list[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-12)


def _apply_decoding_filters(
    logits: list[float],
    seen_ids: list[int],
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
) -> tuple[list[float], bool]:
    """Return filtered probability distribution and whether decoding is greedy."""
    work = logits[:]
    if repetition_penalty > 1.0 and seen_ids:
        for tid in set(seen_ids[-32:]):
            if work[tid] > 0:
                work[tid] /= repetition_penalty
            else:
                work[tid] *= repetition_penalty

    if temperature <= 0.05:
        best = max(range(len(work)), key=lambda i: work[i])
        probs = [0.0] * len(work)
        probs[best] = 1.0
        return probs, True

    scaled = [v / temperature for v in work]
    probs = _softmax(scaled)

    if 0 < top_k < len(probs):
        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        keep = set(ranked[:top_k])
        probs = [p if i in keep else 0.0 for i, p in enumerate(probs)]

    if 0.0 < top_p < 1.0:
        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        acc = 0.0
        keep: set[int] = set()
        for i in ranked:
            if probs[i] <= 0:
                continue
            keep.add(i)
            acc += probs[i]
            if acc >= top_p:
                break
        if keep:
            probs = [p if i in keep else 0.0 for i, p in enumerate(probs)]

    total = sum(probs)
    if total <= 0:
        return _softmax(scaled), False
    return [p / total for p in probs], False


def _sample_from_probs(probs: list[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return max(range(len(probs)), key=lambda i: probs[i])


def _step_token(
    token_id: int,
    pos: int,
    cfg: dict[str, Any],
    weights: dict[str, Any],
    k_cache: list[list[list[float]]],
    v_cache: list[list[list[float]]],
    attn_recorder: list[list[list[float]]] | None = None,
) -> list[float]:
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
            scores = [sum(map(_MUL, qh, kc[s][hs:he])) * scale for s in range(seq_len)]
            probs = _softmax(scores)
            if attn_recorder is not None:
                attn_recorder[layer][h].append([round(pr, 4) for pr in probs])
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
    block_size = int(cfg["block_size"])
    n_layer = int(cfg["n_layer"])
    cond = ids[-block_size:]
    k_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    v_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    logits: list[float] = []
    for pos, tok_id in enumerate(cond):
        logits = _step_token(tok_id, pos, cfg, weights, k_cache, v_cache)
    return logits


def inspect_attention(payload: dict[str, Any], prompt: str) -> dict[str, Any]:
    """Compute exact causal attention maps across all layers and heads for `prompt`."""
    tok_state = payload["tokenizer"]
    stoi: dict[str, int] = tok_state["stoi"]
    itos: dict[int, str] = {int(k): v for k, v in tok_state["itos"].items()}
    cfg = payload["config"]
    block_size = int(cfg["block_size"])
    n_layer = int(cfg["n_layer"])
    n_head = int(cfg["n_head"])

    encoded = [stoi[c] for c in prompt if c in stoi]
    if not encoded:
        encoded = [0]
    cond = encoded[-block_size:]
    tokens = [itos[i] for i in cond]

    k_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    v_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
    recorder: list[list[list[list[float]]]] = [
        [[] for _ in range(n_head)] for _ in range(n_layer)
    ]

    last_logits: list[float] = []
    for pos, tok_id in enumerate(cond):
        # Pad row to T length after loop
        last_logits = _step_token(tok_id, pos, cfg, payload["gpt_weights"], k_cache, v_cache, recorder)

    T = len(cond)
    # Pad causal triangle rows with 0.0 so frontend gets clean T x T matrices
    matrices: list[list[list[list[float]]]] = []
    for l_idx in range(n_layer):
        layer_heads = []
        for h_idx in range(n_head):
            rows = [row + [0.0] * (T - len(row)) for row in recorder[l_idx][h_idx]]
            layer_heads.append(rows)
        matrices.append(layer_heads)

    probs = _softmax(last_logits)
    ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)[:8]
    return {
        "tokens": tokens,
        "truncated": len(encoded) > block_size,
        "n_layer": n_layer,
        "n_head": n_head,
        "attention": matrices,
        "next_token_entropy": round(_entropy_bits(probs), 3),
        "next_token_top": [{"token": itos[i], "prob": round(p, 4)} for i, p in ranked],
    }


def generate_text(
    payload: dict[str, Any],
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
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
    top_next: list[dict[str, Any]] = []
    step_traces: list[dict[str, Any]] = []
    nll_sum = 0.0

    def record_step(step_idx: int, probs: list[float], nxt: int) -> None:
        nonlocal nll_sum, top_next
        raw_p = max(probs[nxt], 1e-12)
        nll_sum += -math.log(raw_p)
        ent = _entropy_bits(probs)
        ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)[:5]
        if step_idx == 0:
            top_ranked = sorted(enumerate(probs), key=lambda kv: kv[1], reverse=True)[:8]
            top_next = [{"token": itos[i], "prob": round(p, 4)} for i, p in top_ranked]
        step_traces.append(
            {
                "step": step_idx + 1,
                "token": itos[nxt],
                "prob": round(probs[nxt], 4),
                "entropy": round(ent, 3),
                "top5": [{"token": itos[i], "prob": round(p, 4)} for i, p in ranked],
            }
        )

    if model_type == "bigram":
        table = payload["bigram_weights"]["table.weight"]
        for step in range(max_new_tokens):
            logits = table[ids[-1]]
            probs, is_greedy = _apply_decoding_filters(
                logits, ids, temperature, top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty
            )
            nxt = max(range(len(probs)), key=lambda i: probs[i]) if is_greedy else _sample_from_probs(probs, rng)
            record_step(step, probs, nxt)
            ids.append(nxt)
    else:
        weights = payload["gpt_weights"]
        k_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
        v_cache: list[list[list[float]]] = [[] for _ in range(n_layer)]
        cond = ids[-block_size:]
        logits: list[float] = []
        for pos, tok_id in enumerate(cond):
            logits = _step_token(tok_id, pos, cfg, weights, k_cache, v_cache)

        for step in range(max_new_tokens):
            probs, is_greedy = _apply_decoding_filters(
                logits, ids, temperature, top_k=top_k, top_p=top_p, repetition_penalty=repetition_penalty
            )
            nxt = max(range(len(probs)), key=lambda i: probs[i]) if is_greedy else _sample_from_probs(probs, rng)
            record_step(step, probs, nxt)
            ids.append(nxt)
            if step + 1 < max_new_tokens:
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
    avg_ent = sum(s["entropy"] for s in step_traces) / max(1, len(step_traces))
    avg_prob = sum(s["prob"] for s in step_traces) / max(1, len(step_traces))
    ppl = math.exp(min(nll_sum / max(1, len(step_traces)), 20.0))
    return {
        "model": model_type,
        "prompt": prompt,
        "dropped_chars": "".join(sorted(set(dropped))),
        "generated": gen_only,
        "full_text": full_text,
        "top_first_tokens": top_next,
        "steps": step_traces,
        "metrics": {
            "avg_entropy_bits": round(avg_ent, 3),
            "avg_token_prob": round(avg_prob, 4),
            "perplexity": round(ppl, 2),
        },
    }
