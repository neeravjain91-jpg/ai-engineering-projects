"""Train MiniGPT and BigramBaseline using gpt.py and export compact JSON weights.

This lets the Vercel web app run exact character-level Transformer inference
in pure Python (zero PyTorch dependency, tiny bundle, fast cold start) while
keeping gpt.py and test_gpt.py completely untouched.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import asdict

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gpt import (  # noqa: E402
    BigramBaseline,
    CharTokenizer,
    DEFAULT_CORPUS,
    GPTConfig,
    MiniGPT,
    cosine_lr,
    estimate_loss,
    get_batch,
)


def _round_nested(obj: object, digits: int = 5) -> object:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, list):
        return [_round_nested(x, digits) for x in obj]
    return obj


def _export_state(module: torch.nn.Module, digits: int = 5) -> dict[str, object]:
    return {
        k: _round_nested(v.detach().cpu().tolist(), digits)
        for k, v in module.state_dict().items()
    }


def main() -> None:
    torch.manual_seed(42)
    text = DEFAULT_CORPUS
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.85 * len(data))
    train_data, val_data = data[:split], data[split:]
    block_size = 32
    steps = 200

    # Train Bigram baseline
    bigram = BigramBaseline(tok.vocab_size)
    b_opt = torch.optim.AdamW(bigram.parameters(), lr=3e-2)
    bigram_history: list[dict[str, float | int]] = []
    for step in range(80):
        xb, yb = get_batch(train_data, block_size, batch_size=16)
        _, loss = bigram(xb, yb)
        b_opt.zero_grad(set_to_none=True)
        loss.backward()
        b_opt.step()
        if step in (0, 39, 79):
            ev = estimate_loss(bigram, train_data, val_data, block_size)
            bigram_history.append(
                {"step": step, "train": round(ev["train"], 4), "val": round(ev["val"], 4)}
            )
    b_eval = estimate_loss(bigram, train_data, val_data, block_size)

    # Train MiniGPT
    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        n_embd=64,
        n_head=4,
        n_layer=2,
        dropout=0.0,
    )
    model = MiniGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    gpt_history: list[dict[str, float | int]] = []

    for step in range(steps):
        lr = cosine_lr(step, steps, max_lr=3e-3, min_lr=3e-4)
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb, yb = get_batch(train_data, block_size, batch_size=16)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            ev = estimate_loss(model, train_data, val_data, block_size)
            gpt_history.append(
                {
                    "step": step,
                    "lr": round(lr, 6),
                    "train": round(ev["train"], 4),
                    "val": round(ev["val"], 4),
                }
            )

    payload = {
        "config": asdict(cfg),
        "tokenizer": tok.state_dict(),
        "stats": {
            "params": model.count_parameters(),
            "bigram_params": sum(p.numel() for p in bigram.parameters()),
            "vocab_size": tok.vocab_size,
            "train_tokens": len(train_data),
            "val_tokens": len(val_data),
            "steps": steps,
            "bigram_train_loss": round(b_eval["train"], 4),
            "bigram_val_loss": round(b_eval["val"], 4),
            "gpt_train_loss": gpt_history[-1]["train"],
            "gpt_val_loss": gpt_history[-1]["val"],
        },
        "history": {
            "bigram": bigram_history,
            "gpt": gpt_history,
        },
        "corpus_sample": DEFAULT_CORPUS[:260],
        "bigram_weights": _export_state(bigram, digits=4),
        "gpt_weights": _export_state(model, digits=4),
    }

    out_path = HERE / "model_weights.json"
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024
    print(f"Exported {out_path.name} ({size_kb:.1f} KB)")
    print(
        f"Bigram val={b_eval['val']:.4f} | MiniGPT val={gpt_history[-1]['val']:.4f} "
        f"| params={model.count_parameters():,}"
    )

    # Sanity check: compare PyTorch logits with pure-Python forward pass on "Measure "
    model.eval()
    prompt = "Measure "
    ids = tok.encode(prompt)
    with torch.no_grad():
        pt_logits, _ = model(torch.tensor([ids], dtype=torch.long))
        pt_last = pt_logits[0, -1].tolist()

    # Load exported JSON to verify rounded precision
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    from inference import forward_gpt_last_logits  # noqa: E402

    py_last = forward_gpt_last_logits(ids, raw["config"], raw["gpt_weights"])
    max_diff = max(abs(a - b) for a, b in zip(pt_last, py_last))
    print(f"Pure-Python vs PyTorch max logit diff: {max_diff:.6f}")
    assert max_diff < 5e-3, f"Logit mismatch too large: {max_diff}"

    # Verify Bigram too
    with torch.no_grad():
        b_logits, _ = bigram(torch.tensor([ids], dtype=torch.long))
        b_pt = b_logits[0, -1].tolist()
    b_py = raw["bigram_weights"]["table.weight"][ids[-1]]
    b_diff = max(abs(a - b) for a, b in zip(b_pt, b_py))
    print(f"Bigram max logit diff: {b_diff:.6f}")
    assert b_diff < 5e-3


if __name__ == "__main__":
    main()
