"""Character-level GPT (decoder-only Transformer) vs Bigram baseline in PyTorch.

Inspired by Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out."
Includes:
- Bigram baseline for principled comparison
- Train/validation split (zero leakage)
- Cosine LR schedule with AdamW
- Checkpoint save/load (`--save` / `--load`)
- Interactive generation (`--prompt`, `--tokens`)

Usage:
    python gpt.py --steps 200 --save outputs/minigpt.pt
    python gpt.py --load outputs/minigpt.pt --prompt "Measure " --tokens 120
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
import pathlib
import torch
import torch.nn as nn
from torch.nn import functional as F


DEFAULT_CORPUS = (
    "Measure before claiming. Every reported metric must cite the exact evaluation partition, "
    "split protocol, and confidence intervals. Eliminate data leakage: fit standardizers only "
    "on training windows and enforce strict causal boundaries. Analyze where systems fail and "
    "inspect real error envelopes. Build beyond the notebook with typed APIs, tests, and audits. "
) * 30


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 32
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 2
    dropout: float = 0.0


class CharTokenizer:
    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def state_dict(self) -> dict:
        return {"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}

    @classmethod
    def from_state_dict(cls, state: dict) -> CharTokenizer:
        tok = cls.__new__(cls)
        tok.stoi = state["stoi"]
        tok.itos = {int(k): v for k, v in state["itos"].items()}
        tok.vocab_size = len(tok.stoi)
        return tok


class BigramBaseline(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        logits = self.table(idx)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        wei = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = (wei @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-4)
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(
    model: nn.Module, train_data: torch.Tensor, val_data: torch.Tensor, block_size: int, eval_iters: int = 10
) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = [model(*get_batch(data, block_size, batch_size=16))[1].item() for _ in range(eval_iters)]
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def cosine_lr(step: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    progress = min(1.0, step / max(1, max_steps))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(model: MiniGPT, tok: CharTokenizer, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.cfg), "tokenizer": tok.state_dict(), "weights": model.state_dict()}, path)


def load_checkpoint(path: pathlib.Path) -> tuple[MiniGPT, CharTokenizer]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = MiniGPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["weights"])
    tok = CharTokenizer.from_state_dict(ckpt["tokenizer"])
    return model, tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or sample from MiniGPT")
    parser.add_argument("--data", type=pathlib.Path, default=None, help="Optional text corpus path")
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--save", type=pathlib.Path, default=None)
    parser.add_argument("--load", type=pathlib.Path, default=None)
    parser.add_argument("--prompt", type=str, default="Measure ")
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.load:
        model, tok = load_checkpoint(args.load)
        seed_ids = tok.encode(args.prompt) or [0]
        out = model.generate(torch.tensor([seed_ids], dtype=torch.long), args.tokens)[0].tolist()
        print(tok.decode(out))
        return

    text = args.data.read_text(encoding="utf-8") if args.data else DEFAULT_CORPUS
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.85 * len(data))
    train_data, val_data = data[:split], data[split:]
    block_size = 32

    bigram = BigramBaseline(tok.vocab_size)
    b_opt = torch.optim.AdamW(bigram.parameters(), lr=3e-2)
    for _ in range(80):
        xb, yb = get_batch(train_data, block_size, batch_size=16)
        _, loss = bigram(xb, yb)
        b_opt.zero_grad(set_to_none=True)
        loss.backward()
        b_opt.step()
    b_eval = estimate_loss(bigram, train_data, val_data, block_size)
    print(f"Bigram baseline | train {b_eval['train']:.4f} | val {b_eval['val']:.4f}")

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=64, n_head=4, n_layer=2)
    model = MiniGPT(cfg)
    print(f"MiniGPT params: {model.count_parameters():,}")
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    for step in range(args.steps):
        lr = cosine_lr(step, args.steps, max_lr=3e-3, min_lr=3e-4)
        for pg in opt.param_groups:
            pg["lr"] = lr
        xb, yb = get_batch(train_data, block_size, batch_size=16)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == args.steps - 1:
            ev = estimate_loss(model, train_data, val_data, block_size)
            print(f"step {step:3d} | lr {lr:.4f} | train {ev['train']:.4f} | val {ev['val']:.4f}")

    if args.save:
        save_checkpoint(model, tok, args.save)
        print(f"Saved checkpoint -> {args.save}")

    seed_ids = tok.encode(args.prompt) or [0]
    out = model.generate(torch.tensor([seed_ids], dtype=torch.long), args.tokens)[0].tolist()
    print("\nGenerated sample:\n" + tok.decode(out))


if __name__ == "__main__":
    main()
