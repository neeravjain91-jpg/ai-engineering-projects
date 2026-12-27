import pathlib
import torch
from gpt import BigramBaseline, CharTokenizer, GPTConfig, MiniGPT, cosine_lr, get_batch, load_checkpoint, save_checkpoint


def test_tokenizer_roundtrip():
    text = "AeroPulse-X 2026!"
    tok = CharTokenizer(text)
    assert tok.decode(tok.encode(text)) == text


def test_minigpt_beats_initial_loss_and_checkpoint_roundtrips(tmp_path: pathlib.Path):
    torch.manual_seed(0)
    text = "hello world! " * 30
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=16, n_embd=32, n_head=4, n_layer=1)
    model = MiniGPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    xb, yb = get_batch(data, cfg.block_size, batch_size=8)
    _, loss_start = model(xb, yb)
    for _ in range(30):
        logits, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    _, loss_end = model(xb, yb)
    assert logits.shape == (8, 16, tok.vocab_size)
    assert loss_end.item() < loss_start.item()

    ckpt = tmp_path / "minigpt.pt"
    save_checkpoint(model, tok, ckpt)
    loaded, loaded_tok = load_checkpoint(ckpt)
    assert loaded_tok.vocab_size == tok.vocab_size
    assert loaded.count_parameters() == model.count_parameters()


def test_bigram_and_cosine_lr_and_generate():
    torch.manual_seed(1)
    bigram = BigramBaseline(10)
    x = torch.randint(0, 10, (2, 8))
    y = torch.randint(0, 10, (2, 8))
    logits, loss = bigram(x, y)
    assert logits.shape == (2, 8, 10) and loss.item() > 0
    assert abs(cosine_lr(0, 100, 1e-2, 1e-3) - 1e-2) < 1e-9
    assert abs(cosine_lr(100, 100, 1e-2, 1e-3) - 1e-3) < 1e-9

    cfg = GPTConfig(vocab_size=10, block_size=8, n_embd=16, n_head=2, n_layer=1)
    model = MiniGPT(cfg)
    out = model.generate(torch.tensor([[1, 2, 3]], dtype=torch.long), max_new_tokens=10)
    assert out.shape == (1, 13)
