# AI Engineering Projects Suite

Five runnable, tested, zero-API-key implementations inspired by core AI engineering patterns:

| # | Directory | What It Builds | Run Demo |
| :---: | :--- | :--- | :--- |
| 1 | [`01-mini-gpt/`](./01-mini-gpt/) | Character-level PyTorch GPT (causal self-attention, LayerNorm, residual blocks) vs. Bigram baseline with train/val split, cosine LR schedule, and checkpoint save/load | `python 01-mini-gpt/gpt.py --steps 160` |
| 2 | [`02-rag-from-scratch/`](./02-rag-from-scratch/) | Overlapping chunker, hybrid TF-IDF cosine + BM25 retrieval fused with Reciprocal Rank Fusion (RRF), grounded citation prompt builder, and `Recall@K` / `MRR` benchmark | `python 02-rag-from-scratch/rag.py` |
| 3 | [`03-agent-workflows/`](./03-agent-workflows/) | Composable agent patterns: `prompt_chain`, `route`, `parallelize`, `orchestrator_workers`, `evaluator_optimizer`, and bounded `tool_use_loop` | `python 03-agent-workflows/workflows.py` |
| 4 | [`04-mcp-weather-server/`](./04-mcp-weather-server/) | Stdio JSON-RPC 2.0 Model Context Protocol server exposing `get_alerts(state)` and `get_forecast(latitude, longitude)` backed by `api.weather.gov` (includes subprocess integration test) | Configure in Claude Desktop / MCP host |
| 5 | [`05-llm-evals-starter/`](./05-llm-evals-starter/) | Domain-specific LLM evaluation harness: deterministic checks (`no_pii`, `no_prompt_leak`, `valid_json_keys`, `max_length`), `cohens_kappa` judge agreement, regression detector, and interactive HTML trace viewer | `python 05-llm-evals-starter/evals.py` |

## Quick Verification
Run every project's test suite:
```powershell
foreach ($d in Get-ChildItem -Directory) { Push-Location $d.FullName; python -m pytest -v; Pop-Location }
```

## Requirements
- Python 3.10+
- `01-mini-gpt`: `torch`
- `02-rag-from-scratch`: Python standard library only
- `03-agent-workflows`: Python standard library only
- `04-mcp-weather-server`: `httpx`
- `05-llm-evals-starter`: Python standard library only
- Testing: `pytest`, `pytest-asyncio`
