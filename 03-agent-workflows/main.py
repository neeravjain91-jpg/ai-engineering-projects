"""Vercel FastAPI app for 03-agent-workflows (6 composable agent patterns)."""

from __future__ import annotations

import pathlib
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from workflows import (
    AgentDecision,
    evaluator_optimizer,
    orchestrator_workers,
    parallelize,
    prompt_chain,
    route,
    tool_use_loop,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "public" / "index.html"

PATTERNS = [
    {
        "id": "prompt_chain",
        "name": "Prompt Chaining",
        "description": "Sequential steps (normalize -> extract keywords -> format brief) with programmatic gate checks.",
        "default_input": "Audit AeroPulse-X telemetry latency, NASA ACES validation metrics, and FastAPI deployment readiness.",
    },
    {
        "id": "route",
        "name": "Routing",
        "description": "Classifies intent and dispatches to a specialized handler (security, performance, docs, or general).",
        "default_input": "Investigate potential SQL injection and API key exposure in auth endpoint",
    },
    {
        "id": "parallelize",
        "name": "Parallelization",
        "description": "Fans out independent checks concurrently across a ThreadPoolExecutor and aggregates results.",
        "default_input": "benchmarks, tests, security, deployment",
    },
    {
        "id": "orchestrator_workers",
        "name": "Orchestrator-Workers",
        "description": "Decomposes a high-level goal into dynamic subtasks, runs worker handlers, and synthesizes a final report.",
        "default_input": "Evaluate AeroPulse-X production readiness",
    },
    {
        "id": "evaluator_optimizer",
        "name": "Evaluator-Optimizer",
        "description": "Iterative draft -> critique -> revise loop until quality criteria pass or max_iterations is reached.",
        "default_input": "Write a concise release note for Hybrid RAG v1.0",
    },
    {
        "id": "tool_use_loop",
        "name": "Tool-Use Loop",
        "description": "Bounded dynamic planner -> tool execution -> observation loop with strict max_steps safety.",
        "default_input": "Compute total pass rate and recommend next action for ai-engineering-projects",
    },
]

app = FastAPI(title="Agent Workflows Playground", version="1.0.0")


class RunWorkflowRequest(BaseModel):
    pattern: Literal[
        "prompt_chain",
        "route",
        "parallelize",
        "orchestrator_workers",
        "evaluator_optimizer",
        "tool_use_loop",
    ]
    input_text: str = Field(..., min_length=1, max_length=1000)
    max_iterations: int = Field(default=3, ge=1, le=6)
    max_steps: int = Field(default=5, ge=1, le=8)
    fail_gate: bool = False


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "agent-workflows"}


@app.get("/api/patterns")
def list_patterns() -> dict[str, object]:
    return {"patterns": PATTERNS}


@app.post("/api/run")
def run_workflow(req: RunWorkflowRequest) -> dict[str, object]:
    t0 = time.perf_counter()
    trace: list[dict[str, object]] = []
    text = req.input_text.strip()
    meta: dict[str, object] = {}

    if req.pattern == "prompt_chain":
        def step_normalize(s: str) -> str:
            out = " ".join(s.strip().split())
            trace.append({"step": "1. normalize", "output": out})
            return out

        def step_extract(s: str) -> str:
            words = [w.strip(".,;:!?") for w in s.split() if len(w) > 4]
            unique = list(dict.fromkeys(w.lower() for w in words))[:6]
            out = ", ".join(unique)
            trace.append({"step": "2. extract_keywords", "output": out})
            return out

        def step_brief(s: str) -> str:
            if req.fail_gate:
                out = ""
            else:
                out = f"ACTION BRIEF | Focus topics: {s} | Status: ready for execution."
            trace.append({"step": "3. format_brief", "output": out or "<empty>"})
            return out

        def gate(idx: int, value: str) -> bool:
            ok = bool(value.strip())
            trace.append({"step": f"gate_{idx}", "passed": ok, "reason": "non-empty check"})
            return ok

        try:
            final_output = prompt_chain(text, [step_normalize, step_extract, step_brief], gate=gate)
            meta["status"] = "completed"
        except ValueError as exc:
            final_output = str(exc)
            meta["status"] = "gate_blocked"

    elif req.pattern == "route":
        def classifier(s: str) -> str:
            low = s.lower()
            if any(k in low for k in ("security", "sql", "key", "auth", "vuln", "xss")):
                label = "security"
            elif any(k in low for k in ("slow", "latency", "perf", "memory", "cpu")):
                label = "performance"
            elif any(k in low for k in ("doc", "readme", "guide", "tutorial")):
                label = "docs"
            else:
                label = "general"
            trace.append({"step": "classifier", "label": label})
            return label

        routes = {
            "security": lambda s: f"[SECURITY TRIAGE] Check input validation, secrets scan, and OWASP guardrails for: {s}",
            "performance": lambda s: f"[PERF TRIAGE] Profile p95 latency, cache hit rate, and bundle size for: {s}",
            "docs": lambda s: f"[DOCS TRIAGE] Draft structured quickstart, API contract, and examples for: {s}",
            "general": lambda s: f"[GENERAL HANDLER] Break down scope, add tests, and verify acceptance criteria for: {s}",
        }
        chosen, final_output = route(text, classifier, routes, default_route="general")
        trace.append({"step": f"handler:{chosen}", "output": final_output})
        meta["chosen_route"] = chosen

    elif req.pattern == "parallelize":
        items = [x.strip() for x in text.split(",") if x.strip()]
        if not items:
            items = ["benchmarks", "tests", "security"]

        def worker(item: str) -> str:
            low = item.lower()
            lookup = {
                "benchmarks": "PASS (Recall@2=1.00, MRR=1.00)",
                "tests": "PASS (14/14 pytest cases green)",
                "security": "PASS (0 secrets leaked, PII guard active)",
                "deployment": "READY (5 standalone FastAPI Vercel apps)",
            }
            out = f"{item}: {lookup.get(low, 'REVIEWED (check completed)')}"
            trace.append({"step": f"worker:{item}", "output": out})
            return out

        def aggregator(results: list[str]) -> str:
            return f"Parallel sweep across {len(results)} workers:\n" + "\n".join(f"- {r}" for r in results)

        final_output = parallelize(items, worker, aggregator, max_workers=4)
        meta["worker_count"] = len(items)

    elif req.pattern == "orchestrator_workers":
        def orchestrator(task: str) -> list[str]:
            subs = ["architecture", "verification", "rollout"]
            low = task.lower()
            if "security" in low or "audit" in low:
                subs.append("security_review")
            if "cost" in low or "perf" in low:
                subs.append("latency_budget")
            trace.append({"step": "orchestrator", "subtasks": subs})
            return subs

        def worker(subtask: str) -> str:
            info = {
                "architecture": "Modular zero-API-key core with thin FastAPI adapters",
                "verification": "Automated pytest suite passing across all 5 projects",
                "rollout": "Per-project Vercel deployments with independent URLs",
                "security_review": "No hardcoded credentials; strict input validation enabled",
                "latency_budget": "Sub-second serverless cold starts with lightweight stdlib/FastAPI",
            }
            out = info.get(subtask, f"Completed scoped check for {subtask}")
            trace.append({"step": f"worker:{subtask}", "output": out})
            return out

        def synthesizer(task: str, outputs: list[tuple[str, str]]) -> str:
            lines = [f"Synthesis for '{task}':"]
            for k, v in outputs:
                lines.append(f"- [{k}] {v}")
            return "\n".join(lines)

        final_output = orchestrator_workers(text, orchestrator, worker, synthesizer)

    elif req.pattern == "evaluator_optimizer":
        def generator(task: str, feedback: str | None) -> str:
            if feedback is None:
                return f"Draft: {task}."
            if "metrics" in feedback:
                return f"{task} — ships hybrid TF-IDF + BM25 + RRF retrieval with Recall@2=1.00 and MRR=1.00."
            return f"{task} — ships hybrid TF-IDF + BM25 + RRF retrieval with Recall@2=1.00, MRR=1.00, and zero external API keys."

        def evaluator(task: str, draft: str) -> tuple[bool, str]:
            if "Recall@2" not in draft:
                return False, "Missing concrete metrics (add Recall@2 / MRR)."
            if "zero external API keys" not in draft:
                return False, "Mention deployment constraint (zero external API keys)."
            return True, "Accepted: specific, concise, and backed by concrete metrics."

        res = evaluator_optimizer(text, generator, evaluator, max_iterations=req.max_iterations)
        for i, (draft, critique) in enumerate(res.history, start=1):
            trace.append({"iteration": i, "draft": draft, "critique": critique})
        final_output = res.final_output
        meta = {"iterations": res.iterations, "accepted": res.accepted}

    else:  # tool_use_loop
        tools = {
            "list_projects": lambda args: "5 projects: 01-mini-gpt, 02-rag-from-scratch, 03-agent-workflows, 04-mcp-weather-server, 05-llm-evals-starter",
            "get_test_counts": lambda args: "passed=14, failed=0, pass_rate=100%",
            "recommend_deploy": lambda args: f"Deploy all {args.get('count', 5)} services independently on Vercel with FastAPI.",
        }

        def planner(task: str, hist: list[dict]) -> AgentDecision:
            if len(hist) == 0:
                return AgentDecision(done=False, tool_name="list_projects", tool_args={})
            if len(hist) == 1:
                return AgentDecision(done=False, tool_name="get_test_counts", tool_args={"scope": "all"})
            if len(hist) == 2:
                return AgentDecision(done=False, tool_name="recommend_deploy", tool_args={"count": 5})
            summary = " | ".join(str(item.get("result", item.get("error", ""))) for item in hist)
            return AgentDecision(
                done=True,
                final_answer=f"Completed '{task}' in {len(hist)} tool calls.\nSummary: {summary}",
            )

        try:
            final_output, loop_trace = tool_use_loop(text, planner, tools, max_steps=req.max_steps)
            trace.extend(loop_trace)
            meta["steps_used"] = len(loop_trace)
            meta["status"] = "completed"
        except RuntimeError as exc:
            final_output = str(exc)
            meta["status"] = "max_steps_exceeded"

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "pattern": req.pattern,
        "result": final_output,
        "trace": trace,
        "meta": meta,
        "elapsed_ms": elapsed_ms,
    }


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
