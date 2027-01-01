"""Vercel FastAPI app for 03-agent-workflows — Agent Orchestration Studio & DAG Lab."""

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
        "category": "Sequential",
        "description": "Multi-stage pipeline with deterministic gate assertions between steps.",
        "default_input": "Audit AeroPulse-X telemetry latency, NASA ACES validation metrics, and FastAPI deployment readiness.",
        "nodes": [
            {"id": "input", "label": "User Task", "x": 40, "y": 95},
            {"id": "normalize", "label": "1. Normalize", "x": 195, "y": 95},
            {"id": "extract", "label": "2. Extract Terms", "x": 360, "y": 95},
            {"id": "gate", "label": "Gate Check", "x": 525, "y": 95},
            {"id": "brief", "label": "3. Action Brief", "x": 680, "y": 95},
        ],
        "edges": [["input", "normalize"], ["normalize", "extract"], ["extract", "gate"], ["gate", "brief"]],
    },
    {
        "id": "route",
        "name": "Routing",
        "category": "Conditional",
        "description": "Intent classifier routes requests to specialized domain handlers.",
        "default_input": "Investigate potential SQL injection and API key exposure in auth endpoint",
        "nodes": [
            {"id": "input", "label": "Request", "x": 40, "y": 110},
            {"id": "classifier", "label": "Classifier", "x": 220, "y": 110},
            {"id": "security", "label": "Security", "x": 460, "y": 28},
            {"id": "performance", "label": "Performance", "x": 460, "y": 84},
            {"id": "docs", "label": "Docs", "x": 460, "y": 140},
            {"id": "general", "label": "General", "x": 460, "y": 196},
            {"id": "output", "label": "Response", "x": 670, "y": 110},
        ],
        "edges": [
            ["input", "classifier"],
            ["classifier", "security"],
            ["classifier", "performance"],
            ["classifier", "docs"],
            ["classifier", "general"],
            ["security", "output"],
            ["performance", "output"],
            ["docs", "output"],
            ["general", "output"],
        ],
    },
    {
        "id": "parallelize",
        "name": "Parallelization",
        "category": "Concurrent",
        "description": "ThreadPoolExecutor fan-out running independent checks simultaneously + aggregator.",
        "default_input": "benchmarks, tests, security, deployment",
        "nodes": [
            {"id": "input", "label": "Input List", "x": 40, "y": 110},
            {"id": "fanout", "label": "ThreadPool", "x": 210, "y": 110},
            {"id": "w1", "label": "Worker 1", "x": 400, "y": 32},
            {"id": "w2", "label": "Worker 2", "x": 400, "y": 86},
            {"id": "w3", "label": "Worker 3", "x": 400, "y": 140},
            {"id": "w4", "label": "Worker 4", "x": 400, "y": 194},
            {"id": "agg", "label": "Aggregator", "x": 620, "y": 110},
        ],
        "edges": [
            ["input", "fanout"],
            ["fanout", "w1"],
            ["fanout", "w2"],
            ["fanout", "w3"],
            ["fanout", "w4"],
            ["w1", "agg"],
            ["w2", "agg"],
            ["w3", "agg"],
            ["w4", "agg"],
        ],
    },
    {
        "id": "orchestrator_workers",
        "name": "Orchestrator-Workers",
        "category": "Dynamic",
        "description": "Decomposes a goal dynamically, delegates subtasks to workers, then synthesizes.",
        "default_input": "Evaluate AeroPulse-X production readiness, security audit, and latency cost",
        "nodes": [
            {"id": "input", "label": "Goal", "x": 40, "y": 110},
            {"id": "orch", "label": "Orchestrator", "x": 205, "y": 110},
            {"id": "sub1", "label": "Architecture", "x": 410, "y": 36},
            {"id": "sub2", "label": "Verification", "x": 410, "y": 90},
            {"id": "sub3", "label": "Rollout", "x": 410, "y": 144},
            {"id": "sub4", "label": "Audit/Perf", "x": 410, "y": 198},
            {"id": "synth", "label": "Synthesizer", "x": 635, "y": 110},
        ],
        "edges": [
            ["input", "orch"],
            ["orch", "sub1"],
            ["orch", "sub2"],
            ["orch", "sub3"],
            ["orch", "sub4"],
            ["sub1", "synth"],
            ["sub2", "synth"],
            ["sub3", "synth"],
            ["sub4", "synth"],
        ],
    },
    {
        "id": "evaluator_optimizer",
        "name": "Evaluator-Optimizer",
        "category": "Iterative",
        "description": "Generate -> critique -> revise loop converging on acceptance rubric.",
        "default_input": "Write a concise release note for Hybrid RAG v2.0",
        "nodes": [
            {"id": "input", "label": "Prompt", "x": 40, "y": 100},
            {"id": "gen", "label": "Generator", "x": 240, "y": 100},
            {"id": "eval", "label": "Evaluator", "x": 460, "y": 100},
            {"id": "done", "label": "Accepted", "x": 665, "y": 100},
        ],
        "edges": [["input", "gen"], ["gen", "eval"], ["eval", "gen"], ["eval", "done"]],
    },
    {
        "id": "tool_use_loop",
        "name": "Tool-Use Loop",
        "category": "Agentic",
        "description": "Bounded autonomous planner -> tool call -> observation loop with max_steps safety.",
        "default_input": "Compute total pass rate and recommend next action for ai-engineering-projects",
        "nodes": [
            {"id": "input", "label": "Task", "x": 40, "y": 100},
            {"id": "planner", "label": "Planner", "x": 230, "y": 100},
            {"id": "tools", "label": "Tool Runtime", "x": 455, "y": 100},
            {"id": "final", "label": "Final Answer", "x": 665, "y": 100},
        ],
        "edges": [["input", "planner"], ["planner", "tools"], ["tools", "planner"], ["planner", "final"]],
    },
]

app = FastAPI(title="Agent Orchestration Studio", version="2.0.0")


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
    inject_unknown_tool: bool = False
    strict_rubric: bool = False


def _est_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


def _execute_pattern(req: RunWorkflowRequest) -> dict[str, object]:
    t0 = time.perf_counter()
    trace: list[dict[str, object]] = []
    text = req.input_text.strip()
    meta: dict[str, object] = {}
    active_nodes: list[str] = ["input"]

    def push(node_id: str, step: str, status: str, output: str, extra: dict[str, object] | None = None) -> None:
        dt = round((time.perf_counter() - t0) * 1000, 3)
        entry: dict[str, object] = {
            "seq": len(trace) + 1,
            "node_id": node_id,
            "step": step,
            "status": status,
            "t_ms": dt,
            "tokens_est": _est_tokens(output),
            "output": output,
        }
        if extra:
            entry.update(extra)
        trace.append(entry)
        if node_id not in active_nodes:
            active_nodes.append(node_id)

    if req.pattern == "prompt_chain":
        def step_normalize(s: str) -> str:
            out = " ".join(s.strip().split())
            push("normalize", "normalize", "passed", out)
            return out

        def step_extract(s: str) -> str:
            words = [w.strip(".,;:!?") for w in s.split() if len(w) > 4]
            unique = list(dict.fromkeys(w.lower() for w in words))[:6]
            out = ", ".join(unique)
            push("extract", "extract_keywords", "passed", out)
            return out

        def step_brief(s: str) -> str:
            out = "" if req.fail_gate else f"ACTION BRIEF | Focus topics: {s} | Status: ready for rollout."
            push("brief", "format_brief", "blocked" if not out else "passed", out or "<empty draft>")
            return out

        def gate(idx: int, value: str) -> bool:
            ok = bool(value.strip())
            push("gate", f"gate_{idx}", "passed" if ok else "blocked", "non-empty assertion", {"passed": ok})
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
            if any(k in low for k in ("security", "sql", "key", "auth", "vuln", "xss", "inject")):
                label, conf = "security", 0.94
            elif any(k in low for k in ("slow", "latency", "perf", "memory", "cpu", "cache")):
                label, conf = "performance", 0.91
            elif any(k in low for k in ("doc", "readme", "guide", "tutorial", "spec")):
                label, conf = "docs", 0.89
            else:
                label, conf = "general", 0.72
            push("classifier", "classifier", "passed", f"label={label} (conf={conf})", {"label": label, "confidence": conf})
            return label

        routes = {
            "security": lambda s: f"[SECURITY TRIAGE] Check input validation, secrets scan, and OWASP guardrails for: {s}",
            "performance": lambda s: f"[PERF TRIAGE] Profile p95 latency, cache hit rate, and bundle size for: {s}",
            "docs": lambda s: f"[DOCS TRIAGE] Draft structured quickstart, API contract, and examples for: {s}",
            "general": lambda s: f"[GENERAL HANDLER] Break down scope, add tests, and verify acceptance criteria for: {s}",
        }
        chosen, final_output = route(text, classifier, routes, default_route="general")
        push(chosen, f"handler:{chosen}", "passed", final_output)
        push("output", "emit_response", "passed", final_output)
        meta = {"chosen_route": chosen, "status": "completed"}

    elif req.pattern == "parallelize":
        items = [x.strip() for x in text.split(",") if x.strip()][:8] or ["benchmarks", "tests", "security", "deployment"]
        push("fanout", "dispatch_pool", "passed", f"Fan-out to {len(items)} concurrent workers")

        def worker(item: str) -> str:
            low = item.lower()
            lookup = {
                "benchmarks": "PASS (Recall@3=1.00, NDCG@3=1.00)",
                "tests": "PASS (14/14 pytest green)",
                "security": "PASS (0 secrets leaked, XSS escaped)",
                "deployment": "READY (5 Vercel FastAPI apps live)",
                "latency": "PASS (p95 < 120ms for stdlib endpoints)",
            }
            out = f"{item}: {lookup.get(low, 'REVIEWED (check completed)')}"
            idx = (items.index(item) % 4) + 1 if item in items else 1
            push(f"w{idx}", f"worker:{item}", "passed", out)
            return out

        def aggregator(results: list[str]) -> str:
            summary = f"Parallel sweep across {len(results)} workers:\n" + "\n".join(f"- {r}" for r in results)
            push("agg", "aggregate", "passed", summary)
            return summary

        final_output = parallelize(items, worker, aggregator, max_workers=4)
        meta = {"worker_count": len(items), "status": "completed"}

    elif req.pattern == "orchestrator_workers":
        def orchestrator(task: str) -> list[str]:
            subs = ["architecture", "verification", "rollout"]
            low = task.lower()
            if any(k in low for k in ("security", "audit", "risk")):
                subs.append("security_review")
            if any(k in low for k in ("cost", "perf", "latency")):
                subs.append("latency_budget")
            push("orch", "orchestrator_plan", "passed", f"Decomposed into {len(subs)} subtasks: {', '.join(subs)}", {"subtasks": subs})
            return subs

        def worker(subtask: str) -> str:
            info = {
                "architecture": "Modular zero-API-key core with thin FastAPI adapters",
                "verification": "Automated pytest suite passing across all 5 projects",
                "rollout": "Per-project Vercel deployments with independent URLs",
                "security_review": "No hardcoded credentials; strict input validation enabled",
                "latency_budget": "Sub-second serverless cold starts with lightweight stdlib/FastAPI",
            }
            node_map = {
                "architecture": "sub1",
                "verification": "sub2",
                "rollout": "sub3",
                "security_review": "sub4",
                "latency_budget": "sub4",
            }
            out = info.get(subtask, f"Completed scoped check for {subtask}")
            push(node_map.get(subtask, "sub4"), f"worker:{subtask}", "passed", out)
            return out

        def synthesizer(task: str, outputs: list[tuple[str, str]]) -> str:
            lines = [f"Synthesis for '{task}':"] + [f"- [{k}] {v}" for k, v in outputs]
            out = "\n".join(lines)
            push("synth", "synthesizer", "passed", out)
            return out

        final_output = orchestrator_workers(text, orchestrator, worker, synthesizer)
        meta = {"status": "completed"}

    elif req.pattern == "evaluator_optimizer":
        def generator(task: str, feedback: str | None) -> str:
            if feedback is None:
                draft = f"Draft: {task}."
            elif "metrics" in feedback:
                draft = f"{task} — ships hybrid TF-IDF + BM25 + RRF retrieval with Recall@3=1.00 and NDCG@3=1.00."
            elif "API keys" in feedback:
                draft = f"{task} — ships hybrid TF-IDF + BM25 + RRF retrieval with Recall@3=1.00, NDCG@3=1.00, and zero external API keys."
            else:
                draft = f"{task} — ships hybrid TF-IDF + BM25 + RRF retrieval with Recall@3=1.00, NDCG@3=1.00, zero external API keys, and verified pytest coverage."
            push("gen", "generator_draft", "passed", draft)
            return draft

        def evaluator(task: str, draft: str) -> tuple[bool, str]:
            if "Recall@3" not in draft:
                crit = "Missing concrete metrics (add Recall@3 / NDCG@3)."
                push("eval", "evaluator_critique", "revised", crit)
                return False, crit
            if "zero external API keys" not in draft:
                crit = "Mention deployment constraint (zero external API keys)."
                push("eval", "evaluator_critique", "revised", crit)
                return False, crit
            if req.strict_rubric and "pytest" not in draft:
                crit = "Strict rubric requires verification evidence (add pytest coverage)."
                push("eval", "evaluator_critique", "revised", crit)
                return False, crit
            crit = "Accepted: concise, metric-grounded, and verifiable."
            push("eval", "evaluator_critique", "passed", crit)
            return True, crit

        res = evaluator_optimizer(text, generator, evaluator, max_iterations=req.max_iterations)
        if res.accepted:
            push("done", "accepted", "passed", res.final_output)
        final_output = res.final_output
        meta = {"iterations": res.iterations, "accepted": res.accepted, "status": "completed" if res.accepted else "max_iterations"}

    else:  # tool_use_loop
        tools = {
            "list_projects": lambda args: "5 projects: 01-mini-gpt, 02-rag-from-scratch, 03-agent-workflows, 04-mcp-weather-server, 05-llm-evals-starter",
            "get_test_counts": lambda args: "passed=14, failed=0, pass_rate=100%",
            "recommend_deploy": lambda args: f"Deploy all {args.get('count', 5)} services independently on Vercel.",
        }

        def planner(task: str, hist: list[dict]) -> AgentDecision:
            step_n = len(hist)
            if req.inject_unknown_tool and step_n == 1:
                push("planner", "plan_tool_call", "revised", "Calling nonexistent_tool (fault injection)")
                return AgentDecision(done=False, tool_name="nonexistent_tool", tool_args={})
            if step_n == 0:
                push("planner", "plan_tool_call", "passed", "Selected list_projects()")
                return AgentDecision(done=False, tool_name="list_projects", tool_args={})
            if step_n == (2 if req.inject_unknown_tool else 1):
                push("planner", "plan_tool_call", "passed", "Selected get_test_counts(scope='all')")
                return AgentDecision(done=False, tool_name="get_test_counts", tool_args={"scope": "all"})
            if step_n == (3 if req.inject_unknown_tool else 2):
                push("planner", "plan_tool_call", "passed", "Selected recommend_deploy(count=5)")
                return AgentDecision(done=False, tool_name="recommend_deploy", tool_args={"count": 5})
            summary = " | ".join(str(item.get("result", item.get("error", ""))) for item in hist)
            ans = f"Completed '{task}' in {len(hist)} tool steps.\nSummary: {summary}"
            push("final", "final_answer", "passed", ans)
            return AgentDecision(done=True, final_answer=ans)

        try:
            final_output, loop_trace = tool_use_loop(text, planner, tools, max_steps=req.max_steps)
            for item in loop_trace:
                push(
                    "tools",
                    f"tool:{item.get('tool')}",
                    "blocked" if "error" in item else "passed",
                    str(item.get("result", item.get("error", ""))),
                )
            meta = {"steps_used": len(loop_trace), "status": "completed"}
        except RuntimeError as exc:
            push("planner", "safety_stop", "blocked", str(exc))
            final_output = str(exc)
            meta = {"status": "max_steps_exceeded"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    total_tokens = sum(int(t["tokens_est"]) for t in trace)
    return {
        "pattern": req.pattern,
        "result": final_output,
        "trace": trace,
        "active_nodes": active_nodes,
        "meta": meta,
        "elapsed_ms": elapsed_ms,
        "total_tokens_est": total_tokens,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "agent-orchestration-studio"}


@app.get("/api/patterns")
def list_patterns() -> dict[str, object]:
    return {"patterns": PATTERNS}


@app.post("/api/run")
def run_workflow(req: RunWorkflowRequest) -> dict[str, object]:
    return _execute_pattern(req)


@app.post("/api/compare")
def compare_patterns(input_text: str = "Evaluate AeroPulse-X production readiness and security audit") -> dict[str, object]:
    rows = []
    for p in PATTERNS:
        res = _execute_pattern(RunWorkflowRequest(pattern=p["id"], input_text=input_text))
        rows.append(
            {
                "pattern": p["id"],
                "name": p["name"],
                "category": p["category"],
                "steps": len(res["trace"]),
                "tokens_est": res["total_tokens_est"],
                "elapsed_ms": res["elapsed_ms"],
                "status": res["meta"].get("status", "completed"),
            }
        )
    return {"comparisons": rows}


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(INDEX_PATH)
