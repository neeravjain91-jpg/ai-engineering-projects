"""Composable agent workflow patterns inspired by Anthropic's
"Building effective agents" (Dec 19, 2024).

Patterns implemented with pluggable callables (works offline & with any LLM SDK):
1. prompt_chain          — Sequential steps with optional gate checks
2. route                 — Classifier directs input to a specialized handler
3. parallelize           — Run independent subtasks concurrently and aggregate
4. orchestrator_workers  — Decompose task -> run worker subtasks -> synthesize
5. evaluator_optimizer   — Iterative draft -> critique -> revise loop
6. tool_use_loop         — Bounded dynamic tool-calling loop with max_steps safety
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable


ToolFunc = Callable[[dict], str]


def prompt_chain(
    initial_input: str,
    steps: list[Callable[[str], str]],
    gate: Callable[[int, str], bool] | None = None,
) -> str:
    current = initial_input
    for idx, step in enumerate(steps):
        current = step(current)
        if gate is not None and not gate(idx, current):
            raise ValueError(f"Chain gate failed at step {idx}")
    return current


def route(
    user_input: str,
    classifier: Callable[[str], str],
    routes: dict[str, Callable[[str], str]],
    default_route: str,
) -> tuple[str, str]:
    label = classifier(user_input).strip().lower()
    chosen = label if label in routes else default_route
    return chosen, routes[chosen](user_input)


def parallelize(
    items: list[str],
    worker: Callable[[str], str],
    aggregator: Callable[[list[str]], str],
    max_workers: int = 4,
) -> str:
    if not items:
        return aggregator([])
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as pool:
        results = list(pool.map(worker, items))
    return aggregator(results)


def orchestrator_workers(
    task: str,
    orchestrator: Callable[[str], list[str]],
    worker: Callable[[str], str],
    synthesizer: Callable[[str, list[tuple[str, str]]], str],
) -> str:
    subtasks = orchestrator(task)
    outputs = [(sub, worker(sub)) for sub in subtasks]
    return synthesizer(task, outputs)


@dataclass
class OptimizationResult:
    final_output: str
    iterations: int
    accepted: bool
    history: list[tuple[str, str]]


def evaluator_optimizer(
    task: str,
    generator: Callable[[str, str | None], str],
    evaluator: Callable[[str, str], tuple[bool, str]],
    max_iterations: int = 3,
) -> OptimizationResult:
    feedback: str | None = None
    history: list[tuple[str, str]] = []
    draft = ""
    for i in range(1, max_iterations + 1):
        draft = generator(task, feedback)
        passed, critique = evaluator(task, draft)
        history.append((draft, critique))
        if passed:
            return OptimizationResult(
                final_output=draft, iterations=i, accepted=True, history=history
            )
        feedback = critique
    return OptimizationResult(
        final_output=draft, iterations=max_iterations, accepted=False, history=history
    )


@dataclass
class AgentDecision:
    done: bool
    tool_name: str | None = None
    tool_args: dict | None = None
    final_answer: str | None = None


def tool_use_loop(
    task: str,
    planner: Callable[[str, list[dict]], AgentDecision],
    tools: dict[str, ToolFunc],
    max_steps: int = 5,
) -> tuple[str, list[dict]]:
    trace: list[dict] = []
    for _ in range(max_steps):
        decision = planner(task, trace)
        if decision.done:
            return decision.final_answer or "", trace
        if decision.tool_name not in tools:
            trace.append(
                {
                    "tool": decision.tool_name,
                    "args": decision.tool_args,
                    "error": f"Unknown tool: {decision.tool_name}",
                }
            )
            continue
        output = tools[decision.tool_name](decision.tool_args or {})
        trace.append(
            {"tool": decision.tool_name, "args": decision.tool_args or {}, "result": output}
        )
    raise RuntimeError(f"Agent exceeded max_steps={max_steps}")


if __name__ == "__main__":
    summary = orchestrator_workers(
        task="Evaluate AeroPulse-X readiness",
        orchestrator=lambda t: ["benchmarks", "tests", "deployment"],
        worker=lambda s: {
            "benchmarks": "NASA ACES AUROC 0.960; synthetic accuracy 99.81%",
            "tests": "308 passed, 0 failed",
            "deployment": "Live FastAPI + Next.js on Vercel",
        }[s],
        synthesizer=lambda t, outs: f"{t}:\n" + "\n".join(f"- {k}: {v}" for k, v in outs),
    )
    print(summary)
