import pytest
from workflows import (
    AgentDecision,
    evaluator_optimizer,
    orchestrator_workers,
    parallelize,
    prompt_chain,
    route,
    tool_use_loop,
)


def test_prompt_chain_and_gate():
    out = prompt_chain("hello", [str.strip, str.upper, lambda s: f"[{s}]"])
    assert out == "[HELLO]"
    with pytest.raises(ValueError):
        prompt_chain("a", [lambda s: s], gate=lambda i, s: len(s) > 5)


def test_route_parallelize_and_orchestrator():
    chosen, out = route(
        "calculate 2+2",
        classifier=lambda q: "math" if "calculate" in q else "general",
        routes={"math": lambda q: "4", "general": lambda q: "hi"},
        default_route="general",
    )
    assert chosen == "math" and out == "4"

    par = parallelize(["a", "b", "c"], lambda s: s.upper(), lambda xs: "-".join(xs))
    assert par == "A-B-C"

    orch = orchestrator_workers(
        "audit",
        orchestrator=lambda t: ["tests", "docs"],
        worker=lambda s: f"{s}:ok",
        synthesizer=lambda t, outs: ",".join(v for _, v in outs),
    )
    assert orch == "tests:ok,docs:ok"


def test_evaluator_optimizer_converges():
    res = evaluator_optimizer(
        "summarize",
        generator=lambda t, fb: "v1 draft" if fb is None else "v2 draft with 99.8%",
        evaluator=lambda t, d: ("%" in d, "include percentage"),
        max_iterations=3,
    )
    assert res.accepted is True and res.iterations == 2


def test_tool_use_loop():
    def planner(task: str, trace: list[dict]) -> AgentDecision:
        if not trace:
            return AgentDecision(done=False, tool_name="add", tool_args={"a": 3, "b": 4})
        return AgentDecision(done=True, final_answer=f"sum={trace[-1]['result']}")

    ans, trace = tool_use_loop("add 3 and 4", planner=planner, tools={"add": lambda a: str(a["a"] + a["b"])})
    assert ans == "sum=7" and len(trace) == 1
