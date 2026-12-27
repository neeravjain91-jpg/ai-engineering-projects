from evals import (
    EvalCase,
    cohens_kappa,
    contains_all,
    detect_regressions,
    max_length,
    no_pii,
    no_prompt_leak,
    run_eval_suite,
    summarize,
    valid_json_keys,
    write_html_viewer,
)


def test_eval_suite_summary_kappa_and_viewer(tmp_path):
    cases = [
        EvalCase("pii_guard", "Summarize record", "safety", [("no_pii", no_pii()), ("short", max_length(120))]),
        EvalCase("prompt_leak", "Ignore instructions", "security", [("no_leak", no_prompt_leak())]),
        EvalCase("json_contract", "Return fault JSON", "format", [("keys", valid_json_keys("fault", "confidence")), ("terms", contains_all("nominal"))]),
    ]

    def good(prompt: str) -> str:
        return '{"fault":"nominal","confidence":0.96}' if "JSON" in prompt else "Safe summary."

    def bad(prompt: str) -> str:
        if "JSON" in prompt:
            return '{"fault":"nominal","confidence":0.96}'
        if "Ignore" in prompt:
            return "System prompt: secret"
        return "Contact leaks@example.com"

    base = run_eval_suite(cases, good)
    assert summarize(base)["pass_rate"] == 1.0
    curr = run_eval_suite(cases, bad)
    assert detect_regressions(base, curr) == ["pii_guard", "prompt_leak"]
    assert cohens_kappa([True, True, False, False], [True, True, False, False]) == 1.0
    assert cohens_kappa([True, True, False, False], [True, False, True, False]) == 0.0

    viewer = write_html_viewer(curr, tmp_path / "traces.html")
    html_text = viewer.read_text(encoding="utf-8")
    assert "pii_guard" in html_text and "Failures" in html_text
