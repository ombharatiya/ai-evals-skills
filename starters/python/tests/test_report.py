import json

from evals.report import code, markdown
from evals.run_eval import main as run_eval_main

REPORT = """<!-- ai-evals -->
### Evals: BLOCK

| Metric | Baseline | Candidate | Difference | 95% CI | N | Band |
|---|---|---|---|---|---|---|
| Pass-all rate | 1.000 | 0.750 | -0.250 | [-0.699, +0.274] | 4 | hold |
| Regression set | | 0/1 | | | 1 | block |

Verdict: **BLOCK**. A row of the regression set fails, and that blocks a release whatever the average says.

Problems:
- 1 ids have no scored row in the baseline and weren't compared: `x \\|@y`

<details open>
<summary>Regression set, fails: 1</summary>

| Id | Why |
|---|---|
| `m` | `must_include: missing: 30 days` |

</details>

Judge: `claude-opus-5-5`, effort `medium`, rubric `abcdef12`; dataset `o.jsonl` @ `99999999`; about $0.12. [How to read this](https://www.aievals.co/learn/production/release-gates)
"""


def row(id, passed=True, **extra):
    return {"id": id, "must_pass": False, "passed": passed, "check_failures": [], "critique": None, "error": None, **extra}


def summary(**extra):
    return {"verdict": "block", "judge": {"model": "claude-opus-5-5", "effort": "medium", "rubric_sha256": "abcdef1234"},
            "pass_rate": 0.75, "pass_rate_ci": [0.3, 0.95], "scored": 4, "must_pass_failures": [], "problems": [], "notes": [],
            "dataset": {"path": "o.jsonl", "sha256": "9" * 64}, "estimated_cost_usd": 0.12,
            "windows": {"indifference": 0.01, "minor_regression": 0.02}, **extra}


def test_the_report_matches_the_typescript_starter():
    vs = {"n": 4, "baseline_rate": 1.0, "candidate_rate": 0.75, "delta": -0.25, "ci": [-0.699, 0.274], "band": "hold"}
    results = [row("a"), row("b"), row("c"), row("m", False, must_pass=True, check_failures=["must_include: missing: 30 days"]), row("x |@y")]
    s = summary(vs_baseline=vs, must_pass_failures=["m"],
                problems=["1 ids have no scored row in the baseline and weren't compared: x |@y"])
    assert markdown(s, results, {"a": True, "b": True, "c": True, "m": True}) == REPORT


def test_text_from_the_data_stays_in_a_code_span():
    assert code("a `b` | c\n\n# @team") == "`a 'b' \\| c # @team`"
    assert code("x" * 300) == "`" + "x" * 197 + "...`"
    assert code("") == ""
    hostile = "`</details><script>x</script> @everyone [x](http://evil)"
    text = markdown(summary(verdict="investigate", vs_baseline={"n": 4, "baseline_rate": 1.0, "candidate_rate": 0.75, "delta": -0.25,
                                                                "ci": [-0.4, -0.1], "band": "investigate"}),
                    [row(hostile, False, critique=hostile)], {hostile: True})
    line = next(x for x in text.splitlines() if "script" in x)
    assert line == f"| {code(hostile, 80)} | {code(hostile)} |" and line.count("`") == 4


def test_each_verdict_says_what_to_do():
    def text(verdict, ci=(0, 0), **extra):
        vs = {"n": 4, "baseline_rate": 1.0, "candidate_rate": 0.75, "delta": -0.25, "ci": ci, "band": verdict}
        return markdown(summary(verdict=verdict, vs_baseline=vs, notes=["a note"], **extra), [], {})
    assert "whole interval is above zero" in text("ship", (0.01, 0.1))
    assert "inside the 1-point indifference window" in text("ship", (-0.01, 0.01))
    assert "can't tell the change from no change" in text("hold") and "Note: a note." in text("hold")
    assert "written reason" in text("investigate") and "a note" not in text("investigate")
    assert "worse, by more than the 2-point" in text("block")
    assert "can't be trusted" in text("invalid")


def test_the_report_reaches_the_job_summary(tmp_path, monkeypatch):
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"id": "a", "query": "q", "response": "no", "must_include": "yes", "must_pass": True}) + "\n")
    page = tmp_path / "page.md"
    page.write_text("earlier step\n")
    for name, value in {"GITHUB_STEP_SUMMARY": str(page), "GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "7"}.items():
        monkeypatch.setenv(name, value)
    assert run_eval_main(["--data", str(data), "--checks-only", "--out", str(tmp_path / "runs")]) == 1
    report = next((tmp_path / "runs").glob("*-eval/report.md")).read_text()
    assert page.read_text() == "earlier step\n" + report
    assert "### Evals, code checks only: BLOCK" in report and "| Regression set | | 0/1 | | | 1 | block |" in report
    assert "No judge; dataset" in report and "(https://github.com/o/r/actions/runs/7). [How to read this]" in report
