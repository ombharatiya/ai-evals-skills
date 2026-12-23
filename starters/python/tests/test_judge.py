from types import SimpleNamespace

import pytest

from evals.judge import ClaudeJudge, JudgeConfig, JudgeError, estimate_cost, pick_few_shots, render_system
from tests.fakes import StubClient, message, verdict_json

ROW = {"id": "t-1", "query": "Refund after 60 days?", "response": "Yes, within 90 days."}


def judge_with(response, **config):
    client = StubClient(response)
    return ClaudeJudge(JudgeConfig(rubric="PASS if correct.", **config), client=client), client


def test_request_shape_pins_the_judge():
    judge, client = judge_with(message(verdict_json("FAIL", "Says 90 days.")))
    verdict = judge(ROW)
    assert verdict.label == "FAIL" and verdict.critique == "Says 90 days."
    req = client.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["output_config"]["effort"] == "medium"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert req["fallbacks"] == "default"
    assert "temperature" not in req and "top_p" not in req and "thinking" not in req
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Refund after 60 days?" in req["messages"][0]["content"]


def test_unusable_answers_raise_and_still_carry_their_cost():
    for response in (message(None, stop_reason="refusal"), message(None, stop_reason="max_tokens"),
                     message("not json"), message(verdict_json("MAYBE")), message("[1, 2]"), message("null")):
        judge, _ = judge_with(response)
        with pytest.raises(JudgeError) as exc:
            judge(ROW)
        assert exc.value.cost_usd > 0


def test_fallback_verdict_is_flagged_and_priced_per_call():
    iterations = [
        SimpleNamespace(type="message", model=None, input_tokens=1000, output_tokens=0,
                        cache_creation_input_tokens=0, cache_read_input_tokens=0),
        SimpleNamespace(type="fallback_message", model="claude-opus-4-8", input_tokens=1000, output_tokens=400,
                        cache_creation_input_tokens=0, cache_read_input_tokens=0),
    ]
    judge, _ = judge_with(message(verdict_json("PASS"), model="claude-opus-4-8", iterations=iterations))
    verdict = judge(ROW)
    assert verdict.fallback_used and verdict.model == "claude-opus-4-8"
    # First call at Opus 5.5 input price, the rescue at Opus 4.8 prices.
    assert verdict.cost_usd == pytest.approx((1000 * 4) / 1e6 + (1000 * 5 + 400 * 25) / 1e6)


def test_cost_uses_the_price_table_and_charges_unknown_models_at_the_top_rate():
    usage = SimpleNamespace(input_tokens=1000, output_tokens=400, cache_creation_input_tokens=0,
                            cache_read_input_tokens=1000, iterations=None)
    assert estimate_cost("claude-opus-5-5", usage) == pytest.approx((1000 * 4 + 1000 * 0.20 + 400 * 20) / 1e6)
    assert estimate_cost("some-new-model", usage) > estimate_cost("claude-opus-5-5", usage)


def test_few_shots_are_balanced_and_prefer_critiques():
    train = [
        {"id": "p1", "query": "q", "response": "r", "label": "PASS"},
        {"id": "p2", "query": "q", "response": "r", "label": "PASS", "critique": "fine"},
        {"id": "f1", "query": "q", "response": "r", "label": "FAIL", "critique": "wrong window"},
        {"id": "f2", "query": "q", "response": "r", "label": "FAIL"},
    ]
    picked = pick_few_shots(train, n=3)
    assert [r["id"] for r in picked] == ["f1", "p2", "f2"]
    system = render_system(JudgeConfig(rubric="R", few_shots=picked))
    assert "<explanation>wrong window</explanation>" in system and system.count("<example>") == 3


def test_fingerprint_changes_with_any_prompt_change():
    shot = {"id": "f1", "query": "q", "response": "r", "label": "FAIL", "critique": "old"}
    a = JudgeConfig(rubric="R", few_shots=[shot]).describe()
    b = JudgeConfig(rubric="R", few_shots=[{**shot, "critique": "new"}]).describe()
    c = JudgeConfig(rubric="R2", few_shots=[shot]).describe()
    assert a["few_shot_ids"] == b["few_shot_ids"]  # same ids...
    assert a["prompt_sha256"] != b["prompt_sha256"] != c["prompt_sha256"]  # ...different prompt
    assert JudgeConfig(rubric="R", few_shots=[shot]).describe() == a


def test_fingerprint_matches_the_typescript_starter():
    # Same canonical JSON in both languages; the TypeScript test checks the same value.
    shot = {"id": "f1", "query": "q", "response": "r", "label": "FAIL", "critique": "naïve x"}
    assert JudgeConfig(rubric="R", few_shots=[shot]).describe()["prompt_sha256"] == (
        "7837062c1b9d6ee52eb994de04b29ecc8a25eb5ab6e1e8e902e4cc12fdac4189"
    )


def test_a_windows_rubric_fingerprints_the_same_as_the_typescript_starter(tmp_path):
    # A byte-order mark and CRLF endings are dropped on read in both languages;
    # the TypeScript test pins the same values.
    from evals.data import read_text

    path = tmp_path / "rubric.md"
    path.write_bytes(b"\xef\xbb\xbfR\r\n")
    rubric = read_text(path)
    assert rubric == "R\n"
    shot = {"id": "f1", "query": "q", "response": "r", "label": "FAIL", "critique": "naïve x"}
    described = JudgeConfig(rubric=rubric, few_shots=[shot]).describe()
    assert described["prompt_sha256"] == "7837062c1b9d6ee52eb994de04b29ecc8a25eb5ab6e1e8e902e4cc12fdac4189"
    assert described["rubric_sha256"] == "13b30eab8afdfab285103004686b2e6140ce53aa45a4f917341c740dfdb6e956"


def test_without_an_iteration_breakdown_the_served_model_is_priced():
    usage = SimpleNamespace(input_tokens=1000, output_tokens=400, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0, iterations=None)
    assert estimate_cost("claude-opus-5-5", usage, "claude-opus-4-8") == pytest.approx((1000 * 5 + 400 * 25) / 1e6)


def test_only_a_finished_answer_counts():
    # schema_enforcement_failed arrives with HTTP 200 and text that may look like a verdict.
    for reason in ("schema_enforcement_failed", "pause_turn", "model_context_window_exceeded"):
        judge = ClaudeJudge(JudgeConfig(rubric="R"), client=StubClient(message(stop_reason=reason)))
        with pytest.raises(JudgeError, match=reason) as err:
            judge({"id": "a", "query": "q", "response": "r"})
        assert err.value.cost_usd > 0


def test_your_own_price_covers_a_model_without_one():
    config = JudgeConfig(rubric="R", model="claude-new")
    assert not config.price_known
    config.price = (1.0, 2.0)
    assert config.price_known
    judge = ClaudeJudge(config, client=StubClient(message(model="claude-new")))
    assert judge({"id": "a", "query": "q", "response": "r"}).cost_usd == pytest.approx((1000 * 1 + 400 * 2) / 1e6)


def test_context_reaches_the_judge_only_when_a_row_has_it():
    from evals.judge import render_user

    row = {"id": "a", "query": "q", "response": "r"}
    assert render_user(row) == "Grade this response.\n\n<query>q</query>\n\n<response>r</response>"
    assert render_user({**row, "context": ["p1", "p2"]}) == (
        "Grade this response.\n\n<query>q</query>\n\n<context>p1\n\np2</context>\n\n<response>r</response>")
    shot = {**row, "label": "FAIL", "context": "p1"}
    assert "<query>q</query>\n<context>p1</context>\n<response>r</response>" in render_system(JudgeConfig(rubric="R", few_shots=[shot]))


def test_an_empty_variable_counts_as_unset():
    # GitHub Actions passes a variable that isn't configured as an empty string.
    import os
    import subprocess
    import sys

    env = {**os.environ, "JUDGE_MODEL": "", "JUDGE_EFFORT": ""}
    code = "from evals.judge import DEFAULT_MODEL, DEFAULT_EFFORT; print(DEFAULT_MODEL, DEFAULT_EFFORT)"
    assert subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout.split() == ["claude-opus-5-5", "medium"]


def test_only_the_claude_judge_needs_the_sdk(tmp_path):
    import json
    import os
    import subprocess
    import sys

    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps({"id": "a", "query": "q", "response": "r"}) + "\n")
    rubric = tmp_path / "rubric.md"
    rubric.write_text("R")
    (tmp_path / "no_sdk.py").write_text(
        "import sys\n"
        "sys.modules['anthropic'] = None  # import anthropic now raises ModuleNotFoundError\n"
        "from evals.run_eval import main\n"
        "sys.exit(main(sys.argv[1:]))\n")

    def run(*args):
        cmd = [sys.executable, str(tmp_path / "no_sdk.py"), "--data", str(data), "--out", str(tmp_path / "runs"), *args]
        return subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    assert run("--checks-only").returncode == 0
    done = run("--rubric", str(rubric))
    assert done.returncode == 2 and "pip install" in done.stderr and "Traceback" not in done.stderr
