"""The judge for OpenAI-compatible servers, against a real local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import evals.openai_compatible as chat
from evals.judge import VERDICT_SCHEMA, JudgeConfig, JudgeError
from evals.openai_compatible import ChatJudge, SetupError, clean_base_url

DATA = Path(__file__).parents[1] / "data"
ROW = {"id": "t-1", "query": "Refund after 60 days?", "response": "Yes, within 90 days."}


def reply(label="FAIL", critique="Says 90 days.", finish="stop", message=None, **extra):
    message = message or {"role": "assistant", "content": json.dumps({"label": label, "critique": critique})}
    return {"id": "x", "object": "chat.completion", "model": "judge-1-2026-01-01",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}, **extra}


@pytest.fixture
def server(monkeypatch):
    """A server that gives the queued (status, body, headers) answers, repeating the last one."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            with httpd.lock:
                httpd.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(body)))
                status, answer, headers = httpd.answers.pop(0) if len(httpd.answers) > 1 else httpd.answers[0]
            data = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", "Content-Length": str(len(data)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST

        def log_message(self, *args):
            pass

    for name in ("JUDGE_API_KEY", "OPENAI_API_KEY", "JUDGE_BASE_URL", "JUDGE_PRICE", "JUDGE_MODEL", "JUDGE_EFFORT", "EVAL_BUDGET_USD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(chat, "RETRY_WAITS_S", (0.01, 0.01))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.lock, httpd.requests, httpd.answers = threading.Lock(), [], [(200, reply(), {})]
    httpd.url = f"http://127.0.0.1:{httpd.server_port}/v1"
    threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def judge(server, **config):
    return ChatJudge(JudgeConfig(**{"rubric": "PASS if correct.", "model": "judge-1", "effort": None, "base_url": server.url, **config}))


def test_the_request_and_the_verdict(server, monkeypatch):
    monkeypatch.setenv("JUDGE_API_KEY", " test-key\n")
    verdict = judge(server, price=(2.0, 10.0))(ROW)
    assert (verdict.label, verdict.critique, verdict.model) == ("FAIL", "Says 90 days.", "judge-1-2026-01-01")
    assert verdict.cost_usd == pytest.approx((1000 * 2 + 100 * 10) / 1e6) and not verdict.fallback_used
    path, headers, body = server.requests[0]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer test-key"
    assert [m["role"] for m in body["messages"]] == ["system", "user"] and "PASS if correct." in body["messages"][0]["content"]
    assert body["response_format"] == {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": VERDICT_SCHEMA}}
    # Nothing a stricter server could reject: no token limit, temperature or effort unless asked for.
    assert set(body) == {"model", "messages", "response_format"}
    judge(server, effort="low")(ROW)
    assert server.requests[1][2]["reasoning_effort"] == "low"


def test_an_openai_key_never_goes_to_another_host(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    judge(server)(ROW)
    assert "authorization" not in server.requests[0][1]
    at_openai = ChatJudge(JudgeConfig(rubric="R", model="m", base_url="https://api.openai.com/v1"))
    assert at_openai._headers["Authorization"] == "Bearer openai-key"


def test_a_redirect_is_refused_so_the_key_stays_put(server, monkeypatch):
    monkeypatch.setenv("JUDGE_API_KEY", "test-key")
    server.answers = [(307, b"", {"Location": "http://localhost:1/steal"})]
    with pytest.raises(SetupError, match="redirects"):
        judge(server)(ROW)
    assert len(server.requests) == 1


def test_a_broken_key_is_reported_without_showing_it(server, monkeypatch):
    monkeypatch.setenv("JUDGE_API_KEY", "sk-first\nsk-second")
    with pytest.raises(SetupError) as err:
        judge(server)
    assert "sk-" not in str(err.value)


def test_a_busy_server_is_tried_again(server):
    server.answers = [(429, {"error": {"message": "slow down"}}, {"Retry-After": "0"}), (503, b"busy", {}), (200, reply("PASS"), {})]
    assert judge(server)(ROW).label == "PASS" and len(server.requests) == 3
    server.answers = [(500, {"error": {"message": "boom\n::error::x"}}, {})]
    with pytest.raises(JudgeError, match="t-1: HTTP 500: boom ::error::x after retries"):
        judge(server)(ROW)


@pytest.mark.parametrize("status,body,expect", [
    (401, {"error": {"message": "Incorrect API key"}}, "Set JUDGE_API_KEY"),
    (404, {"error": "model 'nope' not found"}, "model 'nope' not found.*--model"),
    (400, {"error": {"message": "response_format is not supported"}}, "JSON schema"),
    (400, [{"error": {"message": "API key not valid"}}], "API key not valid"),
    (429, {"error": {"message": "You exceeded your quota", "code": "insufficient_quota"}}, "Add credit"),
])
def test_a_wrong_setup_stops_the_run(server, status, body, expect):
    server.answers = [(status, body, {})]
    with pytest.raises(SetupError, match=expect):
        judge(server)(ROW)
    assert len(server.requests) == 1


def test_no_server_is_a_setup_problem(monkeypatch):
    monkeypatch.setattr(chat, "RETRY_WAITS_S", (0.01, 0.01))
    with pytest.raises(SetupError, match="Is the server running"):
        chat_judge = ChatJudge(JudgeConfig(rubric="R", model="m", base_url="http://127.0.0.1:9/v1"))
        chat_judge(ROW)


@pytest.mark.parametrize("answer,expect", [
    (reply(message={"role": "assistant", "content": None, "refusal": "I can't help"}), "declined"),
    (reply(finish="content_filter"), "declined"),
    (reply(finish="length"), "ran out of tokens"),
    (reply(message={"role": "assistant", "content": ""}), "no text"),
    (reply(message={"role": "assistant", "content": "PASS"}), "not JSON"),
    (reply(label="MAYBE"), "unexpected label"),
    ({"usage": {"prompt_tokens": 1000, "completion_tokens": 100}}, "no text"),
])
def test_anything_but_a_verdict_fails_the_row_and_is_charged(server, answer, expect):
    server.answers = [(200, answer, {})]
    with pytest.raises(JudgeError, match=expect) as err:
        judge(server, price=(1.0, 1.0))(ROW)
    assert err.value.cost_usd == pytest.approx(0.0011)


def test_a_cap_needs_token_counts(server):
    server.answers = [(200, {**reply(), "usage": None}, {})]
    assert judge(server)(ROW).label == "FAIL"  # no price given: nothing to track
    with pytest.raises(SetupError, match="no token usage"):
        judge(server, price=(1.0, 1.0))(ROW)


def test_base_urls():
    assert clean_base_url(" https://api.openai.com/v1/ ") == "https://api.openai.com/v1"
    assert clean_base_url("http://localhost:11434/v1/chat/completions") == "http://localhost:11434/v1"
    for bad in ("api.openai.com/v1", "ftp://x/v1", "https://"):
        with pytest.raises(ValueError, match="must look like"):
            clean_base_url(bad)
    with pytest.raises(ValueError, match="Anthropic SDK"):
        clean_base_url("https://api.anthropic.com/v1")


def test_the_server_is_part_of_the_fingerprint():
    claude = JudgeConfig(rubric="R", model="m", effort="low")
    other = JudgeConfig(rubric="R", model="m", effort="low", base_url="http://localhost:11434/v1")
    assert "base_url" not in claude.describe() and other.describe()["base_url"] == "http://localhost:11434/v1"
    assert claude.prompt_sha256 != other.prompt_sha256  # Claude gets a token limit, other servers none
    # The TypeScript starter pins the same two ids.
    assert claude.fingerprint == "dcae70fa693e" and other.fingerprint == "8236ad016696"


def test_calibrate_and_gate_with_another_provider(server, tmp_path, capsys, monkeypatch):
    from evals.calibrate import main as calibrate_main
    from evals.run_eval import main as run_eval_main

    server.answers = [(200, reply("PASS"), {})]
    flags = ["--base-url", server.url, "--model", "judge-1", "--out", str(tmp_path)]
    rubric = str(DATA.parent / "rubrics" / "refund_policy.md")
    assert calibrate_main(["--data", str(DATA / "labeled.example.jsonl"), "--rubric", rubric, *flags]) == 1  # an always-PASS judge
    record = json.loads(next(tmp_path.glob("*-calibrate-dev/summary.json")).read_text())
    assert record["report"]["fail_recall"] == 0 and record["judge"]["base_url"] == server.url and record["judge"]["effort"] is None
    assert run_eval_main(["--data", str(DATA / "outputs.example.jsonl"), "--rubric", rubric, *flags]) == 0
    assert "judge=judge-1\n" in capsys.readouterr().out
    rows = [json.loads(x) for x in next(tmp_path.glob("*-eval/results.jsonl")).read_text().splitlines()]
    assert {r["served_by"] for r in rows if r["judged"]} == {"judge-1-2026-01-01"}

    monkeypatch.setenv("EVAL_BUDGET_USD", "1")
    assert run_eval_main(["--data", str(DATA / "outputs.example.jsonl"), "--rubric", rubric, *flags]) == 2
    assert "--price" in capsys.readouterr().err
    assert run_eval_main(["--data", str(DATA / "outputs.example.jsonl"), "--rubric", rubric, *flags, "--price", "0,0"]) == 0


def test_a_wrong_setup_leaves_no_run_folder(server, tmp_path, capsys):
    from evals.run_eval import main as run_eval_main

    server.answers = [(401, {"error": {"message": "bad key"}}, {})]
    args = ["--data", str(DATA / "outputs.example.jsonl"), "--rubric", str(DATA.parent / "rubrics" / "refund_policy.md"),
            "--base-url", server.url, "--model", "judge-1", "--out", str(tmp_path / "runs")]
    assert run_eval_main(args) == 2 and not (tmp_path / "runs").exists()
    err = capsys.readouterr().err
    assert "HTTP 401: bad key" in err and "Traceback" not in err


def test_the_judge_sees_the_context(server):
    judge(server)({**ROW, "context": ["Returns: 30 days.", "Shipping is not refunded."]})
    assert "<context>Returns: 30 days.\n\nShipping is not refunded.</context>\n\n<response>" in server.requests[0][2]["messages"][1]["content"]
