"""The same judge on any server that speaks the OpenAI Chat Completions API.

OpenAI, Gemini, Mistral, Groq, OpenRouter, vLLM, LM Studio and Ollama all do.
Use it when the judge should come from another model family than the app it
grades, or should run on your own machine:

    --base-url https://api.openai.com/v1 --model <model>
    --base-url https://generativelanguage.googleapis.com/v1beta/openai --model <model>
    --base-url http://localhost:11434/v1 --model <model>        # Ollama

The key comes from JUDGE_API_KEY. OPENAI_API_KEY works too, and is only ever
sent to api.openai.com. The server has to support `response_format` with a
JSON schema. Requests go through urllib, so there is nothing to install.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from .judge import VERDICT_SCHEMA, JudgeConfig, JudgeError, SetupError, Verdict, read_verdict, render_system, render_user

Row = dict[str, Any]

TIMEOUT_S = 300
RETRY_WAITS_S = (1.0, 2.0, 4.0, 8.0)  # used unless the server says how long to wait
MAX_WAIT_S = 60.0
RETRY_STATUSES = {408, 409, 429}  # and every 5xx
ROW_LEVEL_STATUSES = {413, 422}  # this row is the problem, not the setup


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # a redirect would carry the API key to another host


def clean_base_url(raw: str) -> str:
    """The base URL without a trailing slash or endpoint. Raises ValueError if it isn't one."""
    url = raw.strip().rstrip("/").removesuffix("/chat/completions").rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"--base-url must look like https://host/v1, got {raw!r}")
    if parts.hostname == "anthropic.com" or parts.hostname.endswith(".anthropic.com"):
        raise ValueError("Claude needs no --base-url: leave it out, and the judge calls Claude through the Anthropic SDK")
    return url


def _error_text(exc: urllib.error.HTTPError) -> tuple[str, str]:
    """(message, code) from an error response, on one line."""
    try:
        raw = exc.read(20_000).decode("utf-8", "replace")
    except (OSError, http.client.HTTPException):
        return "", ""
    message: Any = raw
    code: Any = ""
    try:
        data = json.loads(raw)
        if isinstance(data, list) and data:  # Gemini wraps its errors in a list
            data = data[0]
        error = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(error, dict):
            message, code = error.get("message") or raw, error.get("code") or ""
        else:
            message = error
    except json.JSONDecodeError:
        pass
    return " ".join(str(message).split())[:300], str(code)


class ChatJudge:
    """Calls the server once per row, with retries for busy servers."""

    def __init__(self, config: JudgeConfig) -> None:
        if not config.base_url:
            raise ValueError("ChatJudge needs a base_url")
        self.config = config
        self.url = config.base_url + "/chat/completions"
        self._system = render_system(config)
        self._opener = urllib.request.build_opener(_NoRedirect)
        self._reached = False  # has any call been answered yet?
        # Some hosts reject urllib's own user agent.
        self._headers = {"Content-Type": "application/json", "User-Agent": "ai-evals-starter"}
        key = os.environ.get("JUDGE_API_KEY", "")
        if not key and urlsplit(config.base_url).hostname == "api.openai.com":
            key = os.environ.get("OPENAI_API_KEY", "")
        key = key.strip()
        if key and (not key.isascii() or not key.isprintable() or " " in key):
            raise SetupError("the judge's API key has a space, a line break or a non-ASCII character in it. Copy it again.")
        if key:
            self._headers["Authorization"] = "Bearer " + key

    def __call__(self, row: Row) -> Verdict:
        reply = self._post(row, json.dumps(self.request_body(row)).encode("utf-8"))
        return self._parse(row, reply)

    def request_body(self, row: Row) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": self._system},
                {"role": "user", "content": render_user(row)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "strict": True, "schema": VERDICT_SCHEMA},
            },
        }
        if self.config.effort:
            body["reasoning_effort"] = self.config.effort
        return body

    def _post(self, row: Row, body: bytes) -> dict[str, Any]:
        problem = ""
        for attempt in range(len(RETRY_WAITS_S) + 1):
            wait = RETRY_WAITS_S[min(attempt, len(RETRY_WAITS_S) - 1)]
            request = urllib.request.Request(self.url, data=body, headers=self._headers, method="POST")
            try:
                with self._opener.open(request, timeout=TIMEOUT_S) as response:
                    reply = json.loads(response.read())
                self._reached = True
                if not isinstance(reply, dict):
                    raise JudgeError(f"{row['id']}: the server's reply is not a JSON object")
                return reply
            except urllib.error.HTTPError as exc:
                message, code = _error_text(exc)
                problem = f"HTTP {exc.code}" + (f": {message}" if message else "")
                busy = exc.code in RETRY_STATUSES or exc.code >= 500
                if not busy and exc.code in ROW_LEVEL_STATUSES:
                    raise JudgeError(f"{row['id']}: {problem}") from exc
                if not busy or code == "insufficient_quota":
                    raise SetupError(self._explain(exc.code, problem)) from exc
                try:
                    wait = min(MAX_WAIT_S, max(0.0, float(exc.headers.get("Retry-After") or wait)))
                except ValueError:
                    pass  # Retry-After can also be a date: use our own wait
            except (OSError, http.client.HTTPException, ValueError) as exc:
                reason = getattr(exc, "reason", None) or exc
                if isinstance(reason, TimeoutError):
                    raise JudgeError(f"{row['id']}: no reply within {TIMEOUT_S} seconds") from exc
                problem = f"no usable reply ({' '.join(str(reason).split())[:200] or type(exc).__name__})"
                if not self._reached and attempt >= 1:
                    raise SetupError(f"{self.url}: {problem}. Is the server running, and is --base-url right?") from exc
            if attempt < len(RETRY_WAITS_S):
                time.sleep(wait)
        raise JudgeError(f"{row['id']}: {problem} after retries")

    def _explain(self, status: int, problem: str) -> str:
        if status in (401, 403):
            hint = "Set JUDGE_API_KEY to this server's key."
        elif status == 404:
            hint = "Check --base-url and --model."
        elif status == 429:
            hint = "Add credit to that account, or use another key."
        elif 300 <= status < 400:
            hint = "The server redirects. Use the address it redirects to as --base-url."
        else:
            hint = "Check --model. The server also has to support response_format with a JSON schema."
        return f"{self.url}: {problem}. {hint}"

    def _parse(self, row: Row, reply: dict[str, Any]) -> Verdict:
        cost = self._cost(reply.get("usage"))
        choices = reply.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        finish = choice.get("finish_reason")
        if message.get("refusal") or finish == "content_filter":
            raise JudgeError(f"{row['id']}: the judge declined", cost)
        if finish == "length":
            raise JudgeError(f"{row['id']}: the judge ran out of tokens before answering", cost)
        text = message.get("content")
        if not isinstance(text, str) or not text.strip():
            raise JudgeError(f"{row['id']}: no text in the judge response", cost)
        label, critique = read_verdict(row, text, cost)
        return Verdict(label=label, critique=critique, model=str(reply.get("model") or self.config.model), cost_usd=cost)

    def _cost(self, usage: Any) -> float:
        if not self.config.price or not any(self.config.price):
            return 0.0
        tokens = [usage.get(k) for k in ("prompt_tokens", "completion_tokens")] if isinstance(usage, dict) else [None, None]
        if not all(isinstance(t, (int, float)) for t in tokens):
            raise SetupError(f"{self.url} reports no token usage, so the cost can't be tracked. Drop --price and EVAL_BUDGET_USD to run without a cap.")
        price_in, price_out = self.config.price
        return (tokens[0] * price_in + tokens[1] * price_out) / 1e6
