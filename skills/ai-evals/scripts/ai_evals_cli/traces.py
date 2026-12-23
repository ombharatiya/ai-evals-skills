"""Read traces from whatever you exported and give every row the same shape.

Reads JSON Lines, JSON, CSV and TSV files, or a folder of them. Finds the
question, the answer and the conversation in plain rows, chat `messages`
(OpenAI, Anthropic, Gemini and LangChain shapes), and exports from LangSmith,
Langfuse, Braintrust, Phoenix, promptfoo, DeepEval, Ragas and OpenTelemetry.
When the guess is wrong, name the fields: --query-field, --response-field and
--id-field take dotted paths such as `inputs.question`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Record = Dict[str, Any]

JSON_SPACE = " \t\r\n"
DATA_SUFFIXES = (".jsonl", ".ndjson", ".json", ".csv", ".tsv")

# A span id comes before a trace id: many spans share one trace.
ID_FIELDS = ("id", "context.span_id", "span_id", "spanId", "trace_id", "traceId", "context.trace_id", "run_id", "runId",
             "request_id", "requestId", "uuid", "example_id")
QUERY_FIELDS = ("query", "question", "user_message", "user_input", "userInput", "user_query", "attributes.input.value",
                "input", "inputs", "prompt", "user", "instruction", "vars", "request")
RESPONSE_FIELDS = ("response", "answer", "actual_output", "actualOutput", "assistant_message", "assistant_text",
                   "attributes.output.value", "output", "outputs", "completion", "model_output", "generated_answer",
                   "generation", "generated", "prediction", "reply", "assistant", "result")
# Where a chat history can live, and where the reply to it can live.
HISTORY_FIELDS = ("messages", "input.messages", "inputs.messages", "request.messages", "request.body.messages", "body.messages",
                  "attributes.gen_ai.input.messages", "attributes.llm.input_messages", "attributes.input.value",
                  "input", "inputs", "prompt", "user_input", "conversation", "conversations", "contents", "turns", "chat", "history")
REPLY_FIELDS = ("attributes.gen_ai.output.messages", "attributes.llm.output_messages", "outputs.messages", "output.messages",
                "choices", "output.choices", "outputs.choices", "response.choices", "response.body.choices", "output", "outputs",
                "response", "completion", "attributes.output.value")
# Keys worth trying, in order, when a value is an object rather than text.
ANSWER_KEYS = ("text", "content", "answer", "output", "response", "result", "assistant_text", "generation", "completion",
               "value", "message")
QUESTION_KEYS = ("question", "query", "user_message", "user_input", "input", "text", "content", "prompt", "value", "message")
# Names that can mean something else, a person's name for example. A clearer name in the same file wins.
VAGUE = {"user", "request", "message", "result", "assistant", "reply"}
# Columns such as customer_message, "Bot reply" and final_answer: the last word says what it is, an earlier one whose.
ASKERS = {"customer", "user", "client", "human", "visitor", "caller", "guest", "member", "patient", "student", "employee"}
ANSWERERS = {"bot", "chatbot", "assistant", "agent", "ai", "model", "llm", "gpt", "copilot"}
SAID = {"message", "msg", "text", "content", "utterance", "body"}
QUESTIONS = {"question", "query", "prompt", "input", "request"}
ANSWERS = {"answer", "response", "reply", "completion", "output"}
NOT_SAID = {"expected", "reference", "ideal", "gold", "golden", "correct", "target", "system", "template", "previous", "example", "feedback", "tool", "function"}
# An "Email ID" or a customer_id says who someone is, not which row this is.
PEOPLE = ASKERS | {"email", "mail", "phone", "account", "person"}
# Fields the starters read, kept when a row is converted.
STARTER_FIELDS = ("label", "critique", "must_include", "must_not_include", "must_call", "must_not_call", "max_words", "must_pass",
                  "provisional", "labels", "annotator")
# What the answer had to be based on. The starters' judge sees it as `context`.
CONTEXT_FIELDS = tuple(where + name for name in ("context", "contexts", "retrieved_contexts", "retrieval_context", "retrieved_context", "retrieved_documents",
                                                 "source_documents", "documents", "docs", "passages", "chunks", "sources")
                       for where in ("", "inputs.", "input.", "outputs.", "output.", "vars.", "metadata."))
ROLES = {"human": "user", "ai": "assistant", "model": "assistant", "bot": "assistant", "function": "tool", "developer": "system",
         "aimessage": "assistant", "humanmessage": "user", "systemmessage": "system", "toolmessage": "tool",
         "aimessagechunk": "assistant", "gpt": "assistant"}
KNOWN_ROLES = {"user", "assistant", "system", "tool"}
# Items in an OpenAI Responses `output` list that carry no role.
BARE_ITEMS = {"function_call", "function_call_output", "reasoning"}

PASS_WORDS = {"pass", "passed", "true", "yes", "y", "t", "1", "1.0", "correct", "good", "ok", "success", "accept", "accepted"}
FAIL_WORDS = {"fail", "failed", "false", "no", "n", "f", "0", "0.0", "incorrect", "bad", "failure", "reject", "rejected", "wrong"}
NO_VERDICT = {"unsure", "unknown", "n/a", "na", "nan", "none", "null", "skip", "skipped", "error", "abstain", "not_attempted",
              "not attempted", "invalid", "-", "?"}
HUMAN_FIELDS = ("human", "human_label", "human_verdict", "label", "gold", "expected_label", "pass_fail", "annotation")
JUDGE_FIELDS = ("judge", "judge_label", "judge_verdict", "verdict", "passed", "pass", "success", "prediction", "predicted",
                "decision", "is_correct", "grade", "result", "outcome", "score", "label", "pass_fail")


class InputError(ValueError):
    """Something about the user's file or flags. The message says what to do."""


def plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def shorten(items: Iterable[str], limit: int = 3) -> str:
    items = list(items)
    return ", ".join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


# --- reading files -------------------------------------------------------


def read_text(path: Path) -> str:
    """UTF-8 text with any byte-order mark dropped and line endings normalized."""
    try:
        raw = path.read_bytes()
    except IsADirectoryError:
        raise InputError(f"{path} is a folder") from None
    except OSError as exc:
        raise InputError(f"can't read {path}: {exc.strerror or exc}") from None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            text = raw.decode("utf-16")
        elif raw[:4] == b"PAR1":
            raise InputError(f"{path} is a Parquet file; export it as CSV or JSON Lines first") from None
        else:
            text = raw.decode("cp1252", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _records_in(value: Any) -> Optional[List[Any]]:
    """The list of rows inside a JSON document, wherever the exporter put it."""
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("resourceSpans"), list):
        return _otlp_spans(value)
    for key in ("traces", "results", "rows", "examples", "runs", "items", "records", "observations", "spans", "events",
                "conversations", "data", "tests", "logs"):
        inner = value.get(key)
        if isinstance(inner, list) and inner:
            return inner
        if isinstance(inner, dict):  # promptfoo: {"results": {"results": [...]}}
            nested = _records_in(inner)
            if nested:
                return nested
    return None


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if "arrayValue" in value:
        return [_otlp_value(v) for v in (value["arrayValue"] or {}).get("values", [])]
    if "kvlistValue" in value:
        return {kv.get("key"): _otlp_value(kv.get("value")) for kv in (value["kvlistValue"] or {}).get("values", [])}
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            return value[key]
    return value


def _otlp_spans(doc: Record) -> List[Record]:
    spans = []
    for resource in doc["resourceSpans"]:
        for scope in resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []:
            for span in scope.get("spans", []):
                flat = {k: v for k, v in span.items() if k != "attributes"}
                flat["attributes"] = {a.get("key"): _otlp_value(a.get("value")) for a in span.get("attributes") or []}
                spans.append(flat)
    return spans


def read_records(source: str) -> List[Record]:
    """Every row in a file, or in all the data files of a folder."""
    path = Path(source).expanduser()
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in DATA_SUFFIXES and p.is_file())
        if not files:
            raise InputError(f"{source}: no .jsonl, .json, .csv or .tsv files in this folder")
        return [row for f in files for row in _read_file(f)]
    if not path.exists():
        raise InputError(f"{source}: no such file")
    return _read_file(path)


def _read_file(path: Path) -> List[Record]:
    text = read_text(path)
    if not text.strip():
        raise InputError(f"{path}: the file is empty")
    if path.suffix.lower() in (".csv", ".tsv"):
        rows: List[Any] = _read_table(path, text)
    else:
        rows = _read_json(path, text)
    rows = [{"messages": r} if isinstance(r, list) and _message_list(r) else r for r in rows]
    bad = next((i for i, row in enumerate(rows, start=1) if not isinstance(row, dict)), None)
    if bad is not None:
        raise InputError(f"{path}: row {bad} is {type(rows[bad - 1]).__name__}, not an object with fields")
    if not rows:
        raise InputError(f"{path}: no rows")
    return rows


def _read_table(path: Path, text: str) -> List[Record]:
    limit = 2 ** 31 - 1
    csv.field_size_limit(limit)
    first = text.split("\n", 1)[0]
    delimiter = "\t" if path.suffix.lower() == ".tsv" or ("\t" in first and "," not in first) else ";" if ";" in first and "," not in first else ","
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    rows = []
    for row in reader:
        row.pop(None, None)  # cells beyond the header
        rows.append({(k or "").strip(): v for k, v in row.items() if v not in (None, "")})
    return [r for r in rows if r]


def _read_json(path: Path, text: str) -> List[Any]:
    lines = [(i, line) for i, line in enumerate(text.split("\n"), start=1) if line.strip(JSON_SPACE)]
    # One JSON document, or one object per line? A first line that parses alone means JSON Lines.
    try:
        first = json.loads(lines[0][1])
    except json.JSONDecodeError as first_error:
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            if exc.lineno <= 1 and len(lines) > 1:
                raise InputError(f"{path}:{lines[0][0]}: not valid JSON ({first_error.msg})") from None
            raise InputError(f"{path}:{exc.lineno}: not valid JSON ({exc.msg})") from None
        return _document_rows(path, document)
    if len(lines) == 1:
        return _document_rows(path, first)
    rows = [first]
    for lineno, line in lines[1:]:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise InputError(f"{path}:{lineno}: not valid JSON ({exc.msg})") from None
    if all(isinstance(r, dict) and isinstance(r.get("resourceSpans"), list) for r in rows):
        return [span for r in rows for span in _otlp_spans(r)]  # one OTLP batch per line
    return rows


def _document_rows(path: Path, document: Any) -> List[Any]:
    if isinstance(document, list) and _message_list(document):
        return [{"messages": document}]  # the whole file is one conversation
    if isinstance(document, dict) and find_messages(document)[0]:
        return [document]
    rows = _records_in(document)
    if rows is None:
        if isinstance(document, dict):
            return [document]
        raise InputError(f"{path}: expected a list of rows, got {type(document).__name__}")
    return rows


# --- finding things in a row ---------------------------------------------


def dig(record: Any, path: str) -> Any:
    """The value at a dotted path, also when the export kept the dots in one flat key."""
    if not isinstance(record, dict):
        if isinstance(record, list) and path.split(".", 1)[0].isdigit():
            head, _, tail = path.partition(".")
            index = int(head)
            if index < len(record):
                return dig(record[index], tail) if tail else record[index]
        return None
    if path in record:
        return record[path]
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        head = ".".join(parts[:cut])
        if head in record:
            found = dig(record[head], ".".join(parts[cut:]))
            if found is not None:
                return found
    return None


def without(record: Record, path: str) -> Record:
    """A copy of the row with the value at a dotted path (resolved the way dig does) left out."""
    if path in record:
        return {k: v for k, v in record.items() if k != path}
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        head, tail = ".".join(parts[:cut]), ".".join(parts[cut:])
        if isinstance(record.get(head), dict) and dig(record[head], tail) is not None:
            inner = without(record[head], tail)
            return {k: (inner if k == head else v) for k, v in record.items() if k != head or inner}
    return record


def maybe_json(value: Any) -> Any:
    """Parse a string that holds JSON, as CSV and span exports often do."""
    if isinstance(value, str) and value.lstrip(JSON_SPACE)[:1] in ("{", "["):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def to_text(value: Any, keys: Tuple[str, ...] = ANSWER_KEYS) -> str:
    """The readable text in a value: a string, a message, content blocks or an object."""
    if isinstance(value, str):
        # An app whose answer is JSON should show that JSON. Unpack only an encoded message.
        parsed = maybe_json(value)
        if parsed is value or not (_message_list(parsed) or (isinstance(parsed, dict) and "choices" in parsed)):
            return value
        value = parsed
    if value is None:
        return ""
    if isinstance(value, (bool, int, float)):
        return json.dumps(value)
    if isinstance(value, list):
        if value and all(_looks_like_message(v) for v in value):
            messages = [m for v in value for m in normalize_message(v)]
            replies = [m for m in messages if m["role"] == "assistant"] or messages
            return message_text(replies[-1])
        parts = [to_text(v, keys) for v in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        if _looks_like_message(value):
            messages = normalize_message(value)
            return message_text(messages[-1]) if messages else ""
        if isinstance(value.get("choices"), list) and value["choices"]:
            return to_text(value["choices"][:1], keys)
        found = next((value[k] for k in keys if value.get(k) not in (None, "", [], {})), None)
        if found is not None:
            return to_text(found, keys)
        if len(value) == 1:
            return to_text(next(iter(value.values())), keys)
    return json.dumps(value, ensure_ascii=False, indent=2)


def _role_of(value: Record) -> Optional[str]:
    role = value.get("role") or value.get("message.role") or dig(value, "message.role") or value.get("from")
    if not role and isinstance(value.get("type"), str):
        role = value["type"] if value["type"].lower() in ("human", "ai", "system", "tool", "function") else None
    if not role and isinstance(value.get("id"), list) and value["id"]:
        role = value["id"][-1]  # LangChain's serialized form: ["langchain", ..., "HumanMessage"]
    if not isinstance(role, str):
        return None
    role = role.lower()
    return ROLES.get(role, role)


def _looks_like_message(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("type") in BARE_ITEMS or (isinstance(value.get("message"), dict) and _role_of(value["message"])):
        return True
    has_body = any(k in value for k in ("content", "parts", "text", "tool_calls", "kwargs", "value")) \
        or any(str(k).startswith("message.") for k in value)
    return bool(has_body and _role_of(value) in KNOWN_ROLES)


def _arguments(value: Any) -> str:
    value = maybe_json(value)
    return value if isinstance(value, str) else json.dumps(value if value is not None else {}, ensure_ascii=False)


def _tool_call(call: Any) -> Optional[Dict[str, str]]:
    if not isinstance(call, dict):
        return None
    call = call.get("tool_call") if isinstance(call.get("tool_call"), dict) else call
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = function.get("name") or call.get("function.name") or call.get("tool_call.function.name")
    if not name:
        return None
    raw = next((function[k] for k in ("arguments", "args", "input") if k in function), None)
    if raw is None:
        raw = call.get("function.arguments") or call.get("tool_call.function.arguments")
    return {"name": str(name), "args": _arguments(raw)}


def normalize_message(value: Any) -> List[Dict[str, Any]]:
    """One exported message as [{role, text, calls}]; tool results become messages of their own."""
    if isinstance(value, str):
        return [{"role": "assistant", "text": value, "calls": []}]
    if not isinstance(value, dict):
        return []
    if value.get("type") in BARE_ITEMS:
        value = {"role": "assistant", "content": [value]}
    if isinstance(value.get("message"), dict) and not value.get("role"):
        value = value["message"]  # OpenAI choices, OpenInference spans
    body = value["kwargs"] if isinstance(value.get("kwargs"), dict) else value
    role = _role_of(value) or "assistant"
    content = next((body[k] for k in ("content", "parts", "contents", "message.content", "message.contents", "text", "value")
                    if body.get(k) not in (None, "", [])), None)
    out: List[Dict[str, Any]] = []
    texts: List[str] = []
    calls: List[Dict[str, str]] = []
    for block in content if isinstance(content, list) else [content]:
        if block is None:
            continue
        if isinstance(block, str):
            texts.append(block)
            continue
        if isinstance(block, dict) and isinstance(block.get("message_content"), dict):
            block = block["message_content"]
        if not isinstance(block, dict):
            texts.append(json.dumps(block, ensure_ascii=False))
            continue
        kind = str(block.get("type") or "").lower()
        if kind in ("tool_use", "tool_call", "server_tool_use", "function_call") or "functionCall" in block:
            call = _tool_call(block.get("functionCall") or block)
            if call:
                calls.append(call)
        elif kind in ("tool_result", "tool_call_response", "function_call_output") or "functionResponse" in block:
            result = next((block[k] for k in ("content", "response", "output", "result", "functionResponse") if k in block), "")
            out.append({"role": "tool", "text": to_text(result), "calls": []})
        elif kind in ("thinking", "reasoning", "redacted_thinking"):
            thought = to_text(block.get("thinking") or block.get("content") or block.get("text") or block.get("summary") or "")
            if thought:
                texts.append("[thinking] " + thought)
        elif "text" in block or kind in ("text", "input_text", "output_text"):
            texts.append(to_text(block.get("text") if block.get("text") is not None else block.get("content")))
        elif kind:
            texts.append(f"[{kind}]")  # an image, audio or document this tool doesn't render
        else:
            texts.append(to_text(block))
    raw_calls = body.get("tool_calls") or body.get("message.tool_calls") or []
    for call in raw_calls if isinstance(raw_calls, list) else []:
        parsed = _tool_call(call)
        if parsed:
            calls.append(parsed)
    text = "\n".join(t for t in texts if t)
    if text or calls or not out:
        out.append({"role": role, "text": text, "calls": calls})
    return out


def _message_list(value: Any) -> List[Dict[str, Any]]:
    value = maybe_json(value)
    if isinstance(value, dict) and isinstance(value.get("messages"), list):
        value = value["messages"]
    if isinstance(value, dict) and _looks_like_message(value):
        value = [value]
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]  # LangChain batches: messages=[[...]]
    if isinstance(value, list) and value and all(_looks_like_message(maybe_json(v)) for v in value):
        messages = [m for v in value for m in normalize_message(maybe_json(v))]
        return [m for m in messages if m["text"] or m["calls"]] or messages[:1]
    return []


def _unflatten_messages(record: Record, prefix: str, used: List[str]) -> List[Dict[str, Any]]:
    """OpenInference's flat form: llm.input_messages.0.message.role, .content and so on."""
    pools = [("", record)] + [(k + ".", record[k]) for k in ("attributes",) if isinstance(record.get(k), dict)]
    found: Dict[int, Record] = {}
    pattern = re.compile(r"(?:^|\.)" + re.escape(prefix) + r"\.(\d+)\.message\.(.+)$")
    for where, pool in pools:
        for key, value in pool.items():
            match = pattern.search(str(key))
            if match:
                found.setdefault(int(match.group(1)), {})[match.group(2)] = value
                used.append(where + str(key))
    out = []
    for index in sorted(found):
        flat = found[index]
        calls: Dict[str, Record] = {}
        for key, value in flat.items():
            match = re.match(r"tool_calls\.(\d+)\.tool_call\.function\.(name|arguments)$", key)
            if match:
                calls.setdefault(match.group(1), {})[match.group(2)] = value
        texts = [flat["content"]] if flat.get("content") else [
            flat[k] for k in sorted(flat) if re.match(r"contents\.\d+\.message_content\.text$", k)]
        out.extend(normalize_message({"role": flat.get("role", "user"), "content": "\n".join(map(str, texts)),
                                      "tool_calls": [{"function": c} for _, c in sorted(calls.items())]}))
    return out


def find_messages(record: Record) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The conversation in a row, reply included, and the fields it came from.

    An empty list means the row is plain input and output.
    """
    used: List[str] = []
    history = _unflatten_messages(record, "llm.input_messages", used)
    for name in HISTORY_FIELDS if not history else ():
        history = _message_list(dig(record, name))
        if history:
            used.append(name)
            break
    system = dig(record, "attributes.gen_ai.system_instructions") or dig(record, "request.system") or record.get("system")
    reply = _unflatten_messages(record, "llm.output_messages", used)
    for name in REPLY_FIELDS if not reply else ():
        value = maybe_json(dig(record, name))
        if value in (None, "", [], {}):
            continue
        reply = _message_list(value)
        if not reply and history and (isinstance(value, str) or history[-1]["role"] != "assistant"):
            text = to_text(value)
            reply = [{"role": "assistant", "text": text, "calls": []}] if text else []
        if reply:
            used.append(name)
            break
    if not history:
        # Plain text in, but the output lists steps worth showing (tool calls, several messages).
        name, asked = _text_at(record, QUERY_FIELDS, QUESTION_KEYS)
        if not asked or not (len(reply) > 1 or any(m["calls"] for m in reply)):
            return [], []
        used.append(name)
        history = [{"role": "user", "text": asked, "calls": []}]
    if system and not any(m["role"] == "system" for m in history):
        history = [{"role": "system", "text": to_text(system), "calls": []}] + history
    if reply and _same_tail(history, reply):
        return history, used
    return history + reply, used


def _same_tail(history: List[Dict[str, Any]], reply: List[Dict[str, Any]]) -> bool:
    """True when the exported reply is already the end of the history (or repeats all of it)."""
    tail = history[-len(reply):]
    return [(m["role"], m["text"].strip()) for m in tail] == [(m["role"], m["text"].strip()) for m in reply]


def message_text(message: Dict[str, Any]) -> str:
    calls = [f"[called {c['name']}({c['args']})]" for c in message["calls"]]
    return "\n".join([t for t in [message["text"]] if t] + calls)


def _split_conversation(messages: List[Dict[str, Any]]) -> Tuple[str, str]:
    """The question and the final answer. Several user turns are kept as a transcript."""
    last = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    response = message_text(messages[last]) if last is not None else ""
    before = [m for m in messages[:last if last is not None else len(messages)] if m["role"] != "system"]
    users = [m for m in before if m["role"] == "user"]
    if len(before) == 1 and users:
        return users[0]["text"], response
    return "\n\n".join(f"{m['role']}: {message_text(m)}" for m in before), response


# --- the shared row shape -------------------------------------------------


@dataclass
class Trace:
    id: str
    query: str
    response: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    fields: Record = field(default_factory=dict)  # everything else in the row
    ready: bool = False  # the row came in the starters' shape: an id, a query and a response


def content_id(query: str, response: str) -> str:
    """A stable id for a row that has none, so a re-export keeps its place in the split."""
    return "h-" + hashlib.sha256((query + "\0" + response).encode("utf-8", "surrogatepass")).hexdigest()[:12]


def _words(name: str) -> List[str]:
    return re.findall(r"[a-z]+|\d+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).lower())


def _known_as(key: str, names: Iterable[str]) -> Optional[str]:
    """The known name this one spells in another way: Input, "User Message"."""
    return next((name for name in names if _words(name) == _words(key)), None)


def _guess(records: List[Record], names: Tuple[str, ...], who: Set[str], what: Set[str]) -> Optional[str]:
    """The column that holds this side's text, going by its name. None when nothing fits, or when several fit equally well."""
    ranked: Dict[int, List[str]] = {}
    for key in dict.fromkeys(k for r in records[:200] for k in r):
        words, known = _words(key), _known_as(key, names)
        if not words or NOT_SAID & set(words) or not any(isinstance(r.get(key), str) and r[key].strip() for r in records[:200]):
            continue
        if known and known not in VAGUE:
            rank = 0
        elif who & set(words[:-1]) and words[-1] in what | SAID:
            rank = 1  # customer_message
        elif what & set(words) and words[-1] in what | SAID:
            rank = 2  # final_answer, question_text
        elif known:
            rank = 3  # User, which may be a person's name
        else:
            continue
        ranked.setdefault(rank, []).append(key)
    best = ranked[min(ranked)] if ranked else []
    return best[0] if len(best) == 1 else None


def _guess_fields(records: List[Record], query_field: Optional[str], response_field: Optional[str]) -> Tuple[Optional[str], Optional[str], str]:
    """The question and answer fields when no known name fits, and a note on what was read as which."""
    found = {"question": query_field, "answer": response_field}
    sides = [(side, names, who, what) for side, names, who, what in (("question", (*QUERY_FIELDS, "message"), ASKERS, QUESTIONS),
                                                                     ("answer", RESPONSE_FIELDS, ANSWERERS, ANSWERS))
             if not found[side] and not any(_first(r, [n for n in names if n not in VAGUE])[0] for r in records)]
    unsure = []
    if sides and not any(find_messages(r)[0] for r in records):
        for side, names, who, what in sides:
            found[side] = _guess(records, names, who, what)
            if found[side] and _known_as(found[side], names) in (None, *VAGUE):
                unsure.append(f"{found[side]!r} as the {side}")
    note = f"read {' and '.join(unsure)}. If that's wrong, use --query-field and --response-field" if unsure else ""
    return found["question"], found["answer"], note


def _guess_id(records: List[Record]) -> Optional[str]:
    """A column such as conversation_id or "Ticket ID", if it tells every row apart."""
    for key in records[0]:
        words, values = _words(key), [r.get(key) for r in records]
        if words[-1:] != ["id"] or PEOPLE & set(words) or not all(isinstance(v, (str, int)) and v != "" for v in values):
            continue
        if len({str(v) for v in values}) == len(values):
            return key
    return None


def _first(record: Record, names: Iterable[str]) -> Tuple[Optional[str], Any]:
    for name in names:
        value = dig(record, name)
        if value not in (None, "", [], {}):
            return name, value
    return None, None


def _text_at(record: Record, names: Iterable[str], keys: Tuple[str, ...]) -> Tuple[str, str]:
    """Where the first non-empty field is, down to the key the text came from, and the text."""
    name, value = _first(record, names)
    if name is None:
        return "", ""
    if keys is QUESTION_KEYS:
        value = maybe_json(value)
    while isinstance(value, dict) and not _looks_like_message(value) and not isinstance(record.get(name), str):
        key = next((k for k in keys if value.get(k) not in (None, "", [], {})), None)
        if key is None:
            break
        name, value = name + "." + key, value[key]
    return name, to_text(value, keys)


def normalize(record: Record, query_field: Optional[str] = None, response_field: Optional[str] = None,
              id_field: Optional[str] = None) -> Trace:
    messages, used = ([], []) if query_field or response_field else find_messages(record)
    query = record["query"] if isinstance(record.get("query"), str) and not query_field else None
    response = record["response"] if isinstance(record.get("response"), str) and not response_field else None
    used += [k for k, v in (("query", query), ("response", response)) if v is not None]
    if messages and (query is None or response is None):
        asked, answered = _split_conversation(messages)
        query = asked if query is None else query
        response = answered if response is None else response
    if query is None:
        name, query = _text_at(record, [query_field] if query_field else QUERY_FIELDS, QUESTION_KEYS)
        used.append(name)
    if response is None:
        name, response = _text_at(record, [response_field] if response_field else RESPONSE_FIELDS, ANSWER_KEYS)
        used.append(name)
    id_name, raw_id = (id_field, dig(record, id_field)) if id_field else _first(record, ID_FIELDS)
    has_id = raw_id not in (None, "") and not isinstance(raw_id, (dict, list))
    if has_id:
        used.append(id_name or "")
    rest = record
    for path in used:
        rest = without(rest, path)
    return Trace(id=str(raw_id) if has_id else content_id(query, response), query=query, response=response,
                 messages=messages, fields=rest, ready=all(isinstance(record.get(k), str) for k in ("id", "query", "response")))


def load_traces(source: str, query_field: Optional[str] = None, response_field: Optional[str] = None,
                id_field: Optional[str] = None) -> Tuple[List[Trace], List[str]]:
    """Every trace in a file, with notes on anything the reader should know about."""
    return to_traces(read_records(source), source, query_field, response_field, id_field)


def to_traces(records: List[Record], source: str, query_field: Optional[str] = None, response_field: Optional[str] = None,
              id_field: Optional[str] = None) -> Tuple[List[Trace], List[str]]:
    notes = []
    if not id_field and not any(_first(r, ID_FIELDS)[0] for r in records):
        id_field = _guess_id(records)
    query_field, response_field, guess = _guess_fields(records, query_field, response_field)
    notes += [guess] if guess else []
    traces = [normalize(r, query_field, response_field, id_field) for r in records]
    empty = [t for t in traces if not t.query.strip() and not t.response.strip()]
    if len(empty) == len(traces):
        keys = sorted({k for r in records[:50] for k in r})
        raise InputError(f"{source}: can't tell which fields hold the question and the answer. "
                         f"Name them with --query-field and --response-field. Fields: {', '.join(keys[:20])}")
    if empty:
        traces = [t for t in traces if t.query.strip() or t.response.strip()]
        notes.append(f"skipped {plural(len(empty), 'row')} with no question and no answer (a span without text, for example)")
    for flag, side, texts in (("--query-field", "questions", (t.query for t in traces)), ("--response-field", "answers", (t.response for t in traces))):
        if not any(text.strip() for text in texts):
            notes.append(f"no {side} found; name the field with {flag} if there is one")
    seen: Dict[str, int] = {}
    repeats = 0
    for t in traces:
        count = seen[t.id] = seen.get(t.id, 0) + 1
        if count > 1:
            repeats += 1
            t.id = f"{t.id}#{count}"
    if repeats:
        notes.append(f"{plural(repeats, 'row')} had an id already in use; renamed with #2, #3 and so on")
    return traces, notes


def sample(traces: List[Trace], size: Optional[int]) -> List[Trace]:
    """`size` traces picked by a hash of the id: random, but the same ones every time."""
    if not size or size >= len(traces):
        return traces
    chosen = {t.id for t in sorted(traces, key=lambda t: hashlib.sha256(t.id.encode("utf-8", "surrogatepass")).digest())[:size]}
    return [t for t in traces if t.id in chosen]


def _context(fields: Record) -> Any:
    """The retrieved passages in a row, as the text or the list of texts that the starters read."""
    value = maybe_json(_first(fields, CONTEXT_FIELDS)[1])
    if isinstance(value, list):
        return [text for text in (to_text(v, ("page_content", *ANSWER_KEYS)) for v in value) if text]
    return to_text(value, ("page_content", *ANSWER_KEYS))


def _tool_calls(trace: Trace) -> List[Record]:
    """Every tool the agent called, in order, in the shape the starters' must_call check reads."""
    own = trace.fields.get("tool_calls")
    calls = [c for m in trace.messages for c in m["calls"]]
    if not calls and isinstance(maybe_json(own), list):
        calls = [{"name": c, "args": ""} if isinstance(c, str) else _tool_call(c) for c in maybe_json(own)]
    return [{"name": c["name"], **({"args": maybe_json(c["args"])} if c["args"] else {})} for c in calls if c and c["name"]]


def _message(m: Record) -> Record:
    calls = [{"function": {"name": c["name"], "arguments": c["args"]}} for c in m["calls"]]
    return {"role": m["role"], "content": m["text"], **({"tool_calls": calls} if calls else {})}


def left_out(traces: List[Trace], keep: Iterable[str] = ()) -> List[str]:
    """The fields of an export that starter_row drops, most common first."""
    counts: Dict[str, int] = {}
    for t in traces:
        kept = {name.split(".")[0] for name in keep} | set(starter_row(t)) | {_first(t.fields, CONTEXT_FIELDS)[0]}
        for key, value in t.fields.items():
            if key not in kept and value not in (None, "", [], {}):
                counts[key] = counts.get(key, 0) + 1
    return sorted(counts, key=lambda k: -counts[k])


def starter_row(trace: Trace, keep: Iterable[str] = ()) -> Record:
    """The row the starters read: the question, the answer and what a reader or a judge needs to tell if it's right.

    Other fields of an export are dropped unless they're named, because they can hold personal data. A file
    that is in this shape already keeps the short ones: someone chose them.
    """
    row: Record = {"id": trace.id, "query": trace.query, "response": trace.response}
    if trace.ready:
        row.update({k: v for k, v in trace.fields.items() if isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 500)})
    row.update({name.split(".")[-1]: dig(trace.fields, name) for name in keep if dig(trace.fields, name) not in (None, "")})
    context, calls = _context(trace.fields), _tool_calls(trace)
    if context:
        row["context"] = context
    if calls:
        row["tool_calls"] = calls
    if calls or sum(1 for m in trace.messages if m["role"] != "system") > 2:
        row["messages"] = [_message(m) for m in trace.messages]
    if not row.get("messages"):
        row.pop("messages", None)
    for key in STARTER_FIELDS:
        if trace.fields.get(key) not in (None, ""):
            row[key] = maybe_json(trace.fields[key]) if key != "label" else trace.fields[key]
    if "label" in row:
        verdict = as_verdict(row["label"])
        if verdict is None:
            row["original_label"] = row.pop("label")
        else:
            row["label"] = "PASS" if verdict else "FAIL"
    return row


# --- verdicts ---------------------------------------------------------------


def as_verdict(value: Any, pass_at: Optional[float] = None) -> Optional[bool]:
    """True for PASS, False for FAIL, None when the value is neither."""
    if value is None or value == "":
        return None
    if pass_at is not None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return None if math.isnan(number) else number >= pass_at
    if isinstance(value, bool):
        return value
    word = str(value).strip().lower()
    return True if word in PASS_WORDS else False if word in FAIL_WORDS else None


def _no_verdict(value: Any) -> bool:
    return value in (None, "") or str(value).strip().lower() in NO_VERDICT


def pick_field(records: List[Record], names: Iterable[str], pass_at: Optional[float] = None) -> Optional[str]:
    """The first of these fields that holds verdicts."""
    for name in names:
        values = [dig(r, name) for r in records]
        present = [v for v in values if not _no_verdict(v)]
        if present and sum(1 for v in present if as_verdict(v, pass_at) is not None) >= 0.9 * len(present):
            return name
    return None


def read_verdicts(records: List[Record], source: str, names: Iterable[str], flag: str, chosen: Optional[str] = None,
                  pass_at: Optional[float] = None) -> Tuple[str, List[Optional[bool]]]:
    """The verdict on every row, from the named field or the first one that holds verdicts."""
    if chosen:
        if all(dig(r, chosen) is None for r in records):
            raise InputError(f"{source}: no field named {chosen!r}")
        name: Optional[str] = chosen
    else:
        name = pick_field(records, names, pass_at)
    if name is None:
        keys = sorted({k for r in records[:50] for k in r})
        numeric = [k for k in keys if any(isinstance(maybe_number(r.get(k)), float) for r in records[:50])]
        hint = f" If they are scores, say what counts as a pass: {flag} {numeric[0]} --pass-at 4." if numeric else ""
        raise InputError(f"{source}: no field with pass/fail verdicts. Name it with {flag}. Fields: {', '.join(keys[:20])}.{hint}")
    verdicts = [as_verdict(dig(r, name), pass_at) for r in records]
    odd = sorted({str(dig(r, name)) for r, v in zip(records, verdicts) if v is None and not _no_verdict(dig(r, name))})
    if odd and all(v is None for v in verdicts):
        raise InputError(f"{source}: {name!r} holds {', '.join(odd[:5])}, not pass/fail. "
                         "If they are scores, say what counts as a pass, for example --pass-at 4.")
    if odd and pass_at is None:
        raise InputError(f"{source}: {name!r} mixes verdicts with other values ({', '.join(odd[:5])}). "
                         "Fix those rows, or use --pass-at N if they are scores.")
    return name, verdicts


def maybe_number(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def row_id(record: Record) -> Optional[str]:
    _, value = _first(record, ID_FIELDS)
    return None if value is None or isinstance(value, (dict, list)) else str(value)


# --- writing ------------------------------------------------------------------


def dumps(value: Any, indent: Optional[int] = None) -> str:
    def safe(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: safe(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [safe(x) for x in v]
        return v

    return json.dumps(safe(value), ensure_ascii=False, allow_nan=False, indent=indent)


_UMASK = os.umask(0)
os.umask(_UMASK)


def write_text(path: Path, text: str) -> None:
    """Replace the file in one step, so an interrupted write can't lose labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(path.parent), prefix="." + path.name + ".")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.chmod(temp, path.stat().st_mode & 0o777 if path.exists() else 0o666 & ~_UMASK)
        os.replace(temp, str(path))
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise


def write_jsonl(path: Path, rows: Iterable[Record]) -> None:
    write_text(path, "".join(dumps(r) + "\n" for r in rows))
