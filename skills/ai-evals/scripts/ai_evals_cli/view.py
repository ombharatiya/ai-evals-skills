"""Read and label traces in the browser.

A small server on this machine only. Nothing leaves it, and the page loads
nothing from the network. Labels are saved as you type:

    traces.labeled.jsonl   rows marked PASS or FAIL, ready for the starters
    traces.unsure.jsonl    rows marked unsure, or with a note and no verdict

A label marked `"provisional": true` is someone's draft, often a model's. It
stays hidden until the reader asks, and stays a draft until they decide.

With --html the same page becomes one file you can send to a domain expert.
"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, quote, urlsplit

from .term import bold, dim, program, shell_arg, yellow
from .traces import (JUDGE_FIELDS, InputError, Record, Trace, as_verdict, dig, dumps, load_traces, pick_field, plural, read_records,
                     row_id, sample, starter_row, write_jsonl, write_text)

# Hidden until the reader asks, so that a judge's opinion doesn't sway theirs.
OPINION = re.compile(r"judge|verdict|score|grade|passed|^pass$|success|rating|reason|explanation|feedback|critique|served_by|fallback"
                     r"|^label$|^labels$|annotat", re.I)
# Shown next to the answer: what a reader needs to tell whether it is right.
EVIDENCE = re.compile(r"context|document|chunk|source|passage|retriev|tool|step|reference|expected|gold|ground_truth", re.I)
VERDICT_WORDS = {"pass", "passed", "fail", "failed", "correct", "incorrect"}  # tone: "PASS" is an opinion, whatever the field is called
VERDICTS = ("PASS", "FAIL", "UNSURE")
LABEL_FIELDS = ("label", "critique", "failure_mode")
MAX_BODY = 20_000_000

Notes = Dict[str, Dict[str, str]]


def git_ignores(path: Path) -> bool:
    """True when labels saved here won't be committed. A folder that ignores itself, like the demo's, is meant to be thrown away."""
    folder = path.resolve().parent
    own = folder / ".gitignore"
    if not any((up / ".git").exists() for up in (folder, *folder.parents)) or (own.is_file() and own.read_text(encoding="utf-8", errors="replace").strip() == "*"):
        return False
    try:
        return subprocess.run(["git", "-C", str(folder), "check-ignore", "-q", path.name], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "mode"


class Review:
    """The labels on disk: which rows are marked, and where they are saved."""

    def __init__(self, source: str, traces: List[Trace], mode: str = "", annotator: str = "", output: str = "") -> None:
        self.traces = {t.id: t for t in traces}
        self.mode, self.annotator = mode, annotator
        path = Path(source)
        stem = path.name if path.is_dir() else path.stem
        extra = "".join("." + slug(part) for part in (mode, annotator) if part)
        if output:
            self.labeled = Path(output)
        elif stem.endswith(".labeled") and not extra:
            self.labeled = path.with_name(stem[:-len(".labeled")] + ".relabeled.jsonl")
        else:
            self.labeled = path.with_name(f"{stem}{extra}.labeled.jsonl")
        name = self.labeled.name
        self.unsure = self.labeled.with_name(
            name[:-len(".labeled.jsonl")] + ".unsure.jsonl" if name.endswith(".labeled.jsonl") else self.labeled.stem + ".unsure.jsonl")
        if self.labeled.exists() and path.is_file() and self.labeled.resolve() == path.resolve():
            raise InputError("labels would overwrite the file you're reading; choose another name with --output")
        self.notes: Notes = {}
        self.kept: Dict[str, Record] = {}  # labeled rows whose trace isn't in this file any more
        self.drafts: Dict[str, Record] = {}  # provisional rows in the labeled file: nobody has decided yet
        self.lock = threading.Lock()
        self.seen: List[Tuple[int, ...]] = []

    def _stamps(self) -> List[Tuple[int, ...]]:
        found = [path.stat() for path in (self.labeled, self.unsure) if path.exists()]
        return [(s.st_ino, s.st_mtime_ns, s.st_size) for s in found]

    def refresh(self) -> None:
        """Take in what's on disk when it changed since we last looked: an agent may be naming failure
        modes in the same file. Nothing already marked is ever dropped."""
        stamps = self._stamps()
        if stamps == self.seen:
            return
        for path in (self.unsure, self.labeled):
            if path.exists() and path.stat().st_size:
                for row in read_records(str(path)):
                    key = row_id(row)
                    if key is None:
                        continue
                    if as_verdict(row.get("provisional")):
                        self.drafts[key] = row
                        continue
                    if key not in self.traces:
                        self.kept[key] = row
                    self.notes[key] = _note(row)
        self.seen = stamps

    def draft(self, trace: Trace) -> Record:
        """The label someone proposed for this trace, for as long as nobody has decided."""
        row = self.drafts.get(trace.id) or (trace.fields if as_verdict(trace.fields.get("provisional")) else {})
        return {key: row[key] for key in LABEL_FIELDS if row.get(key) not in (None, "")}

    def load(self) -> str:
        """Pick up earlier labels. Returns a line about where they came from, if there were any."""
        started = self._earlier_labels()
        drafts = sum(1 for t in self.traces.values() if self.draft(t) and t.id not in self.notes)
        hidden = f"{plural(drafts, 'draft label')} (provisional) hidden: decide first, then press V to compare." if drafts else ""
        return " ".join(line for line in (started, hidden) if line)

    def _earlier_labels(self) -> str:
        self.refresh()
        if self.notes:
            return f"Picked up {plural(len(self.notes), 'earlier label')} from {self.labeled.name}."
        if not self.annotator:  # a second reader starts blank, or their agreement means nothing
            for t in self.traces.values():
                if as_verdict(t.fields.get("label")) is not None and not self.draft(t):
                    self.notes[t.id] = _note(t.fields)
            if self.notes:
                return f"{plural(len(self.notes), 'row')} in the file already had a label."
        return self._start_from_open_coding() if self.mode else ""

    def first_pass(self) -> Path:
        """Where labels from the read before this one are: the same name, without the failure mode."""
        return self.labeled.with_name(self.labeled.name.replace("." + slug(self.mode), "", 1))

    def _start_from_open_coding(self) -> str:
        """PASS stays PASS for any one failure mode, and a FAIL counts only when its mode matches."""
        path = self.first_pass()
        if path == self.labeled or not path.exists() or not path.stat().st_size:
            return ""
        for row in read_records(str(path)):
            key, verdict = row_id(row), as_verdict(row.get("label"))
            if as_verdict(row.get("provisional")) or (self.annotator and row.get("annotator") != self.annotator):
                continue  # a draft, or what another reader thinks
            if key in self.traces and (verdict or (verdict is False and slug(str(row.get("failure_mode") or "")) == slug(self.mode))):
                self.notes[str(key)] = dict(_note(row), failure_mode="")
        return f"Started from {path.name}: {plural(len(self.notes), 'label')} carried over. Check the rest for this one problem." if self.notes else ""

    def update(self, changes: Dict[str, Any]) -> None:
        clean: Notes = {}
        for key, value in changes.items():
            if key not in self.traces or not isinstance(value, dict):
                raise InputError(f"unknown trace {key!r}")
            label = value.get("label") or ""
            if label and label not in VERDICTS:
                raise InputError(f"unknown label {label!r}")
            clean[key] = {"label": label, "critique": str(value.get("critique") or ""), "failure_mode": str(value.get("failure_mode") or "")}
        with self.lock:
            self.refresh()
            self.notes.update(clean)
            self.save()
            self.seen = self._stamps()

    def save(self) -> None:
        labeled, unsure = self.rows()
        for path, rows in ((self.labeled, labeled), (self.unsure, unsure)):
            if rows:
                write_jsonl(path, rows)
            elif path.exists():
                write_text(path, "")

    def rows(self) -> Tuple[List[Record], List[Record]]:
        labeled: List[Record] = []
        unsure: List[Record] = []
        for key in dict.fromkeys([*self.traces, *self.kept, *self.drafts]):
            note = self.notes.get(key)
            if not note or not any(note.values()):
                labeled += [self.drafts[key]] if key in self.drafts else []
                continue
            row = dict(self.kept[key]) if key in self.kept else {**_unlabeled(self.traces[key]), **note_fields(note, self.annotator)}
            (labeled if note["label"] in ("PASS", "FAIL") else unsure).append(row)
        return labeled, unsure

    def counts(self) -> Counter:
        return Counter(n["label"] for n in self.notes.values() if n["label"])


def _note(row: Record) -> Dict[str, str]:
    verdict = as_verdict(row.get("label"))
    label = "PASS" if verdict else "FAIL" if verdict is False else "UNSURE" if str(row.get("label") or "").upper() == "UNSURE" else ""
    return {"label": label, "critique": str(row.get("critique") or ""), "failure_mode": str(row.get("failure_mode") or "")}


def _unlabeled(trace: Trace) -> Record:
    """The row without anyone's label or draft. What the reader decides goes on top."""
    return {k: v for k, v in starter_row(trace).items() if k not in (*LABEL_FIELDS, "provisional", "original_label")}


def note_fields(note: Dict[str, str], annotator: str) -> Record:
    out: Record = {"label": note["label"] or None, "critique": note["critique"].strip()}
    if note["failure_mode"].strip():
        out["failure_mode"] = note["failure_mode"].strip()
    if annotator:
        out["annotator"] = annotator
    return out


# --- the page -------------------------------------------------------------------


def _shown(value: Any) -> str:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "\n\n".join(f"{i}. {v}" for i, v in enumerate(value, start=1))  # retrieved passages, for example
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def page_data(traces: List[Trace], review: Review, source: str, standalone: bool, note: str = "") -> Record:
    records = [t.fields for t in traces]
    verdict_field = pick_field(records, [n for n in JUDGE_FIELDS if n not in ("label", "pass_fail")])
    human_label = not review.annotator and any(as_verdict(r.get("label")) is not None for r in records)
    shown = []
    for t in traces:
        groups: Dict[str, List[List[str]]] = {"evidence": [], "opinion": [], "other": []}
        draft = review.draft(t)
        for key, value in t.fields.items():
            if value in (None, "", [], {}) or key == "provisional" or (key in LABEL_FIELDS and (draft or human_label)):
                continue
            opinion = OPINION.search(key) or (isinstance(value, str) and value.strip().lower() in VERDICT_WORDS)
            groups["opinion" if opinion else "evidence" if EVIDENCE.search(key) else "other"].append([key, _shown(value)])
        groups["opinion"] += [["draft " + key, _shown(value)] for key, value in draft.items()]
        verdict = as_verdict(dig(t.fields, verdict_field)) if verdict_field else None
        shown.append({"id": t.id, "query": t.query, "response": t.response, "messages": t.messages,
                      "judge": None if verdict is None else "PASS" if verdict else "FAIL", **groups})
    visible = {t.id for t in traces}
    return {"source": Path(source).name, "mode": review.mode, "annotator": review.annotator, "standalone": standalone, "note": note,
            "labeled": review.labeled.name, "unsure": review.unsure.name,
            "traces": shown, "notes": {k: v for k, v in review.notes.items() if k in visible},
            "rows": {t.id: _unlabeled(t) for t in traces} if standalone else {}}


def render(data: Record, nonce: str) -> str:
    template = (Path(__file__).parent / "viewer.html").read_text(encoding="utf-8")
    # "<" is escaped so that text inside a trace can never close the script element.
    blob = dumps(data).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    connect = "'none'" if data["standalone"] else "'self'"
    head, tail = template.replace("__NONCE__", nonce).replace("__CONNECT__", connect).split("__DATA__")
    return head + blob + tail


# --- the server -------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server: "Server"

    def _refused(self) -> bool:
        """Only this machine's own browser, holding the link we printed, gets in."""
        host = urlsplit("//" + self.headers.get("Host", "")).hostname
        origin = self.headers.get("Origin")
        same = origin is None or urlsplit(origin).netloc == self.headers.get("Host")
        token = parse_qs(urlsplit(self.path).query).get("t", [""])[0]
        if host in ("127.0.0.1", "localhost", "::1") and same and hmac.compare_digest(token.encode(), self.server.token.encode()):
            return False
        self._send(403, "Open the full link printed in the terminal.", "text/plain")
        return True

    def _send(self, status: int, body: str, kind: str) -> None:
        raw = body.encode("utf-8", "surrogatepass" if status == 200 else "replace")
        self.send_response(status)
        for name, value in (("Content-Type", kind + "; charset=utf-8"), ("Content-Length", str(len(raw))), ("Cache-Control", "no-store"),
                            ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/favicon.ico":
            self._send(404, "", "text/plain")
        elif not self._refused():
            try:
                self._send(200, self.server.page(), "text/html")
            except InputError as exc:  # the labels file was edited into something unreadable
                self._send(500, f"{exc}. Fix that file, then reload this page.", "text/plain")

    def do_POST(self) -> None:
        if self._refused():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            self._send(413, "too large", "text/plain")
            return
        try:
            self.server.review.update(json.loads(self.rfile.read(length)))
        except (ValueError, AttributeError) as exc:  # InputError is a ValueError
            self._send(400, str(exc), "text/plain")
        except OSError as exc:
            self._send(500, f"couldn't write {self.server.review.labeled}: {exc.strerror}", "text/plain")
        else:
            self._send(200, "saved", "text/plain")

    def log_message(self, format: str, *args: Any) -> None:
        pass


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, traces: List[Trace], review: Review, source: str, note: str) -> None:
        self.token = secrets.token_urlsafe(16)
        self.review, self._traces, self._source, self._note = review, traces, source, note
        super().__init__(("127.0.0.1", port), Handler)

    def page(self) -> str:
        with self.review.lock:
            self.review.refresh()
        return render(page_data(self._traces, self.review, self._source, False, self._note), base64.b64encode(secrets.token_bytes(16)).decode())

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/?t={quote(self.token)}"


def _can_open_browser() -> bool:
    if os.environ.get("SSH_CONNECTION") or os.environ.get("CI"):
        return False
    return not sys.platform.startswith("linux") or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _merge_verdicts(traces: List[Trace], source: str) -> int:
    extra = {}
    for row in read_records(source):
        key = row_id(row)
        if key is not None:
            extra[key] = {k: v for k, v in row.items() if k not in ("id", "query", "response", "messages", "input", "output")}
    matched = 0
    for t in traces:
        if t.id in extra:
            matched += 1
            t.fields = {**t.fields, **{("judge_" + k if k in ("label", "critique") else k): v for k, v in extra[t.id].items()}}
    if not matched:
        raise InputError(f"{source}: no row shares an id with the traces")
    return matched


def cmd_view(args: argparse.Namespace) -> int:
    traces, notes = load_traces(args.file, args.query_field, args.response_field, args.id_field)
    if args.verdicts:
        _merge_verdicts(traces, args.verdicts)
    review = Review(args.file, traces, args.mode or "", args.annotator or "", args.output or "")
    started = review.load()
    shown = sample(traces, args.sample)

    if args.html:
        target = Path(args.html)
        write_text(target, render(page_data(shown, review, args.file, True), base64.b64encode(secrets.token_bytes(16)).decode()))
        print(f"{plural(len(shown), 'trace')} written to {bold(str(target))}. It opens in any browser, needs no setup and sends nothing.")
        print(f"The reader labels, presses \"Download labels\" and sends you {review.labeled.name}.")
        for note in notes:
            print(yellow(f"note: {note}"))
        return 0

    try:
        server = Server(args.port, shown, review, args.file, started)
    except OSError as exc:
        raise InputError(f"can't use port {args.port}: {exc.strerror}") from None
    opened = not args.no_open and _can_open_browser() and webbrowser.open(server.url)
    print(f"{plural(len(shown), 'trace')} from {args.file}" + (f" (a sample of {len(traces):,})" if len(shown) < len(traces) else ""))
    for line in [started] if started else []:
        print(line)
    for note in notes:
        print(yellow(f"note: {note}"))
    if len(shown) > 1000:
        print(yellow("That's a lot to read. --sample 100 picks a random 100, which is a good first pass."))
    print(f"\n  {bold(server.url)}{dim('   (opened in your browser)') if opened else ''}\n")
    if os.environ.get("SSH_CONNECTION"):
        port = server.server_address[1]
        print(f"On a remote machine? Run `ssh -L {port}:127.0.0.1:{port} <host>` on yours first, or use --html to get one file.")
    print(f"Labels save as you go to {review.labeled}. Press Ctrl+C when you're done.", flush=True)
    if git_ignores(review.labeled):
        print(yellow("note: git ignores that file, and labels can't be regenerated. To keep them, start again with -o and a file you commit, "
                     "such as evals/data/labeled.jsonl"), flush=True)
    # Started in the background, a process ignores Ctrl+C unless told otherwise; agents stop it with SIGTERM.
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, signal.default_int_handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    _wrap_up(review, args)
    return 0


def _next_pass(review: Review, args: argparse.Namespace, mode: str) -> str:
    """The command that labels one failure mode next, starting from the labels saved here."""
    command = ["view", args.file, "--mode", mode]
    for name in ("query_field", "response_field", "id_field", "annotator"):
        if getattr(args, name):
            command += ["--" + name.replace("_", "-"), getattr(args, name)]
    if Review(args.file, [], mode, args.annotator or "").first_pass() != review.labeled:  # saved somewhere else, so say where
        command += ["-o", str(review.labeled.with_name(f"{review.labeled.stem}.{slug(mode)}{review.labeled.suffix}"))]
    return " ".join([program(), *map(shell_arg, command)])


def _wrap_up(review: Review, args: argparse.Namespace) -> None:
    counts = review.counts()
    done = counts["PASS"] + counts["FAIL"]
    print()
    if not counts:
        print("No labels yet.")
        return
    print(f"{plural(done, 'label')} in {review.labeled}: {counts['PASS']} PASS, {counts['FAIL']} FAIL."
          + (f" {counts['UNSURE']} unsure in {review.unsure}." if counts["UNSURE"] else ""))
    modes = Counter(n["failure_mode"].strip() for n in review.notes.values() if n["label"] == "FAIL" and n["failure_mode"].strip())
    for name, count in modes.most_common():
        print(f"  {count:>3}  {name}")
    print("git ignores that file. Move it to a folder you commit: labels can't be regenerated." if git_ignores(review.labeled) else
          "Commit that file: labels can't be regenerated.")
    if done < 30:
        print("Next: keep going. 100 is a good first pass, and new problems still show up after 30.")
    elif counts["FAIL"] and not modes and not review.mode:
        print("Next: group your notes into 4 to 7 failure modes, then fill in the failure mode on each FAIL.")
    elif modes and not review.mode:
        top = modes.most_common(1)[0][0]
        print(f"Next: label the top one on its own, to test a judge against:\n  {_next_pass(review, args, top)}")
