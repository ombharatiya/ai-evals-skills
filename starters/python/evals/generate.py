"""Run your app over a set of inputs and save what it answers.

    python -m evals.generate --inputs inputs.jsonl --app my_app.bot:answer --out outputs.jsonl
    python -m evals.generate --inputs inputs.jsonl --cmd "node bot.js" --out outputs.jsonl

--app names a Python function, as module:function or path/to/file.py:function.
It takes the query and returns the answer. If it needs a second argument, it
also gets the whole input row as a dict. An async function works too.

--cmd runs a command once per input, with the query on stdin and the answer on
stdout, so your app can be in any language.

The answer is a string. To keep more than that, return a dict (or print a JSON
object) with a "response" and, for example, "context" (the passages a RAG app
retrieved, which the judge then sees) or "tool_calls" (what an agent did, which
the must_call and must_not_call checks read).

Each output row keeps its input's fields (id, must_pass, the expectations for
the code checks) and adds the answer. When the app fails on an input, that row
is left out and the run exits 1: run_eval then reports the missing row instead
of scoring a set with holes in it.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .cli import run
from .data import Row, load_jsonl, write_jsonl
from .runner import map_rows

# These describe an earlier answer, so they never carry over to a new one.
OLD_ANSWER = ("response", "tool_calls", "label", "critique", "failure_mode", "annotator", "provisional")


class AppError(Exception):
    """The app ran, but gave no usable answer."""


def load_app(spec: str) -> Callable[..., Any]:
    """The function that `module:function` or `file.py:function` names."""
    where, _, name = spec.rpartition(":")
    if not where or not name:
        raise ValueError(f"--app takes module:function or file.py:function, got {spec!r}")
    if where.endswith(".py"):
        path = Path(where).resolve()
        if not path.is_file():
            raise ValueError(f"--app: no file {where}")
        sys.path.insert(0, str(path.parent))
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        assert module_spec and module_spec.loader
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[path.stem] = module
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(where)
        except ModuleNotFoundError as exc:
            if exc.name and (where == exc.name or where.startswith(exc.name + ".")):
                raise ValueError(f"--app: no module {where}. Run this from the folder that holds it, or pass path/to/file.py:{name}") from exc
            raise  # the app was found, but one of its own imports is missing
    fn: Any = module
    for part in name.split("."):
        fn = getattr(fn, part, None)
    if not callable(fn):
        raise ValueError(f"--app: {where} has no function {name}")
    return fn


def wants_row(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return sum(1 for q in params if q.default is q.empty and q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)) >= 2


def call_app(fn: Callable[..., Any], row: Row) -> Any:
    answer = fn(row["query"], row) if wants_row(fn) else fn(row["query"])
    return asyncio.run(_wait(answer)) if inspect.isawaitable(answer) else answer


async def _wait(answer: Any) -> Any:
    return await answer


def call_command(command: str, query: str, timeout: float) -> Any:
    # The shell sees only your own command line. The query goes in on stdin.
    done = subprocess.run(command, shell=True, input=query.encode("utf-8"), capture_output=True, timeout=timeout)
    if done.returncode != 0:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise AppError(f"exit code {done.returncode}" + (f": {lines[-1]}" if lines else ""))
    text = done.stdout.decode("utf-8").replace("\r\n", "\n").rstrip("\n")
    try:
        data = json.loads(text)
    except ValueError:
        return text
    return data if isinstance(data, dict) and isinstance(data.get("response"), str) else text


def answer_fields(answer: Any) -> Row:
    if isinstance(answer, str):
        return {"response": answer}
    if isinstance(answer, dict) and isinstance(answer.get("response"), str):
        return {k: v for k, v in answer.items() if k not in ("id", "query")}
    raise AppError(f"the app returned {type(answer).__name__}, not a string or a dict with a 'response' string")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog=f"python -m {__spec__.name}", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True, nargs="+", metavar="FILE", help="JSONL of inputs (id, query); several files are joined")
    how = p.add_mutually_exclusive_group(required=True)
    how.add_argument("--app", metavar="MODULE:FUNCTION", help="the Python function that answers a query")
    how.add_argument("--cmd", metavar="COMMAND", help="a command that reads the query on stdin and prints the answer")
    p.add_argument("--out", required=True, metavar="FILE", help="where to write the outputs (replaced if it exists)")
    p.add_argument("--workers", type=int, default=4, help="how many inputs to run at once (default: %(default)s)")
    p.add_argument("--timeout", type=float, default=300, help="seconds one --cmd call may take (default: %(default)s)")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be at least 1")
    if Path(args.out).resolve() in {Path(f).resolve() for f in args.inputs}:
        p.error("--out would replace one of the --inputs files; write somewhere else")

    try:
        rows = [row for path in args.inputs for row in load_jsonl(path, fields=("id", "query"))]
        ids = [row["id"] for row in rows]
        twice = next((i for i in ids if ids.count(i) > 1), None)
        if twice is not None:
            raise ValueError(f"--inputs: id {twice!r} is in more than one file")
        if args.app:
            fn = load_app(args.app)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2

    def one(row: Row) -> Row | str:
        try:
            answer = call_app(fn, row) if args.app else call_command(args.cmd, row["query"], args.timeout)
            fields = answer_fields(answer)
        except Exception as exc:  # one bad input must not lose the others
            kind = "" if isinstance(exc, AppError) else f"{type(exc).__name__}: "
            return f"{row['id']!r}: {kind}{' '.join(str(exc).split())[:300]}"
        return {**{k: v for k, v in row.items() if k not in OLD_ANSWER}, **fields}

    answers = map_rows(one, rows, args.workers, "answering")
    outputs = [a for a in answers if isinstance(a, dict)]
    failures = [a for a in answers if isinstance(a, str)]
    if outputs:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out, outputs)
    print(f"{len(outputs)} of {len(rows)} inputs answered" + (f", wrote {args.out}" if outputs else ", nothing written"))
    for failure in failures[:10]:
        print(f"  failed on {failure}", file=sys.stderr)
    if len(failures) > 10:
        print(f"  and {len(failures) - 10} more", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    run(main)
