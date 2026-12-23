"""The command line. Each command lives in its own module; this file only parses and dispatches."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

from . import __version__
from .term import program, setup_streams
from .traces import InputError, dig, dumps, left_out, load_traces, plural, sample, shorten, starter_row, write_jsonl

HELP = """\
usage: {run} <command> [options]

Look at real outputs
  demo          see the whole method on generated data: offline, a few seconds
  view          read and label traces in your browser
  convert       turn an export (CSV, chat messages, Langfuse, LangSmith, ...) into JSON Lines

Check the numbers
  rate          34/40 is 85%. How sure can you be?
  compare       is version B better than version A, or is it noise?
  size          how many rows do you need?
  check-judge   does your LLM judge agree with people, on good and bad answers?
  kappa         do two people agree with each other?

Set up evals in a project
  audit         find what a repo's evals are missing
  init          copy a working eval harness into your project (Python or TypeScript)

Your data stays on your machine. Add --help to a command for its options.
"""


class Parser(argparse.ArgumentParser):
    """Errors in one line, with the way to get help."""

    def error(self, message: str) -> Any:
        self.exit(2, f"error: {message}\nRun `{self.prog} --help` for usage.\n")


def cmd_convert(args: argparse.Namespace) -> int:
    traces, notes = load_traces(args.file, args.query_field, args.response_field, args.id_field)
    traces = sample(traces, args.sample)
    keep = [name.strip() for name in (args.keep or "").split(",") if name.strip()]
    missing = [name for name in keep if all(dig(t.fields, name) in (None, "") for t in traces)]
    if missing:
        raise InputError(f"{args.file}: no field named {', '.join(missing)}. Fields: {', '.join(sorted({k for t in traces for k in t.fields})[:20])}")
    rows = [starter_row(t, keep) for t in traces]
    dropped = left_out(traces, keep)
    if dropped:
        groups = next((name for name in dropped if 1 < len({dumps(t.fields.get(name)) for t in traces}) <= min(20, len(traces) // 2)), "")
        notes.append(f"left out {shorten(dropped, 6)}. " + (f"To compare groups later, keep the field that names them: --keep {groups}" if groups
                                                           else "Keep one with --keep NAME"))
    if args.output:
        target = Path(args.output)
        if target.exists() and target.resolve() == Path(args.file).resolve():
            raise InputError("the output would overwrite the input; choose another name")
        write_jsonl(target, rows)
    else:
        for row in rows:
            print(dumps(row))
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    asked = len({" ".join(t.query.lower().split()) for t in traces})
    different = f" ({asked:,} different questions)" if 1 < asked < len(rows) else ""
    print(f"{plural(len(rows), 'trace')}{different}" + (f" written to {args.output}" if args.output else ""), file=sys.stderr)
    return 0


def _fields(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--query-field", metavar="NAME", help="field with the question, if the guess is wrong (dots go deeper: inputs.question)")
    parser.add_argument("--response-field", metavar="NAME", help="field with the answer")
    parser.add_argument("--id-field", metavar="NAME", help="field with the id")


def _verdict_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--pass-at", type=float, metavar="N", help="treat scores of N or more as PASS")
    parser.add_argument("--id-field", metavar="NAME", help="field that identifies a row in both files")


def _output_options(parser: argparse.ArgumentParser, show: bool = True) -> None:
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    if show:
        parser.add_argument("--show", type=int, default=5, metavar="N", help="rows to list under each heading (default 5)")


def build_parser() -> argparse.ArgumentParser:
    from . import audit, demo, scaffold, verdicts, view

    run = program()
    parser = Parser(prog=run, add_help=False)
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("--version", action="version", version=f"ai-evals {__version__}")
    commands = parser.add_subparsers(dest="command", parser_class=Parser, metavar="command")

    def add(name: str, text: str, func: Any) -> argparse.ArgumentParser:
        p = commands.add_parser(name, description=text, prog=f"{run} {name}")
        p.set_defaults(func=func)
        return p

    p = add("demo", "See the whole method on generated data. Offline, no API key.", demo.cmd_demo)
    p.add_argument("--dir", default="ai-evals-demo", help="folder for the demo's files (default ai-evals-demo)")

    p = add("convert", "Turn an export into the JSON Lines rows the other commands and the starters read.", cmd_convert)
    p.add_argument("file", help="JSON Lines, JSON, CSV or TSV file, or a folder of them")
    p.add_argument("-o", "--output", metavar="FILE", help="write here instead of the terminal")
    p.add_argument("--sample", type=int, metavar="N", help="keep N traces, picked at random but the same ones every time")
    p.add_argument("--keep", metavar="NAMES", help="other fields to keep, separated by commas, such as channel,metadata.plan")
    _fields(p)

    p = add("view", "Read and label traces in your browser. Labels save to a file next to the traces as you type.", view.cmd_view)
    p.add_argument("file", help="traces in any format `convert` reads")
    p.add_argument("--sample", type=int, metavar="N", help="read N traces, picked at random but the same ones every time (100 is a good first pass)")
    p.add_argument("--mode", metavar="NAME", help="label one failure mode only, to calibrate a judge for it")
    p.add_argument("--annotator", metavar="NAME", help="your name, when two people label the same traces; starts blank and saves separately")
    p.add_argument("--verdicts", metavar="FILE", help="a judge's results for the same ids, hidden until you ask")
    p.add_argument("--html", metavar="FILE", help="write one self-contained page to send to someone, instead of starting a server")
    p.add_argument("-o", "--output", metavar="FILE", help="where to save labels (default: <file>.labeled.jsonl)")
    p.add_argument("--port", type=int, default=0, help="port to use (default: any free one)")
    p.add_argument("--no-open", action="store_true", help="print the link without opening a browser")
    _fields(p)

    p = add("rate", "The 95% interval around a pass rate, and what went wrong most often.", verdicts.cmd_rate)
    p.add_argument("what", nargs="+", help="a fraction such as 34/40, or a results file")
    p.add_argument("--field", metavar="NAME", help="field with the verdict, if the guess is wrong")
    p.add_argument("--pass-at", type=float, metavar="N", help="treat scores of N or more as PASS")
    p.add_argument("--by", metavar="NAME", help="also the pass rate for each value of this field (dots go deeper: labels.feature)")
    p.add_argument("--tries", metavar="NAME", help="field that names the task, when an agent ran each task several times: "
                                                   "a task passes only if every try does")
    _output_options(p, show=False)

    p = add("compare", "Compare two versions: ship, hold, investigate or block.", verdicts.cmd_compare)
    p.add_argument("baseline", help="results file of the current version, or a fraction such as 34/40")
    p.add_argument("candidate", help="results file of the new version, or a fraction")
    p.add_argument("--field", metavar="NAME", help="field with the verdict in both files, if the guess is wrong")
    _verdict_options(p)
    p.add_argument("--indifference", type=verdicts.change, default=0.01, metavar="POINTS", help="a difference this small doesn't matter (default 1 point)")
    p.add_argument("--minor-regression", type=verdicts.change, default=0.02, metavar="POINTS",
                   help="a drop up to this size is INVESTIGATE rather than BLOCK (default 2 points)")
    p.add_argument("--gate", action="store_true", help="exit 1 on INVESTIGATE, BLOCK or INVALID, for CI")
    _output_options(p)

    p = add("size", "How many rows you need.", verdicts.cmd_size)
    p.add_argument("--change", type=verdicts.change, default=0.05, metavar="POINTS", help="the smallest difference you care about (default 5 points)")
    p.add_argument("--rate", type=verdicts.share, default=0.85, metavar="RATE", help="your pass rate, roughly (default 85%%)")
    p.add_argument("--disagree", type=verdicts.share, metavar="SHARE", help="share of rows where the two versions get different verdicts")
    p.add_argument("--indifference", type=verdicts.change, default=0.01, metavar="POINTS", help="the gate's no-difference window (default 1 point)")
    p.add_argument("--have", type=int, metavar="N", help="also say what N rows can detect")
    _output_options(p, show=False)

    p = add("check-judge", "Compare a judge's verdicts with human labels, class by class.", verdicts.cmd_check_judge)
    p.add_argument("labels", help="file with human labels")
    p.add_argument("verdicts", nargs="?", help="file with the judge's verdicts; leave out when both are in one file")
    p.add_argument("--human", metavar="NAME", help="field with the human label")
    p.add_argument("--judge", metavar="NAME", help="field with the judge's verdict")
    _verdict_options(p)
    p.add_argument("--min-recall", type=verdicts.share, default=0.90, metavar="RATE", help="bar for both recalls (default 90%%)")
    p.add_argument("--min-kappa", type=float, default=0.60, metavar="K", help="bar for kappa (default 0.60)")
    p.add_argument("--min-per-class", type=int, default=30, metavar="N", help="labels needed in each class (default 30)")
    p.add_argument("--gate", action="store_true", help="exit 1 when the judge isn't ready, for CI")
    _output_options(p)

    p = add("kappa", "How far two people agree, corrected for chance.", verdicts.cmd_kappa)
    p.add_argument("first", help="one person's labels")
    p.add_argument("second", help="the other person's labels")
    p.add_argument("--field", metavar="NAME", help="field to compare; any categories work (default: the pass/fail label)")
    p.add_argument("--id-field", metavar="NAME", help="field that identifies a row in both files")
    _output_options(p)

    p = add("audit", "Find what a repo's evals are missing. Reads files only; changes nothing and sends nothing.", audit.cmd_audit)
    p.add_argument("path", nargs="?", default=".", help="folder to check (default: this one)")
    p.add_argument("--strict", action="store_true", help="exit 1 if anything needs fixing, for CI")
    _output_options(p, show=False)

    p = add("init", "Copy a working eval harness into your project: code checks, a judge, its calibration and a release gate.", scaffold.cmd_init)
    p.add_argument("language", nargs="?", choices=["python", "typescript"], help="default: the one your project uses")
    p.add_argument("--dir", default="evals", metavar="FOLDER", help="where to put it (default evals)")
    p.add_argument("--ci", action="store_true", help="also add a GitHub Actions workflow; works on an existing harness too")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    setup_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.help or not args.command:
        print(HELP.format(run=program()), end="")
        return 0
    if args.command == "size":
        args.disagree_is_default = args.disagree is None
        args.disagree = args.disagree or 0.20
    try:
        code = args.func(args)
        sys.stdout.flush()
        return code
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:  # piped into head
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
