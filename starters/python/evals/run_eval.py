"""Score new outputs and gate a release on them.

    python -m evals.run_eval --data outputs.jsonl --checks-only

    python -m evals.run_eval --data outputs.jsonl --rubric rubric.md \\
        --labeled labeled.jsonl --calibration runs/<calibrate-test-run>/summary.json \\
        --baseline runs/<previous-eval>/results.jsonl

Each row runs the code checks first. A failed check fails the row and skips
the judge. Rows that pass every check go to the calibrated judge. The run
reports the pass-all rate with a Wilson interval and a per-check drill-down,
and writes runs/<timestamp>-eval/ with results.jsonl, summary.json, report.md
and a copy of the rubric. results.jsonl is written as soon as scoring finishes.

--checks-only leaves the judge out: no key, no cost, seconds to run. Use it for
the smoke tier on every push.

With --baseline (an earlier results.jsonl), it pairs the two runs on their
shared ids, computes the difference in pass rate with Newcombe's paired
interval, and prints ship, hold, investigate, block or invalid. By default the
exit code is 0 for ship (or a first run with no baseline) and 1 otherwise. In
CI, pass --fail-on investigate so a hold (an interval too wide to call either
way) is reported for a person to read instead of failing every build; block
and invalid always fail. On GitHub Actions the verdict also shows as a warning
or error annotation on the pull request, and report.md on the run's page.

Nothing ships silently:
- a failing or missing row marked "must_pass": true (the regression set) blocks
- a broken measurement gives INVALID, which always fails: a judge that
  differs from the calibrated one, a calibration record that isn't a passing
  test read, a baseline scored by another judge, rows with no verdict, rows
  missing on either side, fewer than --min-paired paired rows, or verdicts from
  a fallback model
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .checks import run_checks
from .cli import add_judge_options, check_budget, judge_config, run, setup_problem
from .data import RUNS, dumps, file_sha256, jsonl_lines, load_jsonl, read_text, run_dir, split_rows, write_jsonl, write_text
from .gate import band, no_change_halfwidth, paired_delta, rows_for_indifference
from .judge import ClaudeJudge, Judge, pick_few_shots
from .metrics import wilson
from .openai_compatible import ChatJudge
from .report import markdown, run_url
from .runner import Budget, judge_rows


def score_rows(rows: list[dict], judge: Judge | None, workers: int = 4, budget: Budget | None = None,
               judge_id: str | None = None) -> list[dict]:
    """Code checks on every row, then the judge on the rows that pass them all.

    With no judge, the code checks decide. `judge_id` is saved on judged rows,
    so a later run can tell whether the same judge scored its baseline.
    """
    results: dict[str, dict] = {}
    to_judge = []
    for row in rows:
        checks = run_checks(row)
        failed = [c for c in checks if not c.passed]
        results[row["id"]] = {
            "id": row["id"],
            "query": row["query"],
            "response": row["response"],
            "must_pass": bool(row.get("must_pass")),
            **({"labels": row["labels"]} if row.get("labels") else {}),
            "checks": {c.name: c.passed for c in checks},
            "check_failures": [f"{c.name}: {c.detail}" for c in failed],
            "judged": False,
            "judge": None,
            "judge_id": None,
            "critique": None,
            "served_by": None,
            "fallback_used": None,
            "error": None,
        }
        if not failed:
            to_judge.append(row)
    for outcome in judge_rows(judge, to_judge, workers=workers, budget=budget) if judge else []:
        r = results[outcome.row["id"]]
        r.update(judged=True, judge_id=judge_id)
        if outcome.verdict:
            r.update(judge=outcome.verdict.label, critique=outcome.verdict.critique,
                     served_by=outcome.verdict.model, fallback_used=outcome.verdict.fallback_used)
        else:
            r["error"] = outcome.error
    for r in results.values():
        if r["error"]:
            r["passed"] = None  # unknown: excluded from rates, reported separately
        else:
            r["passed"] = not r["check_failures"] and (r["judge"] == "PASS" or judge is None)
    return [results[row["id"]] for row in rows]


def rogan_gladen(observed: float, pass_recall: float | None, fail_recall: float | None) -> float | None:
    """Rogan-Gladen correction for judge error (point estimate only)."""
    values = (observed, pass_recall, fail_recall)
    if any(v is None or v != v for v in values):
        return None
    denom = pass_recall + fail_recall - 1
    if denom <= 0:
        return None
    return min(1.0, max(0.0, (observed + fail_recall - 1) / denom))


def corrected_pass_rate(results: list[dict], pass_recall: float | None, fail_recall: float | None) -> float | None:
    """Correct only the judged rows, then put the code-check failures back in.

    Rows that failed a code check never reached the judge, so judge error
    doesn't apply to them: they stay failed.
    """
    known = [r for r in results if r["passed"] is not None]
    judged = [r for r in known if r["judged"] and not r["check_failures"]]
    if not known or not judged:
        return None
    observed = sum(1 for r in judged if r["judge"] == "PASS") / len(judged)
    corrected = rogan_gladen(observed, pass_recall, fail_recall)
    if corrected is None:
        return None
    return corrected * len(judged) / len(known)


@dataclass
class Baseline:
    passed: dict[str, bool] = field(default_factory=dict)  # pass or fail per scored id
    must_pass: set[str] = field(default_factory=set)
    ids: set[str] = field(default_factory=set)  # every id, scored or not
    judge_ids: set[str] = field(default_factory=set)
    judged: bool | None = None  # False: code checks only. None: the file doesn't say

    def judge_problem(self, judge_id: str | None) -> str | None:
        """Pass rates are comparable only when the same judge, or none, produced both."""
        if judge_id is None:
            return ("the baseline used a judge and this run is code checks only, so their pass rates mean different things"
                    if self.judged else None)
        if self.judged is False:
            return "the baseline is code checks only and this run used a judge, so their pass rates mean different things"
        if self.judge_ids - {judge_id}:
            return "the baseline was scored by a different judge (model, effort, prompt or few-shots); score it again with this one"
        return None


def read_baseline(path: str) -> Baseline:
    base = Baseline()
    for lineno, line in jsonl_lines(path):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: not valid JSON; --baseline takes a results.jsonl from an earlier run") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or "passed" not in row:
            raise ValueError(f"{path}:{lineno}: missing 'id' or 'passed'; --baseline takes a results.jsonl from an earlier run")
        base.ids.add(row["id"])
        if row["passed"] is not None:
            base.passed[row["id"]] = bool(row["passed"])
        if row.get("must_pass"):
            base.must_pass.add(row["id"])
        if row.get("judge_id"):
            base.judge_ids.add(str(row["judge_id"]))
        if row.get("judged"):
            base.judged = True
        elif row.get("judged") is False and row["passed"] and base.judged is None:
            base.judged = False  # it passed without a judge
    if not base.passed:
        raise ValueError(f"{path}: no scored rows")
    return base


def show_ids(ids: list[str], limit: int | None = 10) -> str:
    """Ids for a message, with line breaks escaped so an id can't start an output
    line of its own (on GitHub Actions a line that starts with :: is a command)."""
    shown = ids if limit is None else ids[:limit]
    text = ", ".join(i.replace("\r", "\\r").replace("\n", "\\n") for i in shown)
    return text + (", ..." if limit is not None and len(ids) > limit else "")


def annotation_text(text: str) -> str:
    """Escape a GitHub Actions annotation message (ids come from your data)."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def read_calibration(path: str) -> dict:
    try:
        data = json.loads(read_text(path))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: not valid JSON; --calibration takes a calibrate summary.json") from exc
    if not isinstance(data, dict) or "judge" not in data or "report" not in data:
        raise ValueError(f"{path}: --calibration takes the summary.json from a calibrate run")
    return data


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog=f"python -m {__spec__.name}", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="JSONL of outputs to score (id, query, response)")
    p.add_argument("--rubric", default=None, help="the judge's rubric file (required unless --checks-only)")
    p.add_argument("--checks-only", action="store_true", help="run the code checks and no judge: no key, no cost")
    p.add_argument("--labeled", default=None, help="labeled JSONL whose train split supplies few-shots")
    p.add_argument("--seed", type=int, default=42, help="split seed; match the calibration run")
    p.add_argument("--few-shots", type=int, default=4, help="few-shot count; match the calibration run")
    p.add_argument("--calibration", default=None, help="calibrate summary.json, used to correct the pass rate")
    p.add_argument("--baseline", default=None, help="earlier results.jsonl to compare against")
    p.add_argument("--indifference", type=float, default=0.01, help="ship when the whole interval is within this")
    p.add_argument("--minor-regression", type=float, default=0.02, help="a sure drop up to this is investigate")
    p.add_argument("--min-paired", type=int, default=30, help="fewest paired rows a ship can rest on")
    p.add_argument("--fail-on", default="hold,investigate",
                   help="which of hold and investigate exit 1; block and invalid always do "
                        "(CI: investigate reports a hold for a person to read)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", default=RUNS, help="where the run folder goes (default: %(default)s)")
    add_judge_options(p)
    args = p.parse_args(argv)
    if args.checks_only and (args.rubric or args.labeled or args.calibration):
        p.error("--checks-only runs no judge, so it takes no --rubric, --labeled or --calibration")
    if not args.checks_only and not args.rubric:
        p.error("--rubric is required, unless you pass --checks-only to run without a judge")
    fail_on = {v.strip() for v in args.fail_on.split(",") if v.strip()}
    if not fail_on <= {"hold", "investigate", "block", "invalid"}:
        p.error("--fail-on takes a comma list of hold and investigate; block and invalid always fail")

    # Check every input before spending anything on judge calls.
    try:
        budget = Budget.from_env()
        rows = load_jsonl(args.data)
        base = read_baseline(args.baseline) if args.baseline else None
        calibration = read_calibration(args.calibration) if args.calibration else None
        labeled = load_jsonl(args.labeled, require_label=True) if args.labeled else None
        config = None if args.checks_only else judge_config(args, read_text(args.rubric))
        if config:
            check_budget(budget, config)
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    if config and labeled is not None:
        train, _, _ = split_rows(labeled, seed=args.seed)
        config.few_shots = pick_few_shots(train, n=args.few_shots)
        for label in ("PASS", "FAIL"):
            if config.few_shots and label not in {r.get("label") for r in config.few_shots}:
                print(f"warning: the few-shots have no {label} example: train holds none; label more rows", file=sys.stderr)

    problems: list[str] = []
    calibration_ok = False
    flip_rate = 0.0
    if calibration and config:
        bar = calibration.get("bar") or {}
        if calibration["judge"] != config.describe():
            problems.append("this judge (model, effort, prompt or few-shots) differs from the calibrated one; calibrate again")
        elif calibration.get("split") != "test" or not bar.get("passed"):
            problems.append("the calibration record isn't a passing test read; calibrate on dev until it clears the bar, then read test")
        else:
            calibration_ok = True
        flips, scored = calibration.get("label_flips_across_repeats"), calibration.get("report", {}).get("n")
        if flips is not None and scored:
            flip_rate = flips / scored

    try:
        judge = None if config is None else ChatJudge(config) if config.base_url else ClaudeJudge(config)
        results = score_rows(rows, judge, workers=args.workers, budget=budget,
                             judge_id=config.fingerprint if config else None)
    except Exception as exc:
        problem = setup_problem(exc)
        if problem is None:
            raise
        print(problem, file=sys.stderr)
        return 2
    out_dir = run_dir(args.out, "eval")
    out_dir.mkdir(parents=True)
    write_jsonl(out_dir / "results.jsonl", results)  # paid for: save before anything else can fail
    if config:
        write_text(out_dir / "rubric.md", config.rubric)

    known = [r for r in results if r["passed"] is not None]
    passed = sum(1 for r in known if r["passed"])
    rate = passed / len(known) if known else float("nan")
    lo, hi = wilson(passed, len(known))
    check_fails = Counter(name for r in results for name, ok in r["checks"].items() if not ok)
    judge_fails = sum(1 for r in results if r["judge"] == "FAIL")
    must_fail = [r["id"] for r in results if r["must_pass"] and r["passed"] is False]
    errors = [r for r in results if r["error"]]
    fallbacks = sum(1 for r in results if r.get("fallback_used"))
    if errors:
        problems.append(f"{len(errors)} rows have no verdict (refusal, budget or bad output); see results.jsonl")
    if fallbacks:
        problems.append(f"{fallbacks} verdicts came from a fallback model, not the calibrated judge")

    summary: dict = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judge": config.describe() if config else None,
        "judge_id": config.fingerprint if config else None,
        "dataset": {"path": args.data, "sha256": file_sha256(args.data)},
        "n": len(results),
        "scored": len(known),
        "pass_rate": rate,
        "pass_rate_ci": [lo, hi],
        "check_failures": dict(check_fails),
        "judge_failures": judge_fails,
        "fallback_verdicts": fallbacks,
        "must_pass_failures": must_fail,
        "errors": len(errors),
        "estimated_cost_usd": round(budget.spent_usd, 4),
        "windows": {"indifference": args.indifference, "minor_regression": args.minor_regression},
    }
    if calibration_ok:
        cr = calibration["report"]
        summary["pass_rate_corrected"] = corrected_pass_rate(results, cr.get("pass_recall"), cr.get("fail_recall"))

    # Without a baseline there is nothing to compare: this run becomes the baseline.
    verdict = "baseline"
    if base is not None:
        judge_problem = base.judge_problem(summary["judge_id"])
        if judge_problem:
            problems.append(judge_problem)
        cand = {r["id"]: bool(r["passed"]) for r in known}
        unpaired = sorted(set(cand) - set(base.passed))
        if unpaired:
            problems.append(f"{len(unpaired)} ids have no scored row in the baseline and weren't compared: {show_ids(unpaired)}")
        # Every baseline id counts here, scored or not, so a regression row that had
        # no verdict in the baseline still blocks when this run drops it.
        absent = sorted(base.ids - {r["id"] for r in results})
        if absent:
            problems.append(f"{len(absent)} baseline ids are missing from this run: {show_ids(absent)}")
        absent_must = sorted(set(absent) & base.must_pass)
        if absent_must:
            # A regression row the candidate didn't produce can't count as passing.
            must_fail = must_fail + absent_must
            summary["must_pass_failures"] = must_fail
        if not set(cand) & set(base.passed):
            problems.append("the baseline shares no scored ids with this run, so nothing was compared")
        else:
            d = paired_delta(base.passed, cand)
            verdict = band(d, indifference=args.indifference, minor_regression=args.minor_regression)
            if d.n < args.min_paired:
                problems.append(f"only {d.n} paired rows; a verdict needs at least {args.min_paired}")
            summary["vs_baseline"] = {
                "n": d.n, "baseline_rate": d.baseline_rate, "candidate_rate": d.candidate_rate,
                "delta": d.delta, "ci": list(d.ci), "band": verdict, "unpaired_ids": unpaired, "missing_ids": absent,
                "paired_counts": {"both_pass": d.both_pass, "baseline_only": d.baseline_only,
                                  "candidate_only": d.candidate_only, "both_fail": d.both_fail},
            }
    # The gate set's resolution: how wide the interval is for an unchanged
    # candidate, and how many rows the indifference window needs.
    res_n, res_rate = (summary["vs_baseline"]["n"], summary["vs_baseline"]["baseline_rate"]) if "vs_baseline" in summary else (len(known), rate)
    notes: list[str] = []
    if res_n and res_rate == res_rate and (config or base):  # a smoke run compares nothing
        half = no_change_halfwidth(res_n, res_rate, flip_rate)
        needed = rows_for_indifference(res_rate, args.indifference, start=res_n, flip_rate=flip_rate)
        summary["resolution"] = {"n": res_n, "flip_rate": flip_rate, "no_change_halfwidth": half,
                                 "rows_for_indifference": needed}
        flips_text = (f" and the judge flipping {flip_rate:.1%} of labels between runs" if flip_rate
                      else " and a judge that never flips a label")
        if half > args.indifference:
            notes.append(
                f"with {res_n} rows at this pass rate{flips_text}, an unchanged candidate's interval is at least "
                f"+-{half:.3f}, wider than the {args.indifference:.3f} indifference window, so a candidate can't ship by "
                f"staying the same. This is a floor: regenerated outputs and judge noise widen it. Size the window from an "
                f"A/A run (score the unchanged system twice and compare)"
                + (f", or grow the gate set past {needed} rows" if needed else "")
            )
    summary["notes"] = notes
    # Integrity problems mean the measurement itself can't be trusted, so they
    # always fail, whatever --fail-on says. --fail-on only decides whether an
    # honest hold (an interval too wide to call) or an investigate fails.
    if must_fail:
        verdict = "block"
    elif problems:
        verdict = "invalid"
    summary["verdict"] = verdict
    summary["problems"] = problems
    write_text(out_dir / "summary.json", dumps(summary, indent=2) + "\n")
    report = markdown(summary, results, base.passed if base else None, run_url())
    write_text(out_dir / "report.md", report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):  # the run's page on GitHub Actions
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(report)

    print(f"pass-all rate {rate:.3f}  95% CI [{lo:.2f}, {hi:.2f}]  n={len(known)}  "
          f"judge={config.name if config else 'none (code checks only)'}")
    if summary.get("pass_rate_corrected") is not None:
        print(f"  corrected for judge error: {summary['pass_rate_corrected']:.3f} (point estimate)")
    for name, count in sorted(check_fails.items()):
        print(f"  code check {name}: {count} failed")
    if config:
        print(f"  judge: {judge_fails} failed")
    if "vs_baseline" in summary:
        v = summary["vs_baseline"]
        print(f"  vs baseline: {v['baseline_rate']:.3f} -> {v['candidate_rate']:.3f}  delta {v['delta']:+.3f}  "
              f"95% CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  n={v['n']}  band={v['band']}")
    if must_fail:
        print(f"  regression set failures: {show_ids(must_fail, limit=None)}")
    for reason in problems:
        print(f"  problem: {reason}")
    for note in notes:
        print(f"  note: {note}")
    print(f"  estimated cost ${summary['estimated_cost_usd']:.2f}")
    print(f"verdict: {verdict.upper()}   wrote {out_dir}")
    failed = verdict in ("block", "invalid") or verdict in fail_on
    if os.environ.get("GITHUB_ACTIONS") == "true" and verdict not in ("ship", "baseline"):
        # Show the verdict on the pull request even when it doesn't fail the job.
        level = "error" if failed else "warning"
        details = list(problems)
        if must_fail:
            details.append(f"regression rows failed: {show_ids(must_fail, limit=None)}")
        if "vs_baseline" in summary:
            v = summary["vs_baseline"]
            details.append(f"delta {v['delta']:+.3f}, 95% CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], n={v['n']}")
        details.append("read the rows in results.jsonl (the eval-run artifact in CI)")
        print(f"::{level} title=Release gate {verdict.upper()}::{annotation_text('; '.join(details))}")
    return 1 if failed else 0


if __name__ == "__main__":
    run(main)
