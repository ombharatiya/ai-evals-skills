"""The result of an eval run as Markdown, for a pull request comment or the job summary.

Text that comes from your data (ids, critiques) always goes inside a code
span, so it can't mention people, add links or break the table.
"""
from __future__ import annotations

import os
from typing import Any

MAX_ROWS = 20
RELEASE_GATES = "https://www.aievals.co/learn/production/release-gates"
MARKER = "<!-- ai-evals -->"  # how CI finds its earlier comment and updates it


def code(text: Any, limit: int = 200) -> str:
    """Text from the data as a one-line code span that is safe inside a table."""
    flat = " ".join(str(text).split())
    if len(flat) > limit:
        flat = flat[:limit - 3].rstrip() + "..."
    return "`" + flat.replace("`", "'").replace("|", "\\|") + "`" if flat else ""


def why(row: dict) -> str:
    """Why this row failed: the code checks, or what the judge said."""
    return code("; ".join(row["check_failures"]) or row["critique"] or row["error"] or "")


def _points(window: float) -> str:
    return f"{window * 100:g}-point"


def _verdict_text(summary: dict) -> str:
    vs, windows = summary.get("vs_baseline"), summary["windows"]
    verdict = summary["verdict"]
    if summary["must_pass_failures"]:
        return "A row of the regression set fails, and that blocks a release whatever the average says."
    if verdict == "invalid":
        return "The measurement can't be trusted, so it says nothing about the change yet. Fix the problems below and run again."
    if verdict == "baseline" and not summary["judge"]:
        return "Code checks ran on every row, and no baseline was given to compare with."
    if verdict == "baseline":
        return "There is no baseline to compare with. Keep this run's `results.jsonl` as the baseline for the next one."
    if verdict == "ship" and vs["ci"][0] > 0:
        return "The new version is better: the whole interval is above zero."
    if verdict == "ship":
        return f"No change worth acting on: the whole interval is inside the {_points(windows['indifference'])} indifference window."
    if verdict == "hold":
        return (f"This run can't tell the change from no change: the interval contains zero and reaches past the "
                f"{_points(windows['indifference'])} indifference window. Someone should read the rows that changed and decide.")
    if verdict == "investigate":
        return (f"The new version is worse, by less than the {_points(windows['minor_regression'])} minor-regression window. "
                "Read about 50 traces from the part that got worse, and ship only with a written reason.")
    return f"The new version is worse, by more than the {_points(windows['minor_regression'])} minor-regression window."


def _rows_table(title: str, rows: list[dict]) -> list[str]:
    lines = ["<details open>", f"<summary>{title}: {len(rows)}</summary>", "", "| Id | Why |", "|---|---|"]
    lines += [f"| {code(r['id'], 80)} | {why(r)} |" for r in rows[:MAX_ROWS]]
    if len(rows) > MAX_ROWS:
        lines.append(f"| {len(rows) - MAX_ROWS} more | in `results.jsonl` |")
    return lines + ["", "</details>", ""]


def run_url() -> str | None:
    """The page of this GitHub Actions run, which has the eval-run artifact."""
    server, repo, run = (os.environ.get(name) for name in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID"))
    return f"{server}/{repo}/actions/runs/{run}" if server and repo and run else None


def markdown(summary: dict, results: list[dict], baseline: dict[str, bool] | None, url: str | None = None) -> str:
    vs = summary.get("vs_baseline")
    rate, (lo, hi), n = summary["pass_rate"], summary["pass_rate_ci"], summary["scored"]
    lines = [MARKER, f"### Evals{'' if summary['judge'] else ', code checks only'}: {summary['verdict'].upper()}", "",
             "| Metric | Baseline | Candidate | Difference | 95% CI | N | Band |", "|---|---|---|---|---|---|---|"]
    if vs:
        lines.append(f"| Pass-all rate | {vs['baseline_rate']:.3f} | {vs['candidate_rate']:.3f} | {vs['delta']:+.3f} | "
                     f"[{vs['ci'][0]:+.3f}, {vs['ci'][1]:+.3f}] | {vs['n']} | {vs['band']} |")
    elif n:
        lines.append(f"| Pass-all rate | | {rate:.3f} | | [{lo:.3f}, {hi:.3f}] | {n} | |")
    must = [r for r in results if r["must_pass"]]
    if must or summary["must_pass_failures"]:
        # A regression row that is missing from this run counts as one that failed.
        absent = [i for i in summary["must_pass_failures"] if i not in {r["id"] for r in must}]
        passed, total = sum(1 for r in must if r["passed"]), len(must) + len(absent)
        lines.append(f"| Regression set | | {passed}/{total} | | | {total} | {'ship' if passed == total else 'block'} |")
    lines += ["", f"Verdict: **{summary['verdict'].upper()}**. {_verdict_text(summary)}", ""]

    if summary["problems"]:
        lines.append("Problems:")
        for problem in summary["problems"]:
            text, _, ids = problem.partition(": ")
            lines.append(f"- {text}" + (f": {code(ids)}" if ids else ""))
        lines.append("")
    if summary["must_pass_failures"]:
        by_id = {r["id"]: r for r in results}
        missing = {"check_failures": ["missing from this run"], "critique": None, "error": None}
        lines += _rows_table("Regression set, fails", [{**missing, "id": i, **by_id.get(i, {})} for i in summary["must_pass_failures"]])
    failing = [r for r in results if r["passed"] is False and r["id"] not in summary["must_pass_failures"]]
    if baseline is None:
        if failing:
            lines += _rows_table("Fails", failing)
    else:
        worse = [r for r in failing if baseline.get(r["id"])]
        better = sum(1 for r in results if r["passed"] and baseline.get(r["id"]) is False)
        if worse:
            lines += _rows_table("Passed before, fails now", worse)
        if better:
            lines += [f"Failed before, passes now: {better}.", ""]
    if summary["verdict"] == "hold":
        lines += [f"Note: {note}." for note in summary["notes"]] + [""]

    judge = summary["judge"]
    who = (f"Judge: {code(judge['model'])}" + (f", effort {code(judge['effort'])}" if judge["effort"] else "")
           + f", rubric `{judge['rubric_sha256'][:8]}`") if judge else "No judge"
    lines.append(f"{who}; dataset {code(summary['dataset']['path'])} @ `{summary['dataset']['sha256'][:8]}`; "
                 f"about ${summary['estimated_cost_usd']:.2f}. "
                 + (f"[Every row is in the eval-run artifact]({url}). " if url else "") + f"[How to read this]({RELEASE_GATES})")
    return "\n".join(lines) + "\n"
