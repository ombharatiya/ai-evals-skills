"""Check what a repo's evals are missing, with a file and line for each claim.

Four answers are possible: FIX (found a problem, or found nothing where there
should be something), CHECK (files alone can't settle it), OK, and not
applicable. The checks follow https://www.aievals.co and are ordered by how
badly each problem misleads you.
"""
from __future__ import annotations

import argparse
import ast
import re
import textwrap
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import stats
from .scan import Repo, Source, Spot, prompts_text, scan, text_key
from .term import REPO, bold, dim, green, one_line, pct, program, red, shell_arg, yellow
from .traces import InputError, dumps, normalize, plural, shorten

GUIDE = "https://www.aievals.co/"


@dataclass
class Finding:
    key: str
    status: str  # fix, check, ok or n/a
    title: str
    detail: str = ""
    fix: str = ""
    run: str = ""  # a command that helps, without the program's name
    link: str = ""
    evidence: List[Spot] = field(default_factory=list)


# --- how verdicts are read ------------------------------------------------------

OPPOSITES = {"correct": "incorrect", "valid": "invalid", "safe": "unsafe", "relevant": "irrelevant", "consistent": "inconsistent",
             "supported": "unsupported", "faithful": "unfaithful", "accurate": "inaccurate", "appropriate": "inappropriate",
             "helpful": "unhelpful", "acceptable": "unacceptable", "satisfied": "unsatisfied", "compliant": "noncompliant"}
VERDICT_WORDS = set(OPPOSITES) | set(OPPOSITES.values()) | {"yes", "no", "pass", "fail", "passed", "failed", "true", "false", "accept", "reject"}
# What a container must look like to be the judge's text, rather than a list or a dict's keys.
TEXTLIKE = re.compile(r"text|response|output|content|completion|answer|reply|raw|verdict\b|message|judg(e)?ment|generation|\.(lower|upper|strip|casefold)\(\)"
                      r"|\.to(Lower|Upper)Case\(\)|\.trim\(\)", re.I)


def _word(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("lower", "upper"):
        node = node.func.value
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip(" .:\"'<>/[]*").lower()
    return None


def _trap(found: List[str]) -> str:
    """Why searching for these words goes wrong, as concretely as the words allow."""
    for good, bad in OPPOSITES.items():
        if good in found and bad in found:
            return f'"{bad}" contains "{good}", so the result depends on which one is looked for first, and a critique that uses either word can flip it.'
        if good in found:
            return f'"{bad}" contains "{good}", so every reply that says "{bad}" counts as a pass.'
    if "no" in found:
        return '"no" is inside words such as "not", "know" and "cannot", so the wrong branch can match.'
    word = next((w for w in found if w in ("pass", "yes", "true", "accept", "passed")), found[0])
    return f'A critique that mentions the word (for example "does not {word if word != "passed" else "pass"}") can flip the verdict.'


def substring_verdicts(source: Source) -> Tuple[List[Spot], List[str]]:
    if source.tree is None:
        spots, found = [], []
        pattern = re.compile(r"([\w.()\[\]?]+)\.includes\(\s*[\"'`]([^\"'`]{2,20})[\"'`]\s*\)")
        for match in pattern.finditer(source.code):
            word = match.group(2).strip(" .:\"'").lower()
            if word in VERDICT_WORDS and TEXTLIKE.search(match.group(1)):
                spots.append(source.spot(1 + source.code.count("\n", 0, match.start())))
                found.append(word)
        return spots, found
    lists: Dict[str, List[str]] = {}
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
            items = [_word(item) for item in node.value.elts]
            for target in node.targets:
                if isinstance(target, ast.Name) and items and all(items):
                    lists[target.id] = [i for i in items if i]
    loops: Dict[str, List[str]] = {}  # `for grade in GRADES: if grade in text`
    for node in ast.walk(source.tree):
        if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
            if isinstance(node.iter, ast.Name) and node.iter.id in lists:
                loops[node.target.id] = lists[node.iter.id]
            elif isinstance(node.iter, (ast.List, ast.Tuple)):
                loops[node.target.id] = [w for w in map(_word, node.iter.elts) if w]
    spots, found = [], []
    for node in ast.walk(source.tree):
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn))):
            continue
        word = _word(node.left)
        words = [word] if word else loops.get(node.left.id, []) if isinstance(node.left, ast.Name) else []
        words = [w for w in words if w in VERDICT_WORDS]
        container = node.comparators[0]
        if words and not isinstance(container, (ast.List, ast.Tuple, ast.Set, ast.Dict)) and TEXTLIKE.search(_code(source, container)):
            spots.append(source.spot(node.lineno))
            found += words
    return spots, found


def _code(source: Source, node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def check_parsing(repo: Repo) -> Finding:
    spots, found = [], []
    for source in repo.evals:
        s, w = substring_verdicts(source)
        spots += s
        found += w
    if spots:
        return Finding("exact-parsing", "fix", "Verdicts are read by searching the judge's text for a word", _trap(found),
                       "Have the judge return JSON with one PASS or FAIL field, and compare that field exactly.",
                       link="learn/llm-as-judge/judge-prompt-structure", evidence=spots)
    if not repo.judges:
        return Finding("exact-parsing", "n/a", "How verdicts are read")
    return Finding("exact-parsing", "ok", "No verdict is read by searching the judge's text for a word")


# --- labels ---------------------------------------------------------------------------


def _to_read(repo: Repo) -> str:
    """The largest file of questions and answers in the repo, ready to paste into a command."""
    return shell_arg(max(repo.outputs, key=lambda o: o[1])[0]) if repo.outputs else "your-outputs.jsonl"


def _biggest(repo: Repo) -> List[Spot]:
    ranked = sorted(repo.labeled, key=lambda d: -len(d.rows))
    return [Spot(d.path, 0, f"{plural(len(d.rows), 'row')}, field {d.label_field!r}: {d.passes} PASS, {d.fails} FAIL") for d in ranked]


def check_labels(repo: Repo) -> Finding:
    link = "learn/error-analysis/open-coding-workflow"
    if repo.labeled:
        return Finding("human-labels", "ok", "There is data with pass/fail labels. Make sure a person wrote them", link=link, evidence=_biggest(repo))
    if repo.hosted:
        return Finding("human-labels", "check", "No labeled file in the repo", f"You use {shorten(repo.hosted)}, so labels may live there. If they do, "
                       "confirm a person wrote them and that you can export them.", link=link)
    if repo.examples:
        return Finding("human-labels", "fix", "The only labels are example data", "They came with the harness and say nothing about your app.",
                       "Have the person who knows the product best label about 100 real outputs.", f"view {_to_read(repo)}", link,
                       [Spot(name, 0, "example data") for name in repo.examples])
    if not repo.judges:
        return Finding("human-labels", "check", "No file holds pass/fail labels written by a person",
                       "That's fine while code decides every verdict. An LLM judge needs them, and reading outputs is how you find what to check.",
                       "", f"view {_to_read(repo)}", link)
    return Finding("human-labels", "fix", "No file holds pass/fail labels written by a person",
                   "Without them, nothing shows whether a score matches what a person would say.",
                   "Have the person who knows the product best label about 100 real outputs.", f"view {_to_read(repo)}", link)


def check_enough(repo: Repo) -> Finding:
    if not repo.labeled:
        return Finding("enough-labels", "n/a", "Enough labels in each class")
    best = max(repo.labeled, key=lambda d: min(d.passes, d.fails))
    small, n = min((("FAIL", best.fails), ("PASS", best.passes)), key=lambda x: x[1])
    if n >= 30:
        return Finding("enough-labels", "ok", f"At least 30 labels in each class ({best.path})", link="techniques/golden-datasets")
    detail = f"The largest labeled file has no {small} rows, so nothing tests that side of the judge." if n == 0 else \
        f"Even a judge that gets all {n} {small} rows right might really be right only {pct(stats.wilson(n, n)[0], 0)} of the time."
    return Finding("enough-labels", "fix", f"Too few {small} labels", detail, "Label more until each class has at least 30.",
                   link="learn/llm-as-judge/calibration-to-humans", evidence=_biggest(repo)[:1])


def check_splits(repo: Repo) -> Finding:
    title = "Labeled data is clean"
    link = "learn/datasets/construction"
    if not repo.labeled:
        return Finding("clean-data", "n/a", title)
    problems: List[Tuple[str, Spot]] = []
    where: Dict[str, Dict[str, str]] = defaultdict(dict)
    prompts = list(prompts_text(repo))
    for data in repo.labeled:
        split_in_name = re.search(r"(?:^|[/_.-])(train|dev|val|valid|validation|test|holdout)(?=[/_.-]|$)", data.path, re.I)
        seen: Dict[str, Optional[bool]] = {}
        clashes = leaked = 0
        for row, label in zip(data.rows, data.labels):
            key = text_key(row)
            if not key:
                continue
            answer = " ".join(normalize(row).response.lower().split())
            split = str(row.get("split") or (split_in_name.group(1) if split_in_name else "")).lower()
            if split:
                where[key + "\0" + answer][split] = data.path
            if label is not None and seen.setdefault(key + "\0" + answer, label) != label:
                clashes += 1
            leaked += any(len(text) >= 40 and text in prompt for text in (key, answer) for _, prompt in prompts)
        if clashes:
            problems.append((f"{plural(clashes, 'answer')} labeled both PASS and FAIL", Spot(data.path, 0, f"{plural(clashes, 'conflicting row')}")))
        if leaked:
            problems.append(("labeled rows appear word for word in a prompt, so the judge has seen the answers",
                             Spot(data.path, 0, f"{plural(leaked, 'row')} also in a prompt")))
    crossed = [spots for spots in where.values() if len(spots) > 1]
    if crossed:
        problems.append((f"{plural(len(crossed), 'row')} in more than one split", Spot(" and ".join(sorted(set(crossed[0].values()))), 0, "")))
    if problems:
        return Finding("clean-data", "fix", "Labeled data has rows that give a false score", "Found " + "; ".join(p for p, _ in problems) + ".",
                       "Settle conflicting labels, and keep each row in one split and out of the prompt.", link=link, evidence=[s for _, s in problems])
    return Finding("clean-data", "ok", "No row has two labels, sits in two splits or appears in a prompt", link=link)


# --- the judge ----------------------------------------------------------------------------

SCALE = re.compile(
    r"\b(?:scores?|scored|rate|rated|ratings?|scale|grade|graded|points?|rank)\b[^\n]{0,60}?\b(?:0|1|one|zero)\s*(?:-|to|and|through|\u2013)\s*(?:5|7|10|100|five|seven|ten)\b"
    r"|\b(?:0|1)\s*(?:-|to|\u2013)\s*(?:5|7|10|100)\b[^\n]{0,20}\b(?:scale|score|rating|points?)\b|\[score\]\s*/\s*\d+|\bout of (?:5|7|10|100)\b[^\n]{0,30}\b(?:score|rating)\b"
    r"|\b(?:score|rating)\b[^\n]{0,30}\bout of (?:5|7|10|100)\b"
    r"|\b(?:scale|scores?|rating)\b[^\n]{0,20}\b(?:of|from|between)\s+0(?:\.0)?\s*(?:-|to|and)\s*1(?:\.0)?\b", re.I)
SCALE_CODE = re.compile(r"Literal\[\s*[01]\s*,\s*[12]\s*,\s*[23]\s*,\s*[34]|\bge=[01]\s*,\s*le=(?:5|7|10|100)\b|\.min\([01]\)\.max\((?:5|7|10|100)\)")


def check_binary(repo: Repo) -> Finding:
    link = "learn/llm-as-judge/judge-prompt-structure"
    spots = repo.find(SCALE, prompts_only=True) + repo.find(SCALE_CODE)
    if spots:
        return Finding("binary-verdicts", "fix", "A judge scores on a scale", "Two people rarely agree on what a 3 means, so a scale can't be checked against labels, "
                       "and an average of 3.7 doesn't say what to fix.", "Ask one yes-or-no question per failure mode, and count the PASS rate.", link=link, evidence=spots)
    if not repo.judges:
        return Finding("binary-verdicts", "n/a", "Judges answer pass or fail")
    return Finding("binary-verdicts", "ok", "No judge uses a scoring scale", link=link)


BY_CLASS = re.compile(r"\b(?:tpr|tnr)\b|true[_ -]?(?:positive|negative)|sensitivity\W+(?:and\W+)?specificity|kappa|confusion[_ ]?matrix|(?:pass|fail)[_ ]recall", re.I)
OVERALL = re.compile(r"\b(?:accuracy|agreement)(?:_\w+)?\b", re.I)


def check_tested(repo: Repo) -> Finding:
    link = "learn/llm-as-judge/calibration-to-humans"
    if not repo.judges:
        return Finding("judge-tested", "n/a", "The judge is tested against people")
    by_class = repo.find(BY_CLASS)
    if by_class:
        return Finding("judge-tested", "ok", "The judge is measured on good and bad answers separately", link=link, evidence=by_class)
    overall = repo.find(OVERALL)
    how = "Compare its verdicts with the labels, good and bad answers separately. Trust it once both recalls reach 90%."
    run = "check-judge labels.jsonl verdicts.jsonl"
    if overall and repo.labeled:
        return Finding("judge-tested", "fix", "The judge is only checked by overall accuracy or agreement",
                       "If 90% of answers are good, a judge that always says PASS scores 90%.", how, run, link, overall)
    return Finding("judge-tested", "fix", "Nothing compares the judge with a person's labels", "An untested judge's score is a guess.", how, run, link, repo.judges)


LATEST = re.compile(r"[\"'\s:=](?:[\w./-]*(?:gpt|claude|gemini|mistral|llama|command|grok|deepseek)[\w./-]*-latest)\b", re.I)
# "gpt-5" is an alias that OpenAI can point at a newer snapshot; "gpt-5-2025-08-07" stays what it is. `"gpt-5" in name` picks no model.
UNDATED = re.compile(r"[\"'](?:openai[/:])?(?:gpt-\d|o\d(?=[\"'-]))(?![\w.-]*-\d{4})[\w.-]*[\"'](?!\s+(?:not\s+)?in\b)")
MODEL = re.compile(r"\b(?:gpt-\d|o\d-|claude-|gemini-\d|mistral-|llama-?\d|command-r)", re.I)


def check_pinned(repo: Repo) -> Finding:
    link = "learn/production/drift-detection"
    spots, moves = repo.find(LATEST), "The provider can swap the model overnight, and your scores move without a change on your side."
    if spots:
        return Finding("pinned-judge", "fix", 'A judge uses a "-latest" model', moves,
                       "Name an exact model version, and test the judge again when you change it.", link=link, evidence=spots)
    undated = repo.find(UNDATED)
    if undated:
        return Finding("pinned-judge", "check", "An eval names an OpenAI model without a date", "That can be an alias that moves to a newer snapshot. "
                       "If the model's page lists a dated one, name that.", link=link, evidence=undated)
    if not repo.find(MODEL):
        return Finding("pinned-judge", "n/a", "The judge's model is pinned")
    return Finding("pinned-judge", "ok", 'No eval uses a "-latest" model')


# --- what is measured and reported ------------------------------------------------------------

OVERLAP = re.compile(r"\b(?:rouge\w*|bleu\w*|bert[_-]?score|meteor)\b", re.I)


def check_metrics(repo: Repo) -> Finding:
    spots = repo.find(OVERLAP)
    if not spots:
        return Finding("task-metrics", "n/a", "Metrics measure the task")
    return Finding("task-metrics", "check", "A metric counts shared words with a reference (ROUGE, BLEU or similar)",
                   "A fluent wrong answer can score high and a correct one in other words can score low. That's fine as an extra signal, not as the verdict.",
                   "Decide releases on checks for the failures you found while reading outputs.",
                   link="learn/error-analysis/failure-mode-taxonomies", evidence=spots)


INTERVAL = re.compile(r"\bwilson\w*|bootstrap|confidence[_ ]?interval|\bconf_?int\b|newcombe|clopper|proportion_confint|\bstd_err\b|standard[_ ]error|\bci[_ ]?(?:95|low|high|lo|hi)\b|95% ?ci", re.I)


def check_intervals(repo: Repo) -> Finding:
    link = "learn/statistics/confidence-intervals"
    spots = repo.find(INTERVAL)
    if spots:
        return Finding("intervals", "ok", "Results come with an interval", link=link, evidence=spots)
    return Finding("intervals", "fix", "Results are reported without an interval", "34 of 40 is 85%, but the true rate could be anywhere from 71% to 93%.",
                   "Print the interval next to every rate.", "rate 34/40", link)


BASELINE = re.compile(r"\bbaseline_\w+|\w+_baseline\b|--baseline\b|[\"']baseline[\"']|\bbaseline\b(?=\s*[=:.\[,)])|\bprevious_(?:run|version|score)|\bcontrol_(?:run|results?)\b", re.I)
PAIRED = re.compile(r"\bpaired\w*|newcombe|mcnemar|\bdelta\b|regress(?:ed|ions?)\b|pairwise", re.I)
FIXED_BAR = re.compile(r"\bassert\b[^\n]*\b\w*(?:score|accuracy|rate|mean|avg|average)\w*\s*>=?\s*0?\.\d+"
                       r"|\bif\b[^\n]*\b\w*(?:accuracy|pass_?rate|passRate|mean|avg|average)\w*\s*<\s*0?\.\d+", re.I)


def check_comparison(repo: Repo) -> Finding:
    link = "learn/production/release-gates"
    base, paired, bar = repo.find(BASELINE), repo.find(PAIRED), repo.find(FIXED_BAR)
    how, run = "Run both versions on the same rows, and read the interval on the difference.", "compare before.jsonl after.jsonl"
    if base and paired:
        return Finding("fair-comparison", "ok", "New versions are compared with a baseline", link=link, evidence=base)
    if base:
        return Finding("fair-comparison", "check", "A baseline is mentioned. Is the comparison fair?",
                       "It is when both versions run on the same rows and the decision reads the interval on the difference.", "", run, link, base)
    if bar:
        return Finding("fair-comparison", "fix", "Releases are judged against a fixed bar, not the current version",
                       "A drop from 95% to 86% still clears an 85% bar.", how, run, link, bar)
    return Finding("fair-comparison", "fix", "Nothing compares a new version with the current one", "A score on its own can't show a regression.", how, run, link)


REGRESSION = re.compile(r"\bmust_?pass\b|\bregression[_ -]?(?:set|suite|cases?|tests?|rows?)\b|\bknown_failures?\b", re.I)


def check_regression(repo: Repo) -> Finding:
    link = "learn/datasets/regression-sets"
    spots = repo.find(REGRESSION) + [Spot(d.path, 0, "has must_pass rows") for d in repo.labeled if any("must_pass" in r for r in d.rows)]
    spots += [Spot(path, 0, "") for path in [*(s.path for s in repo.evals), *repo.unlabeled] if "regression" in path.lower()]
    if spots:
        return Finding("regression-set", "ok", "Past failures are kept as a regression set", link=link, evidence=spots)
    return Finding("regression-set", "fix", "No regression set", "An average can go up while an old, fixed bug comes back.",
                   'Add each fixed failure as a row with "must_pass": true, and block the release if one fails.', link=link)


# A line that runs something and names evals: `run: python -m evals.run_eval`, `npx promptfoo eval`.
EVALS_IN_CI = re.compile(r"\bpromptfoo\b|\bdeepeval\b|\bbraintrust\b|\bevalite\b|\binspect eval\b|(?<![\w-])[\w./:-]*(?<![a-z])evals?(?![a-z-])[\w./:-]*", re.I)
RUNNER = re.compile(r"\b(?:python3?|pytest|npm|npx|pnpm|yarn|bunx?|node|tsx|uvx?|poetry|make|just|task|tox|nox|deno|go|cargo|bash|sh|docker|promptfoo|deepeval|braintrust)\b"
                    r"|\bai-evals\s+(?:check-judge|compare)\b|\buses:|\bworking-directory:|\./", re.I)
NOT_A_RUN = re.compile(
    r"\beval\s+[\"'$`]"  # eval "$(ssh-agent)"
    r"|--(?:ignore|deselect|exclude|help)|^-?\s*[\"']?!"  # --ignore=tests/evals means they don't run
    r"|\b(?:pip|pip3|npm|pnpm|yarn|bun|uv|poetry)\s+(?:ci|install|add|sync)\b"  # nor do installing, compiling or linting them
    r"|py_compile|\b(?:ruff|mypy|pyright|black|flake8|eslint|prettier|tsc|lint|type-?check)\b"
    r"|\b(?:ai-evals|evals\.py)[\"']?\s+(?:audit|convert|demo|init|kappa|rate|size|view)\b")  # nor does this audit
TEMPLATE = REPO + "/blob/main/starters/python/ci/evals.yml"


def _runs_on_change(flow: Source) -> bool:
    if not flow.path.startswith(".github/"):
        return True  # GitLab, CircleCI and others run on every push unless told otherwise
    if re.search(r"\bpull_request|\bmerge_group", flow.code):
        return True
    push = re.search(r"(?m)^([ \t]*)push:(.*(?:\n\1[ \t]+.*|\n[ \t]*)*)", flow.code)
    if push:
        return "tags:" not in push.group(2) or "branches" in push.group(2)
    return bool(re.search(r"(?m)^on:.*\bpush\b", flow.code))


def _runs_evals(line: str) -> bool:
    return any(EVALS_IN_CI.search(part) and RUNNER.search(part) and not NOT_A_RUN.search(part) for part in re.split(r"&&|\|\||[;|]", line))


def check_ci(repo: Repo) -> Finding:
    link = "learn/production/ci-integration"
    # `init --ci` runs its own harness. Evals written some other way need a workflow of their own.
    ours = not repo.evals or any(re.search(r"(^|/)(run_eval\.py|src/run-eval\.ts)$", s.path) for s in repo.evals)
    run, how = ("init --ci", "") if ours else ("", f" This one shows how to post the result and keep secrets from forks: {TEMPLATE}")
    runs = [(flow, spot) for flow in repo.workflows for spot in flow.find(EVALS_IN_CI) if _runs_evals(spot.text)]
    if not runs:
        return Finding("in-ci", "fix", "Evals don't run in CI" if repo.workflows else "No CI, so evals run only when someone remembers",
                       "A prompt or model change can ship without anyone running them.", "Add a workflow that runs them on every pull request." + how, run, link)
    on_change = [spot for flow, spot in runs if _runs_on_change(flow)]
    if on_change:
        return Finding("in-ci", "ok", "Evals run in CI", link=link, evidence=on_change)
    return Finding("in-ci", "fix", "Evals run in CI, but not on pull requests", "They start by hand, on a tag or on a schedule, so a bad change is found after it merges.",
                   "Run them on pull requests that touch prompts, models or evals.", run, link, [spot for _, spot in runs])


# Most misleading first.
CHECKS: Tuple[Callable[[Repo], Finding], ...] = (
    check_parsing, check_labels, check_tested, check_enough, check_splits, check_binary, check_comparison, check_ci,
    check_regression, check_intervals, check_pinned, check_metrics)


# --- the report ------------------------------------------------------------------------------------


def _print(finding: Finding, run: str) -> None:
    paint = {"fix": red, "check": yellow, "ok": green}[finding.status]
    print(f"{paint(finding.status.upper().ljust(5))} {bold(finding.title) if finding.status != 'ok' else finding.title}")
    for spot in finding.evidence[:3 if finding.status != "ok" else 1]:
        print(f"      {spot}  {dim(one_line(spot.text, max(30, 84 - len(str(spot)))))}".rstrip())
    if finding.status == "ok":
        return
    if len(finding.evidence) > 3:
        print(dim(f"      and {len(finding.evidence) - 3} more"))
    print(textwrap.fill(f"{finding.detail} {finding.fix}".strip(), 86, initial_indent="      ", subsequent_indent="      ",
                        break_on_hyphens=False, break_long_words=False))
    if finding.run:
        print(f"      $ {run} {finding.run}")
    print(dim(f"      {GUIDE}{finding.link}"))
    print()


def _nothing_yet(repo: Repo, root: str, run: str) -> None:
    print(f"{bold('No evals found')} in {root} ({plural(repo.files, 'file')} read).\n")
    if repo.calls:
        print(f"LLM calls, where the outputs worth checking come from ({len(repo.calls)}):")
        for spot in repo.calls[:6]:
            print(f"  {spot}  {dim(one_line(spot.text, max(30, 80 - len(str(spot)))))}")
        if len(repo.calls) > 6:
            print(dim(f"  and {len(repo.calls) - 6} more"))
        print()
    print("Start by reading outputs, not by picking a metric or a framework:\n")
    if repo.outputs:
        name, rows = max(repo.outputs, key=lambda o: o[1])
        print(f"  1. Collect real outputs:      {name} has {plural(rows, 'question')} with answers. Are they recent and typical?")
    elif repo.hosted:
        print(f"  1. Collect real outputs:      your code uses {shorten(repo.hosted)}, so export about 100 traces from there")
    else:
        print("  1. Save about 100 real outputs, each with the input that produced it. Any log or CSV works.")
    print(f"  2. Read and label them:       {run} view {_to_read(repo)}")
    print(f"  3. Add a harness and a gate:  {run} init --ci")
    print(f"\n{GUIDE}learn/error-analysis")


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.path)
    if not root.is_dir():
        raise InputError(f"{args.path}: not a folder")
    repo = scan(root)
    run = program()
    findings = [check(repo) for check in CHECKS] if repo.evals or repo.labeled else []
    to_fix = [f for f in findings if f.status == "fix"]
    if args.json:
        rows = [{**asdict(f), "run": f"{run} {f.run}" if f.run else "", "link": GUIDE + f.link if f.link else ""} for f in findings]
        print(dumps({"path": str(root), "files": repo.files, "eval_files": [s.path for s in repo.evals], "llm_calls": [asdict(s) for s in repo.calls],
                     "hosted_tools": repo.hosted, "findings": rows}, indent=2))
        return 1 if args.strict and (to_fix or not findings) else 0
    if not findings:
        _nothing_yet(repo, str(root), run)
        return 1 if args.strict else 0
    applicable = [f for f in findings if f.status != "n/a"]
    print(f"{bold(f'{len(to_fix)} of {len(applicable)} checks need work.')} Read {plural(repo.files, 'file')}; evals in "
          f"{shorten(s.path for s in repo.evals) or shorten(d.path for d in repo.labeled)}.\n")
    for status in ("fix", "check", "ok"):
        for finding in applicable:
            if finding.status == status:
                _print(finding, run)
    print(dim("\nThis reads files only: it can't see data kept in a hosted tool, and it can misread unusual\ncode. Check the lines it points to."))
    return 1 if args.strict and to_fix else 0
