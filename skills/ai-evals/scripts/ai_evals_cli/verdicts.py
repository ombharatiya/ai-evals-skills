"""Commands about pass/fail verdicts: rate, compare, size, check-judge, kappa.

Verdicts can come from any tool. Rows are matched by id.
"""
from __future__ import annotations

import argparse
import math
import re
import textwrap
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import stats
from .term import bold, dim, green, one_line, pct, points, red, table, yellow
from .traces import (HUMAN_FIELDS, ID_FIELDS, JUDGE_FIELDS, InputError, as_verdict, dig, dumps, normalize, pick_field, plural,
                     read_records, read_verdicts, row_id)

Rows = Dict[str, Dict[str, Any]]
Scored = List[Tuple[Dict[str, Any], Optional[bool]]]

# The verdict on the whole answer. A judge's own verdict is missing on rows that failed a code check, so a rate of it looks too good.
OVERALL = ("passed", "pass", "success")
PEOPLE = ("human", "human_label", "human_verdict", "label")
RATE_FIELDS = tuple(dict.fromkeys((*PEOPLE, *OVERALL, *JUDGE_FIELDS, *HUMAN_FIELDS)))
# Here people's labels come last: two runs over one labeled set carry the same labels, which say nothing about the change.
COMPARE_FIELDS = tuple(dict.fromkeys((*OVERALL, *JUDGE_FIELDS, *HUMAN_FIELDS)))


# --- arguments ----------------------------------------------------------------


def share(text: str) -> float:
    """A rate: 0.85, 85 or 85%."""
    raw = text.strip()
    try:
        value = float(raw.rstrip("%"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a rate such as 0.85 or 85%, got {text!r}") from None
    value = value / 100 if raw.endswith("%") or value > 1 else value
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"a rate is between 0 and 100%, got {text!r}")
    return value


def change(text: str) -> float:
    """A difference in points: 5, 5% or 0.05 all mean five points."""
    raw = text.strip()
    try:
        value = abs(float(raw.rstrip("%")))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of points such as 5 or 0.05, got {text!r}") from None
    value = value / 100 if raw.endswith("%") or value >= 1 else value
    if not 0 < value < 1:
        raise argparse.ArgumentTypeError(f"expected a number of points between 0 and 100, got {text!r}")
    return value


def fraction(text: str) -> Optional[Tuple[int, int]]:
    """(34, 40) from "34/40", or None when the argument isn't a fraction."""
    match = re.fullmatch(r"\s*(\d+)\s*(?:/|of|\s)\s*(\d+)\s*", text)
    if not match:
        return None
    k, n = int(match.group(1)), int(match.group(2))
    if n == 0 or k > n:
        raise InputError(f"{text.strip()}: expected passes out of a total, such as 34/40")
    return k, n


def by_id(records: List[Dict[str, Any]], source: str, id_field: Optional[str] = None) -> Rows:
    rows: Rows = {}
    for number, record in enumerate(records, start=1):
        value = dig(record, id_field) if id_field else row_id(record)
        if value in (None, "") or isinstance(value, (dict, list)):
            raise InputError(f"{source}: row {number} has no id, so it can't be matched. Name the field with --id-field "
                             f"(tried {', '.join(ID_FIELDS[:4])} and others)")
        key = str(value)
        if key in rows:
            raise InputError(f"{source}: id {key!r} appears twice")
        rows[key] = record
    return rows


def excerpt(record: Dict[str, Any], width: int = 88) -> str:
    try:
        response = normalize(record).response
    except Exception:  # a results file may hold no text at all
        return ""
    return one_line(response, width)


# --- rate -------------------------------------------------------------------------


def _ci(k: int, n: int) -> str:
    lo, hi = stats.wilson(k, n)
    return f"[{pct(lo)}, {pct(hi)}]"


def _group_name(value: Any) -> str:
    return "(none)" if value in (None, "") else one_line(value if isinstance(value, str) else dumps(value), 60)


def _grouped(rows: Scored, source: str, field: str) -> Dict[str, List[Optional[bool]]]:
    if all(dig(record, field) in (None, "") for record, _ in rows):
        raise InputError(f"{source}: no field named {field!r}. Fields: {', '.join(sorted({k for r, _ in rows[:50] for k in r})[:20])}")
    groups: Dict[str, List[Optional[bool]]] = {}
    for record, verdict in rows:
        groups.setdefault(_group_name(dig(record, field)), []).append(verdict)
    return groups


def _slices(rows: Scored, source: str, field: str) -> List[Dict[str, Any]]:
    """The pass rate of each value of a field, lowest first."""
    out = []
    for name, verdicts in _grouped(rows, source, field).items():
        known = [v for v in verdicts if v is not None]
        if known:
            k, n = sum(known), len(known)
            out.append({"value": name, "passes": k, "n": n, "rate": k / n, "ci": list(stats.wilson(k, n))})
    return sorted(out, key=lambda g: (g["rate"], -g["n"]))


def _all_tries(rows: Scored, source: str, field: str) -> Dict[str, Any]:
    """How many tasks passed on every try. Tries of one task aren't independent, so tasks are what gets counted."""
    groups = _grouped(rows, source, field)
    if "(none)" in groups:
        raise InputError(f"{source}: {plural(len(groups['(none)']), 'row')} without {field!r}, so the task they belong to is unknown")
    sizes = sorted({len(v) for v in groups.values()})
    if sizes == [1]:
        raise InputError(f"{source}: every {field!r} appears once. Run each task several times and give its tries the same {field!r}")
    failed = sum(1 for v in groups.values() if False in v)
    passed = sum(1 for v in groups.values() if all(v))
    known = failed + passed
    return {"field": field, "tasks": known, "passed_every_try": passed, "rate": passed / known if known else None,
            "ci": list(stats.wilson(passed, known)) if known else None, "tries": sizes, "tasks_without_verdict": len(groups) - known}


def _failure_modes(rows: Scored) -> List[Tuple[str, int]]:
    """The named problems on failed rows, most common first. Empty when nobody has named any."""
    names = [str(record.get("failure_mode") or "").strip() for record, verdict in rows if verdict is False]
    counts = Counter(one_line(name, 60) for name in names if name).most_common()
    unnamed = sum(1 for name in names if not name)
    return counts + [("(no failure mode yet)", unnamed)] if counts and unnamed else counts


def _other_verdicts(records: List[Dict[str, Any]], used: str, k: int, n: int, pass_at: Optional[float]) -> List[Dict[str, Any]]:
    """Other fields in the file that hold verdicts and would give another rate."""
    others = []
    for name in RATE_FIELDS:
        if name != used and pick_field(records, [name], pass_at):
            known = [v for v in (as_verdict(dig(r, name), pass_at) for r in records) if v is not None]
            if (sum(known), len(known)) != (k, n):
                others.append({"field": name, "passes": sum(known), "n": len(known)})
    return others


def cmd_rate(args: argparse.Namespace) -> int:
    counted = fraction(" ".join(args.what))
    rows: Scored = []
    others: List[Dict[str, Any]] = []
    name, slices, tries = None, [], None
    if counted:
        if args.by or args.tries:
            raise InputError("--by and --tries read a results file, not a fraction")
        k, n = counted
    else:
        if len(args.what) != 1:
            raise InputError("give a fraction such as 34/40, or one results file")
        source = args.what[0]
        records = read_records(source)
        name, verdicts = read_verdicts(records, source, RATE_FIELDS, "--field", args.field, args.pass_at)
        rows = list(zip(records, verdicts))
        known = [v for v in verdicts if v is not None]
        if not known:
            raise InputError(f"{source}: no row has a verdict in {name!r}")
        k, n = sum(known), len(known)
        others = [] if args.field else _other_verdicts(records, name, k, n, args.pass_at)
        slices = _slices(rows, source, args.by) if args.by else []
        tries = _all_tries(rows, source, args.tries) if args.tries else None
    skipped, modes = max(0, len(rows) - n), _failure_modes(rows)
    drafts = sum(1 for row, verdict in rows if verdict is not None and as_verdict(row.get("provisional"))) if name in HUMAN_FIELDS else 0
    lo, hi = stats.wilson(k, n)
    rate = k / n
    if args.json:
        out: Dict[str, Any] = {"passes": k, "n": n, "rate": rate, "ci": [lo, hi], "field": name, "rows_without_verdict": skipped}
        if others:
            out["other_fields"] = others
        if drafts:
            out["provisional"] = drafts
        if modes:
            out["failure_modes"] = [{"name": m, "rows": c, "share": c / n, "ci": list(stats.wilson(c, n))} for m, c in modes]
        if args.by:
            out["by"] = {"field": args.by, "groups": slices}
        if tries:
            out["tries"] = tries
        print(dumps(out, indent=2))
        return 0
    shown_field = f"   field: {name}" if name else ""
    if tries:
        _print_tries(tries, k, n, shown_field)
    else:
        print(f"{k:,} of {n:,} = {bold(pct(rate))}   95% CI [{pct(lo)}, {pct(hi)}]{shown_field}")
        print()
        print(f"The true rate could be as low as {pct(lo, 0)} or as high as {pct(hi, 0)}.")
        needed = stats.rows_for_margin(rate, 0.05)
        if (hi - lo) / 2 > 0.05 and needed:
            print(f"To pin it down to within 5 points, you need about {plural(needed, 'row')}.")
    if others:
        print(f"The file also has verdicts in {', '.join('{field} ({passes:,} of {n:,})'.format(**o) for o in others)}. "
              f"To read those: --field {others[0]['field']}")
    if skipped:
        print(yellow(f"{plural(skipped, 'row')} had no verdict and isn't counted." if skipped == 1
                     else f"{plural(skipped, 'row')} had no verdict and aren't counted."))
    if drafts:
        print(yellow(f"{plural(drafts, 'label')} marked provisional: only a draft until a person confirms {'it' if drafts == 1 else 'them'}."))
    if modes:
        print(f"\n{bold('What went wrong, most common first')}\n")
        print(table([[f"{c:,}", m, f"{pct(c / n)} of rows", _ci(c, n)] for m, c in modes]))
        print("\nFix the common and the costly ones first, then count again.")
    if slices:
        print(f"\n{bold(f'By {args.by}, lowest first')}\n")
        print(table([[g["value"], f"{g['passes']:,} of {g['n']:,}", pct(g["rate"]), _ci(g["passes"], g["n"])] for g in slices[:20]]))
        if len(slices) > 20:
            print(f"  and {len(slices) - 20:,} more; --json lists them all")
        if len(slices) > 1:
            print("\nThe more groups you compare, the likelier one looks bad by chance. Read its failures before you act.")
    return 0


def _print_tries(tries: Dict[str, Any], k: int, n: int, shown_field: str) -> None:
    sizes = tries["tries"]
    each = f"all {sizes[0]} tries" if len(sizes) == 1 else f"every try ({sizes[0]} to {sizes[-1]} each)"
    passed, tasks = tries["passed_every_try"], tries["tasks"]
    print(f"{passed:,} of {tasks:,} tasks passed {each}"
          + (f" = {bold(pct(tries['rate']))}   95% CI {_ci(passed, tasks)}" if tasks else "") + shown_field)
    print(f"{k:,} of {n:,} single tries passed = {pct(k / n)}")
    print()
    print("The first number is what someone who relies on it gets. Tries of one task aren't")
    print("independent, so the interval counts tasks.")
    if tries["tasks_without_verdict"]:
        print(yellow(f"{plural(tries['tasks_without_verdict'], 'task')} not counted: no try failed, but one has no verdict."))


# --- size --------------------------------------------------------------------------


SAME_ROWS = """Run both versions on the same rows (80% power, 95% interval). To learn how often
they disagree, run 50 rows through both and count."""


def _smallest_shown(n: int, disagree: float) -> Optional[float]:
    """The smallest change n rows can show, or None when that's more than the rows the versions disagree on allow."""
    change = stats.detectable_change(n, disagree)
    return change if change <= disagree else None


def _shown_by(have: int, disagree: float, usual_levels: bool) -> List[Tuple[float, Optional[float]]]:
    return [(d, _smallest_shown(have, d)) for d in (sorted({disagree, 0.10, 0.20, 0.40}) if usual_levels else [disagree])]


def _what_rows_show(have: int, rate: float, disagree: float, usual_levels: bool) -> None:
    lo, hi = stats.wilson(rate * have, have)
    rows = [[f"a rate near {pct(rate, 0)}", f"to within {100 * (hi - lo) / 2:.1f} points"]]
    for d, change in _shown_by(have, disagree, usual_levels):
        rows.append(["a change" if len(rows) == 1 else "",
                     (f"of {100 * change:.1f} points or more" if change else "none") + f", if the two versions disagree on {pct(d, 0)} of rows"])
    print(f"With {plural(have, 'row')} you can see:\n")
    print(table(rows))
    print(f"\n{SAME_ROWS}")


def cmd_size(args: argparse.Namespace) -> int:
    rate, delta = args.rate, args.change
    disagree = args.disagree
    pin = stats.rows_for_margin(rate, delta)
    gate = stats.rows_for_indifference(rate, args.indifference)
    levels = sorted({disagree} | {0.10, 0.20, 0.40}) if args.disagree_is_default else [disagree]
    levels = [d for d in levels if d >= delta] or [max(delta, disagree)]
    detect = [(d, stats.rows_for_change(delta, d)) for d in levels]
    if args.json:
        print(dumps({"rate": rate, "change": delta, "rows_to_pin_rate": pin,
                     "rows_to_detect_change": [{"disagree": d, "rows": n} for d, n in detect],
                     "rows_for_unchanged_to_ship": gate, "indifference": args.indifference,
                     **({"have": args.have, "smallest_change_shown": [{"disagree": d, "change": c} for d, c in
                                                                      _shown_by(args.have, disagree, args.disagree_is_default)]} if args.have else {})}, indent=2))
        return 0
    if args.have:
        _what_rows_show(args.have, rate, args.disagree, args.disagree_is_default)
        print(f"A {100 * delta:g}-point change needs {stats.rows_for_change(delta, max(delta, disagree)):,} rows at {pct(max(delta, disagree), 0)} disagreement.")
        return 0
    size = f"{100 * delta:g}-point"
    rows = [[f"{pin:,}" if pin else "over 10 million", f"to know a rate near {pct(rate, 0)} within {100 * delta:g} points"]]
    for d, n in detect:
        rows.append([f"{n:,}", f"to see a {size} change, if the two versions disagree on {pct(d, 0)} of rows"])
    rows.append([f"{gate:,}" if gate else "over 10 million", f"for a version that didn't change to ship through a {100 * args.indifference:g}-point gate"])
    print("Rows you need:\n")
    print(table(rows))
    print()
    print(SAME_ROWS)
    return 0


# --- compare -------------------------------------------------------------------------

BAND_TEXT = {
    "ship": "the change is safe: the interval is above zero, or too close to zero to matter.",
    "hold": "can't tell. The interval contains zero, so this could be noise.",
    "investigate": "a small drop, and it's real: the whole interval is below zero.",
    "block": "a real drop: the whole interval is below zero.",
}


def _why_hold(d: stats.Delta, indifference: float) -> Dict[str, Any]:
    """What rows like these could have shown, so that HOLD isn't read as "no difference"."""
    differ = d.baseline_only + d.candidate_only
    if not differ:
        return {"rows_that_differ": 0, "rows_to_ship_unchanged": stats.rows_for_indifference(d.baseline_rate, indifference)}
    share = differ / d.n
    return {"rows_that_differ": differ, "smallest_change_shown": _smallest_shown(d.n, share),
            "rows_for_this_change": stats.rows_for_change(d.delta, share) if d.delta else None}


def _print_hold(d: stats.Delta, why: Dict[str, Any]) -> None:
    if not why["rows_that_differ"]:
        needed = why["rows_to_ship_unchanged"]
        text = (f"Not one row changed, but {plural(d.n, 'row')} can't rule out a drop of {100 * -d.lo:.1f} points."
                + (f" An unchanged version ships at about {needed:,} rows." if needed else ""))
    else:
        smallest, needed = why["smallest_change_shown"], why["rows_for_this_change"]
        text = (f"The two versions differ on {why['rows_that_differ']:,} of {d.n:,} rows. With that much disagreement, {d.n:,} rows "
                + (f"can show a change of {100 * smallest:.1f} points or more" if smallest else "are too few to show any change")
                + (f"; one of {100 * abs(d.delta):.1f} points needs about {needed:,}." if needed else "."))
    print(textwrap.fill(text, 88))


def _was_judged(rows: Rows) -> Optional[bool]:
    """True when a judge scored rows, False when answers passed on code checks alone, None when the file doesn't say."""
    if any(r.get("judged") is True for r in rows.values()):
        return True
    return False if any(r.get("judged") is False and as_verdict(r.get("passed")) for r in rows.values()) else None


def _judge_problem(base: Rows, cand: Rows, field: str) -> str:
    """Two pass rates are comparable only when the same judge, or none, scored both."""
    if field in PEOPLE:
        return ""
    ids = [{str(r["judge_id"]) for r in rows.values() if r.get("judge_id")} for rows in (base, cand)]
    if ids[0] and ids[1] and ids[0] != ids[1]:
        named = " and ".join(", ".join(sorted(i)[:3]) for i in ids)
        return f"different judges scored the two files (judge_id {named}), so the difference may be the judge's. Score both with the same one."
    judged = [_was_judged(rows) for rows in (base, cand)]
    if field in OVERALL and set(judged) == {True, False}:
        with_judge, without = ("baseline", "candidate") if judged[0] else ("candidate", "baseline")
        return f"a judge scored the {with_judge}, but the {without} only ran code checks, so their pass rates mean different things."
    return ""


def _paint_band(band: str) -> str:
    return {"ship": green, "hold": yellow, "investigate": yellow}.get(band, red)(band.upper())


def cmd_compare(args: argparse.Namespace) -> int:
    a, b = fraction(args.baseline), fraction(args.candidate)
    if (a is None) != (b is None):
        raise InputError("compare two fractions (34/40 38/40) or two results files, not one of each")
    problems: List[str] = []
    worse: List[str] = []
    better: List[str] = []
    broken: List[str] = []
    candidate: Rows = {}
    field, invalid = "", ""
    if a and b:
        d = stats.unpaired_delta(a[0], a[1], b[0], b[1])
        counts = (a, b)
    else:
        base_rows = by_id(read_records(args.baseline), args.baseline, args.id_field)
        candidate = by_id(read_records(args.candidate), args.candidate, args.id_field)
        both_files = [list(base_rows.values()), list(candidate.values())]
        in_both = args.field or next((f for f in COMPARE_FIELDS if all(pick_field(r, [f], args.pass_at) for r in both_files)), None)
        field, base_v = read_verdicts(both_files[0], args.baseline, COMPARE_FIELDS, "--field", in_both, args.pass_at)
        other, cand_v = read_verdicts(both_files[1], args.candidate, COMPARE_FIELDS, "--field", in_both, args.pass_at)
        if field != other:
            problems.append(f"the verdicts come from {field!r} in the baseline and {other!r} in the candidate; check that they mean the same")
        invalid = _judge_problem(base_rows, candidate, field)
        base = {i: v for i, v in zip(base_rows, base_v) if v is not None}
        cand = {i: v for i, v in zip(candidate, cand_v) if v is not None}
        shared = [i for i in base if i in cand]
        if not shared:
            raise InputError("the two files share no ids with a verdict on both sides, so there is nothing to compare")
        worse = [i for i in shared if base[i] and not cand[i]]
        better = [i for i in shared if cand[i] and not base[i]]
        both = sum(1 for i in shared if base[i] and cand[i])
        d = stats.paired_delta(both, len(worse), len(better), len(shared) - both - len(worse) - len(better))
        counts = ((both + len(worse), len(shared)), (both + len(better), len(shared)))
        must = {i for rows in (base_rows, candidate) for i, r in rows.items() if as_verdict(r.get("must_pass"))}
        broken = sorted(i for i in must if cand.get(i) is not True)
        for label, missing in (("candidate", set(base) - set(cand)), ("baseline", set(cand) - set(base))):
            if missing:
                problems.append(f"{plural(len(missing), 'row')} with a verdict only on the other side: the {label} has none for "
                                + ", ".join(one_line(i, 40) for i in sorted(missing)[:5]) + (", ..." if len(missing) > 5 else ""))
        if len(shared) < 30:
            problems.append(f"only {plural(len(shared), 'row')} in both files; 30 is the least worth reading")
    band = stats.band(d, args.indifference, args.minor_regression)
    verdict = "block" if broken else "invalid" if invalid else band
    if broken and invalid:
        problems.append(invalid)
    why_hold = _why_hold(d, args.indifference) if band == "hold" and d.paired else {}
    (k1, n1), (k2, n2) = counts
    if args.json:
        if invalid and not broken:
            problems.append(invalid)
        print(dumps({"n": d.n, "paired": d.paired, "field": field or None, "baseline_rate": d.baseline_rate, "baseline_ci": stats.wilson(k1, n1),
                     "candidate_rate": d.candidate_rate, "candidate_ci": stats.wilson(k2, n2), "delta": d.delta,
                     "ci": [d.lo, d.hi], **why_hold, "band": band, "verdict": verdict, "worse": worse, "better": better,
                     "must_pass_failures": broken, "problems": problems}, indent=2))
    else:
        print(table([["baseline", f"{k1:,} of {n1:,}", pct(d.baseline_rate), f"95% CI {_ci(k1, n1)}"],
                     ["candidate", f"{k2:,} of {n2:,}", pct(d.candidate_rate), f"95% CI {_ci(k2, n2)}"]], indent=""))
        print(f"difference {bold(points(d.delta))} points   95% CI [{points(d.lo)}, {points(d.hi)}]" + (f"   the same {d.n:,} rows   field: {field}" if d.paired else ""))
        print()
        if broken:
            print(f"{red('BLOCK')}: {plural(len(broken), 'regression row')} (must_pass) failed or went missing: " + ", ".join(one_line(i, 40) for i in broken[:10]))
            print(f"The average alone would have said {band}.")
        elif invalid:
            print(f"{red('INVALID')}: {invalid}")
        else:
            print(f"{_paint_band(band)}: {BAND_TEXT[band]}")
            if why_hold:
                _print_hold(d, why_hold)
        if not d.paired:
            print("These are totals only. If both versions ran on the same rows, compare the two")
            print("results files instead: matching rows by id gives a tighter interval.")
        for title, ids in (("Got worse", worse), ("Got better", better)):
            if ids:
                print(f"\n{title}: {plural(len(ids), 'row')}")
                for i in ids[:args.show]:
                    print(f"  {one_line(i, 40)}  {dim(excerpt(candidate[i]))}".rstrip())
                if len(ids) > args.show:
                    print(dim(f"  and {len(ids) - args.show} more (--show {len(ids)})"))
        if (worse or better) and args.show and not any(excerpt(candidate[i]) for i in (worse + better)[:50]):
            print(dim("\nThese files hold no answers, so look the rows up by id. Results that keep the answer show it here."))
        for p in problems:
            print(yellow(f"\nnote: {p}"))
    return 1 if args.gate and verdict in ("investigate", "block", "invalid") else 0


# --- check-judge --------------------------------------------------------------------------


def _pair_labels(args: argparse.Namespace) -> Tuple[List[str], List[Optional[bool]], List[Optional[bool]], Rows, str, str, List[str]]:
    """Human and judge verdicts lined up by id, from two files or two columns of one."""
    notes: List[str] = []
    labels = by_id(read_records(args.labels), args.labels, args.id_field)
    human_name, human = read_verdicts(list(labels.values()), args.labels, HUMAN_FIELDS, "--human", args.human)
    same_file = args.verdicts is None
    source = args.labels if same_file else args.verdicts
    rows = labels if same_file else by_id(read_records(source), source, args.id_field)
    names = [n for n in JUDGE_FIELDS if not (same_file and n == human_name)]
    if same_file and not args.judge and pick_field(list(rows.values()), names, args.pass_at) is None:
        raise InputError(f"{source}: found human labels in {human_name!r} but no judge verdicts. "
                         "Pass the judge's results as a second file, or name the column with --judge.")
    judge_name, judge = read_verdicts(list(rows.values()), source, names, "--judge", args.judge, args.pass_at)
    judged = dict(zip(rows, judge))
    ids = [i for i in labels if i in judged]
    if not ids:
        raise InputError("the two files share no ids, so labels and verdicts can't be matched")
    if len(ids) < len(labels):
        notes.append(f"{plural(len(labels) - len(ids), 'labeled row')} missing from {source}")
    if len(rows) > len(ids):
        notes.append(f"{plural(len(rows) - len(ids), 'judged row')} without a human label, ignored")
    truth = dict(zip(labels, human))
    return ids, [truth[i] for i in ids], [judged[i] for i in ids], {i: {**rows[i], **labels[i]} for i in ids}, human_name, judge_name, notes


def judge_reasons(c: stats.Confusion, kappa: float, min_recall: float, min_kappa: float, min_per_class: int) -> List[str]:
    reasons = []
    for name, value in (("PASS recall", c.pass_recall), ("FAIL recall", c.fail_recall)):
        if not value >= min_recall:
            reasons.append(f"{name} is below {pct(min_recall, 0)}")
    if not kappa >= min_kappa:
        reasons.append(f"kappa is below {min_kappa:.2f}")
    for label, n in (("PASS", c.human_pass), ("FAIL", c.human_fail)):
        if n < min_per_class:
            reasons.append(f"only {plural(n, f'human {label} label')}; the interval needs {min_per_class} or more to mean much")
    return reasons


def report_judge(c: stats.Confusion, indent: str = "  ") -> str:
    lo_p, hi_p = stats.wilson(c.tp, c.human_pass)
    lo_f, hi_f = stats.wilson(c.tn, c.human_fail)
    return table([
        ["PASS recall", pct(c.pass_recall), f"95% CI [{pct(lo_p)}, {pct(hi_p)}]", f"{c.tp}/{c.human_pass} good answers passed"],
        ["FAIL recall", pct(c.fail_recall), f"95% CI [{pct(lo_f)}, {pct(hi_f)}]", f"{c.tn}/{c.human_fail} bad answers caught"],
    ], indent=indent)


def cmd_check_judge(args: argparse.Namespace) -> int:
    ids, human, judge, rows, human_name, judge_name, notes = _pair_labels(args)
    unjudged = [i for i, h, j in zip(ids, human, judge) if h is not None and j is None]
    unlabeled = sum(1 for h in human if h is None)
    scored = [(i, h, j) for i, h, j in zip(ids, human, judge) if h is not None and j is not None]
    if not scored:
        raise InputError("no row has both a human label and a judge verdict")
    c = stats.confusion((h, j) for _, h, j in scored)
    kappa = stats.cohen_kappa([h for _, h, _ in scored], [j for _, _, j in scored])
    reasons = judge_reasons(c, kappa, args.min_recall, args.min_kappa, args.min_per_class)
    if unjudged:
        reasons.append(f"the judge gave no verdict on {plural(len(unjudged), 'labeled row')}")
    drafts = sum(1 for i, _, _ in scored if as_verdict(rows[i].get("provisional")))
    if drafts:
        reasons.append(f"{plural(drafts, 'label')} marked provisional: a person has to confirm them before they can test a judge")
    missed = [i for i, h, j in scored if not h and j]
    alarms = [i for i, h, j in scored if h and not j]
    if args.json:
        lo_p, hi_p = stats.wilson(c.tp, c.human_pass)
        lo_f, hi_f = stats.wilson(c.tn, c.human_fail)
        print(dumps({"n": c.n, "human_field": human_name, "judge_field": judge_name,
                     "pass_recall": c.pass_recall, "pass_recall_ci": [lo_p, hi_p], "pass_n": c.human_pass,
                     "fail_recall": c.fail_recall, "fail_recall_ci": [lo_f, hi_f], "fail_n": c.human_fail,
                     "kappa": kappa, "agreement": c.agreement, "ready": not reasons, "reasons": reasons,
                     "bad_answers_passed": missed, "good_answers_failed": alarms, "notes": notes}, indent=2))
        return 1 if args.gate and reasons else 0
    print(f"{plural(c.n, 'row')} with both a human label ({human_name}) and a judge verdict ({judge_name})\n")
    print(report_judge(c))
    lazy = "PASS" if c.human_pass >= c.human_fail else "FAIL"
    print(f"\n  kappa {'n/a' if math.isnan(kappa) else f'{kappa:.2f}'}. Agreement is {pct(c.agreement)}; "
          f"a judge that always says {lazy} would get {pct(max(c.human_pass, c.human_fail) / c.n)}.\n")
    if not reasons:
        print(f"{green('READY')}: both recalls reach {pct(args.min_recall, 0)}. If you tuned the prompt on these rows, confirm once on rows")
        print("you haven't looked at, and keep that number.")
    else:
        lead = f"it lets {c.fp} of {c.human_fail} bad answers through." if c.fp and c.fail_recall < args.min_recall else \
            f"it fails {c.fn} of {c.human_pass} good answers." if c.pass_recall < args.min_recall else "see below."
        print(f"{red('NOT READY')}: {lead}")
        for reason in reasons:
            print(f"  - {reason}")
    for title, found in (("Bad answers the judge passed. Read these first", missed), ("Good answers the judge failed", alarms)):
        if found:
            print(f"\n{title} ({len(found)}):")
            for i in found[:args.show]:
                note = rows[i].get("critique")
                print(f"  {one_line(i, 40)}  {dim(excerpt(rows[i]))}".rstrip())
                if isinstance(note, str) and note.strip() and title.startswith("Bad"):
                    print(f"  {' ' * len(one_line(i, 40))}  person: {one_line(note, 90)}")
            if len(found) > args.show:
                print(dim(f"  and {len(found) - args.show} more (--show {len(found)})"))
    if unlabeled:
        notes.append(f"{plural(unlabeled, 'row')} without a usable human label, ignored")
    for note in notes:
        print(yellow(f"\nnote: {note}"))
    return 1 if args.gate and reasons else 0


# --- kappa ------------------------------------------------------------------------------------

KAPPA_BANDS = ((0.4, "too low to use: the definition is unclear, so rewrite it before labeling more"),
               (0.6, "borderline: talk through the disagreements and tighten the definition"),
               (0.8, "usable"), (2.0, "high"))


def cmd_kappa(args: argparse.Namespace) -> int:
    first = by_id(read_records(args.first), args.first, args.id_field)
    second = by_id(read_records(args.second), args.second, args.id_field)
    shared = [i for i in first if i in second]
    if not shared:
        raise InputError("the two files share no ids, so the labels can't be matched")
    if args.field:
        pairs = [(i, dig(first[i], args.field), dig(second[i], args.field)) for i in shared]
        pairs = [(i, str(a).strip(), str(b).strip()) for i, a, b in pairs if a not in (None, "") and b not in (None, "")]
        if not pairs:
            raise InputError(f"no row has {args.field!r} filled in on both sides")
        name = args.field
    else:
        name, left = read_verdicts([first[i] for i in shared], args.first, HUMAN_FIELDS, "--field")
        _, right = read_verdicts([second[i] for i in shared], args.second, HUMAN_FIELDS, "--field")
        say = {True: "PASS", False: "FAIL"}
        pairs = [(i, say[a], say[b]) for i, a, b in zip(shared, left, right) if a is not None and b is not None]
        if not pairs:
            raise InputError("no row has a label on both sides")
    kappa = stats.cohen_kappa([a for _, a, _ in pairs], [b for _, _, b in pairs])
    same = sum(1 for _, a, b in pairs if a == b)
    split = [(i, a, b) for i, a, b in pairs if a != b]
    meaning = "undefined: both people used one label for every row, so add rows of the other kind" if math.isnan(kappa) else \
        next(text for limit, text in KAPPA_BANDS if kappa < limit)
    if args.json:
        print(dumps({"n": len(pairs), "field": name, "kappa": kappa, "agreement": same / len(pairs), "meaning": meaning,
                     "disagreements": [{"id": i, "first": a, "second": b} for i, a, b in split]}, indent=2))
        return 0
    print(f"{plural(len(pairs), 'row')} labeled by both people ({name})\n")
    print(f"  kappa      {bold('n/a' if math.isnan(kappa) else f'{kappa:.2f}')}   {meaning}")
    print(f"  agreement  {pct(same / len(pairs))}   {same} of {len(pairs)}, not corrected for chance")
    if len(pairs) < 50:
        print("\nAbout 50 rows labeled by both people gives a steadier number.")
    if split:
        print(f"\nThey disagree on {plural(len(split), 'row')}:")
        for i, a, b in split[:args.show]:
            print(f"  {one_line(i, 40)}  {one_line(a, 30)} / {one_line(b, 30)}  {dim(excerpt(first[i], 70))}".rstrip())
        if len(split) > args.show:
            print(dim(f"  and {len(split) - args.show} more (--show {len(split)})"))
    return 0
