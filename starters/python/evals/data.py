"""Load traces and split a labeled set.

A trace file is JSON Lines, one object per line:

    {"id": "t-001", "query": "...", "response": "...", "label": "PASS"}

`label` is the human verdict (PASS or FAIL) and is required for calibration.
For scoring new outputs it is optional. A row with `"must_pass": true` belongs
to the regression set and must pass for the release gate to pass.

Optional fields:

- `provisional`: true on a label that is only a draft. `calibrate` doesn't accept
  those until a person confirms them.
- `context`: what the answer had to be based on, a string or a list of strings.
  The judge sees it, so put retrieved passages here for a RAG app.
- `tool_calls`: what an agent did, a list of tool names or of
  {"name": ..., "args": ...}.
- `labels`: what kind of input this is, such as {"feature": "refunds"}. Results
  keep it, so you can read the pass rate of each kind.
- for the code checks: `must_include`, `must_not_include`, `must_call`,
  `must_not_call` (lists of strings) and `max_words` (a number).
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

LABELS = ("PASS", "FAIL")
LIST_FIELDS = ("must_include", "must_not_include", "must_call", "must_not_call")

Row = dict[str, Any]


JSON_SPACE = " \t\r\n"

# Where runs go: next to data/ when the harness lives in one folder of your
# repo (the layout `ai-evals init` makes), else runs/ in the current folder.
_HERE = Path(__file__).resolve().parent
RUNS = "runs"
if (_HERE / "data").is_dir():
    _RUNS, _CWD = _HERE / "runs", Path.cwd().resolve()
    RUNS = str(_RUNS.relative_to(_CWD) if _CWD in _RUNS.parents else _RUNS)


def read_text(path: str | Path) -> str:
    """Read a UTF-8 file the way the TypeScript starter does.

    A leading byte-order mark is dropped and CRLF or CR line endings become
    LF, so a rubric saved on Windows hashes the same in both languages.
    """
    text = Path(path).read_bytes().decode("utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def jsonl_lines(path: str | Path):
    """(line number, line) for each non-blank line. Splits on \\n only: JSON
    strings may hold U+2028 and friends, which str.splitlines() would split on."""
    for lineno, line in enumerate(read_text(path).split("\n"), start=1):
        if line.strip(JSON_SPACE):
            yield lineno, line


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _check_optional_fields(row: Row, where: str) -> None:
    """Report a wrong type with its line number, before a run spends anything on it."""
    for name in LIST_FIELDS:
        value = row.get(name)
        if isinstance(value, str):
            row[name] = [value]  # one string is a list of one, not a list of letters
        elif value is not None and not _strings(value):
            raise ValueError(f"{where}: '{name}' must be a list of strings")
    limit = row.get("max_words")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or limit < 0):
        raise ValueError(f"{where}: 'max_words' must be a number")
    for name in ("must_pass", "provisional"):
        if not isinstance(row.get(name, False), bool):
            raise ValueError(f"{where}: '{name}' must be true or false")
    context = row.get("context")
    if context is not None and not isinstance(context, str) and not _strings(context):
        raise ValueError(f"{where}: 'context' must be a string or a list of strings")
    calls = row.get("tool_calls")
    if calls is not None and not (isinstance(calls, list) and all(
            isinstance(c, str) or (isinstance(c, dict) and isinstance(c.get("name"), str)) for c in calls)):
        raise ValueError(f"{where}: 'tool_calls' must be a list of tool names, or of objects with a 'name'")


def load_jsonl(path: str | Path, require_label: bool = False,
               fields: tuple[str, ...] = ("id", "query", "response")) -> list[Row]:
    rows: list[Row] = []
    seen: set[str] = set()
    for lineno, line in jsonl_lines(path):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: not valid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: each line must be a JSON object")
        for field in fields:
            if not isinstance(row.get(field), str):
                raise ValueError(f"{path}:{lineno}: '{field}' must be a string")
        if row["id"] in seen:
            raise ValueError(f"{path}:{lineno}: duplicate id {row['id']!r}")
        seen.add(row["id"])
        label = row.get("label")
        if label is not None:
            label = str(label).upper()
            if label not in LABELS:
                raise ValueError(f"{path}:{lineno}: label must be PASS or FAIL, got {row['label']!r}")
            row["label"] = label
        elif require_label:
            raise ValueError(f"{path}:{lineno}: 'label' is required here")
        _check_optional_fields(row, f"{path}:{lineno}")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def json_safe(value: Any) -> Any:
    """NaN and infinity aren't valid JSON. Write them as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def dumps(value: Any, **kwargs: Any) -> str:
    return json.dumps(json_safe(value), ensure_ascii=False, allow_nan=False, **kwargs)


def write_text(path: str | Path, text: str) -> None:
    """UTF-8 with LF line endings on every platform."""
    Path(path).write_bytes(text.encode("utf-8"))


def write_jsonl(path: str | Path, rows: list[Row]) -> None:
    write_text(path, "".join(dumps(r) + "\n" for r in rows))


def run_dir(out: str | Path, name: str) -> Path:
    """An unused folder name for one run, such as runs/20260131T101500Z-eval.

    The caller creates it once there is something to save, so a run that stops
    on a wrong key leaves nothing behind. Two runs in one second get two names,
    and names always sort in the order the runs finished.
    """
    when = datetime.now(timezone.utc)
    while (path := Path(out) / f"{when:%Y%m%dT%H%M%SZ}-{name}").exists():
        when += timedelta(seconds=1)
    return path


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_unit(row_id: str, seed: int) -> float:
    """A number in [0, 1) that depends only on the id and the seed."""
    digest = hashlib.sha256(f"{seed}:{row_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def split_rows(
    rows: list[Row], seed: int = 42, train: float = 0.15, dev: float = 0.40
) -> tuple[list[Row], list[Row], list[Row]]:
    """Split labeled rows into train / dev / test by a stable hash of each id.

    Train holds few-shot examples for the judge prompt, dev is where you
    iterate on the rubric, and test is read once at the end. The default
    15 / 40 / 45 fractions follow the calibration recipe on aievals.co.

    A row's split depends only on its id and the seed, so labeling more rows
    never moves an existing row from test into train or dev, and the PASS:FAIL
    ratio of each split matches the whole set in expectation. Split sizes are
    approximate on small sets; the calibration run prints the per-class
    counts, and the guide's target is 30 to 50 of each class in dev and test.
    """
    if not 0 < train < 1 or not 0 < dev < 1 or train + dev >= 1:
        raise ValueError("train and dev must be fractions with train + dev < 1")
    out: tuple[list[Row], list[Row], list[Row]] = ([], [], [])
    for row in sorted(rows, key=lambda r: r["id"]):
        u = split_unit(row["id"], seed)
        out[0 if u < train else 1 if u < train + dev else 2].append(row)
    return out


def class_counts(rows: list[Row]) -> dict[str, int]:
    return {label: sum(1 for r in rows if r.get("label") == label) for label in LABELS}
