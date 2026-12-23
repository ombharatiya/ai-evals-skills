import json
import sys

import pytest

from evals.data import load_jsonl
from evals.generate import main


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


@pytest.fixture
def app(tmp_path):
    """An app in a file of its own, next to a module it imports."""
    (tmp_path / "helper_for_app.py").write_text("GREETING = 'Hi: '\n")
    (tmp_path / "my_app.py").write_text(
        "from helper_for_app import GREETING\n"
        "def answer(query): return GREETING + query\n"
        "async def later(query): return query.upper()\n"
        "def rag(query): return {'response': 'ok', 'context': ['p1'], 'tool_calls': ['search'], 'id': 'ignored'}\n"
        "def with_row(query, row): return row['plan']\n"
        "def sometimes(query):\n"
        "    if query == 'b': raise KeyError('no such order')\n"
        "    return query\n"
        "def broken(query): return None\n"
    )
    yield lambda name: ["--app", f"{tmp_path / 'my_app.py'}:{name}"]
    sys.path.remove(str(tmp_path))
    sys.modules.pop("my_app", None)
    sys.modules.pop("helper_for_app", None)


def test_the_answer_joins_the_input_row(tmp_path, app):
    # An old answer and its label never carry over: the label was about that answer.
    inputs = write(tmp_path / "in.jsonl", [{"id": "a", "query": "x", "must_pass": True, "must_include": ["x"],
                                            "response": "old", "label": "FAIL", "critique": "bad", "tool_calls": ["t"]}])
    out = tmp_path / "deep" / "out.jsonl"
    assert main(["--inputs", inputs, *app("answer"), "--out", str(out)]) == 0
    assert load_jsonl(out) == [{"id": "a", "query": "x", "must_pass": True, "must_include": ["x"], "response": "Hi: x"}]


def test_async_apps_dict_answers_and_the_whole_row(tmp_path, app):
    inputs = write(tmp_path / "in.jsonl", [{"id": "a", "query": "x", "plan": "pro"}])
    out = tmp_path / "out.jsonl"
    main(["--inputs", inputs, *app("later"), "--out", str(out)])
    assert load_jsonl(out)[0]["response"] == "X"
    main(["--inputs", inputs, *app("rag"), "--out", str(out)])
    assert load_jsonl(out)[0] == {"id": "a", "query": "x", "plan": "pro", "response": "ok", "context": ["p1"], "tool_calls": ["search"]}
    main(["--inputs", inputs, *app("with_row"), "--out", str(out)])
    assert load_jsonl(out)[0]["response"] == "pro"


def test_a_failing_input_is_left_out_and_fails_the_run(tmp_path, app, capsys):
    inputs = write(tmp_path / "in.jsonl", [{"id": i, "query": i} for i in "abc"])
    out = tmp_path / "out.jsonl"
    assert main(["--inputs", inputs, *app("sometimes"), "--out", str(out)]) == 1
    assert [r["id"] for r in load_jsonl(out)] == ["a", "c"]
    printed = capsys.readouterr()
    assert "2 of 3 inputs answered" in printed.out and "'b': KeyError: 'no such order'" in printed.err
    out.unlink()
    assert main(["--inputs", inputs, *app("broken"), "--out", str(out)]) == 1
    assert "returned NoneType" in capsys.readouterr().err and not out.exists()


def test_a_command_in_any_language(tmp_path, capsys):
    script = tmp_path / "bot.py"
    script.write_text("import sys, json\n"
                      "q = sys.stdin.buffer.read().decode('utf-8')\n"
                      "if q == 'die': sys.exit('no key')\n"
                      "sys.stdout.buffer.write((json.dumps({'response': q, 'context': 'c'}) if q == 'json' else q + '!\\n').encode('utf-8'))\n")
    inputs = write(tmp_path / "in.jsonl", [{"id": "1", "query": "caf\u00e9 $(whoami)"}, {"id": "2", "query": "json"}, {"id": "3", "query": "die"}])
    out = tmp_path / "out.jsonl"
    assert main(["--inputs", inputs, "--cmd", f'"{sys.executable}" "{script}"', "--out", str(out)]) == 1
    rows = load_jsonl(out)
    assert rows[0]["response"] == "caf\u00e9 $(whoami)!"  # the query is data, never part of the command
    assert rows[1] == {"id": "2", "query": "json", "response": "json", "context": "c"}
    assert "'3': exit code 1: no key" in capsys.readouterr().err


@pytest.mark.parametrize("args,expect", [
    (["--app", "no_such_module_x:answer"], "no module no_such_module_x"),
    (["--app", "evals.example_app:nope"], "has no function nope"),
    (["--app", "evals.example_app"], "module:function"),
    (["--app", "missing.py:answer"], "no file missing.py"),
])
def test_a_wrong_app_is_a_one_line_error(tmp_path, capsys, args, expect):
    inputs = write(tmp_path / "in.jsonl", [{"id": "a", "query": "x"}])
    assert main(["--inputs", inputs, *args, "--out", str(tmp_path / "out.jsonl")]) == 2
    assert expect in capsys.readouterr().err


def test_inputs_are_checked(tmp_path, capsys):
    one = write(tmp_path / "one.jsonl", [{"id": "a", "query": "x"}])
    two = write(tmp_path / "two.jsonl", [{"id": "a", "query": "y"}])
    app = ["--app", "evals.example_app:answer"]
    assert main(["--inputs", one, two, *app, "--out", str(tmp_path / "out.jsonl")]) == 2
    assert "in more than one file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--inputs", one, *app, "--out", one])


def test_the_example_app_passes_its_own_checks(tmp_path):
    from pathlib import Path

    from evals.checks import run_checks

    data = Path(__file__).parents[1] / "data"
    out = tmp_path / "out.jsonl"
    files = [str(data / "inputs.example.jsonl"), str(data / "regression.example.jsonl")]
    assert main(["--inputs", *files, "--app", "evals.example_app:answer", "--out", str(out)]) == 0
    assert [c for row in load_jsonl(out) for c in run_checks(row) if not c.passed] == []
    assert all(r.get("must_pass") for r in load_jsonl(out) if r["id"].startswith("reg-"))
