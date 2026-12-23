"""Shared by the tests: a folder of its own for each test, and the command line run in-process.

    python3 -m unittest discover -s tests

Standard library only, like the tools themselves.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills" / "ai-evals" / "scripts"
STARTER = ROOT / "starters" / "python"
sys.dont_write_bytecode = True
# The starter comes first: its `evals` package and the launcher, evals.py, share a name.
sys.path[:0] = [str(STARTER), str(SCRIPTS)]

from ai_evals_cli.main import main  # noqa: E402


def sample(code):
    """Source code for a test repo. JUDGE_ stands for "judge", so that an audit of this repo doesn't take a sample for a real one."""
    return code.replace("JUDGE_", "judge")


class Result:
    def __init__(self, out, err):
        self.out, self.err = out, err

    @property
    def json(self):
        return json.loads(self.out)


class Case(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)

    def write(self, name, content):
        """A file in the test's folder: text as it is, or a list of rows as JSON Lines."""
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, list):
            content = "".join(json.dumps(row) + "\n" for row in content)
        path.write_bytes(content.encode("utf-8"))
        return path

    def rows(self, name):
        return [json.loads(line) for line in (self.folder / name).read_text(encoding="utf-8").splitlines()]

    def cli(self, *args, code=0):
        """Run a command. The test fails unless it exits with `code`."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                got = main([str(a) for a in args])
            except SystemExit as exc:
                got = exc.code
        self.assertEqual(got or 0, code, f"{args}\n{out.getvalue()}{err.getvalue()}")
        return Result(out.getvalue(), err.getvalue())


def verdicts(passed, failed, first=1, **extra):
    """Rows with ids r1, r2 and so on: `passed` that passed, then `failed` that didn't."""
    return [{"id": f"r{i}", "passed": i < first + passed, **extra} for i in range(first, first + passed + failed)]
