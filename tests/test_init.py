"""init: what it puts in a project, what it refuses to touch, and that the result runs."""
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import unittest
import urllib.error
from unittest import mock

from support import ROOT, Case

from ai_evals_cli import scaffold


def archive(files, top="ai-evals-skills-main"):
    """A tarball like GitHub's: everything under one folder."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return out.getvalue()


class Init(Case):
    def files(self, folder="."):
        base = self.folder / folder
        return sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and ".git/" not in p.as_posix())

    def test_python_harness_runs_as_printed(self):
        out = self.cli("init", "python").out
        steps = [line.strip() for line in out.splitlines() if " -m evals." in line]
        self.assertEqual(len(steps), 2)

        def run():
            return [subprocess.run([sys.executable, *step.split()[1:]], capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
                    for step in steps]
        generated, scored = run()
        self.assertEqual((generated.returncode, scored.returncode), (0, 0), generated.stderr + scored.stderr)
        self.assertIn("pass-all rate 1.000", scored.stdout)
        self.assertNotIn("evals/tests", " ".join(self.files()))

        # Its README says: break the app like this, and the run is blocked.
        self.assertIn("in `evals/example_app.py`, change `30 days`", (self.folder / "evals/README.md").read_text(encoding="utf-8"))
        app = self.folder / "evals/example_app.py"
        lines = app.read_text(encoding="utf-8").splitlines(keepends=True)
        last = max(i for i, line in enumerate(lines) if "30 days" in line)
        self.assertTrue(lines[last].startswith("DEFAULT"))
        lines[last] = lines[last].replace("30 days", "60 days")
        app.write_text("".join(lines), encoding="utf-8")
        generated, scored = run()
        self.assertEqual((generated.returncode, scored.returncode), (0, 1), generated.stderr + scored.stderr)
        self.assertIn("verdict: BLOCK", scored.stdout)
        self.assertIn("regression set failures: o-001", scored.stdout)

        # The repo's README shows this report, in a quote, with lines wrapped.
        report = " ".join(max((self.folder / "evals/runs").glob("*/report.md"), key=os.path.getmtime).read_text(encoding="utf-8").split())
        quote = re.search(r"(?:^>.*\n)+(?=\nThe code checks)", (ROOT / "README.md").read_text(encoding="utf-8"), re.M).group()
        for part in re.sub(r"(?m)^> ?", "", quote).split("\n\n"):
            self.assertIn(" ".join(part.split()), report)

    @unittest.skipIf(os.name == "nt", "makes an executable the Unix way")
    def test_prints_a_python_the_next_shell_will_have(self):
        for folder, name in ((".cache/uv/archive-v0/x1/bin", "python3"), ("venv/bin", "python")):  # uvx's own copy is gone once it exits
            with self.subTest(folder):
                self.write(f"{folder}/python", "#!/bin/sh\n").chmod(0o755)
                with mock.patch.dict(os.environ, {"PATH": str(self.folder / folder)}):
                    self.assertIn(f"  {name} -m {name}_evals.generate", self.cli("init", "python", "--dir", f"{name}_evals").out)

    def test_typescript_is_a_package_of_its_own(self):
        self.cli("init", "typescript", "--dir", "tools/evals")
        package = json.loads((self.folder / "tools/evals/package.json").read_text(encoding="utf-8"))
        self.assertEqual(package["name"], "evals")
        self.assertNotIn("test", package["scripts"])  # the starter's own tests aren't copied
        self.assertNotIn("vitest", package["devDependencies"])
        self.assertIn("src/run-eval.ts", self.files("tools/evals"))
        self.assertIn("../../src/bot.ts:answer", (self.folder / "tools/evals/README.md").read_text(encoding="utf-8"))

    def test_labels_go_where_git_keeps_them_and_the_judge_is_tested_on_them(self):
        for lang, folder in (("python", "evals"), ("typescript", "tools/evals")):
            with self.subTest(lang):
                printed = self.cli("init", lang, "--dir", folder).out
                readme = (self.folder / folder / "README.md").read_text(encoding="utf-8")
                saved = re.findall(r"\bview \S+(?: --mode \"[^\"]+\")? -o (\S+)", printed + readme)
                self.assertEqual(len(saved), 3)  # printed once, twice in the README
                self.assertFalse([path for path in saved if "runs/" in path])
                self.assertIn(f"--data {saved[-1]} ", readme)  # calibrate reads the labels for that one failure
                self.assertIn(f"--labeled {saved[-1]} ", readme)

    def test_picks_the_projects_language(self):
        self.assertIn("Pick one", self.cli("init", code=2).err)
        self.write("package.json", "{}")
        self.assertIn("TypeScript", self.cli("init").out)
        self.write("pyproject.toml", "")
        self.assertIn("both Python and JavaScript", self.cli("init", "--dir", "other", code=2).err)

    def test_picks_the_language_of_code_further_down(self):
        self.write("services/bot/main.ts", "export {};\n")
        self.assertIn("TypeScript", self.cli("init").out)

    def test_traces_collected_first_are_welcome_and_kept(self):
        mine = self.write("evals/data/traces.jsonl", '{"id": "1"}\n').read_bytes()
        self.write("evals/README.md", "my notes")
        out = self.cli("init", "python").out
        self.assertIn("Added a working Python eval harness", out)
        self.assertIn("Kept your own evals/README.md", out)
        self.assertEqual((self.folder / "evals/data/traces.jsonl").read_bytes(), mine)
        self.assertEqual((self.folder / "evals/README.md").read_text(encoding="utf-8"), "my notes")

    def test_never_mixes_with_your_code(self):
        self.write("evals/score.py", "print('mine')")
        self.assertIn("evals/ already has code in it (score.py)", self.cli("init", "python", code=2).err)
        self.assertEqual(self.files(), ["evals/score.py"])
        self.write("evals2", "a file")
        self.assertIn("is a file, not a folder", self.cli("init", "python", "--dir", "evals2", code=2).err)

    def test_twice_is_refused_but_ci_can_come_later(self):
        self.cli("init", "python")
        self.assertIn("Add --ci", self.cli("init", "python", code=2).err)
        self.cli("init", "python", "--ci")
        self.assertIn(".github/workflows/evals.yml", self.files())
        self.assertIn("never overwrites", self.cli("init", "python", "--ci", code=2).err)

    def test_stays_inside_the_project(self):
        for folder in ("../out", "/tmp/out", "a b", "C:\\out"):
            with self.subTest(folder):
                self.cli("init", "typescript", "--dir", folder, code=2)
        for folder in ("my-evals", "class"):
            with self.subTest(folder):
                self.assertIn("Python imports this folder", self.cli("init", "python", "--dir", folder, code=2).err)
        self.assertEqual(self.files(), [])

    def test_workflow_points_at_the_chosen_folder_and_branch(self):
        git = ["git", "-c", "init.defaultBranch=master", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
        self.cli("init", "python", "--dir", "tools/checks", "--ci")
        flow = (self.folder / ".github/workflows/evals.yml").read_text(encoding="utf-8")
        self.assertIn("branches: [master]", flow)
        self.assertIn("python -m tools.checks.run_eval", flow)
        self.assertNotRegex(flow, r"(?<![\w./-])evals/")


class Download(Case):
    """A skill installed without the starters fetches them, and trusts nothing about the archive."""

    def setUp(self):
        super().setUp()
        nowhere = mock.patch.object(scaffold, "__file__", str(self.folder / "a/b/c/d/e/scaffold.py"))
        nowhere.start()
        self.addCleanup(nowhere.stop)
        self.asked = []

    def serve(self, **by_ref):
        def urlopen(url, timeout):
            self.asked.append(url.rsplit("/refs/", 1)[1])
            data = by_ref.get("tag" if "/tags/" in url else "main")
            if data is None:
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
            return io.BytesIO(data)
        patch = mock.patch.object(scaffold.urllib.request, "urlopen", urlopen)
        patch.start()
        self.addCleanup(patch.stop)

    def starter(self):
        base = ROOT / "starters" / "python"
        return {f"starters/python/{name}": data for name, data in scaffold._read_folder(base).items()}

    def test_uses_the_matching_version_or_main(self):
        self.serve(main=archive(self.starter()))
        self.cli("init", "python")
        self.assertEqual(self.asked, [f"tags/v{scaffold.__version__}", "heads/main"])
        self.assertTrue((self.folder / "evals/run_eval.py").is_file())

    def test_paths_that_climb_out_are_dropped(self):
        hostile = {"starters/python/evals/../../../../../pwned.py": b"x", "../starters/python/evals/pwned.py": b"x", "starters/python/tests/t.py": b"x"}
        self.serve(tag=archive({**self.starter(), **hostile}))
        self.cli("init", "python")
        self.assertNotIn("pwned.py", " ".join(p.name for p in self.folder.rglob("*")))
        self.assertFalse((self.folder.parent / "pwned.py").exists())
        self.assertFalse((self.folder / "evals/tests").exists())

    def test_says_how_to_go_on_without_the_download(self):
        self.serve()
        self.assertIn("git clone", self.cli("init", "python", code=2).err)
        self.serve(tag=b"not a tarball")
        self.assertIn("couldn't download the starter", self.cli("init", "python", code=2).err)
        self.serve(main=archive({"README.md": b"hi"}))
        self.assertIn("no starter in it", self.cli("init", "python", code=2).err)
        self.assertFalse((self.folder / "evals").exists())


if __name__ == "__main__":
    unittest.main()
