"""The docs and the tools agree: every documented command exists, and the demo's numbers hold."""
import contextlib
import io
import re
import shlex
import subprocess
import sys
import unittest

from support import ROOT, SCRIPTS, Case, sample

from ai_evals_cli import __version__
from ai_evals_cli.main import build_parser
from ai_evals_cli.stats import wilson

DOCS = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", ROOT / "skills/ai-evals/SKILL.md", *sorted((ROOT / "skills/ai-evals/references").glob("*.md")),
        *sorted((ROOT / "commands").glob("*.md")), ROOT / "rules/agents/AGENTS.md", *sorted((ROOT / "starters").glob("*/README.md"))]
COMMANDS = "demo|view|convert|rate|compare|size|check-judge|kappa|audit|init"
# After the program's name in any of its forms, or on its own in a code span: `rate results.jsonl`.
CALL = re.compile(rf"(?:evals\.py\"?|(?<![\w/.-])ai-evals)\s+((?:{COMMANDS})\b[^`\n#|]*)|`((?:{COMMANDS})(?:\s[^`\n]+)?)`")
FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def documented():
    """(file, command, whether it's a full call rather than just the name in a sentence)"""
    for path in DOCS:
        text = FRONT.sub("", path.read_text(encoding="utf-8")).replace("\\\n", " ")
        for match in CALL.finditer(text):
            command = (match.group(1) or match.group(2)).strip().rstrip(".,;:)")
            if "..." not in command and "$ARGUMENTS" not in command:
                yield path.relative_to(ROOT).as_posix(), command, bool(match.group(1)) or " " in command


def arguments(command):
    """What the parser would get, with [optional] parts left out and placeholders such as <labels> filled in."""
    return shlex.split(re.sub(r"<([^>]*)>", lambda m: m.group(1).replace(" ", "-"), re.sub(r"\[[^\]]*\]", "", command)))


class Documented(unittest.TestCase):
    def test_every_command_in_the_docs_is_accepted(self):
        found = [(path, command) for path, command, call in documented() if call]
        self.assertGreater(len(found), 40)
        for path, command in found:
            with self.subTest(f"{path}: {command}"):
                errors = io.StringIO()
                try:
                    with contextlib.redirect_stderr(errors):
                        build_parser().parse_args(arguments(command))
                except (SystemExit, ValueError) as exc:
                    self.fail(errors.getvalue() or str(exc))

    def test_slash_commands_may_run_the_tools_they_tell_claude_to_run(self):
        for path in sorted((ROOT / "commands").glob("*.md")):
            front, body = FRONT.match(path.read_text(encoding="utf-8")).group(1), FRONT.sub("", path.read_text(encoding="utf-8"))
            allowed = set(re.findall(r'evals\.py" ([a-z-]+) \*\)', front))
            used = set(re.findall(r'evals\.py" ([a-z-]+)', body))
            with self.subTest(path.name):
                self.assertTrue(used, "runs no tool at all")
                self.assertLessEqual(used, allowed)

    def test_every_command_is_documented(self):
        used = {command.split()[0] for path, command, _ in documented() if path == "skills/ai-evals/SKILL.md"}
        self.assertEqual(used, set(COMMANDS.split("|")))


class Demo(Case):
    def test_its_story_holds_and_its_files_say_the_same(self):
        out = self.cli("demo").out
        for claim in ("agrees with people on 84% of answers", "always says PASS would agree on 82%", "4/36 bad answers caught", "NOT READY", "READY: both recalls reach 90%",
                      "+7.5 points", "The average says ship", "BLOCK: it broke a question"):
            self.assertIn(claim, out)
        demo = "ai-evals-demo/"
        first = self.cli("check-judge", demo + "dev.labeled.jsonl", demo + "dev.judge-v1.jsonl", "--json").json
        second = self.cli("check-judge", demo + "test.labeled.jsonl", demo + "test.judge-v2.jsonl", "--json").json
        gate = self.cli("compare", demo + "baseline.jsonl", demo + "candidate.jsonl", "--gate", "--json", code=1).json
        self.assertEqual((first["ready"], second["ready"], gate["band"], gate["verdict"]), (False, True, "ship", "block"))
        self.assertEqual((self.folder / demo / ".gitignore").read_text(encoding="utf-8"), "*\n")

    def test_never_writes_into_a_folder_of_yours(self):
        self.write("mine/file.txt", "x")
        self.assertIn("isn't a demo folder", self.cli("demo", "--dir", "mine", code=2).err)


class Snippets(unittest.TestCase):
    def test_the_interval_to_copy_is_the_tools_own(self):
        text = (ROOT / "skills/ai-evals/references/statistics.md").read_text(encoding="utf-8")
        copied = {}
        exec(re.search(r"^```python\n(.*?)^```", text, re.M | re.S).group(1), copied)
        for passes, n in ((34, 40), (0, 10), (10, 10), (1, 1), (612, 725)):
            for got, expected in zip(copied["wilson"](passes, n), wilson(passes, n)):
                self.assertAlmostEqual(got, expected, places=12)


class Quoted(Case):
    """What the README shows as output is what the tools print."""

    def quoted(self, first):
        """The lines of the README's text block that starts with these words."""
        blocks = re.findall(r"^```text\n(.*?)^```", (ROOT / "README.md").read_text(encoding="utf-8"), re.M | re.S)
        return [line for block in blocks if block.startswith(first) for line in block.splitlines() if line.strip()]

    def assertPrints(self, lines, out):
        self.assertTrue(lines)
        printed = iter(out.splitlines())
        for line in lines:  # in this order, with others left out
            self.assertIn(line, printed)

    def test_the_demo(self):
        self.assertPrints(self.quoted("1. The judge"), self.cli("demo").out)

    def test_the_audit(self):
        self.write("app/bot.py", "from openai import OpenAI\n\nclient = OpenAI()\n\n\ndef answer(question):\n"
                                 "    reply = client.chat.completions.create(model='gpt-5', messages=[{'role': 'user', 'content': question}])\n"
                                 "    return reply.choices[0].message.content\n")
        self.write("evals/judge.py", sample('''from openai import OpenAI

client = OpenAI()

PROMPT = """You JUDGE_ a support bot. Is the answer correct?
Question: {question}
Answer: {answer}
Reply "correct" or "incorrect", then explain."""


def JUDGE_(question, answer):
    reply = client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "user", "content": PROMPT.format(question=question, answer=answer)}],
    )
    text = reply.choices[0].message.content.lower()
    return "correct" in text
'''))
        self.write("evals/run.py", '''import json

from app.bot import answer
from evals.judge import judge

rows = [json.loads(line) for line in open("evals/questions.jsonl")]
passed = [judge(r["question"], answer(r["question"])) for r in rows]
accuracy = sum(passed) / len(passed)
print(f"accuracy: {accuracy:.0%}")
assert accuracy >= 0.85
''')
        self.write("evals/questions.jsonl", [{"question": "Can I return opened headphones?"}, {"question": "Do you ship to Norway?"}])
        self.write(".github/workflows/test.yml", "on: [pull_request]\njobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n      - run: pytest tests\n")
        self.assertPrints(self.quoted("7 of 9 checks"), self.cli("audit", ".").out)


class Launcher(Case):
    def run_it(self, *args, **options):
        return subprocess.run([sys.executable, "-B", str(SCRIPTS / "evals.py"), *args], capture_output=True, text=True, **options)

    def test_runs_from_any_folder_with_nothing_installed(self):
        done = self.run_it("--version")
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"ai-evals {__version__}"), done.stderr)
        self.assertIn("usage:", self.run_it().stdout)
        done = self.run_it("rate", "nothing.jsonl")
        self.assertEqual((done.returncode, done.stdout, done.stderr.count("\n")), (2, "", 1), done.stderr)

    def test_help_works_for_every_command(self):
        for command in COMMANDS.split("|"):
            with self.subTest(command):
                self.assertIn("usage:", self.cli(command, "--help").out)


if __name__ == "__main__":
    unittest.main()
