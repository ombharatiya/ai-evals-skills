"""audit: what it finds in small repos built for one problem each, and that good evals pass."""
import unittest

from support import Case, sample, verdicts

JUDGE = sample('''
import anthropic
client = anthropic.Anthropic()
PROMPT = """You are a strict JUDGE_. Decide whether the answer follows the refund policy.
Reply with one word."""

def judge(question, answer):
    message = client.messages.create(model="claude-opus-5-5", max_tokens=200, messages=[{"role": "user", "content": PROMPT + question + answer}])
    text = message.content[0].text
    %s
''')


class Audit(Case):
    def findings(self, code=0, *flags):
        return {f["key"]: f for f in self.cli("audit", ".", "--json", *flags, code=code).json["findings"]}

    def test_nothing_yet_points_at_the_first_step(self):
        self.write("bot.py", "import openai\nclient = openai.OpenAI()\nreply = client.chat.completions.create(model='gpt-5', messages=[])\n")
        out = self.cli("audit", ".").out
        self.assertIn("No evals found", out)
        self.assertIn("bot.py:3", out)
        self.assertIn("view your-outputs.jsonl", out)
        self.cli("audit", ".", "--strict", code=1)

    def test_real_outputs_in_the_repo_are_what_it_says_to_read(self):
        rows = [{"id": str(i), "question": f"Q{i}?", "answer": f"A{i}."} for i in range(20)]
        self.write("bot.py", "import openai\nreply = openai.OpenAI().chat.completions.create(model='gpt-5', messages=[])\n")
        self.write("logs/web requests.jsonl", [{"path": "/", "status": 200} for _ in range(50)])  # logs, but nothing to read
        self.write("evals/golden_answers.jsonl", rows)  # what an answer should be, not what the app said
        self.write("logs/chat export.csv", "customer_message,bot_reply\n" + "".join(f"Q{i}?,A{i}.\n" for i in range(8)))
        out = self.cli("audit", ".").out
        self.assertIn("logs/chat export.csv has 8 questions with answers", out)
        self.assertIn("view 'logs/chat export.csv'", out)
        self.write("evals/judge.py", JUDGE % "return text")
        self.assertIn("view 'logs/chat export.csv'", self.findings()["human-labels"]["run"])

    def test_where_the_traces_already_are(self):
        call = "reply = openai.OpenAI().chat.completions.create(model='gpt-5', messages=[])\n"
        self.write("bot.py", "from langfuse.openai import openai\n" + call)
        self.assertIn("your code uses Langfuse, so export about 100 traces", self.cli("audit", ".").out)
        self.write("bot.py", "import openai  # not langfuse\nTOOLS = ['langfuse', 'patronus']\n" + call)  # named, not used
        self.assertIn("Save about 100 real outputs", self.cli("audit", ".").out)
        self.write("tests/test_bot.py", "from langfuse.openai import openai\n" + call)  # what a test calls isn't what the app uses
        self.assertEqual(self.cli("audit", ".", "--json").json["hosted_tools"], [])
        for name, code in (("bot.ts", 'import { observeOpenAI } from "@langfuse/openai";\n'), ("eval.js", 'const { init } = require("langfuse");\n'),
                           ("evals.py", "import os\nkey = os.environ['LANGFUSE_SECRET_KEY']\n"), ("graph.py", "import os\nkey = os.environ['LANGCHAIN_API_KEY']\n")):
            with self.subTest(name):
                self.write(name, code + call)
                self.assertEqual(self.cli("audit", ".", "--json").json["hosted_tools"], ["LangSmith" if name == "graph.py" else "Langfuse"])
                (self.folder / name).unlink()

    def test_writing_about_judges_is_not_a_judge(self):
        page = "---\ntitle: How to write one\n---\nYou are an expert %s. Score the answer from 1 to 5. See [this](https://example.com).\n" % "judge"
        self.write("content/judge-prompts.md", page)
        self.write("src/JudgeChart.tsx", "export type Preset = 'baseline' | 'candidate';\nexport const JudgeChart = () => <p>LLM judge, 1 to 5</p>;\n")
        self.write("scripts/judge.out.txt", "LLM judge: 38 of 40 correct\n")
        self.assertEqual(self.cli("audit", ".", "--json").json["eval_files"], [])
        self.write("prompts/judge.md", page.split("---\n", 2)[2])  # the same words, to a model
        found = self.cli("audit", ".", "--json").json
        self.assertEqual(found["eval_files"], ["prompts/judge.md"])
        self.assertEqual({f["key"]: f["status"] for f in found["findings"]}["binary-verdicts"], "fix")

    def test_a_verdict_read_by_searching_for_a_word(self):
        self.write("evals/judge.py", JUDGE % 'return "correct" in text.lower()')
        found = self.findings()
        self.assertEqual(found["exact-parsing"]["status"], "fix")
        self.assertEqual(found["exact-parsing"]["detail"], '"incorrect" contains "correct", so every reply that says "incorrect" counts as a pass.')
        self.assertEqual((found["exact-parsing"]["evidence"][0]["path"], found["exact-parsing"]["evidence"][0]["line"]), ("evals/judge.py", 10))
        self.assertEqual(found["human-labels"]["status"], "fix")
        self.assertEqual(found["judge-tested"]["status"], "fix")

    def test_looking_for_both_words_is_no_claim_that_every_fail_passes(self):
        for code in ('return "correct" in text and "incorrect" not in text', 'return False if "incorrect" in text else "correct" in text'):
            with self.subTest(code):
                self.write("evals/judge.py", JUDGE % code)
                found = self.findings()["exact-parsing"]
                self.assertEqual(found["status"], "fix")
                self.assertIn("a critique that uses either word can flip it", found["detail"])

    def test_a_model_name_that_can_move(self):
        for name, status in (("gpt-5", "check"), ("gpt-5-2025-08-07", "ok"), ("gpt-4-0613", "ok"), ("gpt-4o-mini", "check"), ("o3", "check"), ("o4-mini-2025-04-16", "ok"),
                             ("openai/gpt-5.5", "check"), ("gpt-5-chat-latest", "fix"), ("claude-opus-5-5", "ok"), ("gemini-flash-latest", "fix")):
            with self.subTest(name):
                self.write("evals/judge.py", (JUDGE % "return text").replace("claude-opus-5-5", name))
                self.assertEqual(self.findings()["pinned-judge"]["status"], status)
        self.write("evals/judge.py", JUDGE % 'return "gpt-5" in text or "GPT-5"')  # neither one picks a model
        self.assertEqual(self.findings()["pinned-judge"]["status"], "ok")

    def test_a_judge_is_recognized_by_what_it_does(self):
        """Not only by a prompt that says "you are a judge"."""
        call = "client.messages.create(model='claude-opus-5-5', messages=[])"
        files = {"evals/run.py": f"import anthropic\ndef grade_answer(text):\n    return {call}\n",
                 "evals/llm_judge.py": f"import anthropic\nreply = {call}\n",
                 "evals/run.ts": "import { generateText } from 'ai';\nconst judgeAnswer = async (text) => {\n  return generateText({ model, prompt: text });\n};\n"}
        for name, code in files.items():
            with self.subTest(name):
                self.write(name, code)
                self.assertEqual(self.findings()["judge-tested"]["status"], "fix")
                (self.folder / name).unlink()
        # Calling the app and grading its answer in code is no judge, and neither is an upgrade.
        self.write("evals/run.py", f"import anthropic\ndef upgrade(db):\n    pass\ndef grade(text):\n    return 'refund' in text\ndef ask():\n    return {call}\n")
        self.assertEqual(self.findings()["judge-tested"]["status"], "n/a")

    def test_a_scale(self):
        self.write("evals/judge.py", (JUDGE % "return int(text)").replace("Reply with one word.", "Score the answer from 1 to 5."))
        self.assertEqual(self.findings()["binary-verdicts"]["status"], "fix")

    def test_labels(self):
        self.write("evals/judge.py", JUDGE % "return text")
        self.write("evals/labels.jsonl", [{"id": str(i), "query": f"question number {i}", "response": f"answer number {i}", "label": "PASS" if i < 60 else "FAIL"} for i in range(66)])
        found = self.findings()
        self.assertEqual((found["human-labels"]["status"], found["enough-labels"]["status"], found["clean-data"]["status"]), ("ok", "fix", "ok"))
        self.assertIn("Too few FAIL labels", found["enough-labels"]["title"])
        rows = self.rows("evals/labels.jsonl")
        self.write("evals/labels.jsonl", rows + [{**rows[0], "id": "again", "label": "FAIL"}])
        self.assertEqual(self.findings()["clean-data"]["status"], "fix")

    def test_evals_in_ci(self):
        self.write("evals/judge.py", JUDGE % "return text")
        for line, status in (("python -m evals.run_eval --data x.jsonl", "ok"), ("npx promptfoo eval", "ok"), ("ai-evals compare a.jsonl b.jsonl --gate", "ok"),
                             ("uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals audit . --strict", "fix"),
                             ("python3 skills/ai-evals/scripts/evals.py init --ci", "fix"), ("pytest --ignore=tests/evals", "fix"), ("ruff check evals", "fix"),
                             ("npm --prefix evals run typecheck", "fix"), ("pip install -r evals/requirements.txt", "fix"), ("python -m evals.run_eval --help", "fix"),
                             ("pip install -r evals/requirements.txt && python -m evals.run_eval --data x.jsonl", "ok"), ("cd evals && npm run eval", "ok")):
            with self.subTest(line):
                self.write(".github/workflows/ci.yml", f"on: [pull_request]\njobs:\n  check:\n    steps:\n      - run: {line}\n")
                self.assertEqual(self.findings()["in-ci"]["status"], status)

    def test_ci_advice_that_works_for_this_repo(self):
        self.write("evals/judge.py", JUDGE % "return text")
        found = self.findings()["in-ci"]  # init --ci would refuse: there is code in evals/ already
        self.assertEqual((found["status"], found["run"]), ("fix", ""))
        self.assertIn("starters/python/ci/evals.yml", found["fix"])
        self.assertRegex(self.cli("audit", ".").out, r"https://\S+/starters/python/ci/evals\.yml\n")  # in one piece, so it can be opened
        (self.folder / "evals/judge.py").unlink()
        self.cli("init", "python")
        self.assertIn("init --ci", self.findings()["in-ci"]["run"])

    def test_strict_fails_only_when_something_needs_work(self):
        self.write("evals/judge.py", JUDGE % 'return "yes" in text')
        self.findings(1, "--strict")
        self.findings()

    def test_the_harness_from_init_does_what_it_asks_for(self):
        self.write("requirements.txt", "")
        self.cli("init", "--ci")
        found = self.findings()
        bad = {k: v["title"] for k, v in found.items() if v["status"] == "fix"}
        self.assertEqual(bad, {"human-labels": "The only labels are example data"})
        self.assertIn("view your-outputs.jsonl", found["human-labels"]["run"])  # not the example answers
        self.write("evals/data/labeled.jsonl", [{"id": str(i), "query": f"Q{i}?", "response": f"A{i}.", "label": "FAIL" if i > 2 else "PASS"} for i in range(5)])
        found = self.findings()
        self.assertEqual((found["human-labels"]["status"], found["enough-labels"]["title"]), ("ok", "Too few FAIL labels"))
        self.assertEqual([e["path"] for e in found["enough-labels"]["evidence"]], ["evals/data/labeled.jsonl"])  # theirs, though ours has more rows

    def test_ordinary_code_is_not_an_eval(self):
        self.write("app/evaluate_expression.py", "def evaluate(tree):\n    return eval(compile(tree, '', 'eval'))\n")
        self.write("app/retrieval.py", "def retrieval(query):\n    return []\n")
        self.write("results.jsonl", verdicts(1, 1)[:0] or '{"a": 1}\n')
        self.assertEqual(self.cli("audit", ".", "--json").json["findings"], [])


if __name__ == "__main__":
    unittest.main()
