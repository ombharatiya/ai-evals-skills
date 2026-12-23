# ai-evals-skills

**Find out whether your AI feature works, and keep it working.** This repo teaches your coding
agent to build evals the way [aievals.co](https://www.aievals.co) teaches them. It also gives the
agent the tools: a viewer to read and label answers, statistics you can trust, and a harness that
stops bad changes on every pull request.

[![ci](https://github.com/ombharatiya/ai-evals-skills/actions/workflows/ci.yml/badge.svg)](https://github.com/ombharatiya/ai-evals-skills/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/viewer-dark.png">
  <img src="assets/viewer-light.png" alt="The viewer: a customer's question, the bot's answer, and a person marking it Fail with the note: Promises a full refund after four months. It should offer a warranty claim.">
</picture>

## Try it in 30 seconds

It runs offline, on made-up data, with no API key. You need [uv](https://docs.astral.sh/uv/):

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals demo
```

You'll meet an LLM judge that looks fine and isn't:

```text
1. The judge agrees with people on 84% of answers. Good enough?
   A judge that always says PASS would agree on 82%. So look at good and bad
   answers separately:

     PASS recall  100.0%  95% CI [97.7%, 100.0%]  164/164 good answers passed
     FAIL recall  11.1%   95% CI [4.4%, 25.3%]    4/36 bad answers caught

   NOT READY: it lets 32 of 36 bad answers through. One of them:
```

Then you'll see it fixed, and a new version of the bot that scores better but must not ship.

No uv? Python 3.9 or later is enough:

```bash
git clone https://github.com/ombharatiya/ai-evals-skills.git
python3 ai-evals-skills/skills/ai-evals/scripts/evals.py demo
```

## Check the evals you have

Run this in your project. It reads files, changes nothing and sends nothing:

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals audit .
```

It names the file and line, says what can go wrong, and how to fix it. From a small example
project:

```text
7 of 9 checks need work. Read 5 files; evals in evals/judge.py, evals/run.py.

FIX   Verdicts are read by searching the judge's text for a word
      evals/judge.py:17  return "correct" in text
      "incorrect" contains "correct", so every reply that says "incorrect" counts as a
      pass. Have the judge return JSON with one PASS or FAIL field, and compare that
      field exactly.

FIX   Releases are judged against a fixed bar, not the current version
      evals/run.py:10  assert accuracy >= 0.85
      A drop from 95% to 86% still clears an 85% bar. Run both versions on the same
      rows, and read the interval on the difference.
```

No evals yet? It lists the LLM calls in your code and any logs of real answers it finds, which is
where to start.

## Install it in your agent

### Claude Code

```text
/plugin install ai-evals --marketplace ombharatiya/ai-evals-skills
```

<details>
<summary>On a version before 2.1.275, or to update</summary>

Run these two in Claude Code, one at a time. Pasted together, they arrive as one command and the
second doesn't run.

```text
/plugin marketplace add ombharatiya/ai-evals-skills
```

```text
/plugin install ai-evals@ai-evals-skills
```

To get a newer version later, run this in a terminal and restart Claude Code:

```bash
claude plugin update ai-evals@ai-evals-skills
```

</details>

### Codex

```bash
codex plugin marketplace add ombharatiya/ai-evals-skills
codex plugin add ai-evals@ai-evals-skills
```

### Cursor, Gemini CLI, Copilot and others

[`skills`](https://github.com/vercel-labs/skills) installs it for any agent that reads Agent
Skills. It needs Node 22.20 or later, and asks which agents you use:

```bash
npx skills add ombharatiya/ai-evals-skills
```

### Rules instead of a skill

A skill loads when a task needs it. If you'd rather have the ground rules in every session, add
them to Cursor's rules or to the `AGENTS.md` that most agents read:

```bash
curl --create-dirs -o .cursor/rules/ai-evals.mdc https://raw.githubusercontent.com/ombharatiya/ai-evals-skills/main/rules/cursor/ai-evals.mdc
```

```bash
curl https://raw.githubusercontent.com/ombharatiya/ai-evals-skills/main/rules/agents/AGENTS.md >> AGENTS.md
```

<details>
<summary>By hand</summary>

Clone the repo and copy the skill's folder:

```bash
git clone https://github.com/ombharatiya/ai-evals-skills.git
mkdir -p ~/.claude/skills && cp -r ai-evals-skills/skills/ai-evals ~/.claude/skills/
```

Codex and most other agents read `~/.agents/skills/` instead. To share it with your team through
git, use `.claude/skills/` or `.agents/skills/` in your project.

</details>

## Use it

Ask in your own words, and the agent loads the skill when it fits:

> Audit the evals in this repo.

> We need evals for the refund answers in our support bot. The traces are in `data/traces.jsonl`.

> Is the new prompt better than the one in production?

In Claude Code there are commands too:

| Command | What it does |
|---|---|
| `/ai-evals:demo` | Shows the whole method on made-up data |
| `/ai-evals:audit` | Checks this repo's evals and lists what needs work, worst first |
| `/ai-evals:start` | Adds evals to a feature, starting from its real answers |
| `/ai-evals:view` | Opens your AI's answers in the browser, to read and label |
| `/ai-evals:judge` | Writes or fixes an LLM judge, and tests it against people's labels |
| `/ai-evals:compare` | Decides whether a new version ships |
| `/ai-evals:ci` | Runs evals on every pull request, with a release gate |

## The tools

Your agent runs these for you. You can run them yourself too, after
`uvx --from git+https://github.com/ombharatiya/ai-evals-skills`. They need no API key and no
packages, and your data stays on your machine.

| Tool | The question it answers |
|---|---|
| `ai-evals audit .` | What are my evals missing? |
| `ai-evals convert export.csv -o traces.jsonl` | How do I get my data in? |
| `ai-evals view traces.jsonl` | What does my AI really say, and where does it go wrong? |
| `ai-evals rate traces.labeled.jsonl` | How often does it fail, and which failure comes first? |
| `ai-evals kappa anita.jsonl ben.jsonl` | Do two people agree on what good means? |
| `ai-evals check-judge labels.jsonl verdicts.jsonl` | Can I trust my LLM judge? |
| `ai-evals size --change 5` | How many rows do I need? |
| `ai-evals compare baseline.jsonl candidate.jsonl` | Is the new version better, or is it noise? |
| `ai-evals init --ci` | Can I have all of this running in my project? |

They read JSON Lines, JSON and CSV: a question and an answer per row, chat messages as OpenAI,
Anthropic and Gemini store them, and exports from Langfuse, LangSmith, Braintrust, Phoenix,
OpenTelemetry, promptfoo and others.

## The harness

`init` adds a working eval harness to your project, in Python or TypeScript, and a GitHub Actions
workflow that runs it. The code is yours to change.

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals init python --ci
```

It runs your app on a set of questions, checks each answer with code, and sends only what code
can't decide to a judge you've tested. The judge can be Claude, or any model behind an
OpenAI-compatible API, a local one included. `EVAL_BUDGET_USD` caps what a run can spend.

Break the example app on purpose, by changing its 30-day refund window to 60, and this is the
report:

> ### Evals, code checks only: BLOCK
>
> | Metric | Baseline | Candidate | Difference | 95% CI | N | Band |
> |---|---|---|---|---|---|---|
> | Pass-all rate | | 0.900 | | [0.596, 0.982] | 10 | |
> | Regression set | | 1/2 | | | 2 | block |
>
> Verdict: **BLOCK**. A row of the regression set fails, and that blocks a release whatever the
> average says.
>
> | Id | Why |
> |---|---|
> | `o-001` | `must_include: missing: 30 days` |

The code checks need no API key. The release gate turns on once your judge has passed its test
against people's labels, and then posts its report as a comment on the pull request. Read more in
[`starters/python`](starters/python/README.md) or
[`starters/typescript`](starters/typescript/README.md).

## What it makes your agent do

- Ask for real answers, and have a person read them, before it proposes a metric.
- Never pass off its own labels as a person's.
- Check with code whatever code can decide. An LLM judge is for the rest.
- Write one PASS or FAIL judge per failure, not a score from 1 to 5.
- Test each judge against people's labels, on good and bad answers separately, before anyone
  trusts it.
- Put an interval on every number, and say when there's too little data to tell.
- Compare versions on the same questions, and block a release that breaks a bug you already fixed.

The rules are in [`SKILL.md`](skills/ai-evals/SKILL.md). Its seven
[reference files](skills/ai-evals/references) cover error analysis, judges, datasets, statistics,
CI, and RAG and agents, and link each rule to the guide page that explains it.

## Learn the method

- [Why evals matter](https://www.aievals.co/learn/foundations/why-evals-matter)
- [The 60-80 rule of error analysis](https://www.aievals.co/learn/error-analysis/the-60-80-rule)
- [LLM-as-judge](https://www.aievals.co/learn/llm-as-judge) and
  [calibrating a judge](https://www.aievals.co/cookbook/llm-judge-calibration)
- [Release gates](https://www.aievals.co/learn/production/release-gates)
- [Add evals to a feature with your coding agent](https://www.aievals.co/cookbook/evals-with-a-coding-agent),
  the full walkthrough

## Contributing

Issues and pull requests are welcome, and [CONTRIBUTING.md](CONTRIBUTING.md) says how to run the
checks. The most useful report is an audit finding that was wrong, or an export the viewer
couldn't read.

## License

The code is [MIT](LICENSE): the tools, the starters and the tests. The text of the skill, the
commands and the rules is [CC BY 4.0](LICENSE-CONTENT), like the aievals.co guide it summarizes.
