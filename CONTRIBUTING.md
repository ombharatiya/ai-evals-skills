# Contributing

Bug reports, ideas and pull requests are welcome. Three kinds of report help most:

- **The audit was wrong.** It flagged something that's fine, or missed something that isn't. Send
  the lines it got wrong.
- **The viewer couldn't read your file.** Send one row, with the private parts replaced.
- **Your agent ignored a rule** in the skill. Send what you asked and what it did.

If a rule here disagrees with [aievals.co](https://www.aievals.co), the guide wins. Open an issue
and link the page.

## Where things are

| Folder | What it holds |
|---|---|
| `skills/ai-evals/SKILL.md`, `references/` | the skill: what the agent reads |
| `skills/ai-evals/scripts/` | the offline tools |
| `commands/` | the slash commands for Claude Code |
| `rules/` | the ground rules for Cursor and `AGENTS.md`, the same text in both |
| `starters/python`, `starters/typescript` | the harness that `init` copies |
| `tests/` | tests for the tools, and for what the docs promise |
| `evals/` | evals of the skill itself: does an agent that has it follow the method? |
| `scripts/check_skill.py` | checks on the text: links, sizes, versions |

## Run the checks

Nothing to install for the tools and the text. From the repo's folder:

```bash
python3 -m unittest discover -s tests
python3 scripts/check_skill.py
```

If you change a starter, run its own tests too. They need no API key:

```bash
cd starters/python && pip install -e ".[dev]" && pytest
```

```bash
cd starters/typescript && npm install && npm run typecheck && npm test
```

To try your copy of the tools on a project, run them by path from that project:

```bash
python3 path/to/ai-evals-skills/skills/ai-evals/scripts/evals.py audit .
```

To try the skill and the commands, start Claude Code with your copy loaded:

```bash
claude --plugin-dir path/to/ai-evals-skills
```

## Test the skill on a real model

The cases in `evals/` ask an agent for help with an eval, with and without the skill, and grade
what it does. You need Claude Code 2.1.269 or later. These are real model calls on your own
account, so start with one case, once:

```bash
claude plugin eval . --case better-or-noise --runs 1 --ablation none --allow-tools "Bash(python3 *)"
```

All six cases, three runs each, with and without the skill, stopping at a cost ceiling:

```bash
claude plugin eval . --max-cost-usd 5 --allow-tools "Bash(python3 *)"
```

Did an agent get something wrong with the skill loaded? That's a new case: copy a folder, put your
question in `prompt.md`, and write one yes-or-no question per file in `graders/`.

## Before you open a pull request

- **Tools:** Python 3.9 and the standard library only, on macOS, Linux and Windows. Nothing leaves
  the user's machine.
- **Starters:** change both languages together. They write the same files, and the same judge gets
  the same fingerprint in both.
- **Numbers:** a new number in the docs needs a source, or a test that computes it.
- **Docs:** every command and every output shown is tested, so run the tests after you edit text.
- **Fixes:** add the test that would have caught the bug.

For a release, raise the version in `.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`,
`plugin.json`, `skills/ai-evals/SKILL.md` and `ai_evals_cli/__init__.py`, and add it to
`CHANGELOG.md`. `scripts/check_skill.py` fails if one is forgotten.

By contributing, you agree that your code is licensed under [MIT](LICENSE) and your text under
[CC BY 4.0](LICENSE-CONTENT).
