# Changelog

What changed for people who use the skill, the tools or the starters. Versions follow the
plugin's, which is what decides when an installed copy updates.

## 1.1.0

The skill now brings its own tools, and the starters run on your own app.

**New: offline tools.** `skills/ai-evals/scripts/evals.py` needs Python 3.9+ and nothing else.
Run it from the skill, or anywhere with
`uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals`.

- `demo`: the whole method on generated data, in a few seconds
- `audit`: what a repo's evals are missing, with file and line
- `view`: read and label traces in the browser. Reads CSV, chat messages and common exports
- `convert`: turn an export into the rows the starters read, retrieved context and tool calls
  included
- `rate`, `compare`, `check-judge`, `kappa`, `size`: every number with its interval
- `init`: add a working harness to your project, and a GitHub Actions workflow with `--ci`

**New: slash commands** in Claude Code: `/ai-evals:start`, `audit`, `view`, `judge`, `compare`,
`ci` and `demo`.

**Starters, Python and TypeScript**

- `generate` runs your app over a set of inputs, in any language
- `run_eval --checks-only` needs no API key and costs nothing
- The judge can be any model behind an OpenAI-compatible API, a local one included
- `report.md` in each run folder is a ready pull request comment
- New checks for agents: `must_call` and `must_not_call`. A judge now sees a row's `context`
- `EVAL_BUDGET_USD` works with the newest Claude models, and `--price` sets a price for others
- A baseline scored by a different judge now makes the run INVALID. Before, it went unnoticed
- Labels marked `"provisional": true` can't calibrate a judge until a person confirms them

**Fixed in the starters**

- Two runs within one second wrote to the same folder
- A setup error left an empty run folder behind
- `"must_include": "text"` was checked letter by letter. A single string now means one item
- An answer cut off or rejected by the API is an error that says so, never a verdict
- A fresh `npm install` failed the typecheck with the current Anthropic SDK

**Also new:** a reference on RAG and agents, a one-command install for Codex, and six evals of the
skill itself in `evals/`.

## 1.0.0

The ai-evals skill with its references, the Cursor and AGENTS.md rules, and the Python and
TypeScript starters.
