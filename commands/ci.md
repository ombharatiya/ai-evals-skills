---
description: Run evals on every pull request, with a release gate
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" init *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" audit *)
---

Make this repo's evals run in CI. Anything the user added: $ARGUMENTS

1. Load the `ai-evals:ai-evals` skill and follow its Workflow E.
2. If the repo has no evals yet, `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" init --ci` adds a working harness and a GitHub Actions
   workflow. If it has the harness, the same command adds only the workflow. It never overwrites
   a file. If the repo has evals of its own, or another CI system, keep them and write the jobs
   in the same shape.
3. Fill in the settings at the top of the workflow with this repo's real app, inputs, labels and
   the paths that change what the AI says. Run the smoke job's commands here before you say it
   works.
4. Name the secrets the user has to add. Never ask for a key in the chat.
5. Say what is on now, and what still has to happen before the release gate turns on: a judge
   that passes calibration on the test split, and a baseline from the version in production.
