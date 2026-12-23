---
description: Decide whether a new version ships, from the same rows run on both
argument-hint: "[baseline] [candidate]"
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" compare *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" size *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" rate *)
---

Decide whether a new version is better: $ARGUMENTS

1. If these are two results files, use them. If they are prompts, models or branches, run both
   on the same inputs with the evals in this repo and save a results file for each. If the repo
   has no evals, say so and suggest `/ai-evals:start`.
2. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" compare <baseline> <candidate>`. Rows are matched by id.
   INVALID means that a different judge scored each file: score both with the same one first.
3. Load the `ai-evals:ai-evals` skill and follow its Workflow D. If a judge scored the rows and
   it has no passing calibration record, or if rows are missing on either side, say that the
   comparison can't be trusted yet and why.
4. Report the verdict first, then the difference with its interval and N. Read the rows that
   passed before and fail now, and say what they have in common. If the run is too small to tell
   the versions apart, say how large a change it could have seen and how many rows it needs.
