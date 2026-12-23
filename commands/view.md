---
description: Read and label your AI's answers in the browser
argument-hint: "[file]"
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" rate *)
---

Help the user read and label traces. The file, if they named one: $ARGUMENTS

1. If no file is named, look for traces or an export in this repo and offer what you find.
2. Start `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view <file>` in the background, with `--sample 100` if the file holds more than a
   few hundred. It reads JSON Lines, JSON and CSV, including exports from the common tracing
   tools. If it can't find the question or the answer, name them with `--query-field` and
   `--response-field`.
3. Give the user the link it prints. Tell them: P is pass, F is fail, U is unsure, one line on
   the first thing that went wrong is enough, and labels save as they type. If they work on a
   remote machine, or someone else should do the labeling, use `--html <file>`, which writes one
   page they can open anywhere.
4. Wait. Never label for them. When they say they are done, run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" rate <the labeled file>`
   and read their notes. With at least 30 answers read, propose 4 to 7 named failure modes for
   them to correct.
