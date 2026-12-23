---
description: Check this repo's evals and list what needs work, worst first
argument-hint: "[folder]"
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" audit *)
---

Audit the evals in this repo. Folder or focus, if the user gave one: $ARGUMENTS

1. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" audit .`, with their folder in place of the dot if they named one. It only reads
   files.
2. Load the `ai-evals:ai-evals` skill and follow its Workflow C. The scan matches patterns and
   can't tell what code means, so open every file it points to and confirm or drop each finding.
   Then check the items in the workflow that no scan can see.
3. Report a table of what needs work, worst first: the problem with file and line, what could go
   wrong in this repo because of it, and the fix. Add one line on what is already right.
4. Don't change any code. Finish by offering to fix the first item.
