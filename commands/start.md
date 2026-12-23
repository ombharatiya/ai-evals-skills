---
description: Add evals to an AI feature, starting from its real outputs
argument-hint: "[feature]"
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" convert *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" rate *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" init *)
---

Add evals to an AI feature in this repo. The feature, if the user named one: $ARGUMENTS

Load the `ai-evals:ai-evals` skill and follow its Workflow A.

1. If no feature is named, find the code that calls an LLM and say which feature you picked.
2. Find the policy, documentation or spec that makes an answer right or wrong, and ask for it if
   the repo has none. Then get about 100 real traces. Ask where they are: a log, a database, or an
   export from a tracing tool. If there are none, write realistic inputs that differ in what is asked, who asks and how
   hard it is, and run the feature on them. Remove personal data, then save them with
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" convert <export> -o evals/data/traces.jsonl`.
3. Keep what you noticed in the data to yourself for now, because it would steer their labels.
   Start the viewer in the background with `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view evals/data/traces.jsonl --sample 100` and
   give the user the link it prints. Then stop: marking answers PASS or FAIL is their job, not
   yours. Say that a one-line note on the first thing that went wrong is enough, that 100 is a
   good first pass, and that you need at least 30 to go on.
4. When they are done, group their notes into 4 to 7 named failure modes and show them the list
   to correct. Fix what a prompt or code change can fix. Only then write evals for the rest, in
   the harness that `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" init` adds to `evals/`: code checks first, a judge
   only for what code can't decide.
