---
description: See the whole method work on made-up data, offline, in a few seconds
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" demo *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view *)
---

Show the user what this method finds, on generated data. No API key, nothing sent anywhere.

1. Run `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" demo`. It writes the folder `ai-evals-demo`, which git ignores.
2. Show its output, then explain the three findings in plain words, one or two sentences each: a
   judge that agrees with people 84% of the time and misses most bad answers, the same judge
   after a fix, and a new version whose average is better but that must not ship.
3. Offer to open the made-up answers in the viewer, `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view ai-evals-demo/traces.jsonl` in the
   background, and to do the same on their own data with `/ai-evals:start`.
