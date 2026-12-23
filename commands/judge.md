---
description: Write or fix an LLM judge, and test it against people's labels
argument-hint: "[failure mode or judge file]"
disable-model-invocation: true
allowed-tools: Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" check-judge *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" size *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view *), Bash(python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" rate *)
---

Write a binary PASS/FAIL judge for one failure mode, or fix the one we have: $ARGUMENTS

Load the `ai-evals:ai-evals` skill and follow its Workflow B.

1. First check that code can't decide this: a string match, a parser, a schema or a unit test. If
   it can, write that check instead and say so.
2. If a judge exists and there are human labels, measure it before you change anything:
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" check-judge <labels> <verdicts>`. If there are no human labels, start
   `python3 "${CLAUDE_PLUGIN_ROOT}/skills/ai-evals/scripts/evals.py" view <traces> --mode "<failure mode>"` in the background, give the user the link, and
   stop until they have labeled. Never write the labels yourself.
3. Put the facts the judge has to check against in front of it: the policy, a reference answer or
   the retrieved passages. Ask for them if the repo has none.
4. Take few-shot examples from the train split only. Improve the judge on dev, one change at a
   time, and read every disagreement.
5. Read test once, at the end. Report PASS recall and FAIL recall with N and intervals for each
   split, never agreement on its own, and say plainly whether the judge is ready.
