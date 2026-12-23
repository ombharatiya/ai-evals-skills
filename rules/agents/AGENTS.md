<!-- Paste this section into your repo's AGENTS.md (read by Codex, Cursor and other agents).
     Source: https://github.com/ombharatiya/ai-evals-skills -->

# AI evals

Work the way the aievals.co guide teaches. Cite https://www.aievals.co pages when you
explain a choice.

## Ground rules

1. Look at traces before writing metrics. If there are none, get some (production logs, or
   the system run on 100 realistic inputs) and have a person read them first.
2. People label; you propose. Never write ground-truth labels and present them as human.
   Draft labels are marked `"provisional": true`. Never let a model write both an input and
   its gold answer, unless code computes the answer.
3. Code checks before judges. Anything a parser, schema, regex or unit test can decide is a
   code check. Keep LLM judges for subjective failures that remain after prompt fixes.
4. One binary PASS/FAIL judge per failure mode, with a one-sentence critique. No 1-5
   scales. Report a pass-all rate with a per-check breakdown.
5. Calibrate every judge against human labels. Report PASS recall and FAIL recall
   separately, each with N. Never headline raw agreement.
6. Few-shots from train only, iterate on dev, read test once.
7. Pin the judge: model ID, effort, rubric, schema, few-shot order. Record them with every
   result. Calibrate again when any of them changes. Run dev twice and count label flips.
8. Every rate gets N and a 95% Wilson interval. Compare versions on the same inputs, as
   paired data.
9. The regression set (reproduced bugs, policy boundaries) passes 100% on every PR.
10. Gate releases on the interval of the paired difference: ship if it sits above zero or
    inside a 1-point indifference window; hold if it contains zero and reaches outside that
    window; investigate if it sits below zero with a drop within the 2-point
    minor-regression window; block if the drop is larger.
11. Enforce a spend cap in the eval runner (`EVAL_BUDGET_USD`).
12. Build the smallest thing that works: assertions and about 30 labeled examples before a
    judge; a calibrated judge before dashboards or ensembles.

## Judge prompt shape

1. Role, exact definitions, and the facts to check against: the policy, a reference answer or
   the retrieved context.
2. "PASS if X. FAIL if Y, even if the rest of the response is correct. When in doubt, FAIL
   and explain why."
3. 2 or 3 few-shot examples from train, including one FAIL that looks like a pass.
4. Output `{"label": "PASS" | "FAIL", "critique": "..."}`, enforced by structured output;
   the parser fails loudly on anything else.

## Defaults

- Error analysis: 100+ traces, first failure per trace, 4 to 7 categories.
- Labels: 100 to 200 per failure mode; 30 to 50 PASS and 30 to 50 FAIL in each of dev and
  test; split 15 / 40 / 45, stratified, and never move a row out of test once it's been
  read.
- Judge bar: PASS and FAIL recall at least 0.90 on dev (this site's default), confirmed on
  test once.
- Human agreement: kappa at least 0.6 to proceed, 0.8 for a gold set or a release gate.

## Tools

Offline commands that save you from building a viewer or doing statistics by hand. They run with
[uv](https://docs.astral.sh/uv/), need no API key, and send no data anywhere:

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals <command>
```

- `audit .` finds what a repo's evals are missing, with file and line.
- `view traces.jsonl` lets a person read and label traces in the browser. It keeps running, so
  start it in the background, give them the link it prints, and wait for them to finish.
- `rate results.jsonl`, `compare baseline.jsonl candidate.jsonl`,
  `check-judge labels.jsonl verdicts.jsonl`, `kappa anita.jsonl ben.jsonl` and
  `size --change 5` give every number its interval. Never work one out by hand.
- `init python --ci` or `init typescript --ci` adds a working harness to `evals/` (code checks,
  judge, calibration, release gate) and a GitHub Actions workflow.

Full guidance, with sources: https://github.com/ombharatiya/ai-evals-skills/tree/main/skills/ai-evals
