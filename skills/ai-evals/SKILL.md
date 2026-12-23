---
name: ai-evals
description: Build, review and fix evals for LLM apps, RAG pipelines and agents the way the aievals.co guide teaches, with offline tools included - a repo audit, a trace viewer for labeling, a judge check, a version comparison and a ready harness. Error analysis on real traces before any metric, code checks before LLM judges, one binary PASS/FAIL judge per failure mode, judges calibrated against human labels (PASS and FAIL recall, not agreement), regression sets, intervals on every number, and paired release gates in CI. Use when asked to add evals or tests to an LLM feature, write or debug an LLM-as-judge prompt, label or review traces, pick metrics or sample sizes, compare two prompts or models, check whether an existing eval can be trusted, or wire evals into CI.
license: CC-BY-4.0 for the text, MIT for scripts/
compatibility: The tools in scripts/ need Python 3.9 or later and no packages. The workflows also work without them.
metadata:
  source: https://www.aievals.co
  author: Om Bharatiya
  version: "1.1.0"
---

# AI evals

An eval is a repeatable test that measures whether an AI system does its job. This skill
makes you work the way the aievals.co guide teaches: look at real outputs before you
measure anything, measure the failures you actually found, check every LLM judge against
human labels before you trust it, and put an interval on every number.

The guide is at https://www.aievals.co. Cite its pages when you explain a choice to the
user. The reference files listed at the end carry the details and the sources.

## Ground rules

Follow these in every eval task, whatever the user asked for.

1. **Look at traces before writing metrics.** You can't specify failure modes of a system
   you haven't observed. If the user has no traces, get some first: production logs, or
   the system run on 100 realistic inputs. Then read them.
2. **People label; you propose.** Never write ground-truth labels yourself and present them
   as human judgments. You may draft labels marked `"provisional": true` for a person to
   confirm. Never let a model write both the input and its gold answer, except where code
   computes the answer (SQL results, tests, a calculator).
3. **Code before judges.** Anything a string match, parser, schema check, regex or unit test
   can decide is a code check. Fix what a prompt edit can fix before building any eval.
   Keep the LLM judge for subjective failures that remain.
4. **One binary judge per failure mode.** PASS or FAIL plus a one-sentence critique. No 1-5
   scales. Several quality dimensions means several binary judges, reported as a pass-all
   rate with a per-check breakdown.
5. **Calibrate before trusting a judge.** Compare it with human labels and report PASS
   recall and FAIL recall separately, each with its N. Raw agreement is never the headline:
   a judge that always says PASS agrees 95% of the time when 5% of outputs fail.
6. **Train, dev, test.** Few-shot examples come from train only. Iterate on dev. Read test
   once, at the end. Reading test again after more edits turns it into a second dev set.
7. **Pin the judge.** Model ID, effort, rubric text, output schema and few-shot order are
   part of the instrument. Record them with every result, and calibrate again when any of
   them changes. Don't assume determinism: run dev twice and count label flips.
8. **Every number gets N and an interval.** Use the Wilson interval for rates, never the
   normal approximation. Compare two versions on the same inputs as paired data.
9. **The regression set passes 100% of the time.** It holds reproduced production bugs and
   policy boundaries. One failure blocks the release, and a flaky case is a process bug.
10. **Gate on the difference, not the absolute rate.** Use the four bands in
    [references/ci-and-release-gates.md](references/ci-and-release-gates.md).
11. **Cap spend in the runner.** Judge runs cost money. Enforce a budget in code
    (`EVAL_BUDGET_USD`), not as a printed warning.
12. **Build the smallest thing that works.** Assertions and about 30 labeled examples come
    before a judge, and a calibrated judge comes before dashboards or judge ensembles.

## Tools in this skill

`scripts/evals.py`, next to this file, is an offline command line tool. It needs Python 3.9+,
no packages and no API key, and it sends nothing anywhere. Only `init` may use the network, to
download the starter from GitHub when this skill was installed without it. Run it by its full
path, from the user's project:

```bash
python3 <this skill's folder>/scripts/evals.py <command>
```

| Command | Use it to |
|---|---|
| `audit .` | find what a repo's evals are missing, with file and line |
| `convert <export> -o evals/data/traces.jsonl` | turn an export (CSV, chat messages, Langfuse, LangSmith, Phoenix, OpenTelemetry and others) into rows with an `id`, a `query`, a `response` and any context and tool calls. It says which fields it read and which it left out: correct it with `--query-field` and `--response-field`, and keep more with `--keep channel` |
| `view <traces>` | let a person read and label traces in the browser |
| `rate <results>` | get a pass rate with its interval and the failure modes ranked; `--by labels.feature` splits it, and `--tries labels.task` counts an agent's task only if every try passed. Also takes a fraction: `rate 34/40` |
| `compare <baseline> <candidate>` | decide ship, hold, investigate or block from the paired difference. INVALID when a different judge scored each file |
| `check-judge <labels> <verdicts>` | measure a judge: PASS recall, FAIL recall, kappa and the rows it got wrong. Several judges in one file: `--human tone --judge tone_judge` |
| `kappa <first> <second>` | check that two people agree before you automate their judgment |
| `size --change 5` | say how many rows a question needs; `size --have 200` says what 200 rows can show |
| `init [python or typescript] [--ci]` | add a working harness to `evals/`, and a GitHub Actions workflow |
| `demo` | show the user the whole method on generated data, in a few seconds |

- Use these instead of building a viewer or writing statistics code, and never work out an
  interval by hand. The commands that report numbers take `--json`.
- `view` keeps running until it's stopped. Start it in the background, give the user the link
  it prints, and wait: the labels are theirs to write. A plain shell needs
  `nohup ... view <traces> > view.log 2>&1 &`, and the link is then in `view.log`. If they work on
  a remote machine, or a domain expert does the labeling, `view <traces> --html review.html`
  writes one page that opens in any browser.
- No `python3`? Try `python` or `py -3`. With `uv` and no Python, use
  `uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals <command>`.

## Pick the workflow

| The user wants | Do | Read |
|---|---|---|
| Evals for a feature that has none | Workflow A | error-analysis, judges, datasets |
| Evals for a RAG app or an agent | Workflow A | rag-and-agents first, then the same |
| An LLM-as-judge prompt written or fixed | Workflow B | judges, templates |
| To know whether an existing eval can be trusted | Workflow C | nothing yet; judges and statistics for the fixes |
| To know whether version B beats version A | Workflow D | nothing yet; statistics if the result is unclear |
| Evals running in CI | Workflow E | ci-and-release-gates, datasets |

### Workflow A: add evals to a feature

1. **Find out what makes an answer right**: the policy, the documentation, the spec. If it isn't
   in the repo, ask for it now. Without it no person, check or judge can tell a wrong answer
   from a right one. If the app never gives the model those facts either, say so: that's likely
   the first bug.
2. **Collect traces.** Pull at least 100 diverse traces, or run the system on realistic
   inputs if it isn't live. Check that the code in the repo could have produced them (same
   model, same prompt): evals of a version nobody runs don't help. Remove personal data and
   save them with `convert`, one row per trace with a stable `id`. The trace fields worth
   logging are in [references/templates.md](references/templates.md).
3. **Run error analysis with the user** (details in
   [references/error-analysis.md](references/error-analysis.md)). Start
   `view evals/data/traces.jsonl --sample 100` and give them the link. They read the traces and
   write a one-line note on the first thing that went wrong in each. Don't tell them what you
   found in the data before that: it steers their labels. Once they have read at least 30,
   cluster the notes into 4 to 7 named failure modes, have them correct your clusters, and
   write each name into the `failure_mode` of its rows in the labeled file (the viewer picks
   that up on reload). `rate` on that file then counts them. Rank by frequency times severity.
4. **Fix the cheap ones.** Prompt and code fixes come first. Re-run and re-count.
5. **Add the harness** with `init`, connect the user's app to it, and **write code checks** for
   every remaining mode a rule can detect.
6. **Write one judge per remaining subjective mode** (Workflow B).
7. **Get human labels**: 100 to 200 per failure mode is the target, with 30 to 50 PASS and
   30 to 50 FAIL in each of dev and test. A 40% dev split of 100 rows can't hold 30 of each
   class, and at a low failure rate you have to oversample failures to fill the FAIL side.
   Start with what you have and say how wide the intervals are.
8. **Calibrate** each judge on dev, then confirm on test once.
9. **Build the regression set** from reproduced failures, and wire the suite into CI
   (Workflow E).

Deliverables in the user's repo, unless they already have a layout:

```
evals/
  data/             traces.jsonl, inputs.jsonl, labeled.jsonl (human labels), regression.jsonl
  rubrics/          one file per failure mode
  codebook.md       label, definition, 2 PASS and 2 FAIL examples, last kappa
  generate.*        run the app over the inputs and save its answers
  checks.*          code checks
  judge.*           the judge call, config pinned
  calibrate.*       split, score, report, disagreements
  run_eval.*        score outputs, compare with baseline, exit code for CI
  calibration.json  the judge's passing test read
  baseline.jsonl    the results of the version in production
  runs/             one folder per run, not committed
```

`init` creates the code half of this, in Python or TypeScript, with example data to try it on.
It downloads the starter from GitHub if this skill was installed on its own. The source is at
https://github.com/ombharatiya/ai-evals-skills/tree/main/starters. Use it rather than writing
the harness from scratch, and change it freely: it's the user's code from then on.

### Workflow B: write or fix an LLM judge

1. Confirm the failure mode came from error analysis and that a code check can't catch it. If
   the user names the dimensions themselves (accuracy, helpfulness, tone) and nobody has read
   real answers yet, write one judge for each, and say that reading 30 answers may show that
   something else matters more.
2. Give the judge what a person would need to decide: the policy, the reference answer, the
   passages the app retrieved. A judge that can't see the refund policy can only guess what it
   says. If you don't have it, ask before you write the prompt.
3. Write the prompt in four parts (template in [references/templates.md](references/templates.md)):
   role and exact definitions; binary criteria ("PASS if X. FAIL if Y, even if the rest of
   the response is correct. When in doubt, FAIL and say why."); 2 or 3 few-shot examples
   from train, including one FAIL that looks like a pass; and a strict output schema,
   `{"label": "PASS" | "FAIL", "critique": "..."}`, enforced by structured output where the
   API supports it. The parser must fail loudly on malformed output.
4. Calibrate: run on dev, compute PASS recall, FAIL recall and Cohen's kappa, and read
   every disagreement. Read false passes and false fails separately. If the human label is
   wrong, fix the label, not the rubric. The harness does this with `calibrate`. For a judge
   that lives somewhere else, save its verdicts with the ids and run `check-judge`. No labels
   for this failure mode yet? `view <traces> --mode "<name>"` collects them.

   If the user asks you to make up labeled examples, get the answers from the real app where
   you can, mark every row `"provisional": true`, and include wrong answers that look right.
   Say what that set is: a smoke test that the judge runs and catches obvious mistakes. It
   isn't a calibration, and the tools won't call a judge ready on drafts. The viewer hides a
   draft until the person has decided.
5. Change one thing per iteration, in this order of typical impact: rubric specificity,
   few-shot examples, output schema, and model swap last.
6. Expect a plateau around the second or third iteration. Then add few-shots for the edge
   cases: two PASS examples that look like FAIL on a careless read and two FAIL examples
   that look like PASS. If FAIL recall still doesn't move, the judge model may be the
   ceiling: try a stronger one before changing the rubric again, and treat the new model
   as a new instrument to calibrate from scratch.
7. Stop when PASS and FAIL recall both reach the bar on dev (this guide's default is 0.90;
   set it from the cost of a missed failure versus a false alarm), then read test once.

### Workflow C: audit an existing eval

Run `audit .` first. It finds much of this list by pattern, so open each file it names and
confirm or drop the finding. It can't tell whether a metric matters, who wrote the labels, or
what lives in a hosted tool: check those yourself. If the repo has human labels and judge
verdicts for the same rows, run `check-judge` on them and report the result.

Check each item. Run code to prove a claim when it costs nothing, for example by feeding the
judge's parser the reply "Incorrect."

- The eval runs, and it keeps each answer with its verdict and critique, so that a person can
  read what was scored.
- The metrics trace back to failure modes someone observed in real traces.
- Code checks cover what code can decide; judges are binary, one per failure mode.
- Each judge sees what it needs to decide: the policy, the reference or the retrieved context.
- Each judge has a calibration record: PASS and FAIL recall with N and intervals, on a
  test split the judge never saw. Agreement alone doesn't count.
- Few-shot examples don't appear in dev or test.
- The judge config (model, effort, rubric, schema, few-shots) is pinned and matches the
  config that was calibrated.
- Every reported rate has N and an interval; comparisons are paired.
- A regression set exists, runs on every PR, and passes 100%.
- Release decisions read the paired delta and its interval, not an absolute threshold.
- The dataset is versioned (content hash) and the results name the hash.
- A suite that has sat at 100% for months isn't testing anything. The regression set is
  the one exception.

Report one table, worst first: the problem, file and line, what can go wrong because of it, and
the fix. Say in a line what is already right. Stop there unless the user asked for fixes, and
ask before you run their app or a judge, because both cost money. To keep the findings from
coming back, `audit . --strict` exits 1 while something needs fixing.

### Workflow D: compare two versions

Run both versions on the same inputs, save a results file for each, and run
`compare <baseline> <candidate>`. It reports each pass rate and the paired difference with
their intervals (Newcombe's interval for the difference), lists the rows that broke, and gives
the band. If the results files are there already, first find out what scored them: open that
code, run `audit .`, and look for the judge's calibration record. A narrow interval around
wrong verdicts is still wrong, so lead with that if the judge can't be trusted.

For scores that aren't pass or fail, use a paired bootstrap. Decide the smallest difference
worth detecting first, then the sample size with `size`
([references/statistics.md](references/statistics.md)). Slice by segment when it matters,
and correct for multiple comparisons when you slice many ways. "No significant difference"
from an underpowered run is not evidence of no difference: on a HOLD, `compare` prints how large
a change these rows could have shown and how many rows this one needs. Pass that on.

### Workflow E: evals in CI

On GitHub, `init --ci` adds a workflow with the first two tiers below. The gate stays off
until `evals/calibration.json` is committed. Point the settings at the top of the file at the
user's app and data, and run the smoke job's commands locally before you say it works.

Three tiers: a smoke tier of 10 to 50 deterministic assertions on every push (no judge),
a full tier with the calibrated judge on PRs that change prompts or models, and a nightly
tier with the expanded regression and robustness sets. Post a baseline-versus-candidate
table on the PR with the delta, its 95% interval and a ship, hold, investigate or block
verdict. Fail the job on investigate, block, a regression-set failure or a broken
measurement (rows with no verdict, rows missing on either side, a judge that isn't the
calibrated one), and report a hold for a named person to read: a hold means the interval
can't tell the change from no change.
Size the indifference window from an A/A run of the unchanged system, not from the zero-noise
floor. No silent overrides: an override needs a named person and a written reason. Fork
PRs get no API secrets. Details in [references/ci-and-release-gates.md](references/ci-and-release-gates.md).

## How to report results

Report a table, not a sentence:

| Metric | Value | 95% CI | N | Judge | Dataset |
|---|---|---|---|---|---|
| FAIL recall, refund-policy judge (test) | 0.92 | [0.80, 0.97] | 48 | claude-opus-5-5, medium, rubric a1b2c3 | labeled.jsonl @ 9f8e7d |

Write "not recorded" for a judge or dataset version you can't find, and never fill it in from
memory. Say what the numbers can't support. Write "the interval is wide; label more FAIL
examples" rather than rounding a weak result into a claim. Name the positive class when
you say TPR or TNR: some writing, Hamel Husain's FAQ among it, treats FAIL as positive,
so its TPR is the share of real failures caught. Plain "PASS recall" and "FAIL recall"
avoid the confusion.

## Defaults

Use these unless the user's situation calls for others. "Site default" means aievals.co's
own working number, not a published standard.

| Decision | Default | Source |
|---|---|---|
| First error-analysis pass | 100+ traces, first failure only (Hamel and Shankar FAQ); 15 to 45 seconds each | FAQ, and aievals.co for the pace |
| Failure-mode categories | 4 to 7 after axial coding | aievals.co open-coding guide |
| Labels per failure mode | 100 to 200 | Hamel and Shankar FAQ |
| Split | 15% train, 40% dev, 45% test, stratified (the starters split by a hash of each id instead, so a row never changes split; ratios then match only on average) | aievals.co calibration recipe |
| Per class in dev and in test | 30 to 50 PASS and 30 to 50 FAIL | Hamel and Shankar FAQ |
| Judge recall bar | PASS and FAIL recall at least 0.90 on dev, confirmed on test | site default |
| Human agreement before automating | kappa at least 0.6 to proceed, 0.8 for a gold set or gate | team policy, per the guide |
| Interval for a rate | Wilson, 95% | aievals.co statistics chapter |
| Release-gate windows | 1-point indifference window; 2-point minor-regression window on the primary metric | aievals.co release-gates chapter |
| Regression set | 100% pass on every PR | aievals.co regression-sets chapter |

## References

Load the file that matches the task:

- [references/error-analysis.md](references/error-analysis.md): open, axial and
  structured coding, saturation, prioritizing, the trace viewer, dimensional sampling.
- [references/judges.md](references/judges.md): judge design, calibration, biases and how
  to test for them, direct versus pairwise, recalibration triggers.
- [references/datasets.md](references/datasets.md): sizes by purpose, sourcing, synthetic
  data rules, regression sets, coverage grids, versioning.
- [references/statistics.md](references/statistics.md): Wilson intervals, paired tests,
  clustered errors, sample size, multiple comparisons, correcting judge-scored rates.
- [references/ci-and-release-gates.md](references/ci-and-release-gates.md): CI tiers,
  release-gate bands, online evals, sampling, drift.
- [references/rag-and-agents.md](references/rag-and-agents.md): retrieval versus generation,
  retrieval metrics, claim-level judges, tool calls, end states, repeated tries.
- [references/templates.md](references/templates.md): judge prompt, codebook entry,
  annotation record, trace schema, PR result comment.
