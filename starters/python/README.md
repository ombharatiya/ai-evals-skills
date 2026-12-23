# Python starter

A small eval harness for your own LLM app. It does four things:

1. Runs your app over a set of inputs and saves the answers.
2. Checks each answer with code first, then with a binary PASS/FAIL judge, one failure mode
   per rubric. The judge is Claude by default, or any model with an OpenAI-compatible API.
3. Calibrates that judge against human labels, with PASS recall and FAIL recall reported
   separately with N and Wilson intervals.
4. Gates a release on the paired difference against a baseline, and writes the result as a
   pull request comment.

It needs Python 3.10+. Only the Claude judge needs a package, the `anthropic` SDK. The
example data is a support bot for a fictional store, Brightside Goods, checked for one
failure mode: getting the refund policy wrong. Replace it with your own traces and rubric.

## Put it in your project

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals init python --ci
```

This copies the harness into `evals/`, next to your code, with a short README of its own and
a GitHub Actions workflow. It never overwrites a file. To try the starter where it is, read
on.

## 1. Run your app and check the answers

No API key and nothing to install:

```bash
cd starters/python
python -m evals.generate --inputs data/inputs.example.jsonl --app evals.example_app:answer --out runs/answers.jsonl
python -m evals.run_eval --data runs/answers.jsonl --checks-only
```

Every answer passes. Now break the app on purpose: in `evals/example_app.py`, change `30 days` to
`60 days` in `DEFAULT`, and run both commands again. The verdict turns to BLOCK, the exit code to
1, and `report.md` in the run's folder names the answer that broke.

`evals.example_app` is a keyword stand-in for an app. Point `--app` at your own function, as
`module:function` or `path/to/file.py:function`. It takes the query and returns the answer.
If it needs a second argument, it also gets the whole input row. An async function works too.
For an app in another language, use `--cmd "node bot.js"`: the query arrives on stdin and the
answer is read from stdout.

To save more than the text, return a dict (or print a JSON object) with a `response` and, for
example, the `context` your RAG app retrieved or the `tool_calls` your agent made.

A row has an `id` and a `query`, and these optional fields:

| Field | What it does |
|---|---|
| `must_include`, `must_not_include` | texts the answer has to contain, or must not |
| `max_words` | the longest answer allowed |
| `must_call`, `must_not_call` | tools the agent has to call, or must not, read from `tool_calls` |
| `context` | what the answer had to be based on; the judge sees it |
| `labels` | the kind of input, such as `{"feature": "refunds"}`; results keep it, so you can compare kinds |
| `must_pass` | `true` puts the row in the regression set: if it fails, the release is blocked |

Add your own checks to `CHECKS` in `evals/checks.py`.

## 2. Calibrate the judge on dev

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest             # no API calls
ant auth login     # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

python -m evals.calibrate --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md
```

This splits the labeled set into train, dev and test (about 15 / 40 / 45), puts four train
examples in the prompt as few-shots, and judges the dev split. Each row's split comes from
a hash of its id, so labeling more rows never moves an existing row from test into train or
dev. The output looks like this:

```
split=dev  n=16  train/dev/test=4/16/20  judge=claude-opus-5-5@medium
  PASS recall (TPR) ...  95% CI [...]  n=8 of 8 PASS rows
  FAIL recall (TNR) ...  95% CI [...]  n=8 of 8 FAIL rows
  kappa ...   agreement ... (not the headline)
```

Open `runs/<timestamp>-calibrate-dev/disagreements.jsonl`, find the pattern the judge
missed, change one thing in the rubric, and run again. Use `--repeats 2` to count how many
labels flip between identical runs before you trust a small change.

The bar has five parts:

- a person confirmed every label: none is marked `"provisional": true`, which is how an assistant
  marks its drafts
- every split row gets a verdict, and none comes from a fallback model
- each class has at least 30 rows in the split (`--min-per-class`)
- PASS and FAIL recall both reach 0.90 (`--min-recall`)
- kappa between the judge and the humans reaches 0.60 (`--min-kappa`)

The 40-row example set shows the loop but can't clear the bar: its dev split has 8 FAIL
rows, and the run says so. The guide's target is 100 to 200 labels per failure mode, with
30 to 50 PASS and 30 to 50 FAIL in each of dev and test. At a low failure rate that means
oversampling failures.

### Your own labels

The example labels are made up. For your app, have the person who knows it best mark each answer
PASS or FAIL for this one failure. This opens the answers in the browser:

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals view runs/answers.jsonl --mode "refund policy" -o data/labeled.jsonl
```

Then pass `--data data/labeled.jsonl`, and commit that file: labels can't be regenerated.

### A judge from another provider

A judge from a different model family than your app is less likely to share its blind spots.
Any server that speaks the OpenAI Chat Completions API works, with no package to install:

```bash
export JUDGE_API_KEY=...
python -m evals.calibrate --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md \
  --base-url https://api.openai.com/v1 --model <model>
```

| Provider | `--base-url` |
|---|---|
| OpenAI | `https://api.openai.com/v1` |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai` |
| Mistral | `https://api.mistral.ai/v1` |
| Groq | `https://api.groq.com/openai/v1` |
| OpenRouter | `https://openrouter.ai/api/v1` |
| Ollama, on your machine | `http://localhost:11434/v1` |
| LM Studio, on your machine | `http://localhost:1234/v1` |

The model has to support JSON schema output (`response_format` with a `json_schema`), and not
every model on these servers does. If yours doesn't, the run stops and shows the server's
message. Use the same flags for `run_eval`, or set `JUDGE_BASE_URL` and `JUDGE_MODEL`. If the
server limits you to a few calls at once, lower `--workers`.

## 3. Read test once

When dev clears the bar:

```bash
python -m evals.calibrate --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md --split test
```

Keep that `summary.json`: it's the judge's calibration record. A test run writes no
disagreements file, and if it misses the bar it tells you to label fresh rows rather than
tune on test. Editing the rubric after reading test turns test into a second dev set.

## 4. Score outputs and gate a release

```bash
# First run: this becomes the baseline.
python -m evals.run_eval --data data/outputs.example.jsonl --rubric rubrics/refund_policy.md \
  --labeled data/labeled.example.jsonl --calibration runs/<calibrate-test-run>/summary.json

# Later runs: compare with it.
python -m evals.run_eval --data data/outputs.example.jsonl --rubric rubrics/refund_policy.md \
  --labeled data/labeled.example.jsonl --calibration runs/<calibrate-test-run>/summary.json \
  --baseline runs/<first-eval-run>/results.jsonl
```

Each row runs the code checks first. A row that fails one fails without a judge call. The
rest go to the judge. Pass the same `--labeled`, `--seed` and `--few-shots` you calibrated
with, so the judge's fingerprint matches the calibration record.

The verdict follows the release-gates chapter on aievals.co. It reads the 95% interval of
the paired difference in pass rate (Newcombe's interval for paired proportions) against two
windows:

| Verdict | Rule | Exit code |
|---|---|---|
| ship | the interval sits above zero, or both ends are inside the 1-point indifference window (`--indifference`) | 0 |
| hold | the interval contains zero and reaches outside the indifference window | 1 |
| investigate | the interval sits below zero and the drop is within the 2-point minor-regression window (`--minor-regression`) | 1 |
| block | the interval sits below zero and the drop is larger | 1 |
| invalid | the measurement can't be trusted (the conditions below) | 1, whatever `--fail-on` says |

Some conditions override the band:

- **Block.** Any failing row marked `"must_pass": true` blocks, and so does a baseline
  `must_pass` row that's missing from this run. Give regression rows code checks where you
  can, so they don't depend on the judge.
- **Invalid.** Any of these makes the run INVALID, whatever the interval says:
  - a row with no verdict (a refusal, a budget stop, malformed output)
  - candidate ids missing from the baseline, or baseline ids missing from this run
  - fewer than 30 paired rows (`--min-paired`)
  - a verdict served by a fallback model
  - a baseline scored by a different judge, or by no judge when this run has one
  - a judge whose fingerprint differs from the calibration record
  - a calibration record that isn't a passing test read
- **Exit code.** A first run with no baseline exits 0, unless one of the conditions above
  applies. Block and invalid always exit 1; `--fail-on` decides only whether a hold or an
  investigate does.

Every input file is checked before the first judge call. The run folder gets three files:
`results.jsonl` with every query, answer and verdict, written as soon as scoring finishes;
`summary.json` with the numbers; and `report.md`, the same result as a table for people.

Size the indifference window to your gate set. Every run prints the set's resolution: how
wide the interval is for a candidate that matches the baseline on every row. At a 76% pass
rate that's about plus or minus 5.3 points with 50 rows, so a 1-point window would hold
every unchanged candidate; the 1-point default needs about 280 rows. That's a floor for a
judge that never flips a label: with 2% flips between identical runs it's about 860 rows.
Calibrate with `--repeats 2` and pass that record with `--calibration`, and the resolution
uses the measured flip rate.

These figures are floors. When CI regenerates outputs on every pull request, generation
noise and judge noise widen the interval further, so size the window from an A/A run:
generate and score the unchanged system twice, compare the second run with the first using
`--baseline`, and set `--indifference` a little above the interval that prints.

## Run it on every pull request

[ci/evals.yml](ci/evals.yml) is a GitHub Actions workflow with two jobs. `init --ci` adds it
for you.

- **smoke** runs on every push: your app answers the regression inputs, and the code checks
  read the answers. It needs no judge key.
- **gate** runs on pull requests once you commit `evals/calibration.json`: the judge scores
  the gate set, and the result is compared with `evals/baseline.jsonl` and posted as one
  comment that later runs update.

The gate passes `--fail-on investigate`, so a hold shows as a warning on the pull request,
with the delta and its interval, for a person to read. The job fails on a confirmed
regression (investigate or block), a regression-set failure, or an invalid run.

Pull requests from forks get no secrets from GitHub, so both jobs skip them. The workflow
uploads the run folder as an artifact. On a public repository anyone can download it, so
keep private data out of your inputs.

## Pinning and cost

- The judge defaults to `claude-opus-5-5` at effort `medium`. Change them with `--model`
  and `--effort`, or with `JUDGE_MODEL` and `JUDGE_EFFORT`. `claude-sonnet-5-5` costs about
  half as much. Calibrate again after any change.
- Every run folder records the judge's fingerprint: the model, the effort, the server if it
  isn't Claude, and a SHA-256 of the rendered prompt, schema and max_tokens. It also records
  the rubric hash, the few-shot ids, and the dataset's SHA-256, seed and split fractions.
- Set `EVAL_BUDGET_USD` to stop new judge calls once the estimated spend reaches it. Failed
  calls count too, and fallback calls are priced at the model that served them. With a
  budget set, a model with no known price is refused, so you can't run uncapped by accident.
  Give its price with `--price IN,OUT`, in USD per million tokens.
- The Claude judge sends `fallbacks: "default"`: if Claude declines a request on a safety
  classifier, the API reruns it on a fallback model in the same call. Those verdicts come
  from a model you didn't calibrate, so they are counted in every summary and make the run
  invalid.

## Files

```
evals/
  generate.py           CLI: run your app over the inputs
  calibrate.py          CLI: calibrate the judge on dev or test
  run_eval.py           CLI: score answers, compare with the baseline, exit code for CI
  checks.py             code checks
  judge.py              the Claude judge, prompt rendering, fingerprint, prices
  openai_compatible.py  the same judge on any other provider's API
  metrics.py            confusion matrix, PASS/FAIL recall, kappa, Wilson interval
  gate.py               Newcombe paired interval and the four release bands
  report.py             the pull request comment
  runner.py             worker pool and budget cap
  data.py               load JSONL, hash-based train/dev/test split, JSON helpers
  cli.py                judge options and error messages
  example_app.py        a stand-in for your app
ci/evals.yml            GitHub Actions workflow
rubrics/                one rubric per failure mode
data/                   example inputs, regression rows, labels and outputs
tests/                  pytest, no network
```

The method behind each step is explained at https://www.aievals.co, starting with
https://www.aievals.co/cookbook/llm-judge-calibration. To have a coding agent do this work
with you, see https://www.aievals.co/agent-pack.
