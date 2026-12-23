# TypeScript starter

The same harness as the [Python starter](../python/README.md), for Node projects. Both give the
same verdicts, reports and judge fingerprints on the same data. It does four things:

1. Runs your app over a set of inputs and saves the answers.
2. Checks each answer with code first, then with a binary PASS/FAIL judge, one failure mode
   per rubric. The judge is Claude by default, or any model with an OpenAI-compatible API.
3. Calibrates that judge against human labels: PASS recall and FAIL recall, each with N and a
   Wilson interval.
4. Gates a release on the paired difference against a baseline, and writes the result as a
   pull request comment.

It needs Node 22.12+ and one runtime dependency, `@anthropic-ai/sdk`. The example data is a
support bot for a fictional store, Brightside Goods, checked for getting the refund policy
wrong.

## Put it in your project

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals init typescript --ci
```

This copies the harness into `evals/` as an npm package of its own, so its dependencies stay
out of yours, and adds a GitHub Actions workflow. It never overwrites a file. (`uvx` comes with
[uv](https://docs.astral.sh/uv/). Without it, copy this folder.) To try the starter where it
is, read on.

## 1. Run your app and check the answers

No API key needed:

```bash
cd starters/typescript
npm install
npm run generate -- --inputs data/inputs.example.jsonl --app src/example-app.ts:answer --out runs/answers.jsonl
npm run eval -- --data runs/answers.jsonl --checks-only
```

Every answer passes. Now break the app on purpose: in `src/example-app.ts`, change `30 days` to
`60 days` in `DEFAULT`, and run the last two commands again. The verdict turns to BLOCK, the exit
code to 1, and `report.md` in the run's folder names the answer that broke.

`src/example-app.ts` is a keyword stand-in for an app. Point `--app` at your own function, as
`path/to/file.ts:function` (with no function, the default export). It takes the query and
returns the answer, or a promise of it. If it takes a second argument, it also gets the whole
input row. For an app in another language, use `--cmd "python bot.py"`: the query arrives on
stdin and the answer is read from stdout.

To save more than the text, return an object (or print one as JSON) with a `response` and, for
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

Add your own checks to `CHECKS` in `src/checks.ts`.

## 2. Calibrate the judge on dev

```bash
npm test             # no API calls
ant auth login       # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

npm run calibrate -- --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md
```

The labeled set is split into train, dev and test (about 15 / 40 / 45) by a hash of each
id: the same hash as the Python starter, so both put the same rows in the same splits, and
adding rows never moves an existing one. Read
`runs/<timestamp>-calibrate-dev/disagreements.jsonl`, change one thing in the rubric, and run
again. `--repeats 2` counts labels that flip between identical runs.

The bar: a person confirmed every label (none is marked `"provisional": true`, which is how an
assistant marks its drafts), every split row gets a verdict (none from a fallback model), each
class has at least 30 rows in the split (`--min-per-class`), PASS and FAIL recall reach 0.90
(`--min-recall`), and kappa reaches 0.60 (`--min-kappa`). The 40-row example set shows the loop
but can't clear it.

### Your own labels

The example labels are made up. For your app, have the person who knows it best mark each answer
PASS or FAIL for this one failure. This opens the answers in the browser:

```bash
uvx --from git+https://github.com/ombharatiya/ai-evals-skills ai-evals view runs/answers.jsonl --mode "refund policy" -o data/labeled.jsonl
```

Then pass `--data data/labeled.jsonl`, and commit that file: labels can't be regenerated.

### A judge from another provider

A judge from a different model family than your app is less likely to share its blind spots.
Any server that speaks the OpenAI Chat Completions API works:

```bash
export JUDGE_API_KEY=...
npm run calibrate -- --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md \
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
message. Use the same flags for `eval`, or set `JUDGE_BASE_URL` and `JUDGE_MODEL`. If the
server limits you to a few calls at once, lower `--workers`.

## 3. Read test once

```bash
npm run calibrate -- --data data/labeled.example.jsonl --rubric rubrics/refund_policy.md --split test
```

Do this once, after dev clears the bar, and keep the `summary.json`. A test run writes no
disagreements file; if it misses the bar, label fresh rows instead of tuning on test.

## 4. Score outputs and gate a release

```bash
npm run eval -- --data data/outputs.example.jsonl --rubric rubrics/refund_policy.md \
  --labeled data/labeled.example.jsonl --calibration runs/<calibrate-test-run>/summary.json \
  --baseline runs/<previous-eval-run>/results.jsonl
```

With `--baseline`, the verdict reads the 95% interval of the paired difference (Newcombe's
interval) against a 1-point indifference window and a 2-point minor-regression window:
ship exits 0, and hold, investigate or block exit 1. An invalid run (below) also exits 1,
whatever `--fail-on` says.

Some conditions override the band:

- **Block.** A failing `"must_pass": true` row blocks, and so does a baseline `must_pass` row
  that's missing from this run.
- **Invalid.** Any of these makes the run INVALID, whatever the interval says:
  - rows with no verdict
  - candidate ids missing from the baseline, or baseline ids missing from this run
  - fewer than 30 paired rows (`--min-paired`)
  - fallback verdicts
  - a baseline scored by a different judge, or by no judge when this run has one
  - a judge fingerprint that differs from the calibration record
  - a calibration record that isn't a passing test read
- **Exit code.** Without `--baseline`, the run becomes the baseline and exits 0, unless one
  of the conditions above applies.

Pass the same `--labeled`, `--seed` and `--few-shots` you calibrated with. The run folder gets
`results.jsonl` with every query, answer and verdict, `summary.json` with the numbers, and
`report.md`, the same result as a table for people.

Every run prints the gate set's resolution: how wide the interval is for a candidate that
matches the baseline on every row. At a 76% pass rate that's about plus or minus 5.3 points
with 50 rows, so the 1-point default window needs about 280 rows, and about 860 if the
judge flips 2% of its labels between identical runs. With a `--repeats 2` calibration record
passed as `--calibration`, the resolution uses the measured flip rate.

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

- The judge defaults to `claude-opus-5-5` at effort `medium` (`--model`, `--effort`, or
  `JUDGE_MODEL` and `JUDGE_EFFORT`). Calibrate again after changing either.
- Each run folder records the judge's fingerprint (model, effort, the server if it isn't
  Claude, and a hash of the rendered prompt, schema and max_tokens), the few-shot ids, and the
  dataset's hash, seed and split fractions.
- `EVAL_BUDGET_USD` stops new judge calls once the estimated spend reaches it, failed calls
  included. It must be a plain number. With a budget set, a model with no known price is
  refused: give its price with `--price IN,OUT`, in USD per million tokens.
- Refusal fallbacks are on for the Claude judge (`fallbacks: "default"`). A verdict served by
  a fallback model is counted in the summary and makes the run invalid, because that model
  wasn't the one you calibrated.

## Files

```
src/
  generate.ts           CLI: run your app over the inputs
  calibrate.ts          CLI: calibrate the judge on dev or test
  run-eval.ts           CLI: score answers, compare with the baseline, exit code for CI
  checks.ts             code checks
  judge.ts              the Claude judge, prompt rendering, fingerprint, prices
  openai-compatible.ts  the same judge on any other provider's API
  metrics.ts            confusion matrix, PASS/FAIL recall, kappa, Wilson interval
  gate.ts               Newcombe paired interval and the four release bands
  report.ts             the pull request comment
  runner.ts             worker pool and budget cap
  data.ts               load JSONL, hash-based split, JSON helpers
  cli.ts                flags and error messages
  example-app.ts        a stand-in for your app
ci/evals.yml            GitHub Actions workflow
rubrics/                one rubric per failure mode
data/                   example inputs, regression rows, labels and outputs
tests/                  vitest; the judge tests drive the real SDK and a local HTTP server
```

Method: https://www.aievals.co/cookbook/llm-judge-calibration and
https://www.aievals.co/learn/production/release-gates. With a coding agent:
https://www.aievals.co/agent-pack.
