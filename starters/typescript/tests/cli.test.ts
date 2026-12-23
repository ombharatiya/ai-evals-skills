/**
 * Runs the real run-eval CLI against a fake Messages API on localhost, so the
 * release-gate decisions are checked end to end. No network, no API key.
 */
import { mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe as group, expect, it } from "vitest";
import { describe, makeConfig } from "../src/judge.js";
import { noChangeHalfwidth, rowsForIndifference } from "../src/gate.js";
import { estimateCost } from "../src/judge.js";
import { annotationText, showIds } from "../src/run-eval.js";
import { readText } from "../src/data.js";
import type Anthropic from "@anthropic-ai/sdk";
import { cli, writeLines } from "./helpers.js";

let server: Server;
let baseUrl = "";

beforeAll(async () => {
  server = createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      res.setHeader("content-type", "application/json");
      res.end(
        JSON.stringify({
          id: "msg_test", type: "message", role: "assistant", model: "claude-opus-5-5",
          content: [{ type: "text", text: JSON.stringify({ label: "PASS", critique: "ok" }) }],
          stop_reason: "end_turn", stop_sequence: null, usage: { input_tokens: 10, output_tokens: 5 },
        }),
      );
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (address && typeof address === "object") baseUrl = "http://127.0.0.1:" + address.port;
});

afterAll(() => {
  server.close();
});

async function runEval(dir: string, args: string[], env: Record<string, string> = {}) {
  const out = join(dir, "runs");
  const { code, stdout } = await cli("run-eval.ts", [...args, "--out", out], { ANTHROPIC_API_KEY: "test-key", ANTHROPIC_BASE_URL: baseUrl, ...env });
  const runDir = readdirSync(out).filter((d) => d.endsWith("-eval")).sort().pop()!;
  return { code, stdout, summary: JSON.parse(readFileSync(join(out, runDir, "summary.json"), "utf8")) };
}

group("run-eval CLI", () => {
  it("is invalid when the candidate drops baseline rows, and blocks when one was a regression row", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const rubric = join(dir, "rubric.md");
    writeFileSync(rubric, "R");
    const data = writeLines(join(dir, "data.jsonl"), Array.from({ length: 400 }, (_, i) => ({ id: "r" + i, query: "q", response: "fine" })));
    const base = writeLines(join(dir, "base.jsonl"), Array.from({ length: 500 }, (_, i) => ({ id: "r" + i, passed: true })));
    // A broken comparison fails even when CI only fails on investigate.
    let r = await runEval(dir, ["--data", data, "--rubric", rubric, "--baseline", base, "--indifference", "0.2", "--fail-on", "investigate"]);
    expect(r.code).toBe(1);
    expect(r.summary.verdict).toBe("invalid");
    expect(r.summary.vs_baseline.band).toBe("ship"); // the interval alone would have shipped
    expect(r.summary.vs_baseline.missing_ids).toHaveLength(100);

    const base2 = writeLines(join(dir, "base2.jsonl"), Array.from({ length: 500 }, (_, i) => ({ id: "r" + i, passed: true, must_pass: i === 450 })));
    r = await runEval(dir, ["--data", data, "--rubric", rubric, "--baseline", base2, "--indifference", "0.2"]);
    expect(r.code).toBe(1);
    expect(r.summary.verdict).toBe("block");
    expect(r.summary.must_pass_failures).toContain("r450");
  }, 60_000);

  it("refuses a calibration record that didn't pass", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const rubric = join(dir, "rubric.md");
    writeFileSync(rubric, "R");
    const data = writeLines(join(dir, "data.jsonl"), [{ id: "a", query: "q", response: "r" }]);
    const cal = join(dir, "summary.json");
    writeFileSync(cal, JSON.stringify({ judge: describe(makeConfig("R")), split: "test", report: { pass_recall: 0.9, fail_recall: 0.143 }, bar: { passed: false } }));
    const r = await runEval(dir, ["--data", data, "--rubric", rubric, "--calibration", cal, "--fail-on", "investigate"]);
    expect(r.code).toBe(1);
    expect(r.summary.verdict).toBe("invalid");
    expect(r.summary.problems.some((p: string) => p.includes("passing test read"))).toBe(true);
    expect(r.summary).not.toHaveProperty("pass_rate_corrected");
  }, 60_000);
});

group("run-eval without a judge, and with a different one", () => {
  const latest = (dir: string) => join(dir, "runs", readdirSync(join(dir, "runs")).sort().pop()!);

  it("runs code checks only, with no key", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const data = writeLines(join(dir, "data.jsonl"), [
      { id: "a", query: "q", response: "30 days", must_include: ["30 days"] },
      { id: "b", query: "q", response: "90 days", must_not_include: ["90 days"] },
    ]);
    const page = join(dir, "page.md");
    writeFileSync(page, "earlier step\n");
    const onGitHub = { GITHUB_STEP_SUMMARY: page, GITHUB_SERVER_URL: "https://github.com", GITHUB_REPOSITORY: "o/r", GITHUB_RUN_ID: "7" };
    let r = await runEval(dir, ["--data", data, "--checks-only"], { ANTHROPIC_API_KEY: "", ANTHROPIC_BASE_URL: "http://127.0.0.1:9", ...onGitHub });
    expect(r.code).toBe(0);
    expect(r.stdout).toContain("judge=none");
    expect(r.summary.judge).toBeNull();
    const rows = readFileSync(join(latest(dir), "results.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(rows.map((x) => [x.passed, x.judged, x.judge_id])).toEqual([[true, false, null], [false, false, null]]);
    expect(rows[0]).toMatchObject({ query: "q", response: "30 days" });
    const report = readFileSync(join(latest(dir), "report.md"), "utf8");
    expect(report).toContain("### Evals, code checks only: BASELINE");
    expect(report).toContain("(https://github.com/o/r/actions/runs/7). [How to read this]");
    expect(readFileSync(page, "utf8")).toBe("earlier step\n" + report); // the run's page on GitHub Actions
    // A failing regression row still blocks.
    writeLines(data, [{ id: "a", query: "q", response: "", must_pass: true }]);
    r = await runEval(dir, ["--data", data, "--checks-only"], { ANTHROPIC_API_KEY: "" });
    expect([r.code, r.summary.verdict]).toEqual([1, "block"]);
  }, 60_000);

  it("never compares pass rates from different judges", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const rubric = join(dir, "rubric.md");
    writeFileSync(rubric, "R");
    const data = writeLines(join(dir, "data.jsonl"), Array.from({ length: 40 }, (_, i) => ({ id: "r" + i, query: "q", response: "fine" })));
    const judged = ["--data", data, "--rubric", rubric, "--indifference", "0.2"];
    const checks = ["--data", data, "--checks-only", "--indifference", "0.2"];
    await runEval(dir, judged);
    const byJudge = join(latest(dir), "results.jsonl");
    await runEval(dir, checks);
    const byChecks = join(latest(dir), "results.jsonl");
    let r = await runEval(dir, [...judged, "--baseline", byJudge]);
    expect([r.code, r.summary.verdict]).toEqual([0, "ship"]);
    r = await runEval(dir, [...checks, "--baseline", byChecks]);
    expect([r.code, r.summary.verdict]).toEqual([0, "ship"]);
    r = await runEval(dir, [...checks, "--baseline", byJudge]);
    expect(r.summary.problems[0]).toContain("this run is code checks only");
    r = await runEval(dir, [...judged, "--baseline", byChecks]);
    expect(r.summary.problems[0]).toContain("baseline is code checks only");
    // The rubric changed, so the old baseline answers a different question.
    writeFileSync(rubric, "R2");
    r = await runEval(dir, [...judged, "--baseline", byJudge]);
    expect([r.code, r.summary.verdict]).toEqual([1, "invalid"]);
    expect(r.summary.problems[0]).toContain("different judge");
  }, 60_000);

  it("asks for a rubric or --checks-only", async () => {
    const both = await cli("run-eval.ts", ["--data", "x", "--checks-only", "--rubric", "y"]);
    const neither = await cli("run-eval.ts", ["--data", "x"]);
    expect([both.code, neither.code]).toEqual([2, 2]);
    expect(both.stderr).toContain("runs no judge");
    expect(neither.stderr).toContain("--checks-only");
  }, 60_000);
});

group("parity with the Python starter", () => {
  it("computes the same judge fingerprint", () => {
    const config = makeConfig("R", { fewShots: [{ id: "f1", query: "q", response: "r", label: "FAIL", critique: "naïve x" }] });
    expect(describe(config).prompt_sha256).toBe("7837062c1b9d6ee52eb994de04b29ecc8a25eb5ab6e1e8e902e4cc12fdac4189");
  });

  it("accounts for judge flips in the gate resolution", () => {
    expect(rowsForIndifference(0.76, 0.01, 1, 1_000_000, 0.02)).toBe(856);
    expect(rowsForIndifference(0.76, 0.01, 1, 1_000_000, 0.05)).toBe(1957);
    expect(noChangeHalfwidth(280, 0.76, 0.02)).toBeCloseTo(0.0192, 3);
    // Expected flips aren't rounded to whole rows, so once a size fits, every larger size does.
    expect(noChangeHalfwidth(855, 0.76, 0.02)).toBeGreaterThan(0.01);
    for (let n = 856; n < 1300; n++) expect(noChangeHalfwidth(n, 0.76, 0.02)).toBeLessThanOrEqual(0.01);
  });

  it("fingerprints a rubric saved on Windows the same way", () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const path = join(dir, "rubric.md");
    writeFileSync(path, Buffer.from([0xef, 0xbb, 0xbf, 0x52, 0x0d, 0x0a])); // BOM, "R", CRLF
    const rubric = readText(path);
    expect(rubric).toBe("R\n");
    const config = makeConfig(rubric, { fewShots: [{ id: "f1", query: "q", response: "r", label: "FAIL", critique: "naïve x" }] });
    expect(describe(config).prompt_sha256).toBe("7837062c1b9d6ee52eb994de04b29ecc8a25eb5ab6e1e8e902e4cc12fdac4189");
    expect(describe(config).rubric_sha256).toBe("13b30eab8afdfab285103004686b2e6140ce53aa45a4f917341c740dfdb6e956");
  });

  it("prices a response without a breakdown at the model that served it", () => {
    const usage = { input_tokens: 1000, output_tokens: 400 } as Anthropic.Beta.Messages.BetaUsage;
    expect(estimateCost("claude-opus-5-5", usage, "claude-opus-4-8")).toBeCloseTo((1000 * 5 + 400 * 25) / 1e6, 12);
  });
});

group("run-eval --fail-on", () => {
  it("reports a hold without failing when CI asks only to fail on investigate", async () => {
    // 40 unchanged rows: a clean comparison whose interval is too wide to ship on.
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const rubric = join(dir, "rubric.md");
    writeFileSync(rubric, "R");
    const data = writeLines(join(dir, "data.jsonl"), Array.from({ length: 40 }, (_, i) => ({ id: "r" + i, query: "q", response: "fine" })));
    const base = writeLines(join(dir, "base.jsonl"), Array.from({ length: 40 }, (_, i) => ({ id: "r" + i, passed: true })));
    const strict = await runEval(dir, ["--data", data, "--rubric", rubric, "--baseline", base]);
    expect(strict.summary.verdict).toBe("hold");
    expect(strict.summary.problems).toEqual([]);
    expect(strict.code).toBe(1);
    const ci = await runEval(dir, ["--data", data, "--rubric", rubric, "--baseline", base, "--fail-on", "investigate"], { GITHUB_ACTIONS: "true" });
    expect(ci.summary.verdict).toBe("hold");
    expect(ci.code).toBe(0);
    // GitHub decodes %25 back to %.
    expect(ci.stdout.split("\n").filter((l) => l.startsWith("::"))).toEqual([
      "::warning title=Release gate HOLD::delta +0.000, 95%25 CI [-0.088, +0.088], n=40; read the rows in results.jsonl (the eval-run artifact in CI)",
    ]);
  }, 60_000);

  it("escapes annotation text that comes from the data", () => {
    expect(annotationText("id 100%\nnext")).toBe("id 100%25%0Anext");
    expect(showIds(["a\n::notice::x", "b"])).toBe("a\\n::notice::x, b");
    expect(showIds(["a", "b", "c"], 2)).toBe("a, b, ...");
  });

  it("blocks when a regression row with no baseline verdict is dropped, and keeps ids out of workflow commands", async () => {
    const dir = mkdtempSync(join(tmpdir(), "cli-"));
    const rubric = join(dir, "rubric.md");
    writeFileSync(rubric, "R");
    const data = writeLines(join(dir, "data.jsonl"), Array.from({ length: 40 }, (_, i) => ({ id: "r" + i, query: "q", response: "fine" })));
    const rows = Array.from({ length: 40 }, (_, i) => ({ id: "r" + i, passed: true }) as Record<string, unknown>);
    const base = writeLines(join(dir, "base.jsonl"), [...rows, { id: "rx", passed: null, must_pass: true }, { id: "x\n::notice::injected", passed: true }]);
    const r = await runEval(dir, ["--data", data, "--rubric", rubric, "--baseline", base, "--indifference", "0.2"], { GITHUB_ACTIONS: "true" });
    expect(r.code).toBe(1);
    expect(r.summary.verdict).toBe("block");
    expect(r.summary.must_pass_failures).toEqual(["rx"]);
    const commands = r.stdout.split("\n").filter((l) => l.startsWith("::"));
    expect(commands).toHaveLength(1);
    expect(commands[0]).toMatch(/^::error title=Release gate BLOCK::/);
  }, 60_000);
});
