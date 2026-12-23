/** The judge for OpenAI-compatible servers, against a real local HTTP server. */
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import { join } from "node:path";
import { afterAll, beforeAll, beforeEach, describe as group, expect, it, vi } from "vitest";
import { VERDICT_SCHEMA, JudgeError, describe, fingerprint, makeConfig, type JudgeConfig } from "../src/judge.js";
import { SetupError, chatJudge, cleanBaseUrl } from "../src/openai-compatible.js";
import { cli, data, root, tmp } from "./helpers.js";

const ROW = { id: "t-1", query: "Refund after 60 days?", response: "Yes, within 90 days." };
const RUBRIC = join(root, "rubrics", "refund_policy.md");

type Answer = [status: number, body: unknown, headers?: Record<string, string>];
let server: Server;
let url = "";
let answers: Answer[] = [];
let requests: { path: string; headers: IncomingHttpHeaders; body: Record<string, any> }[] = [];

function reply(label = "FAIL", { critique = "Says 90 days.", finish = "stop", message = undefined as unknown, ...extra } = {}) {
  return {
    id: "x", object: "chat.completion", model: "judge-1-2026-01-01",
    choices: [{ index: 0, message: message ?? { role: "assistant", content: JSON.stringify({ label, critique }) }, finish_reason: finish }],
    usage: { prompt_tokens: 1000, completion_tokens: 100, total_tokens: 1100 }, ...extra,
  };
}

beforeAll(async () => {
  server = createServer((req, res) => {
    let raw = "";
    req.on("data", (chunk) => (raw += chunk));
    req.on("end", () => {
      requests.push({ path: req.url!, headers: req.headers, body: raw ? JSON.parse(raw) : {} });
      const [status, body, headers] = answers.length > 1 ? answers.shift()! : answers[0]!; // the last answer repeats
      res.writeHead(status, { "content-type": "application/json", ...headers });
      res.end(typeof body === "string" ? body : JSON.stringify(body));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  url = "http://127.0.0.1:" + (server.address() as { port: number }).port + "/v1";
});
afterAll(() => void server.close());
beforeEach(() => {
  answers = [[200, reply()]];
  requests = [];
  for (const name of ["JUDGE_API_KEY", "OPENAI_API_KEY"]) vi.stubEnv(name, "");
});

const judge = (config: Partial<JudgeConfig> = {}) =>
  chatJudge(makeConfig("PASS if correct.", { model: "judge-1", effort: null, baseUrl: url, ...config }), [10, 10]);

group("any provider's judge", () => {
  it("sends the prompt and the schema, and reads the verdict", async () => {
    vi.stubEnv("JUDGE_API_KEY", " test-key\n");
    const verdict = await judge({ price: [2, 10] })(ROW);
    expect(verdict).toMatchObject({ label: "FAIL", critique: "Says 90 days.", model: "judge-1-2026-01-01", fallbackUsed: false });
    expect(verdict.costUsd).toBeCloseTo((1000 * 2 + 100 * 10) / 1e6, 12);
    const { path, headers, body } = requests[0]!;
    expect(path).toBe("/v1/chat/completions");
    expect(headers.authorization).toBe("Bearer test-key");
    expect(body.messages.map((m: { role: string }) => m.role)).toEqual(["system", "user"]);
    expect(body.messages[0].content).toContain("PASS if correct.");
    expect(body.response_format).toEqual({ type: "json_schema", json_schema: { name: "verdict", strict: true, schema: VERDICT_SCHEMA } });
    // Nothing a stricter server could reject: no token limit, temperature or effort unless asked for.
    expect(Object.keys(body).sort()).toEqual(["messages", "model", "response_format"]);
    await judge({ effort: "low" })(ROW);
    expect(requests[1]!.body.reasoning_effort).toBe("low");
  });

  it("never sends an OpenAI key to another host", async () => {
    vi.stubEnv("OPENAI_API_KEY", "openai-key");
    await judge()(ROW);
    expect(requests[0]!.headers.authorization).toBeUndefined();
    const sent: Headers[] = [];
    vi.stubGlobal("fetch", async (_: string, init: RequestInit) => {
      sent.push(new Headers(init.headers));
      return new Response(JSON.stringify(reply()));
    });
    try {
      await judge({ baseUrl: "https://api.openai.com/v1" })(ROW);
    } finally {
      vi.unstubAllGlobals();
    }
    expect(sent[0]!.get("authorization")).toBe("Bearer openai-key");
  });

  it("refuses a redirect, so the key stays put", async () => {
    vi.stubEnv("JUDGE_API_KEY", "test-key");
    answers = [[307, "", { location: "http://localhost:1/steal" }]];
    await expect(judge()(ROW)).rejects.toThrow(/redirects/);
    expect(requests).toHaveLength(1);
  });

  it("reports a broken key without showing it", () => {
    vi.stubEnv("JUDGE_API_KEY", "sk-first\nsk-second");
    expect(() => judge()).toThrow(SetupError);
    expect(() => judge()).not.toThrow(/sk-/);
  });

  it("tries a busy server again", async () => {
    answers = [[429, { error: { message: "slow down" } }, { "retry-after": "0" }], [503, "busy"], [200, reply("PASS")]];
    expect((await judge()(ROW)).label).toBe("PASS");
    expect(requests).toHaveLength(3);
    answers = [[500, { error: { message: "boom\n::error::x" } }]];
    const err = await judge()(ROW).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(JudgeError);
    expect((err as Error).message).toBe("t-1: HTTP 500: boom ::error::x after retries");
  });

  for (const [status, body, expected] of [
    [401, { error: { message: "Incorrect API key" } }, /Set JUDGE_API_KEY/],
    [404, { error: "model 'nope' not found" }, /model 'nope' not found.*--model/],
    [400, { error: { message: "response_format is not supported" } }, /JSON schema/],
    [400, [{ error: { message: "API key not valid" } }], /API key not valid/],
    [429, { error: { message: "You exceeded your quota", code: "insufficient_quota" } }, /Add credit/],
  ] as [number, unknown, RegExp][]) {
    it("stops the run on a wrong setup: HTTP " + status + " " + expected.source, async () => {
      answers = [[status, body]];
      const err = await judge()(ROW).catch((e: unknown) => e);
      expect(err).toBeInstanceOf(SetupError);
      expect((err as Error).message).toMatch(expected);
      expect(requests).toHaveLength(1);
    });
  }

  it("says so when no server is there", async () => {
    const err = await judge({ baseUrl: "http://127.0.0.1:9/v1" })(ROW).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(SetupError);
    expect((err as Error).message).toMatch(/Is the server running/);
  });

  for (const [answer, expected] of [
    [reply("PASS", { message: { role: "assistant", content: null, refusal: "I can't help" } }), /declined/],
    [reply("PASS", { finish: "content_filter" }), /declined/],
    [reply("PASS", { finish: "length" }), /ran out of tokens/],
    [reply("PASS", { message: { role: "assistant", content: "" } }), /no text/],
    [reply("PASS", { message: { role: "assistant", content: "PASS" } }), /not JSON/],
    [reply("MAYBE"), /unexpected label/],
    [{ usage: { prompt_tokens: 1000, completion_tokens: 100 } }, /no text/],
  ] as [unknown, RegExp][]) {
    it("fails the row and charges it: " + expected.source, async () => {
      answers = [[200, answer]];
      const err = await judge({ price: [1, 1] })(ROW).catch((e: unknown) => e);
      expect(err).toBeInstanceOf(JudgeError);
      expect((err as Error).message).toMatch(expected);
      expect((err as JudgeError).costUsd).toBeCloseTo(0.0011, 12);
    });
  }

  it("needs token counts to keep a cap", async () => {
    answers = [[200, { ...reply(), usage: null }]];
    expect((await judge()(ROW)).label).toBe("FAIL"); // no price given: nothing to track
    await expect(judge({ price: [1, 1] })(ROW)).rejects.toThrow(/no token usage/);
  });

  it("shows the judge the context", async () => {
    await judge()({ ...ROW, context: ["Returns: 30 days.", "Shipping is not refunded."] });
    expect(requests[0]!.body.messages[1].content).toContain("<context>Returns: 30 days.\n\nShipping is not refunded.</context>\n\n<response>");
  });
});

group("base URLs and fingerprints", () => {
  it("cleans a base URL and rejects what isn't one", () => {
    expect(cleanBaseUrl(" https://api.openai.com/v1/ ")).toBe("https://api.openai.com/v1");
    expect(cleanBaseUrl("http://localhost:11434/v1/chat/completions")).toBe("http://localhost:11434/v1");
    for (const bad of ["api.openai.com/v1", "ftp://x/v1", "https://"]) expect(() => cleanBaseUrl(bad)).toThrow(/must look like/);
    expect(() => cleanBaseUrl("https://api.anthropic.com/v1")).toThrow(/Anthropic SDK/);
  });

  it("makes the server part of the judge's id, the same one as in Python", () => {
    const claude = makeConfig("R", { model: "m", effort: "low" });
    const other = makeConfig("R", { model: "m", effort: "low", baseUrl: "http://localhost:11434/v1" });
    expect(describe(claude)).not.toHaveProperty("base_url");
    expect(describe(claude).prompt_sha256).not.toBe(describe(other).prompt_sha256); // Claude gets a token limit, other servers none
    expect([fingerprint(claude), fingerprint(other)]).toEqual(["dcae70fa693e", "8236ad016696"]);
  });
});

group("the commands with another provider", () => {
  const evalArgs = (out: string) => ["--data", data("outputs.example.jsonl"), "--rubric", RUBRIC, "--base-url", url, "--model", "judge-1", "--out", out];
  const runs = (out: string, name: string) => readdirSync(out).filter((d) => d.endsWith(name)).map((d) => join(out, d));

  it("calibrates and gates", async () => {
    answers = [[200, reply("PASS")]];
    const out = tmp();
    const [calibrated, scored, capped, free] = await Promise.all([
      cli("calibrate.ts", ["--data", data("labeled.example.jsonl"), "--rubric", RUBRIC, "--base-url", url, "--model", "judge-1", "--out", out]),
      cli("run-eval.ts", evalArgs(out)),
      cli("run-eval.ts", evalArgs(tmp()), { EVAL_BUDGET_USD: "1" }),
      cli("run-eval.ts", [...evalArgs(tmp()), "--price", "0,0"], { EVAL_BUDGET_USD: "1" }),
    ]);
    expect(calibrated.code).toBe(1); // an always-PASS judge
    const record = JSON.parse(readFileSync(join(runs(out, "-calibrate-dev")[0]!, "summary.json"), "utf8"));
    expect(record.report.fail_recall).toBe(0);
    expect(record.judge).toMatchObject({ base_url: url, effort: null });
    expect(scored.code).toBe(0);
    expect(scored.stdout).toContain("judge=judge-1\n");
    const rows = readFileSync(join(runs(out, "-eval")[0]!, "results.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
    expect(new Set(rows.filter((r) => r.judged).map((r) => r.served_by))).toEqual(new Set(["judge-1-2026-01-01"]));
    expect(capped.code).toBe(2);
    expect(capped.stderr).toContain("--price");
    expect(free.code).toBe(0);
  }, 60_000);

  it("leaves no run folder behind when the setup is wrong", async () => {
    answers = [[401, { error: { message: "bad key" } }]];
    const out = join(tmp(), "runs");
    const r = await cli("run-eval.ts", evalArgs(out));
    expect(r.code).toBe(2);
    expect(r.stderr).toContain("HTTP 401: bad key");
    expect(r.stderr).not.toMatch(/\n\s+at /); // no stack trace
    expect(existsSync(out)).toBe(false);
  }, 60_000);
});
