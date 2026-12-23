/**
 * The same judge on any server that speaks the OpenAI Chat Completions API.
 *
 * OpenAI, Gemini, Mistral, Groq, OpenRouter, vLLM, LM Studio and Ollama all
 * do. Use it when the judge should come from another model family than the app
 * it grades, or should run on your own machine:
 *
 *   --base-url https://api.openai.com/v1 --model <model>
 *   --base-url https://generativelanguage.googleapis.com/v1beta/openai --model <model>
 *   --base-url http://localhost:11434/v1 --model <model>        # Ollama
 *
 * The key comes from JUDGE_API_KEY. OPENAI_API_KEY works too, and is only
 * ever sent to api.openai.com. The server has to support `response_format`
 * with a JSON schema. Requests go through fetch, so there is nothing to install.
 */
import { setTimeout as sleep } from "node:timers/promises";
import type { Row } from "./data.js";
import { JudgeError, VERDICT_SCHEMA, readVerdict, renderSystem, renderUser, type Judge, type JudgeConfig, type Verdict } from "./judge.js";

const TIMEOUT_MS = 300_000;
/** Used unless the server says how long to wait. */
const RETRY_WAITS_MS = [1000, 2000, 4000, 8000];
const MAX_WAIT_MS = 60_000;
const RETRY_STATUSES = new Set([408, 409, 429]); // and every 5xx
const ROW_LEVEL_STATUSES = new Set([413, 422]); // this row is the problem, not the setup

/** The server, the key or the model is wrong, so every row would fail. */
export class SetupError extends Error {}

/** The base URL without a trailing slash or endpoint. Throws if it isn't one. */
export function cleanBaseUrl(raw: string): string {
  const url = raw.trim().replace(/\/+$/, "").replace(/\/chat\/completions$/, "").replace(/\/+$/, "");
  let host = "";
  if (/^https?:\/\//.test(url)) {
    try {
      host = new URL(url).hostname;
    } catch {
      // reported below
    }
  }
  if (!host) throw new Error("--base-url must look like https://host/v1, got " + JSON.stringify(raw));
  if (host === "anthropic.com" || host.endsWith(".anthropic.com")) {
    throw new Error("Claude needs no --base-url: leave it out, and the judge calls Claude through the Anthropic SDK");
  }
  return url;
}

/** The message and code in an error response, on one line. */
function errorText(raw: string): { message: string; code: string } {
  let message: unknown = raw;
  let code: unknown = "";
  try {
    let data = JSON.parse(raw) as unknown;
    if (Array.isArray(data)) data = data[0]; // Gemini wraps its errors in a list
    const error = (data as { error?: unknown } | null)?.error ?? data;
    if (error && typeof error === "object") {
      message = (error as { message?: unknown }).message ?? raw;
      code = (error as { code?: unknown }).code ?? "";
    } else {
      message = error;
    }
  } catch {
    // not JSON: show it as it is
  }
  return { message: String(message).trim().split(/\s+/).join(" ").slice(0, 300), code: String(code) };
}

interface ChatReply {
  model?: string;
  choices?: { finish_reason?: string; message?: { content?: unknown; refusal?: unknown } | null }[];
  usage?: { prompt_tokens?: unknown; completion_tokens?: unknown } | null;
}

export function requestBody(config: JudgeConfig, row: Row, system = renderSystem(config)) {
  return {
    model: config.model,
    messages: [
      { role: "system", content: system },
      { role: "user", content: renderUser(row) },
    ],
    response_format: { type: "json_schema", json_schema: { name: "verdict", strict: true, schema: VERDICT_SCHEMA } },
    ...(config.effort ? { reasoning_effort: config.effort } : {}),
  };
}

function apiKey(baseUrl: string): string {
  const key = (process.env.JUDGE_API_KEY || (new URL(baseUrl).hostname === "api.openai.com" ? process.env.OPENAI_API_KEY : "") || "").trim();
  if (/[^\x21-\x7e]/.test(key)) {
    throw new SetupError("the judge's API key has a space, a line break or a non-ASCII character in it. Copy it again.");
  }
  return key;
}

/** Calls the server once per row, with retries for busy servers. */
export function chatJudge(config: JudgeConfig, waitsMs: number[] = RETRY_WAITS_MS): Judge {
  if (!config.baseUrl) throw new Error("chatJudge needs a baseUrl");
  const url = config.baseUrl + "/chat/completions";
  const system = renderSystem(config);
  const key = apiKey(config.baseUrl);
  const headers = { "content-type": "application/json", "user-agent": "ai-evals-starter", ...(key ? { authorization: "Bearer " + key } : {}) };
  let reached = false; // has any call been answered yet?

  const explain = (status: number, problem: string): string => {
    const hint =
      status === 401 || status === 403 ? "Set JUDGE_API_KEY to this server's key."
      : status === 404 ? "Check --base-url and --model."
      : status === 429 ? "Add credit to that account, or use another key."
      : status >= 300 && status < 400 ? "The server redirects. Use the address it redirects to as --base-url."
      : "Check --model. The server also has to support response_format with a JSON schema.";
    return url + ": " + problem + ". " + hint;
  };

  const post = async (row: Row): Promise<ChatReply> => {
    const body = JSON.stringify(requestBody(config, row, system));
    let problem = "";
    for (let attempt = 0; attempt <= waitsMs.length; attempt++) {
      let wait = waitsMs[Math.min(attempt, waitsMs.length - 1)] ?? 0;
      let response: Response | null = null;
      let text = "";
      try {
        // A redirect would carry the API key to another host, so none is followed.
        response = await fetch(url, { method: "POST", headers, body, redirect: "manual", signal: AbortSignal.timeout(TIMEOUT_MS) });
        text = await response.text();
      } catch (err) {
        if ((err as Error).name === "TimeoutError") throw new JudgeError(row.id + ": no reply within " + TIMEOUT_MS / 1000 + " seconds");
        const cause = (err as { cause?: { code?: string; message?: string } }).cause;
        problem = "no usable reply (" + (cause?.code ?? cause?.message ?? (err as Error).message) + ")";
        response = null;
      }
      if (response?.ok) {
        try {
          const reply = JSON.parse(text) as unknown;
          reached = true;
          if (reply === null || typeof reply !== "object" || Array.isArray(reply)) throw new JudgeError(row.id + ": the server's reply is not a JSON object");
          return reply as ChatReply;
        } catch (err) {
          if (err instanceof JudgeError) throw err;
          problem = "no usable reply (not JSON)";
          response = null;
        }
      }
      if (response) {
        const { message, code } = errorText(text);
        problem = "HTTP " + response.status + (message ? ": " + message : "");
        const busy = RETRY_STATUSES.has(response.status) || response.status >= 500;
        if (!busy && ROW_LEVEL_STATUSES.has(response.status)) throw new JudgeError(row.id + ": " + problem);
        if (!busy || code === "insufficient_quota") throw new SetupError(explain(response.status, problem));
        const after = Number(response.headers.get("retry-after") || NaN); // it can also be a date: use our own wait
        if (Number.isFinite(after)) wait = Math.min(MAX_WAIT_MS, Math.max(0, after * 1000));
      } else if (!reached && attempt >= 1) {
        throw new SetupError(url + ": " + problem + ". Is the server running, and is --base-url right?");
      }
      if (attempt < waitsMs.length) await sleep(wait);
    }
    throw new JudgeError(row.id + ": " + problem + " after retries");
  };

  const costOf = (usage: ChatReply["usage"]): number => {
    if (!config.price || !config.price.some(Boolean)) return 0;
    const { prompt_tokens: tokensIn, completion_tokens: tokensOut } = usage ?? {};
    if (typeof tokensIn !== "number" || typeof tokensOut !== "number") {
      throw new SetupError(url + " reports no token usage, so the cost can't be tracked. Drop --price and EVAL_BUDGET_USD to run without a cap.");
    }
    return (tokensIn * config.price[0] + tokensOut * config.price[1]) / 1e6;
  };

  return async (row: Row): Promise<Verdict> => {
    const reply = await post(row);
    const cost = costOf(reply.usage);
    const choice = Array.isArray(reply.choices) ? reply.choices[0] : undefined;
    const finish = choice?.finish_reason;
    if (choice?.message?.refusal || finish === "content_filter") throw new JudgeError(row.id + ": the judge declined", cost);
    if (finish === "length") throw new JudgeError(row.id + ": the judge ran out of tokens before answering", cost);
    const text = choice?.message?.content;
    if (typeof text !== "string" || !text.trim()) throw new JudgeError(row.id + ": no text in the judge response", cost);
    return { ...readVerdict(row, text, cost), model: reply.model || config.model, fallbackUsed: false, costUsd: cost };
  };
}
