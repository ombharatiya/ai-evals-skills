/**
 * A binary PASS/FAIL judge on Claude, for one failure mode. To use a model
 * from another provider, see openai-compatible.ts: the prompt, the schema and
 * the fingerprint below are the same for both.
 *
 * The prompt has the four parts the aievals.co judge guide uses: the rubric
 * (role, definitions, PASS/FAIL criteria) from your rubric file, few-shots
 * from the train split only, the trace under review, and a strict JSON
 * schema enforced with structured outputs.
 *
 * describe() fingerprints everything that changes the judge: the model, the
 * effort, and a hash of the rendered system prompt (rubric, few-shot text,
 * instructions), the output schema and max_tokens. Calibration numbers
 * belong to that exact fingerprint. Change any of it and calibrate again.
 */
import { createHash } from "node:crypto";
import Anthropic from "@anthropic-ai/sdk";
import { trimSpace, type Label, type Row } from "./data.js";

export type Effort = "low" | "medium" | "high" | "xhigh" | "max";
export const EFFORTS: Effort[] = ["low", "medium", "high", "xhigh", "max"];

// An empty variable counts as unset: that is how CI passes one that has no value.
export const DEFAULT_MODEL = process.env.JUDGE_MODEL || "claude-opus-5-5";
export const DEFAULT_EFFORT = (process.env.JUDGE_EFFORT || "medium") as Effort;
export const MAX_TOKENS = 16000; // thinking is on for Opus 5.5 and counts against this

export const VERDICT_SCHEMA = {
  type: "object",
  properties: {
    label: { type: "string", enum: ["PASS", "FAIL"] },
    critique: { type: "string" },
  },
  required: ["label", "critique"],
  additionalProperties: false,
};

const SYSTEM_PREAMBLE =
  "You are an evaluator. You grade one assistant response against one rubric and return a JSON verdict. " +
  "Judge only what the rubric asks. Do not reward length, confidence or politeness.";

const OUTPUT_INSTRUCTIONS =
  'Return a JSON object: {"label": "PASS" or "FAIL", "critique": "..."}. The critique is one sentence naming ' +
  "the specific part of the response that decided the label. When in doubt, FAIL and say why.";

/**
 * USD per million tokens: [input, output, cache read]. Cache writes bill at
 * 1.25x input. Used only for the budget estimate. Includes the models that
 * `fallbacks: "default"` can route to. Haiku 5.5's rate is for prompts up to
 * 100K tokens. Check current prices at
 * https://platform.claude.com/docs/en/about-claude/pricing before relying on it.
 * For a model that isn't here, pass --price.
 */
export const PRICES: Record<string, [number, number, number]> = {
  "claude-opus-5-6": [4.0, 20.0, 0.2],
  "claude-opus-5-5": [4.0, 20.0, 0.2],
  "claude-sonnet-5-6": [2.0, 10.0, 0.1],
  "claude-sonnet-5-5": [2.0, 10.0, 0.1],
  "claude-haiku-5-5": [0.1, 0.5, 0.01],
  "claude-opus-5": [5.0, 25.0, 0.5],
  "claude-opus-4-8": [5.0, 25.0, 0.5],
  "claude-sonnet-5": [2.0, 10.0, 0.2],
  "claude-fable-5-2": [8.0, 40.0, 0.2],
  "claude-fable-5-1": [10.0, 50.0, 0.25],
};
/** A model missing from the table is charged at the most expensive known rate. */
const WORST = Object.values(PRICES).reduce((a, b) => (b[1] > a[1] ? b : a));

/** Statuses that fail one row after the SDK's own retries; anything else would fail every row. */
const ROW_LEVEL_STATUSES = new Set([408, 409, 413, 422, 429]);

export class JudgeError extends Error {
  constructor(
    message: string,
    readonly costUsd = 0,
  ) {
    super(message);
  }
}

export interface Verdict {
  label: Label;
  critique: string;
  /** The model that actually answered. */
  model: string;
  fallbackUsed: boolean;
  costUsd: number;
}

export type Judge = (row: Row) => Promise<Verdict>;

export interface JudgeConfig {
  rubric: string;
  model: string;
  /** One of EFFORTS for Claude. null sends no effort, for other servers. */
  effort: string | null;
  fewShots: Row[];
  /** An OpenAI-compatible server. Left out, the judge is Claude. */
  baseUrl?: string;
  /** USD per million tokens, [input, output], for a model PRICES doesn't have. */
  price?: [number, number];
}

export function makeConfig(rubric: string, overrides: Partial<JudgeConfig> = {}): JudgeConfig {
  return { rubric, model: DEFAULT_MODEL, effort: DEFAULT_EFFORT, fewShots: [], ...overrides };
}

const sha256 = (text: string) => createHash("sha256").update(text).digest("hex");

/** JSON with sorted keys and no spaces, the same bytes Python's sort_keys=True, separators=(",", ":") writes. */
export function canonicalJson(value: unknown): string {
  if (Array.isArray(value)) return "[" + value.map(canonicalJson).join(",") + "]";
  if (value && typeof value === "object") {
    const entries = Object.keys(value as object)
      .sort()
      .map((k) => JSON.stringify(k) + ":" + canonicalJson((value as Record<string, unknown>)[k]));
    return "{" + entries.join(",") + "}";
  }
  return JSON.stringify(value);
}

export function describe(config: JudgeConfig) {
  const maxTokens = config.baseUrl ? null : MAX_TOKENS; // other servers get no limit from us
  return {
    model: config.model,
    effort: config.effort,
    prompt_sha256: sha256(canonicalJson({ max_tokens: maxTokens, schema: VERDICT_SCHEMA, system: renderSystem(config) })),
    rubric_sha256: sha256(config.rubric),
    few_shot_ids: config.fewShots.map((r) => r.id),
    ...(config.baseUrl ? { base_url: config.baseUrl } : {}),
  };
}

/** Short id for this exact judge, saved on every row it scores. Same id as the Python starter's. */
export const fingerprint = (config: JudgeConfig) => sha256(canonicalJson(describe(config))).slice(0, 12);

export const judgeName = (config: JudgeConfig) => config.model + (config.effort ? "@" + config.effort : "");

export const priceKnown = (config: JudgeConfig) => config.price !== undefined || (!config.baseUrl && config.model in PRICES);

const byId = (a: Row, b: Row) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/** Balanced few-shots from train: alternating FAIL and PASS, rows with a human critique first. */
export function pickFewShots(train: Row[], n = 4): Row[] {
  const ranked = (label: Label) =>
    train.filter((r) => r.label === label).sort((a, b) => Number(!a.critique) - Number(!b.critique) || byId(a, b));
  const fails = ranked("FAIL");
  const passes = ranked("PASS");
  const picked: Row[] = [];
  while (picked.length < n && (fails.length > 0 || passes.length > 0)) {
    const f = fails.shift();
    if (f) picked.push(f);
    if (picked.length < n) {
      const p = passes.shift();
      if (p) picked.push(p);
    }
  }
  return picked;
}

export function renderSystem(config: JudgeConfig): string {
  // Trim only ASCII whitespace: JavaScript's trim() and Python's strip() disagree on the rest.
  const parts = [SYSTEM_PREAMBLE, "<rubric>\n" + trimSpace(config.rubric) + "\n</rubric>"];
  if (config.fewShots.length > 0) {
    const shots = config.fewShots.map((r) => {
      let shot = "<query>" + r.query + "</query>\n";
      if (r.context?.length) shot += "<context>" + contextText(r.context) + "</context>\n";
      shot += "<response>" + r.response + "</response>\n";
      if (r.critique) shot += "<explanation>" + r.critique + "</explanation>\n";
      return "<example>\n" + shot + "<label>" + r.label + "</label>\n</example>";
    });
    parts.push("<examples>\n" + shots.join("\n") + "\n</examples>");
  }
  parts.push(OUTPUT_INSTRUCTIONS);
  return parts.join("\n\n");
}

const contextText = (context: string | string[]) => (typeof context === "string" ? context : context.join("\n\n"));

export function renderUser(row: Row): string {
  const context = row.context?.length ? "<context>" + contextText(row.context) + "</context>\n\n" : "";
  return "Grade this response.\n\n<query>" + row.query + "</query>\n\n" + context + "<response>" + row.response + "</response>";
}

/** The verdict in the judge's JSON. Fails loudly on anything else. */
export function readVerdict(row: Row, text: string, cost: number): { label: Label; critique: string } {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new JudgeError(row.id + ": judge output is not JSON: " + text.slice(0, 200), cost);
  }
  if (data === null || typeof data !== "object" || Array.isArray(data)) {
    throw new JudgeError(row.id + ": judge output is not a JSON object: " + text.slice(0, 200), cost);
  }
  const verdict = data as { label?: unknown; critique?: unknown };
  const label = String(verdict.label ?? "").toUpperCase();
  if (label !== "PASS" && label !== "FAIL") throw new JudgeError(row.id + ": unexpected label " + String(verdict.label), cost);
  return { label, critique: String(verdict.critique ?? "") };
}

interface TokenCounts {
  input_tokens: number;
  output_tokens: number;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
}

function costOf(model: string | null | undefined, usage: TokenCounts, prices = PRICES): number {
  const [pin, pout, pread] = prices[model ?? ""] ?? WORST;
  const written = usage.cache_creation_input_tokens ?? 0;
  const read = usage.cache_read_input_tokens ?? 0;
  return (usage.input_tokens * pin + written * pin * 1.25 + read * pread + usage.output_tokens * pout) / 1e6;
}

/**
 * Price each model call in the response at the model that made it. With
 * fallbacks, one response can hold several calls, listed in usage.iterations.
 * Without that breakdown, the response is priced at the model that served it.
 * `price` is your own [input, output] rate for the requested model.
 */
export function estimateCost(
  requestedModel: string,
  usage: Anthropic.Beta.Messages.BetaUsage | undefined,
  servedModel?: string | null,
  price?: [number, number],
): number {
  if (!usage) return 0;
  const prices: typeof PRICES = price ? { ...PRICES, [requestedModel]: [price[0], price[1], price[0]] } : PRICES;
  const priced = (usage.iterations ?? []).filter(
    (it): it is Extract<typeof it, TokenCounts> => typeof (it as Partial<TokenCounts>).input_tokens === "number",
  );
  if (priced.length > 0) {
    return priced.reduce((sum, it) => sum + costOf(("model" in it ? (it.model as string | null) : null) ?? requestedModel, it, prices), 0);
  }
  return costOf(servedModel ?? requestedModel, usage, prices);
}

/** Calls Claude once per row. Pass `client` to point it at a stub in tests. */
export function claudeJudge(config: JudgeConfig, client: Anthropic = new Anthropic()): Judge {
  const system = renderSystem(config);
  return async (row: Row): Promise<Verdict> => {
    let response: Anthropic.Beta.Messages.BetaMessage;
    try {
      response = await client.beta.messages.create({
        model: config.model,
        max_tokens: MAX_TOKENS,
        // If Claude declines on a safety classifier, rerun on a fallback model in
        // the same call. A rescued verdict comes from a different judge than the
        // one you calibrated, so it is flagged below.
        betas: ["server-side-fallback-2026-07-01"],
        fallbacks: "default",
        output_config: { effort: config.effort as Effort, format: { type: "json_schema", schema: VERDICT_SCHEMA } },
        // The rubric and few-shots are the same on every call, so cache them.
        system: [{ type: "text", text: system, cache_control: { type: "ephemeral" } }],
        messages: [{ role: "user", content: renderUser(row) }],
      });
    } catch (err) {
      if (err instanceof Anthropic.APIConnectionError) throw new JudgeError(row.id + ": connection failed after retries");
      if (err instanceof Anthropic.APIError && err.status !== undefined && (ROW_LEVEL_STATUSES.has(err.status) || err.status >= 500)) {
        throw new JudgeError(row.id + ": HTTP " + err.status + " after retries");
      }
      throw err;
    }
    // Charge the call before deciding whether it produced a verdict: a refusal
    // or a truncated answer still costs money.
    const cost = estimateCost(config.model, response.usage, response.model, config.price);
    if (response.stop_reason === "refusal") {
      const details = response.stop_details;
      const category = details && "category" in details ? details.category : null;
      throw new JudgeError(row.id + ": the judge declined (category: " + (category ?? "none") + ")", cost);
    }
    if (response.stop_reason === "max_tokens") throw new JudgeError(row.id + ": the judge hit max_tokens", cost);
    if (response.stop_reason !== "end_turn") {
      // Such as schema_enforcement_failed: the text may parse, but it isn't a verdict.
      throw new JudgeError(row.id + ": the judge didn't finish (stop reason: " + response.stop_reason + ")", cost);
    }
    const block = response.content.find((b): b is Anthropic.Beta.Messages.BetaTextBlock => b.type === "text");
    if (!block) throw new JudgeError(row.id + ": no text block in the judge response", cost);
    const { label, critique } = readVerdict(row, block.text, cost);
    const servedBy = response.model ?? config.model;
    const fallbackRan = (response.usage.iterations ?? []).some((it) => it.type === "fallback_message");
    return {
      label,
      critique,
      model: servedBy,
      fallbackUsed: fallbackRan || servedBy !== config.model,
      costUsd: cost,
    };
  };
}
