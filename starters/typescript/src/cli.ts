/** Small helpers shared by the command-line entry points. */
import { realpathSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { parseArgs, type ParseArgsConfig } from "node:util";
import Anthropic from "@anthropic-ai/sdk";
import { DEFAULT_EFFORT, DEFAULT_MODEL, EFFORTS, makeConfig, priceKnown, type Effort, type JudgeConfig } from "./judge.js";
import { SetupError, cleanBaseUrl } from "./openai-compatible.js";
import type { Budget } from "./runner.js";

/** True when this module is the script Node was started with, even through a symlink. */
export function isMain(importMetaUrl: string): boolean {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return realpathSync(entry) === realpathSync(fileURLToPath(importMetaUrl));
  } catch {
    return false;
  }
}

/** Something the person running the command has to fix. Printed without a stack trace. */
export class UsageError extends Error {}

/** The command's flags. --help prints the usage text and exits. */
export function flags<T extends NonNullable<ParseArgsConfig["options"]>>(options: T, usage: string) {
  if (process.argv.slice(2).some((arg) => arg === "--help" || arg === "-h")) {
    console.log(usage.trim());
    process.exit(0);
  }
  try {
    return parseArgs({ options }).values;
  } catch (err) {
    throw new UsageError((err as Error).message + "\nRun it with --help to see the flags.");
  }
}

/** Parse a numeric flag, or throw a message naming the flag. */
export function numberFlag(name: string, raw: string | undefined, { integer = false, min = -Infinity } = {}): number {
  const value = Number(raw);
  const badInteger = integer && (!/^-?\d+$/.test((raw ?? "").trim()) || !Number.isSafeInteger(value));
  if (raw === undefined || raw.trim() === "" || !Number.isFinite(value) || value < min || badInteger) {
    throw new Error("--" + name + " must be " + (integer ? "an integer" : "a number") + (min > -Infinity ? " of at least " + min : "") + ", got " + String(raw));
  }
  return value;
}

export const JUDGE_OPTIONS = {
  model: { type: "string" },
  effort: { type: "string" },
  "base-url": { type: "string" },
  price: { type: "string" },
} as const;

export const JUDGE_USAGE = `
Judge:
  --model NAME       judge model (default: $JUDGE_MODEL or claude-opus-5-5)
  --effort LEVEL     judge effort (default: $JUDGE_EFFORT or medium; with --base-url, not sent unless set)
  --base-url URL     use a model on an OpenAI-compatible server instead of Claude, such as
                     https://api.openai.com/v1 or http://localhost:11434/v1 (default: $JUDGE_BASE_URL).
                     The key comes from JUDGE_API_KEY
  --price IN,OUT     USD per million input and output tokens, for a model src/judge.ts has no price for
                     (default: $JUDGE_PRICE). Needed with EVAL_BUDGET_USD`;

function parsePrice(raw: string | undefined): [number, number] | undefined {
  if (!raw?.trim()) return undefined;
  const parts = raw.split(",").map((part) => (part.trim() ? Number(part) : NaN));
  if (parts.length !== 2 || !parts.every((p) => Number.isFinite(p) && p >= 0)) {
    throw new Error("--price takes two numbers, USD per million input and output tokens, like 0.25,2; got " + JSON.stringify(raw));
  }
  return [parts[0]!, parts[1]!];
}

/** The judge the flags and the environment ask for. Throws on a bad one. */
export function judgeConfig(values: { model?: string; effort?: string; "base-url"?: string; price?: string }, rubric: string): JudgeConfig {
  const price = parsePrice(values.price || process.env.JUDGE_PRICE);
  const baseUrl = values["base-url"] || process.env.JUDGE_BASE_URL;
  const priced = price ? { price } : {};
  if (!baseUrl) {
    const effort = values.effort || DEFAULT_EFFORT;
    if (!EFFORTS.includes(effort as Effort)) throw new Error("--effort must be one of " + EFFORTS.join(", "));
    return makeConfig(rubric, { model: values.model || DEFAULT_MODEL, effort, ...priced });
  }
  const model = values.model || process.env.JUDGE_MODEL;
  if (!model) throw new Error("--base-url needs a model on that server: pass --model or set JUDGE_MODEL");
  return makeConfig(rubric, { model, effort: values.effort || process.env.JUDGE_EFFORT || null, baseUrl: cleanBaseUrl(baseUrl), ...priced });
}

/** A cap can't be kept without a price, so say so instead of running uncapped. */
export function checkBudget(budget: Budget, config: JudgeConfig): void {
  if (budget.limitUsd !== null && !priceKnown(config)) {
    throw new Error(
      "EVAL_BUDGET_USD is set but there's no price for " + config.model + ". Pass --price IN,OUT in USD per million tokens (0,0 for a model you host).",
    );
  }
}

/** What to print for an error that would fail every row. null means a real bug: let it surface. */
export function setupProblem(err: unknown): string | null {
  if (err instanceof SetupError) return "Can't run the judge: " + err.message;
  const wrongKeyOrModel =
    err instanceof Anthropic.AuthenticationError ||
    err instanceof Anthropic.PermissionDeniedError ||
    err instanceof Anthropic.NotFoundError ||
    err instanceof Anthropic.BadRequestError ||
    (err instanceof Error && /authentication method/i.test(err.message));
  if (!wrongKeyOrModel) return null;
  return (
    "Can't run the judge: " + err.message + "\nSet ANTHROPIC_API_KEY (or run `ant auth login`) and check --model. " +
    "To judge with another provider's model, see --base-url."
  );
}

/** Run a command's main() and exit with its code, printing setup problems plainly. */
export function run(main: () => Promise<number>): void {
  main().then(
    (code) => process.exit(code),
    (err: unknown) => {
      const problem = err instanceof UsageError ? err.message : setupProblem(err);
      if (!problem) throw err;
      console.error(problem);
      process.exit(2);
    },
  );
}
