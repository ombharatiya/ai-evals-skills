/** Run a judge over many rows with a fixed number of workers and a hard budget cap. */
import type { Row } from "./data.js";
import { JudgeError, type Judge, type Verdict } from "./judge.js";

/** The error on a row the budget kept from running. calibrate looks for it. */
export const BUDGET_STOP = "not run: budget reached";

/**
 * Stops new judge calls once the estimated spend reaches the limit. The cap
 * is enforced in the runner, not printed as a warning. Set EVAL_BUDGET_USD.
 * Failed calls (refusals, truncations, bad output) are charged too. Calls in
 * flight finish, so spend can overshoot by one call per worker.
 */
export class Budget {
  spentUsd = 0;
  constructor(readonly limitUsd: number | null = null) {}

  static fromEnv(): Budget {
    const raw = (process.env.EVAL_BUDGET_USD ?? "").trim();
    if (!raw) return new Budget();
    const limit = Number(raw);
    if (!Number.isFinite(limit) || limit < 0) {
      throw new Error("EVAL_BUDGET_USD must be a positive number of US dollars, got " + JSON.stringify(raw));
    }
    return new Budget(limit);
  }

  get exceeded(): boolean {
    return this.limitUsd !== null && this.spentUsd >= this.limitUsd;
  }
}

export interface Outcome {
  row: Row;
  verdict?: Verdict;
  error?: string;
}

/**
 * Run `work` on every row, a few at a time, and return the results in order.
 * The first error stops the rows that haven't started and is thrown once the
 * ones in flight finish. A terminal gets a progress line.
 */
export async function mapRows<T>(work: (row: Row) => Promise<T>, rows: Row[], workers: number, doing: string): Promise<T[]> {
  const results = new Array<T>(rows.length);
  const show = Boolean(process.stderr.isTTY) && rows.length > 1;
  const errors: unknown[] = [];
  let next = 0;
  let done = 0;
  const worker = async (): Promise<void> => {
    while (next < rows.length && errors.length === 0) {
      const i = next++;
      try {
        results[i] = await work(rows[i]!);
      } catch (err) {
        errors.push(err);
        return;
      }
      done++;
      if (show) process.stderr.write("\r" + doing + " " + done + "/" + rows.length);
    }
  };
  await Promise.all(Array.from({ length: Math.max(1, workers) }, () => worker()));
  if (show) process.stderr.write("\r" + " ".repeat(doing.length + 24) + "\r");
  if (errors.length) throw errors[0];
  return results;
}

/**
 * Judge every row. A row-level failure becomes an Outcome with an error. Any
 * other error (a bad key, an unknown model) stops new calls at once and is
 * thrown after the calls in flight finish.
 */
export async function judgeRows(judge: Judge, rows: Row[], workers = 4, budget = new Budget()): Promise<Outcome[]> {
  const one = async (row: Row): Promise<Outcome> => {
    if (budget.exceeded) return { row, error: BUDGET_STOP + " (spent " + budget.spentUsd.toFixed(2) + " USD)" };
    try {
      const verdict = await judge(row);
      budget.spentUsd += verdict.costUsd;
      return { row, verdict };
    } catch (err) {
      if (!(err instanceof JudgeError)) throw err;
      budget.spentUsd += err.costUsd;
      return { row, error: err.message };
    }
  };
  return mapRows(one, rows, workers, "judging");
}
