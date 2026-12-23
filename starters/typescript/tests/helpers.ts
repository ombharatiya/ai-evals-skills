import { execFile } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

export const root = fileURLToPath(new URL("..", import.meta.url));
export const data = (name: string) => join(root, "data", name);
export const tmp = () => mkdtempSync(join(tmpdir(), "evals-"));

export function writeLines(path: string, rows: unknown[]): string {
  writeFileSync(path, rows.map((r) => JSON.stringify(r) + "\n").join(""));
  return path;
}

/**
 * The judge's settings must come from the test, not from your shell. Empty
 * counts as unset, which is also what CI passes for a variable with no value.
 */
const CLEAN = {
  GITHUB_ACTIONS: "", GITHUB_STEP_SUMMARY: "", GITHUB_RUN_ID: "", EVAL_BUDGET_USD: "", JUDGE_API_KEY: "", OPENAI_API_KEY: "",
  JUDGE_BASE_URL: "", JUDGE_PRICE: "", JUDGE_MODEL: "", JUDGE_EFFORT: "",
};

/** Run one of the commands in src/ the way npm run does. */
export function cli(script: string, args: string[], env: Record<string, string> = {}): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((done) => {
    const tsx = join(root, "node_modules", "tsx", "dist", "cli.mjs");
    execFile(process.execPath, [tsx, join(root, "src", script), ...args], { cwd: root, env: { ...process.env, ...CLEAN, ...env } }, (err, stdout, stderr) => {
      done({ code: err ? Number(err.code ?? 1) : 0, stdout, stderr });
    });
  });
}
