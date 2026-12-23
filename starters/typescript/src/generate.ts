/**
 * Run your app over a set of inputs and save what it answers.
 *
 *   npm run generate -- --inputs inputs.jsonl --app ../src/bot.ts:answer --out outputs.jsonl
 *   npm run generate -- --inputs inputs.jsonl --cmd "python bot.py" --out outputs.jsonl
 *
 * --app names an exported function, as path/to/file.ts:function (with no
 * function, the default export). It takes the query and returns the answer, or
 * a promise of it. If it takes a second argument, it also gets the whole input
 * row. Paths are relative to this folder, the one with package.json.
 *
 * --cmd runs a command once per input, with the query on stdin and the answer
 * on stdout, so your app can be in any language.
 *
 * The answer is a string. To keep more than that, return an object (or print
 * one as JSON) with a "response" and, for example, "context" (the passages a
 * RAG app retrieved, which the judge then sees) or "tool_calls" (what an agent
 * did, which the must_call and must_not_call checks read).
 *
 * Each output row keeps its input's fields (id, must_pass, the expectations
 * for the code checks) and adds the answer. When the app fails on an input,
 * that row is left out and the run exits 1: run-eval then reports the missing
 * row instead of scoring a set with holes in it.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { UsageError, flags, isMain, numberFlag, run } from "./cli.js";
import { loadJsonl, writeJsonl, type Row } from "./data.js";
import { mapRows } from "./runner.js";

export type App = (query: string, row?: Row) => unknown;

/** These describe an earlier answer, so they never carry over to a new one. */
const OLD_ANSWER = new Set(["response", "tool_calls", "label", "critique", "failure_mode", "annotator", "provisional"]);

/** The app ran, but gave no usable answer. */
export class AppError extends Error {}

/** The function that `file.ts:function` names. */
export async function loadApp(spec: string): Promise<App> {
  // The last colon separates the function, unless it belongs to a Windows drive (C:\app.ts).
  const at = spec.lastIndexOf(":");
  const named = at > 0 && /^[\w$]+$/.test(spec.slice(at + 1));
  const file = named ? spec.slice(0, at) : spec;
  const name = named ? spec.slice(at + 1) : "default";
  const path = resolve(file);
  if (!existsSync(path)) throw new UsageError("--app: no file " + path);
  const module = (await import(pathToFileURL(path).href)) as Record<string, unknown>;
  // A CommonJS module's exports sit under `default`.
  const fn = module[name] ?? (module.default as Record<string, unknown> | undefined)?.[name];
  if (typeof fn !== "function") throw new UsageError("--app: " + file + (named ? " doesn't export a function " + name : " has no default export that is a function"));
  return fn as App;
}

export function callCommand(command: string, query: string, timeoutMs: number): Promise<unknown> {
  return new Promise((done, fail) => {
    // The shell sees only your own command line. The query goes in on stdin.
    const child = spawn(command, { shell: true, stdio: "pipe", windowsHide: true });
    const out: Buffer[] = [];
    const err: Buffer[] = [];
    const timer = setTimeout(() => {
      child.kill();
      child.stdout.destroy();
      child.stderr.destroy();
      fail(new AppError("no answer within " + timeoutMs / 1000 + " seconds"));
    }, timeoutMs);
    child.stdout.on("data", (chunk: Buffer) => out.push(chunk));
    child.stderr.on("data", (chunk: Buffer) => err.push(chunk));
    child.stdin.on("error", () => {}); // a command that doesn't read its input
    child.on("error", (e) => {
      clearTimeout(timer);
      fail(e);
    });
    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        const last = Buffer.concat(err).toString("utf8").trim().split("\n").pop();
        return fail(new AppError("exit code " + code + (last ? ": " + last : "")));
      }
      const text = Buffer.concat(out).toString("utf8").replace(/\r\n/g, "\n").replace(/\n+$/, "");
      try {
        const data = JSON.parse(text) as { response?: unknown } | null;
        if (typeof data?.response === "string") return done(data);
      } catch {
        // plain text
      }
      done(text);
    });
    child.stdin.end(query);
  });
}

export function answerFields(answer: unknown): Partial<Row> & { response: string } {
  if (typeof answer === "string") return { response: answer };
  const fields = answer as (Partial<Row> & { response: string }) | null | undefined;
  if (typeof fields === "object" && typeof fields?.response === "string") {
    const { id: _id, query: _query, ...rest } = fields;
    return rest as Partial<Row> & { response: string };
  }
  throw new AppError("the app returned " + (answer === null ? "null" : typeof answer) + ", not a string or an object with a \"response\" string");
}

const USAGE = `
Run your app over a set of inputs and save what it answers.

  npm run generate -- --inputs inputs.jsonl --app ../src/bot.ts:answer --out outputs.jsonl
  npm run generate -- --inputs inputs.jsonl --cmd "python bot.py" --out outputs.jsonl

  --inputs FILE      JSONL of inputs (id, query). Repeat it to join several files
  --app FILE:NAME    the exported function that answers a query
  --cmd COMMAND      a command that reads the query on stdin and prints the answer
  --out FILE         where to write the outputs (replaced if it exists)
  --workers N        how many inputs to run at once (default: 4)
  --timeout SECONDS  how long one --cmd call may take (default: 300)

Return an object with "response", and "context" or "tool_calls", to keep more than the text.`;

async function main(): Promise<number> {
  const values = flags(
    {
      inputs: { type: "string", multiple: true },
      app: { type: "string" },
      cmd: { type: "string" },
      out: { type: "string" },
      workers: { type: "string", default: "4" },
      timeout: { type: "string", default: "300" },
    },
    USAGE,
  );
  if (!values.inputs?.length || !values.out || !values.app === !values.cmd) {
    throw new UsageError("generate needs --inputs, --out and either --app or --cmd. Run it with --help to see how.");
  }
  let rows: Row[];
  let workers: number;
  let timeoutMs: number;
  try {
    workers = numberFlag("workers", values.workers, { integer: true, min: 1 });
    timeoutMs = numberFlag("timeout", values.timeout, { min: 0.001 }) * 1000;
    if (values.inputs.some((file) => resolve(file) === resolve(values.out!))) throw new Error("--out would replace one of the --inputs files; write somewhere else");
    rows = values.inputs.flatMap((file) => loadJsonl(file, false, ["id", "query"]));
    const seen = new Set<string>();
    for (const { id } of rows) {
      if (seen.has(id)) throw new Error("--inputs: id " + JSON.stringify(id) + " is in more than one file");
      seen.add(id);
    }
  } catch (err) {
    throw new UsageError((err as Error).message);
  }
  const app = values.app ? await loadApp(values.app) : null;

  const one = async (row: Row): Promise<Row | string> => {
    try {
      const answer = !app ? callCommand(values.cmd!, row.query, timeoutMs) : app.length >= 2 ? app(row.query, row) : app(row.query);
      const fields = answerFields(await answer);
      return { ...Object.fromEntries(Object.entries(row).filter(([key]) => !OLD_ANSWER.has(key))), ...fields } as Row;
    } catch (err) {
      // One bad input must not lose the others.
      const text = err instanceof AppError ? err.message : err instanceof Error ? err.name + ": " + err.message : String(err);
      return JSON.stringify(row.id) + ": " + text.trim().split(/\s+/).join(" ").slice(0, 300);
    }
  };
  const answers = await mapRows(one, rows, workers, "answering");
  const outputs = answers.filter((a): a is Row => typeof a !== "string");
  const failures = answers.filter((a): a is string => typeof a === "string");
  if (outputs.length) {
    mkdirSync(dirname(resolve(values.out)), { recursive: true });
    writeJsonl(values.out, outputs);
  }
  console.log(outputs.length + " of " + rows.length + " inputs answered" + (outputs.length ? ", wrote " + values.out : ", nothing written"));
  for (const failure of failures.slice(0, 10)) console.error("  failed on " + failure);
  if (failures.length > 10) console.error("  and " + (failures.length - 10) + " more");
  return failures.length ? 1 : 0;
}

if (isMain(import.meta.url)) run(main);
