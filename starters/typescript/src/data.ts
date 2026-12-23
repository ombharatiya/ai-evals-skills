/**
 * Load traces and split a labeled set.
 *
 * A trace file is JSON Lines, one object per line:
 *
 *   {"id": "t-001", "query": "...", "response": "...", "label": "PASS"}
 *
 * `label` is the human verdict and is required for calibration. A row with
 * `"must_pass": true` belongs to the regression set.
 *
 * Optional fields:
 *
 * - `provisional`: true on a label that is only a draft. `calibrate` doesn't
 *   accept those until a person confirms them.
 * - `context`: what the answer had to be based on, a string or an array of
 *   strings. The judge sees it, so put retrieved passages here for a RAG app.
 * - `tool_calls`: what an agent did, an array of tool names or of
 *   {"name": ..., "args": ...}.
 * - `labels`: what kind of input this is, such as {"feature": "refunds"}. Results
 *   keep it, so you can read the pass rate of each kind.
 * - for the code checks: `must_include`, `must_not_include`, `must_call`,
 *   `must_not_call` (string arrays) and `max_words` (a number).
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export type Label = "PASS" | "FAIL";

export interface Row {
  id: string;
  query: string;
  response: string;
  label?: Label;
  critique?: string;
  must_include?: string[];
  must_not_include?: string[];
  must_call?: string[];
  must_not_call?: string[];
  max_words?: number;
  context?: string | string[];
  tool_calls?: (string | { name: string; [key: string]: unknown })[];
  must_pass?: boolean;
  provisional?: boolean;
  [key: string]: unknown;
}

const JSON_SPACE = " \t\r\n";

/** Trim JSON whitespace (space, tab, CR, LF) only, the way the Python starter's strip(" \t\r\n") does. */
export function trimSpace(text: string): string {
  let start = 0;
  let end = text.length;
  while (start < end && JSON_SPACE.includes(text[start]!)) start++;
  while (end > start && JSON_SPACE.includes(text[end - 1]!)) end--;
  return text.slice(start, end);
}

/**
 * Read a UTF-8 file the way the Python starter does: a leading byte-order mark
 * is dropped and CRLF or CR line endings become LF, so a rubric saved on
 * Windows hashes the same in both languages.
 */
export function readText(path: string): string {
  const text = readFileSync(path, "utf8");
  return (text.startsWith("\ufeff") ? text.slice(1) : text).replace(/\r\n?/g, "\n");
}

/** [line number, line] for each non-blank line of a JSONL file. */
export function jsonlLines(path: string): [number, string][] {
  return readText(path)
    .split("\n")
    .map((line, index): [number, string] => [index + 1, line])
    .filter(([, line]) => trimSpace(line) !== "");
}

const strings = (value: unknown): value is string[] => Array.isArray(value) && value.every((v) => typeof v === "string");

/** Report a wrong type with its line number, before a run spends anything on it. */
function checkOptionalFields(row: Record<string, unknown>, where: string): void {
  const need = (field: string, ok: boolean, type: string) => {
    if (!ok) throw new Error(where + ": '" + field + "' must be " + type);
  };
  for (const field of ["must_include", "must_not_include", "must_call", "must_not_call"]) {
    if (typeof row[field] === "string") row[field] = [row[field]]; // one string is a list of one
    need(field, row[field] == null || strings(row[field]), "a list of strings");
  }
  const { max_words: limit, must_pass: mustPass, provisional, context, tool_calls: calls } = row;
  need("max_words", limit == null || (typeof limit === "number" && limit >= 0), "a number");
  need("must_pass", mustPass === undefined || typeof mustPass === "boolean", "true or false");
  need("provisional", provisional === undefined || typeof provisional === "boolean", "true or false");
  need("context", context == null || typeof context === "string" || strings(context), "a string or a list of strings");
  const isCall = (c: unknown) => typeof c === "string" || typeof (c as { name?: unknown } | null)?.name === "string";
  need("tool_calls", calls == null || (Array.isArray(calls) && calls.every(isCall)), "a list of tool names, or of objects with a 'name'");
}

export function loadJsonl(path: string, requireLabel = false, fields: string[] = ["id", "query", "response"]): Row[] {
  const rows: Row[] = [];
  const seen = new Set<string>();
  jsonlLines(path).forEach(([lineno, line]) => {
    const where = path + ":" + lineno;
    let row: Row;
    try {
      row = JSON.parse(line) as Row;
    } catch {
      throw new Error(where + ": not valid JSON");
    }
    if (row === null || typeof row !== "object" || Array.isArray(row)) throw new Error(where + ": each line must be a JSON object");
    for (const field of fields) {
      if (typeof row[field] !== "string") throw new Error(where + ": '" + field + "' must be a string");
    }
    // JSON-quoted, so an id can't start an output line of its own.
    if (seen.has(row.id)) throw new Error(where + ": duplicate id " + JSON.stringify(row.id));
    seen.add(row.id);
    if (row.label !== undefined && row.label !== null) {
      const label = String(row.label).toUpperCase();
      if (label !== "PASS" && label !== "FAIL") throw new Error(where + ": label must be PASS or FAIL");
      row.label = label;
    } else if (requireLabel) {
      throw new Error(where + ": 'label' is required here");
    }
    checkOptionalFields(row, where);
    rows.push(row);
  });
  if (rows.length === 0) throw new Error(path + ": no rows");
  return rows;
}

/** NaN and infinity aren't valid JSON. Write them as null. */
export function jsonSafe(value: unknown): unknown {
  if (typeof value === "number" && !Number.isFinite(value)) return null;
  if (Array.isArray(value)) return value.map(jsonSafe);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, jsonSafe(v)]));
  }
  return value;
}

export function dumps(value: unknown, indent?: number): string {
  return JSON.stringify(jsonSafe(value), null, indent);
}

export function writeJsonl(path: string, rows: unknown[]): void {
  writeFileSync(path, rows.map((r) => dumps(r) + "\n").join(""));
}

/**
 * An unused folder name for one run, such as runs/20260131T101500Z-eval. The
 * caller creates it once there is something to save, so a run that stops on a
 * wrong key leaves nothing behind. Two runs in one second get two names, and
 * names always sort in the order the runs finished.
 */
export function runDir(out: string, name: string): string {
  for (let when = Date.now(); ; when += 1000) {
    const stamp = new Date(when).toISOString().replace(/[-:]/g, "").replace(/\.\d+Z$/, "Z");
    const path = join(out, stamp + "-" + name);
    if (!existsSync(path)) return path;
  }
}

export function fileSha256(path: string): string {
  return createHash("sha256").update(readFileSync(path)).digest("hex");
}

/** A number in [0, 1) that depends only on the id and the seed. Same hash as the Python starter. */
export function splitUnit(id: string, seed: number): number {
  const digest = createHash("sha256").update(seed + ":" + id).digest();
  return Number(digest.readBigUInt64BE(0)) / 2 ** 64;
}

const byId = (a: Row, b: Row) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

/**
 * Split labeled rows into train / dev / test by a stable hash of each id.
 * Train holds few-shots, dev is where you iterate, test is read once. The
 * default 15 / 40 / 45 fractions follow the calibration recipe on aievals.co.
 *
 * A row's split depends only on its id and the seed, so labeling more rows
 * never moves an existing row from test into train or dev, and each split's
 * PASS:FAIL ratio matches the whole set in expectation. Split sizes are
 * approximate on small sets; the calibration run prints per-class counts.
 */
export function splitRows(rows: Row[], seed = 42, train = 0.15, dev = 0.4): [Row[], Row[], Row[]] {
  if (!(train > 0 && dev > 0 && train + dev < 1)) throw new Error("train and dev must be fractions with train + dev < 1");
  const out: [Row[], Row[], Row[]] = [[], [], []];
  for (const row of [...rows].sort(byId)) {
    const u = splitUnit(row.id, seed);
    out[u < train ? 0 : u < train + dev ? 1 : 2].push(row);
  }
  return out;
}

export function classCounts(rows: Row[]): Record<Label, number> {
  return {
    PASS: rows.filter((r) => r.label === "PASS").length,
    FAIL: rows.filter((r) => r.label === "FAIL").length,
  };
}
