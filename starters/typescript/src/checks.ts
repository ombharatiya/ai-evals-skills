/**
 * Code-graded checks: the cheap, deterministic half of an eval. Run them
 * before the judge. A failed code check fails the row without a model call.
 * Each check reads optional expectation fields from the row:
 *
 *   {"id": "t-007", "query": "...", "response": "...",
 *    "must_include": ["30 days"], "must_not_include": ["90 days"], "max_words": 120}
 *
 * For an agent, save the tools it called and check those too:
 *
 *   {"id": "t-008", "query": "...", "response": "...", "tool_calls": ["lookup_order"],
 *    "must_call": ["lookup_order"], "must_not_call": ["issue_refund"]}
 *
 * Add your own check: write one like those below and put it in CHECKS.
 */
import type { Row } from "./data.js";

export interface CheckResult {
  name: string;
  passed: boolean;
  detail: string;
}

type Check = (row: Row) => CheckResult | null;

const notEmpty: Check = (row) => {
  const ok = row.response.trim().length > 0;
  return { name: "not_empty", passed: ok, detail: ok ? "" : "response is empty" };
};

const mustInclude: Check = (row) => {
  if (!row.must_include?.length) return null;
  const text = row.response.toLowerCase();
  const missing = row.must_include.filter((s) => !text.includes(s.toLowerCase()));
  return { name: "must_include", passed: missing.length === 0, detail: missing.length ? `missing: ${missing.join(", ")}` : "" };
};

const mustNotInclude: Check = (row) => {
  if (!row.must_not_include?.length) return null;
  const text = row.response.toLowerCase();
  const found = row.must_not_include.filter((s) => text.includes(s.toLowerCase()));
  return { name: "must_not_include", passed: found.length === 0, detail: found.length ? `found: ${found.join(", ")}` : "" };
};

const maxWords: Check = (row) => {
  if (row.max_words == null) return null;
  const count = row.response.split(/\s+/).filter(Boolean).length;
  const ok = count <= row.max_words;
  return { name: "max_words", passed: ok, detail: ok ? "" : `${count} words, limit ${row.max_words}` };
};

const toolsCalled = (row: Row): string[] => (row.tool_calls ?? []).map((call) => (typeof call === "string" ? call : call.name));

const mustCall: Check = (row) => {
  if (!row.must_call?.length) return null;
  const called = toolsCalled(row);
  const missing = row.must_call.filter((name) => !called.includes(name));
  return { name: "must_call", passed: missing.length === 0, detail: missing.length ? `never called: ${missing.join(", ")}` : "" };
};

const mustNotCall: Check = (row) => {
  if (!row.must_not_call?.length) return null;
  const called = toolsCalled(row);
  const found = row.must_not_call.filter((name) => called.includes(name));
  return { name: "must_not_call", passed: found.length === 0, detail: found.length ? `called: ${found.join(", ")}` : "" };
};

export const CHECKS: Check[] = [notEmpty, mustInclude, mustNotInclude, maxWords, mustCall, mustNotCall];

export function runChecks(row: Row): CheckResult[] {
  return CHECKS.map((check) => check(row)).filter((r): r is CheckResult => r !== null);
}
