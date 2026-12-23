import { existsSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { describe as group, expect, it } from "vitest";
import { runChecks } from "../src/checks.js";
import { loadJsonl } from "../src/data.js";
import { cli, data, tmp, writeLines } from "./helpers.js";

/** An app in a file of its own, next to a module it imports. */
function app(dir: string): (name: string) => string[] {
  writeFileSync(join(dir, "helper.ts"), "export const GREETING: string = 'Hi: ';\n");
  writeFileSync(join(dir, "my-app.ts"), `
import { GREETING } from "./helper.js";
export default (query: string) => GREETING + query;
export const answer = (query: string) => GREETING + query;
export const later = async (query: string) => query.toUpperCase();
export const rag = () => ({ response: "ok", context: ["p1"], tool_calls: ["search"], id: "ignored" });
export const withRow = (query: string, row: { plan: string }) => row.plan;
export const sometimes = (query: string) => { if (query === "b") throw new Error("no such\\norder"); return query; };
export const broken = () => undefined;
`);
  return (name) => ["--app", join(dir, "my-app.ts") + (name ? ":" + name : "")];
}

group("generate", () => {
  it("joins the answer to the input row", async () => {
    const dir = tmp();
    // An old answer and its label never carry over: the label was about that answer.
    const inputs = writeLines(join(dir, "in.jsonl"), [
      { id: "a", query: "x", must_pass: true, must_include: ["x"], response: "old", label: "FAIL", critique: "bad", tool_calls: ["t"] },
    ]);
    const named = join(dir, "deep", "named.jsonl");
    const byDefault = join(dir, "default.jsonl");
    const [one, two] = await Promise.all([
      cli("generate.ts", ["--inputs", inputs, ...app(dir)("answer"), "--out", named]),
      cli("generate.ts", ["--inputs", inputs, ...app(dir)(""), "--out", byDefault]),
    ]);
    expect([one.code, two.code]).toEqual([0, 0]);
    const expected = [{ id: "a", query: "x", must_pass: true, must_include: ["x"], response: "Hi: x" }];
    expect(loadJsonl(named)).toEqual(expected);
    expect(loadJsonl(byDefault)).toEqual(expected);
  }, 60_000);

  it("takes async apps, object answers and apps that want the whole row", async () => {
    const dir = tmp();
    const inputs = writeLines(join(dir, "in.jsonl"), [{ id: "a", query: "x", plan: "pro" }]);
    const names = ["later", "rag", "withRow"];
    const flags = app(dir);
    await Promise.all(names.map((name) => cli("generate.ts", ["--inputs", inputs, ...flags(name), "--out", join(dir, name)])));
    const [later, rag, withRow] = names.map((name) => loadJsonl(join(dir, name))[0]);
    expect(later!.response).toBe("X");
    expect(rag).toEqual({ id: "a", query: "x", plan: "pro", response: "ok", context: ["p1"], tool_calls: ["search"] });
    expect(withRow!.response).toBe("pro");
  }, 60_000);

  it("leaves a failing input out and fails the run", async () => {
    const dir = tmp();
    const inputs = writeLines(join(dir, "in.jsonl"), ["a", "b", "c"].map((id) => ({ id, query: id })));
    const flags = app(dir);
    const [some, none] = await Promise.all([
      cli("generate.ts", ["--inputs", inputs, ...flags("sometimes"), "--out", join(dir, "some.jsonl")]),
      cli("generate.ts", ["--inputs", inputs, ...flags("broken"), "--out", join(dir, "none.jsonl")]),
    ]);
    expect(some.code).toBe(1);
    expect(loadJsonl(join(dir, "some.jsonl")).map((r) => r.id)).toEqual(["a", "c"]);
    expect(some.stdout).toContain("2 of 3 inputs answered");
    expect(some.stderr).toContain('"b": Error: no such order');
    expect(none.code).toBe(1);
    expect(none.stderr).toContain("the app returned undefined");
    expect(existsSync(join(dir, "none.jsonl"))).toBe(false);
  }, 60_000);

  it("runs a command in any language, with the query as data", async () => {
    const dir = tmp();
    const script = join(dir, "bot.mjs");
    writeFileSync(script, `
let q = ""; for await (const chunk of process.stdin.setEncoding("utf8")) q += chunk;
if (q === "die") { console.error("no key"); process.exit(3); }
if (q === "slow") await new Promise((done) => setTimeout(done, 60_000));
console.log(q === "json" ? JSON.stringify({ response: q, context: "c" }) : q + "!");
`);
    const inputs = writeLines(join(dir, "in.jsonl"), [
      { id: "1", query: "café $(whoami)" }, { id: "2", query: "json" }, { id: "3", query: "die" }, { id: "4", query: "slow" },
    ]);
    const out = join(dir, "out.jsonl");
    const r = await cli("generate.ts", ["--inputs", inputs, "--cmd", `"${process.execPath}" "${script}"`, "--timeout", "5", "--out", out]);
    expect(r.code).toBe(1);
    expect(loadJsonl(out)).toEqual([
      { id: "1", query: "café $(whoami)", response: "café $(whoami)!" }, // the query is data, never part of the command
      { id: "2", query: "json", response: "json", context: "c" },
    ]);
    expect(r.stderr).toContain('"3": exit code 3: no key');
    expect(r.stderr).toContain('"4": no answer within 5 seconds');
  }, 60_000);

  it("explains a wrong --app or --inputs in one line", async () => {
    const dir = tmp();
    const one = writeLines(join(dir, "one.jsonl"), [{ id: "a", query: "x" }]);
    const two = writeLines(join(dir, "two.jsonl"), [{ id: "a", query: "y" }]);
    const out = ["--out", join(dir, "out.jsonl")];
    const example = ["--app", "src/example-app.ts:answer"];
    const cases: [string[], RegExp][] = [
      [["--inputs", one, "--app", "src/example-app.ts:nope", ...out], /doesn't export a function nope/],
      [["--inputs", one, "--app", "src/example-app.ts", ...out], /no default export/],
      [["--inputs", one, "--app", "missing.ts:answer", ...out], /no file .*missing\.ts/],
      [["--inputs", one, "--inputs", two, ...example, ...out], /in more than one file/],
      [["--inputs", one, ...example, "--out", one], /would replace one of the --inputs/],
      [["--inputs", one, ...out], /either --app or --cmd/],
      [["--input", one], /Unknown option '--input'/],
    ];
    const results = await Promise.all(cases.map(([args]) => cli("generate.ts", args)));
    results.forEach((r, i) => {
      expect(r.stderr).toMatch(cases[i]![1]);
      expect(r.stderr).not.toMatch(/\n\s+at /);
      expect(r.code).toBe(2);
    });
  }, 60_000);

  it("has an example app that passes its own checks", async () => {
    const out = join(tmp(), "out.jsonl");
    const files = ["inputs.example.jsonl", "regression.example.jsonl"].flatMap((name) => ["--inputs", data(name)]);
    const r = await cli("generate.ts", [...files, "--app", "src/example-app.ts:answer", "--out", out]);
    expect(r.code).toBe(0);
    const rows = loadJsonl(out);
    expect(rows.flatMap((row) => runChecks(row)).filter((c) => !c.passed)).toEqual([]);
    expect(rows.filter((row) => row.id.startsWith("reg-")).every((row) => row.must_pass)).toBe(true);
  }, 60_000);
});
