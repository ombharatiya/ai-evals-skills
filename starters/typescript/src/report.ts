/**
 * The result of an eval run as Markdown, for a pull request comment or the job
 * summary. Text that comes from your data (ids, critiques) always goes inside
 * a code span, so it can't mention people, add links or break the table.
 */
export const RELEASE_GATES = "https://www.aievals.co/learn/production/release-gates";
/** How CI finds its earlier comment and updates it. */
export const MARKER = "<!-- ai-evals -->";
const MAX_ROWS = 20;

export interface ReportRow {
  id: string;
  must_pass: boolean;
  passed: boolean | null;
  check_failures: string[];
  critique: string | null;
  error: string | null;
}

export interface ReportSummary {
  verdict: string;
  judge: { model: string; effort: string | null; rubric_sha256: string } | null;
  dataset: { path: string; sha256: string };
  scored: number;
  pass_rate: number;
  pass_rate_ci: [number, number];
  must_pass_failures: string[];
  problems: string[];
  notes: string[];
  estimated_cost_usd: number;
  windows: { indifference: number; minor_regression: number };
  vs_baseline?: { n: number; baseline_rate: number; candidate_rate: number; delta: number; ci: [number, number]; band: string };
}

/** Text from the data as a one-line code span that is safe inside a table. */
export function code(text: unknown, limit = 200): string {
  let flat = String(text).trim().split(/\s+/).join(" ");
  const letters = Array.from(flat);
  if (letters.length > limit) flat = letters.slice(0, limit - 3).join("").trimEnd() + "...";
  return flat ? "`" + flat.replace(/`/g, "'").replace(/\|/g, "\\|") + "`" : "";
}

/** Why this row failed: the code checks, or what the judge said. */
const why = (row: Pick<ReportRow, "check_failures" | "critique" | "error">) => code(row.check_failures.join("; ") || row.critique || row.error || "");

export const signed = (x: number) => (x >= 0 ? "+" : "") + x.toFixed(3);
const points = (window: number) => Number((window * 100).toPrecision(6)) + "-point";

function verdictText(s: ReportSummary): string {
  if (s.must_pass_failures.length) return "A row of the regression set fails, and that blocks a release whatever the average says.";
  if (s.verdict === "invalid") return "The measurement can't be trusted, so it says nothing about the change yet. Fix the problems below and run again.";
  if (s.verdict === "baseline" && !s.judge) return "Code checks ran on every row, and no baseline was given to compare with.";
  if (s.verdict === "baseline") return "There is no baseline to compare with. Keep this run's `results.jsonl` as the baseline for the next one.";
  if (s.verdict === "ship" && s.vs_baseline!.ci[0] > 0) return "The new version is better: the whole interval is above zero.";
  const indifference = points(s.windows.indifference) + " indifference window.";
  const minor = points(s.windows.minor_regression) + " minor-regression window.";
  if (s.verdict === "ship") return "No change worth acting on: the whole interval is inside the " + indifference;
  if (s.verdict === "hold") {
    return "This run can't tell the change from no change: the interval contains zero and reaches past the " + indifference + " Someone should read the rows that changed and decide.";
  }
  if (s.verdict === "investigate") {
    return "The new version is worse, by less than the " + minor + " Read about 50 traces from the part that got worse, and ship only with a written reason.";
  }
  return "The new version is worse, by more than the " + minor;
}

function rowsTable(title: string, rows: Pick<ReportRow, "id" | "check_failures" | "critique" | "error">[]): string[] {
  const lines = ["<details open>", "<summary>" + title + ": " + rows.length + "</summary>", "", "| Id | Why |", "|---|---|"];
  lines.push(...rows.slice(0, MAX_ROWS).map((r) => "| " + code(r.id, 80) + " | " + why(r) + " |"));
  if (rows.length > MAX_ROWS) lines.push("| " + (rows.length - MAX_ROWS) + " more | in `results.jsonl` |");
  return [...lines, "", "</details>", ""];
}

/** The page of this GitHub Actions run, which has the eval-run artifact. */
export function runUrl(): string | null {
  const { GITHUB_SERVER_URL: server, GITHUB_REPOSITORY: repo, GITHUB_RUN_ID: id } = process.env;
  return server && repo && id ? server + "/" + repo + "/actions/runs/" + id : null;
}

export function markdown(s: ReportSummary, results: ReportRow[], baseline: Map<string, boolean> | null, url: string | null = null): string {
  const vs = s.vs_baseline;
  const lines = [
    MARKER,
    "### Evals" + (s.judge ? "" : ", code checks only") + ": " + s.verdict.toUpperCase(),
    "",
    "| Metric | Baseline | Candidate | Difference | 95% CI | N | Band |",
    "|---|---|---|---|---|---|---|",
  ];
  if (vs) {
    lines.push("| Pass-all rate | " + vs.baseline_rate.toFixed(3) + " | " + vs.candidate_rate.toFixed(3) + " | " + signed(vs.delta) + " | [" + signed(vs.ci[0]) + ", " + signed(vs.ci[1]) + "] | " + vs.n + " | " + vs.band + " |");
  } else if (s.scored) {
    lines.push("| Pass-all rate | | " + s.pass_rate.toFixed(3) + " | | [" + s.pass_rate_ci[0].toFixed(3) + ", " + s.pass_rate_ci[1].toFixed(3) + "] | " + s.scored + " | |");
  }
  const mustFail = new Set(s.must_pass_failures);
  const must = results.filter((r) => r.must_pass);
  if (must.length || mustFail.size) {
    // A regression row that is missing from this run counts as one that failed.
    const absent = s.must_pass_failures.filter((id) => !must.some((r) => r.id === id));
    const passed = must.filter((r) => r.passed).length;
    const total = must.length + absent.length;
    lines.push("| Regression set | | " + passed + "/" + total + " | | | " + total + " | " + (passed === total ? "ship" : "block") + " |");
  }
  lines.push("", "Verdict: **" + s.verdict.toUpperCase() + "**. " + verdictText(s), "");

  if (s.problems.length) {
    lines.push("Problems:");
    for (const problem of s.problems) {
      const at = problem.indexOf(": ");
      lines.push("- " + (at < 0 ? problem : problem.slice(0, at) + ": " + code(problem.slice(at + 2))));
    }
    lines.push("");
  }
  if (mustFail.size) {
    const missing = { check_failures: ["missing from this run"], critique: null, error: null };
    lines.push(...rowsTable("Regression set, fails", s.must_pass_failures.map((id) => ({ ...missing, id, ...results.find((r) => r.id === id) }))));
  }
  const failing = results.filter((r) => r.passed === false && !mustFail.has(r.id));
  if (!baseline) {
    if (failing.length) lines.push(...rowsTable("Fails", failing));
  } else {
    const worse = failing.filter((r) => baseline.get(r.id));
    const better = results.filter((r) => r.passed && baseline.get(r.id) === false).length;
    if (worse.length) lines.push(...rowsTable("Passed before, fails now", worse));
    if (better) lines.push("Failed before, passes now: " + better + ".", "");
  }
  if (s.verdict === "hold") lines.push(...s.notes.map((note) => "Note: " + note + "."), "");

  const who = s.judge
    ? "Judge: " + code(s.judge.model) + (s.judge.effort ? ", effort " + code(s.judge.effort) : "") + ", rubric `" + s.judge.rubric_sha256.slice(0, 8) + "`"
    : "No judge";
  lines.push(
    who + "; dataset " + code(s.dataset.path) + " @ `" + s.dataset.sha256.slice(0, 8) + "`; about $" + s.estimated_cost_usd.toFixed(2) + ". " +
      (url ? "[Every row is in the eval-run artifact](" + url + "). " : "") + "[How to read this](" + RELEASE_GATES + ")",
  );
  return lines.join("\n") + "\n";
}
