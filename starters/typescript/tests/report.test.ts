import { describe as group, expect, it } from "vitest";
import { code, markdown, type ReportRow, type ReportSummary } from "../src/report.js";

const REPORT = `<!-- ai-evals -->
### Evals: BLOCK

| Metric | Baseline | Candidate | Difference | 95% CI | N | Band |
|---|---|---|---|---|---|---|
| Pass-all rate | 1.000 | 0.750 | -0.250 | [-0.699, +0.274] | 4 | hold |
| Regression set | | 0/1 | | | 1 | block |

Verdict: **BLOCK**. A row of the regression set fails, and that blocks a release whatever the average says.

Problems:
- 1 ids have no scored row in the baseline and weren't compared: \`x \\|@y\`

<details open>
<summary>Regression set, fails: 1</summary>

| Id | Why |
|---|---|
| \`m\` | \`must_include: missing: 30 days\` |

</details>

Judge: \`claude-opus-5-5\`, effort \`medium\`, rubric \`abcdef12\`; dataset \`o.jsonl\` @ \`99999999\`; about $0.12. [How to read this](https://www.aievals.co/learn/production/release-gates)
`;

const row = (id: string, passed = true, extra: Partial<ReportRow> = {}): ReportRow => ({ id, must_pass: false, passed, check_failures: [], critique: null, error: null, ...extra });
const vs = (extra: Partial<NonNullable<ReportSummary["vs_baseline"]>> = {}) => ({
  n: 4, baseline_rate: 1, candidate_rate: 0.75, delta: -0.25, ci: [-0.699, 0.274] as [number, number], band: "hold", ...extra,
});
const summary = (extra: Partial<ReportSummary> = {}): ReportSummary => ({
  verdict: "block", judge: { model: "claude-opus-5-5", effort: "medium", rubric_sha256: "abcdef1234" },
  pass_rate: 0.75, pass_rate_ci: [0.3, 0.95], scored: 4, must_pass_failures: [], problems: [], notes: [],
  dataset: { path: "o.jsonl", sha256: "9".repeat(64) }, estimated_cost_usd: 0.12, windows: { indifference: 0.01, minor_regression: 0.02 }, ...extra,
});

group("the pull request report", () => {
  it("matches the Python starter's", () => {
    const results = [row("a"), row("b"), row("c"), row("m", false, { must_pass: true, check_failures: ["must_include: missing: 30 days"] }), row("x |@y")];
    const s = summary({ vs_baseline: vs(), must_pass_failures: ["m"], problems: ["1 ids have no scored row in the baseline and weren't compared: x |@y"] });
    expect(markdown(s, results, new Map(["a", "b", "c", "m"].map((id) => [id, true])))).toBe(REPORT);
  });

  it("keeps text from the data in a code span", () => {
    expect(code("a `b` | c\n\n# @team")).toBe("`a 'b' \\| c # @team`");
    expect(code("x".repeat(300))).toBe("`" + "x".repeat(197) + "...`");
    expect(code("")).toBe("");
    const hostile = "`</details><script>x</script> @everyone [x](http://evil)";
    const text = markdown(summary({ verdict: "investigate", vs_baseline: vs({ ci: [-0.4, -0.1], band: "investigate" }) }), [row(hostile, false, { critique: hostile })], new Map([[hostile, true]]));
    const line = text.split("\n").find((l) => l.includes("script"))!;
    expect(line).toBe("| " + code(hostile, 80) + " | " + code(hostile) + " |");
    expect(line.split("`")).toHaveLength(5);
  });

  it("says what to do for each verdict", () => {
    const text = (verdict: string, ci: [number, number] = [0, 0]) => markdown(summary({ verdict, vs_baseline: vs({ ci, band: verdict }), notes: ["a note"] }), [], new Map());
    expect(text("ship", [0.01, 0.1])).toContain("whole interval is above zero");
    expect(text("ship", [-0.01, 0.01])).toContain("inside the 1-point indifference window");
    expect(text("hold")).toContain("can't tell the change from no change");
    expect(text("hold")).toContain("Note: a note.");
    expect(text("investigate")).toContain("written reason");
    expect(text("investigate")).not.toContain("a note");
    expect(text("block")).toContain("worse, by more than the 2-point");
    expect(text("invalid")).toContain("can't be trusted");
  });
});
