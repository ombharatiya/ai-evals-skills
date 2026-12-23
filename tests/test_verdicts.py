"""rate, compare, check-judge, kappa and size: the numbers, the exit codes, and what they refuse."""
import unittest

from support import Case, verdicts


class Rate(Case):
    def test_a_fraction(self):
        for form in (["34/40"], ["34", "of", "40"], ["34", "40"]):
            got = self.cli("rate", *form, "--json").json
            self.assertEqual((got["passes"], got["n"]), (34, 40))
            self.assertEqual([round(x, 3) for x in got["ci"]], [0.709, 0.929])
        self.assertIn("34 of 40 = 85.0%", self.cli("rate", "34/40").out)
        for wrong in ("41/40", "1/0"):
            self.assertIn("passes out of a total", self.cli("rate", wrong, code=2).err)

    def test_reads_verdicts_from_any_tool(self):
        rows = {"passed": [True, False, True], "label": ["PASS", "FAIL", "PASS"], "verdict": ["yes", "no", "yes"],
                "success": ["true", "false", "true"], "is_correct": [1, 0, 1], "judge": ["correct", "incorrect", "correct"]}
        for field, values in rows.items():
            with self.subTest(field):
                self.write("r.jsonl", [{"id": str(i), field: v} for i, v in enumerate(values)])
                got = self.cli("rate", "r.jsonl", "--json").json
                self.assertEqual((got["passes"], got["n"], got["field"]), (2, 3, field))

    def test_what_people_said_counts_before_what_a_judge_said(self):
        # A person read three judged answers, and disagreed with the judge.
        self.write("r.labeled.jsonl", [{"id": str(i), "judge": "PASS", "passed": True, "label": v} for i, v in enumerate(["FAIL", "FAIL", "PASS"])])
        run = self.cli("rate", "r.labeled.jsonl")
        self.assertIn("1 of 3", run.out)
        self.assertIn("The file also has verdicts in passed (3 of 3), judge (3 of 3). To read those: --field passed", run.out)
        self.assertNotIn("also has", self.cli("rate", "r.labeled.jsonl", "--field", "judge").out)  # they chose

    def test_draft_labels_are_called_drafts(self):
        rows = [{"id": str(i), "label": "PASS", "judge": "PASS", "provisional": i < 3} for i in range(5)]
        self.write("labels.jsonl", rows)
        self.assertIn("3 labels marked provisional: only a draft until a person confirms them.", self.cli("rate", "labels.jsonl").out)
        self.assertEqual(self.cli("rate", "labels.jsonl", "--json").json["provisional"], 3)
        self.assertNotIn("provisional", self.cli("rate", "labels.jsonl", "--field", "judge").out)  # that isn't the drafted column
        self.write("labels.jsonl", [{**r, "provisional": False} for r in rows])
        self.assertNotIn("provisional", self.cli("rate", "labels.jsonl").out)

    def test_an_answer_that_never_reached_the_judge_still_counts(self):
        # What the starters write: the first answer failed a code check, so no judge saw it.
        self.write("results.jsonl", [{"id": "1", "judged": False, "judge": None, "passed": False}, {"id": "2", "judged": True, "judge": "PASS", "passed": True}])
        got = self.cli("rate", "results.jsonl", "--json").json
        self.assertEqual((got["passes"], got["n"], got["field"]), (1, 2, "passed"))
        self.assertEqual(got["other_fields"], [{"field": "judge", "passes": 1, "n": 1}])

    def test_scores_need_a_bar(self):
        self.write("s.jsonl", [{"id": str(i), "score": v} for i, v in enumerate([1, 3, 4, 5])])
        self.assertIn("--pass-at", self.cli("rate", "s.jsonl", code=2).err)
        self.assertEqual(self.cli("rate", "s.jsonl", "--pass-at", 4, "--json").json["passes"], 2)

    def test_rows_without_a_verdict_are_counted_apart(self):
        self.write("r.jsonl", verdicts(3, 1) + [{"id": "x", "passed": None}])
        self.assertEqual(self.cli("rate", "r.jsonl", "--json").json["rows_without_verdict"], 1)
        self.assertIn("1 row had no verdict", self.cli("rate", "r.jsonl").out)

    def test_what_went_wrong_most_common_first(self):
        modes = ["tone", "wrong price", "wrong price", "", "wrong price"]
        self.write("l.jsonl", [{"id": str(i), "label": "FAIL", "failure_mode": m} for i, m in enumerate(modes)]
                   + [{"id": f"p{i}", "label": "PASS", "failure_mode": "ignored on a pass"} for i in range(5)])
        got = self.cli("rate", "l.jsonl", "--json").json["failure_modes"]
        self.assertEqual([(m["name"], m["rows"], m["share"]) for m in got], [("wrong price", 3, 0.3), ("tone", 1, 0.1), ("(no failure mode yet)", 1, 0.1)])

    def test_by_group_lowest_first(self):
        self.write("r.jsonl", verdicts(9, 1, labels={"feature": "refunds"}) + verdicts(1, 4, first=20, labels={"feature": "shipping"}))
        got = self.cli("rate", "r.jsonl", "--by", "labels.feature", "--json").json["by"]["groups"]
        self.assertEqual([(g["value"], g["passes"], g["n"]) for g in got], [("shipping", 1, 5), ("refunds", 9, 10)])
        self.assertIn("no field named 'nope'", self.cli("rate", "r.jsonl", "--by", "nope", code=2).err)

    def test_a_task_passes_only_if_every_try_does(self):
        tries = [("a", True), ("a", True), ("b", True), ("b", False), ("c", False), ("c", False)]
        self.write("t.jsonl", [{"id": str(i), "task": t, "passed": p} for i, (t, p) in enumerate(tries)])
        got = self.cli("rate", "t.jsonl", "--tries", "task", "--json").json
        self.assertEqual((got["tries"]["passed_every_try"], got["tries"]["tasks"], got["passes"], got["n"]), (1, 3, 3, 6))
        self.assertIn("1 of 3 tasks passed all 2 tries", self.cli("rate", "t.jsonl", "--tries", "task").out)
        self.write("once.jsonl", [{"id": str(i), "task": str(i), "passed": True} for i in range(3)])
        self.assertIn("appears once", self.cli("rate", "once.jsonl", "--tries", "task", code=2).err)


class Compare(Case):
    def pair(self, base, cand):
        self.write("a.jsonl", base)
        self.write("b.jsonl", cand)

    def test_pairs_rows_by_id_whatever_their_order(self):
        base, cand = verdicts(80, 20), verdicts(95, 5)
        self.pair(base, cand[::-1])
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["n"], got["paired"], got["verdict"], round(got["delta"], 4)), (100, True, "ship", 0.15))
        self.assertEqual((got["worse"], len(got["better"])), ([], 15))

    def test_gate_fails_on_a_real_drop_only(self):
        self.pair(verdicts(95, 5), verdicts(70, 30))
        self.assertIn("BLOCK", self.cli("compare", "a.jsonl", "b.jsonl", "--gate", code=1).out)
        self.cli("compare", "a.jsonl", "b.jsonl")  # without --gate it only reports
        self.pair(verdicts(90, 10), verdicts(89, 11))
        self.assertIn("HOLD", self.cli("compare", "a.jsonl", "b.jsonl", "--gate").out)

    def judged(self, passes, n=40, judge="aaa", **more):
        """Results the way the starters write them."""
        return [{"id": str(i), "judged": bool(judge), "judge": ("PASS" if i < passes else "FAIL") if judge else None, "judge_id": judge,
                 "passed": i < passes, **more} for i in range(n)]

    def test_versions_scored_by_different_judges_are_not_compared(self):
        self.pair(self.judged(20), self.judged(36, judge="bbb"))
        run = self.cli("compare", "a.jsonl", "b.jsonl", "--gate", code=1)
        self.assertIn("INVALID: different judges scored the two files (judge_id aaa and bbb)", run.out)
        self.assertNotIn("SHIP", run.out)
        self.pair(self.judged(20), self.judged(36, judge=None))
        run = self.cli("compare", "a.jsonl", "b.jsonl", "--gate", code=1)
        self.assertIn("INVALID: a judge scored the baseline, but the candidate only ran code checks", run.out)
        self.pair(self.judged(20, judge=None), self.judged(36, judge=None))
        self.assertIn("SHIP", self.cli("compare", "a.jsonl", "b.jsonl", "--gate").out)
        # A person's verdicts don't depend on which judge ran.
        self.pair(self.judged(20, label="PASS"), self.judged(36, judge="bbb", label="PASS"))
        self.assertNotIn("INVALID", self.cli("compare", "a.jsonl", "b.jsonl", "--field", "label").out)

    def test_a_broken_regression_row_blocks_whoever_judged_it(self):
        self.pair(self.judged(40), self.judged(39, judge="bbb", must_pass=True))
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["verdict"], got["must_pass_failures"]), ("block", ["39"]))
        self.assertIn("different judges", " ".join(got["problems"]))

    def test_compares_the_same_field_in_both_files(self):
        # The labels came with the dataset, so they are the same in both and say nothing about the change.
        self.pair([{**r, "label": "PASS"} for r in self.judged(36)], [{**r, "label": "PASS"} for r in self.judged(12)])
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["field"], got["verdict"]), ("passed", "block"))
        # An older file without `passed`: read `judge` in both, not one of each.
        self.pair([{"id": r["id"], "judge": r["judge"]} for r in self.judged(36)], self.judged(36))
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["field"], got["problems"]), ("judge", []))
        self.pair([{"id": r["id"], "verdict": r["judge"]} for r in self.judged(36)], self.judged(36))
        self.assertIn("'verdict' in the baseline and 'passed' in the candidate", self.cli("compare", "a.jsonl", "b.jsonl").out)

    def test_each_version_has_its_own_interval(self):
        self.pair(verdicts(49, 11), verdicts(53, 7))
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual([round(x, 3) for x in got["baseline_ci"] + got["candidate_ci"]], [0.701, 0.894, 0.778, 0.942])
        self.assertIn("49 of 60  81.7%  95% CI [70.1%, 89.4%]", self.cli("compare", "a.jsonl", "b.jsonl").out)

    def test_a_hold_says_what_the_rows_could_have_shown(self):
        cand = [{**r, "passed": i < 46 or i >= 53} for i, r in enumerate(verdicts(60, 0))]
        self.pair(verdicts(49, 11), cand)  # 3 worse and 7 better, so +6.7 points on 60 rows
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["band"], got["rows_that_differ"], round(got["smallest_change_shown"], 3), got["rows_for_this_change"]), ("hold", 10, 0.148, 295))
        out = " ".join(self.cli("compare", "a.jsonl", "b.jsonl").out.split())
        self.assertIn("60 rows can show a change of 14.8 points or more; one of 6.7 points needs about 295.", out)
        self.assertIn("These files hold no answers, so look the rows up by id.", out)
        self.pair(verdicts(36, 4), verdicts(36, 4))
        self.assertIn("Not one row changed, but 40 rows can't rule out a drop of 8.4 points.", self.cli("compare", "a.jsonl", "b.jsonl").out)
        self.pair(verdicts(4, 4), verdicts(6, 2))
        self.assertIn("8 rows are too few to show any change", " ".join(self.cli("compare", "a.jsonl", "b.jsonl").out.split()))
        self.pair(verdicts(80, 20), verdicts(95, 5))
        self.assertNotIn("rows_that_differ", self.cli("compare", "a.jsonl", "b.jsonl", "--json").json)

    def test_one_broken_must_pass_row_blocks_a_better_average(self):
        base, cand = verdicts(60, 40), verdicts(95, 5)
        base[0]["must_pass"] = cand[0]["must_pass"] = True
        cand[0]["passed"] = False
        self.pair(base, cand)
        got = self.cli("compare", "a.jsonl", "b.jsonl", "--gate", "--json", code=1).json
        self.assertEqual((got["band"], got["verdict"], got["must_pass_failures"]), ("ship", "block", ["r1"]))
        self.pair(base, cand[1:])  # a regression row that went missing counts as broken too
        self.assertEqual(self.cli("compare", "a.jsonl", "b.jsonl", "--json").json["must_pass_failures"], ["r1"])

    def test_says_when_rows_do_not_line_up(self):
        self.pair(verdicts(40, 0), verdicts(40, 0, first=11))
        self.assertIn("10 rows with a verdict only on the other side", " ".join(self.cli("compare", "a.jsonl", "b.jsonl", "--json").json["problems"]))
        self.pair(verdicts(40, 0), verdicts(40, 0, first=100))
        self.assertIn("share no ids", self.cli("compare", "a.jsonl", "b.jsonl", code=2).err)
        self.pair(verdicts(2, 0) + verdicts(1, 0), verdicts(2, 0))
        self.assertIn("appears twice", self.cli("compare", "a.jsonl", "b.jsonl", code=2).err)

    def test_totals_are_not_paired(self):
        got = self.cli("compare", "80/100", "95/100", "--json").json
        self.assertEqual((got["paired"], got["verdict"]), (False, "ship"))
        self.assertIn("not one of each", self.cli("compare", "80/100", "b.jsonl", code=2).err)


class CheckJudge(Case):
    def files(self, tp, fn, fp, tn):
        pairs = [("PASS", "PASS")] * tp + [("PASS", "FAIL")] * fn + [("FAIL", "PASS")] * fp + [("FAIL", "FAIL")] * tn
        self.write("labels.jsonl", [{"id": str(i), "response": f"answer {i}", "label": h} for i, (h, _) in enumerate(pairs)])
        self.write("judge.jsonl", [{"id": str(i), "judge": j} for i, (_, j) in enumerate(pairs)][::-1])

    def test_ready(self):
        self.files(95, 5, 2, 38)
        got = self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--gate", "--json").json
        self.assertEqual((got["pass_recall"], got["fail_recall"], got["ready"], got["reasons"]), (0.95, 0.95, True, []))
        self.assertIn("READY", self.cli("check-judge", "labels.jsonl", "judge.jsonl").out)

    def test_a_judge_that_always_says_pass_is_not_ready(self):
        self.files(90, 0, 30, 0)
        got = self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--gate", "--json", code=1).json
        self.assertEqual((got["agreement"], got["fail_recall"], got["ready"], len(got["bad_answers_passed"])), (0.75, 0.0, False, 30))
        out = self.cli("check-judge", "labels.jsonl", "judge.jsonl").out
        self.assertIn("NOT READY", out)
        self.assertIn("a judge that always says PASS would get 75.0%", out)

    def test_either_recall_alone_is_enough_to_say_no(self):
        for name, counts in (("FAIL", (95, 5, 8, 32)), ("PASS", (80, 20, 0, 60))):
            with self.subTest(name):
                self.files(*counts)
                got = self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--gate", "--json", code=1).json
                self.assertEqual((got["reasons"], got["kappa"] > 0.6), ([f"{name} recall is below 90%"], True))

    def test_too_few_labels_is_said(self):
        self.files(20, 0, 0, 4)
        reasons = " ".join(self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--json").json["reasons"])
        self.assertIn("only 4 human FAIL labels", reasons)

    def test_a_row_the_judge_skipped_keeps_it_from_ready(self):
        self.files(95, 5, 2, 38)
        self.write("judge.jsonl", self.rows("judge.jsonl")[1:] + [{"id": "139", "judge": "error"}])
        self.assertIn("gave no verdict on 1 labeled row", " ".join(self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--json").json["reasons"]))

    def test_both_columns_in_one_file(self):
        self.write("one.csv", "id,human,judge\n1,pass,pass\n2,fail,pass\n3,fail,fail\n")
        got = self.cli("check-judge", "one.csv", "--json").json
        self.assertEqual((got["n"], got["pass_recall"], got["fail_recall"]), (3, 1.0, 0.5))

    def test_labels_no_person_confirmed_cannot_make_a_judge_ready(self):
        self.files(40, 0, 0, 40)
        self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--gate")
        rows = self.rows("labels.jsonl")
        self.write("labels.jsonl", [{**r, "provisional": i < 3} for i, r in enumerate(rows)])
        got = self.cli("check-judge", "labels.jsonl", "judge.jsonl", "--gate", "--json", code=1).json
        self.assertEqual((got["ready"], len(got["reasons"])), (False, 1))
        self.assertIn("3 labels marked provisional", got["reasons"][0])


class KappaAndSize(Case):
    def test_two_people(self):
        self.write("a.jsonl", [{"id": str(i), "label": "PASS" if i < 25 else "FAIL"} for i in range(50)])
        self.write("b.jsonl", [{"id": str(i), "label": "PASS" if i < 20 or 25 <= i < 35 else "FAIL"} for i in range(50)])
        got = self.cli("kappa", "a.jsonl", "b.jsonl", "--json").json
        self.assertEqual((got["n"], round(got["kappa"], 6), got["agreement"], len(got["disagreements"])), (50, 0.4, 0.7, 15))

    def test_any_categories(self):
        self.write("a.jsonl", [{"id": "1", "mode": "tone"}, {"id": "2", "mode": "price"}, {"id": "3", "mode": "tone"}])
        self.write("b.jsonl", [{"id": "1", "mode": "tone"}, {"id": "2", "mode": "price"}, {"id": "3", "mode": "price"}])
        self.assertEqual(self.cli("kappa", "a.jsonl", "b.jsonl", "--field", "mode", "--json").json["n"], 3)

    def test_size_takes_points_in_any_form(self):
        sizes = [self.cli("size", "--change", c, "--json").json["rows_to_detect_change"] for c in ("5", "5%", "0.05")]
        self.assertEqual(sizes[0], sizes[1])
        self.assertEqual(sizes[0], sizes[2])
        self.assertIn({"disagree": 0.2, "rows": 628}, sizes[0])

    def test_what_the_rows_you_have_can_show(self):
        out = self.cli("size", "--have", 200).out
        self.assertIn("With 200 rows you can see:", out)
        self.assertNotIn("Rows you need", out)  # that's another question
        self.assertIn("8.9 points or more, if the two versions disagree on 20% of rows", out)
        got = self.cli("size", "--have", 200, "--disagree", "20%", "--json").json
        self.assertEqual([(s["disagree"], round(s["change"], 3)) for s in got["smallest_change_shown"]], [(0.2, 0.089)])
        # Versions that disagree on 10% of rows can't differ by 25 points, which is all that 12 rows could show.
        self.assertIsNone(self.cli("size", "--have", 12, "--disagree", "10%", "--json").json["smallest_change_shown"][0]["change"])
        self.assertIn("none, if the two versions disagree on 10% of rows", self.cli("size", "--have", 12, "--disagree", "10%").out)


if __name__ == "__main__":
    unittest.main()
