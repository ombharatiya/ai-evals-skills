"""The viewer: who gets in, what is saved, and what happens when someone else edits the same file."""
import contextlib
import http.client
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import unittest
from urllib.parse import urlsplit

from support import SCRIPTS, Case

from ai_evals_cli.main import build_parser
from ai_evals_cli.traces import load_traces
from ai_evals_cli.view import Review, Server, _wrap_up, git_ignores

TRACES = [{"id": f"t{i}", "query": f"question {i}", "response": f"answer {i}"} for i in range(1, 6)]
NONCE = re.compile(r'nonce="([^"]+)"')


def page(html):
    """The data the page was given."""
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1))


class Viewer(Case):
    def start(self, rows=TRACES, **options):
        if rows:
            self.write("traces.jsonl", rows)
        traces, _ = load_traces("traces.jsonl")
        review = Review("traces.jsonl", traces, **options)
        note = review.load()
        self.server = Server(0, traces, review, "traces.jsonl", note)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_address[1]
        self.path = urlsplit(self.server.url)._replace(scheme="", netloc="").geturl()
        return review

    def ask(self, method="GET", path=None, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, self.path if path is None else path, body=body, headers={k.replace("_", "-"): v for k, v in headers.items()})
        response = connection.getresponse()
        return response.status, response.read().decode("utf-8"), response

    def mark(self, status=200, **changes):
        body = json.dumps({k: {"label": v[0], "critique": v[1], "failure_mode": v[2] if len(v) > 2 else ""} for k, v in changes.items()})
        got, text, _ = self.ask("POST", body=body)
        self.assertEqual(got, status, text)
        return text


class WhoGetsIn(Viewer):
    def test_only_the_printed_link(self):
        self.start()
        self.assertEqual(self.ask()[0], 200)
        self.assertEqual(self.ask(path="/")[0], 403)
        self.assertEqual(self.ask(path="/?t=guess")[0], 403)
        self.assertEqual(self.ask("POST", path="/", body="{}")[0], 403)

    def test_not_another_site_in_the_same_browser(self):
        review = self.start()
        change = json.dumps({"t1": {"label": "PASS"}})
        self.assertEqual(self.ask("POST", body=change, Origin="https://evil.example")[0], 403)
        self.assertEqual(self.ask(Host="evil.example")[0], 403)  # a name that was made to point at this machine
        self.assertEqual(self.ask("POST", body=change, Origin=f"http://127.0.0.1:{self.port}")[0], 200)
        self.assertEqual(review.counts()["PASS"], 1)

    def test_listens_on_this_machine_only(self):
        self.start()
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_the_page_can_load_nothing_from_outside(self):
        self.start()
        _, html, response = self.ask()
        policy = re.search(r'Content-Security-Policy" content="([^"]+)"', html).group(1)
        self.assertIn("default-src 'none'", policy)
        self.assertIn(NONCE.search(html).group(1), policy)
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertNotRegex(html, r'(?:src|href)="https?://')

    def test_text_in_a_trace_cannot_run(self):
        attack = "</script><script>alert(1)</script><!--"
        self.start([{"id": attack, "query": attack, "response": attack}])
        _, html, _ = self.ask()
        self.assertNotIn("<script>alert", html)
        self.assertEqual(page(html)["traces"][0]["response"], attack)  # but the reader sees it as it was


class Labels(Viewer):
    def test_saved_next_to_the_traces(self):
        self.start()
        self.mark(t1=("PASS", ""), t2=("FAIL", "Says 90 days.", "wrong window"), t3=("UNSURE", "Ask Dana"))
        self.assertEqual(self.rows("traces.labeled.jsonl"), [
            {**TRACES[0], "label": "PASS", "critique": ""},
            {**TRACES[1], "label": "FAIL", "critique": "Says 90 days.", "failure_mode": "wrong window"}])
        self.assertEqual([r["id"] for r in self.rows("traces.unsure.jsonl")], ["t3"])
        self.mark(t1=("", ""))  # taken back
        self.assertEqual([r["id"] for r in self.rows("traces.labeled.jsonl")], ["t2"])

    def test_picked_up_again_next_time(self):
        self.start()
        self.mark(t2=("FAIL", "Says 90 days."))
        review = self.start(rows=None)
        self.assertEqual(review.notes["t2"]["critique"], "Says 90 days.")
        self.assertIn("Picked up 1 earlier label", page(self.ask()[1])["note"])

    def test_names_written_by_someone_else_survive_the_next_save(self):
        self.start()
        self.mark(t1=("PASS", ""), t2=("FAIL", "Says 90 days."))
        rows = self.rows("traces.labeled.jsonl")
        rows[1]["failure_mode"] = "wrong window"
        self.write("traces.labeled.jsonl", rows)
        self.mark(t3=("PASS", ""))  # the page wasn't reloaded, so it knows nothing of the new name
        saved = {r["id"]: r for r in self.rows("traces.labeled.jsonl")}
        self.assertEqual((sorted(saved), saved["t2"]["failure_mode"]), (["t1", "t2", "t3"], "wrong window"))
        self.assertEqual(page(self.ask()[1])["notes"]["t2"]["failure_mode"], "wrong window")

    def test_a_file_someone_broke_is_left_alone(self):
        self.start()
        self.mark(t1=("PASS", ""))
        broken = self.write("traces.labeled.jsonl", '{"id": "t1", "label"').read_bytes()
        self.assertIn("not valid JSON", self.mark(status=400, t2=("PASS", "")))
        status, text, _ = self.ask()
        self.assertEqual(status, 500)
        self.assertIn("Fix that file, then reload", text)
        self.assertEqual((self.folder / "traces.labeled.jsonl").read_bytes(), broken)

    def test_labels_for_traces_no_longer_in_the_file_are_kept(self):
        self.write("traces.labeled.jsonl", [{"id": "old", "query": "q", "response": "r", "label": "FAIL", "critique": "x"}])
        self.start()
        self.mark(t1=("PASS", ""))
        self.assertEqual([r["id"] for r in self.rows("traces.labeled.jsonl")], ["t1", "old"])

    def test_bad_requests_change_nothing(self):
        self.start()
        self.mark(t1=("PASS", ""))
        before = (self.folder / "traces.labeled.jsonl").read_bytes()
        for body in ("not json", "[1]", '{"nope": {"label": "PASS"}}', '{"t2": {"label": "MAYBE"}}', '{"t2": "PASS"}'):
            with self.subTest(body):
                self.assertEqual(self.ask("POST", body=body)[0], 400)
        self.assertEqual(self.ask("POST", body="{}", Content_Length="999999999")[0], 413)
        self.assertEqual((self.folder / "traces.labeled.jsonl").read_bytes(), before)

    def test_a_second_reader_starts_blank_and_saves_apart(self):
        self.start([{**t, "label": "PASS"} for t in TRACES], annotator="Anita B")
        data = page(self.ask()[1])
        self.assertEqual(data["notes"], {})
        self.assertNotIn("PASS", json.dumps(data["traces"][0]["evidence"] + data["traces"][0]["other"]))
        self.mark(t1=("FAIL", "no"))
        self.assertEqual(self.rows("traces.anita-b.labeled.jsonl")[0]["annotator"], "Anita B")

    def test_a_second_reader_never_starts_from_the_first_ones_labels(self):
        self.write("labeled.jsonl", [{**TRACES[0], "label": "PASS", "annotator": "Sam"}, {**TRACES[1], "label": "PASS"}, {**TRACES[2], "label": "PASS", "annotator": "Anita B"}])
        for name, carried in (("Anita B", {"t3"}), ("Lee", set()), ("", {"t1", "t2", "t3"})):
            with self.subTest(name):
                self.assertEqual(set(self.start(mode="tone", annotator=name, output="labeled.tone.jsonl").notes), carried)

    def test_a_draft_label_is_hidden_and_stays_a_draft_until_someone_decides(self):
        drafts = [{**TRACES[0], "label": "PASS", "critique": "Looks fine.", "provisional": True}, {**TRACES[1], "label": "FAIL", "provisional": True}]
        # Written by an assistant into the labeled file, or into the file being read.
        for name, rows in (("traces.labeled.jsonl", TRACES), ("traces.jsonl", [*drafts, *TRACES[2:]])):
            with self.subTest(name):
                for old in self.folder.glob("*.jsonl"):
                    old.unlink()
                if name == "traces.labeled.jsonl":
                    self.write(name, drafts)
                review = self.start(rows)
                data = page(self.ask()[1])
                self.assertEqual((data["notes"], review.counts()), ({}, {}))
                self.assertIn("2 draft labels (provisional) hidden", data["note"])
                self.assertEqual(data["traces"][0]["opinion"], [["draft label", "PASS"], ["draft critique", "Looks fine."]])
                self.assertNotIn("PASS", json.dumps([data["traces"][0][k] for k in ("evidence", "other")]))
                self.mark(t1=("FAIL", "Says 90 days."))
                saved = {r["id"]: r for r in self.rows("traces.labeled.jsonl")}
                self.assertEqual(saved.pop("t1"), {**TRACES[0], "label": "FAIL", "critique": "Says 90 days."})  # decided: no longer a draft
                # Nobody decided the other one: it's still a draft, in the file it came from.
                self.assertEqual(saved, {"t2": drafts[1]} if name == "traces.labeled.jsonl" else {})

    def test_labels_downloaded_after_the_viewer_stopped_are_picked_up(self):
        # What the page offers when it can't save: the question, the answer and the label, without the trace's other fields.
        full = {**TRACES[0], "context": "Policy: 30 days."}
        self.write("traces.labeled.jsonl", [{"id": "t1", "query": TRACES[0]["query"], "response": TRACES[0]["response"], "label": "FAIL", "critique": "Wrong window"}])
        review = self.start([full, *TRACES[1:]])
        self.assertEqual(review.counts(), {"FAIL": 1})
        self.mark(t2=("PASS", ""))
        saved = {r["id"]: r for r in self.rows("traces.labeled.jsonl")}
        self.assertEqual(saved["t1"], {**full, "label": "FAIL", "critique": "Wrong window"})  # whole again

    def test_a_verdict_is_hidden_whatever_its_field_is_called(self):
        self.start([{**TRACES[0], "tone": "PASS", "channel": "web"}, *TRACES[1:]])
        first = page(self.ask()[1])["traces"][0]
        self.assertEqual((first["opinion"], first["other"]), ([["tone", "PASS"]], [["channel", "web"]]))

    def test_one_failure_mode_starts_from_the_first_pass(self):
        self.write("traces.labeled.jsonl", [
            {**TRACES[0], "label": "PASS"}, {**TRACES[1], "label": "FAIL", "failure_mode": "Wrong window"}, {**TRACES[2], "label": "FAIL", "failure_mode": "tone"},
            {**TRACES[3], "label": "PASS", "provisional": True}])
        review = self.start(mode="wrong window")
        # A pass has no problem at all. A fail for another reason may or may not have this one: the reader decides. So does a draft.
        self.assertEqual({k: v["label"] for k, v in review.notes.items()}, {"t1": "PASS", "t2": "FAIL"})
        self.assertEqual(review.labeled.name, "traces.wrong-window.labeled.jsonl")

    def test_the_command_it_suggests_next_starts_from_these_labels(self):
        def open_with(argv):
            args = build_parser().parse_args(argv)
            traces, _ = load_traces(args.file, args.query_field, args.response_field, args.id_field)
            return Review(args.file, traces, args.mode or "", args.annotator or "", args.output or ""), args

        self.write("my runs/answers.jsonl", [{"key": f"t{i}", "ask": f"Q{i}?", "said": f"A{i}."} for i in range(40)])
        fields = ["--query-field", "ask", "--response-field", "said", "--id-field", "key"]
        for options, saved in (([], "my runs/answers.refund-policy.labeled.jsonl"), (["--annotator", "Sam"], "my runs/answers.refund-policy.sam.labeled.jsonl"),
                               (["-o", "data/labeled.jsonl"], "data/labeled.refund-policy.jsonl")):
            with self.subTest(options):
                review, args = open_with(["view", "my runs/answers.jsonl", *fields, *options])
                review.update({key: {"label": "FAIL", "failure_mode": "refund policy"} if i < 10 else {"label": "PASS"} for i, key in enumerate(review.traces)})
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    _wrap_up(review, args)
                command = "view " + out.getvalue().strip().splitlines()[-1].split(" view ", 1)[1]
                argv = shlex.split(command) if os.name != "nt" else [part.strip('"') for part in shlex.split(command, posix=False)]
                again, _ = open_with(argv)
                self.assertIn("40 labels carried over", again.load())
                self.assertEqual(again.labeled.as_posix(), saved)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_warns_when_git_would_not_keep_the_labels(self):
        self.write("runs/answers.jsonl", TRACES)
        self.assertFalse(git_ignores(self.folder / "runs/answers.labeled.jsonl"))  # not a repo
        subprocess.run(["git", "init", "-q", str(self.folder)], check=True)
        self.write(".gitignore", "runs/\n")
        self.assertTrue(git_ignores(self.folder / "runs/answers.labeled.jsonl"))
        self.assertFalse(git_ignores(self.folder / "data/labeled.jsonl"))
        self.write("scratch/.gitignore", "*\n")
        self.assertFalse(git_ignores(self.folder / "scratch/answers.labeled.jsonl"))  # a folder made to be thrown away

    def test_never_writes_over_the_file_it_reads(self):
        path = self.write("done.labeled.jsonl", [{**TRACES[0], "label": "PASS"}])
        traces, _ = load_traces("done.labeled.jsonl")
        self.assertEqual(Review(str(path), traces).labeled.name, "done.relabeled.jsonl")
        self.assertIn("overwrite", self.cli("view", "done.labeled.jsonl", "-o", "done.labeled.jsonl", "--no-open", code=2).err)


class OnePage(Viewer):
    def test_html_is_one_file_that_connects_to_nothing(self):
        self.write("traces.jsonl", TRACES)
        out = self.cli("view", "traces.jsonl", "--html", "review.html").out
        html = (self.folder / "review.html").read_text(encoding="utf-8")
        self.assertIn("connect-src 'none'", html)
        self.assertEqual(len(page(html)["rows"]), 5)
        self.assertIn("traces.labeled.jsonl", out)

    def test_a_judge_file_shows_as_the_judges_opinion(self):
        self.write("traces.jsonl", TRACES)
        self.write("judge.jsonl", [{"id": "t1", "label": "FAIL", "critique": "off topic"}])
        self.cli("view", "traces.jsonl", "--verdicts", "judge.jsonl", "--html", "r.html")
        first = page((self.folder / "r.html").read_text(encoding="utf-8"))["traces"][0]
        self.assertEqual((first["judge"], sorted(k for k, _ in first["opinion"])), ("FAIL", ["judge_critique", "judge_label"]))
        self.write("other.jsonl", [{"id": "zzz", "label": "FAIL"}])
        self.assertIn("no row shares an id", self.cli("view", "traces.jsonl", "--verdicts", "other.jsonl", "--html", "r.html", code=2).err)

    @unittest.skipUnless(shutil.which("node"), "needs node to parse the page's script")
    def test_the_script_parses(self):
        html = (SCRIPTS / "ai_evals_cli" / "viewer.html").read_text(encoding="utf-8")
        script = html.split('<script nonce="__NONCE__">')[1].split("</script>")[0]
        done = subprocess.run(["node", "--check", str(self.write("page.js", script))], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
