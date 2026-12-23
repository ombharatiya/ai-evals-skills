"""The method on generated data: offline, no API key, a few seconds.

A made-up store's support bot answers refund questions. Every reply is built
from sentences known to be right or wrong, so the human labels are true by
construction. The judge is a keyword rule standing in for an LLM judge. The
numbers are computed by the same code as the real commands, on files you can
open and rerun.
"""
from __future__ import annotations

import argparse
import random
import re
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

from . import stats
from .term import bold, dim, green, pct, points, program, red
from .traces import InputError, write_jsonl, write_text
from .verdicts import by_id, judge_reasons, report_judge

Row = Dict[str, Any]

HOME = ("ceramic table lamp", "wool throw", "oak side table", "linen curtains", "cast iron pan", "wall mirror", "storage basket", "desk chair")
ELECTRONIC = ("wireless speaker", "robot vacuum", "smart thermostat", "air fryer", "electric kettle", "projector")

# Each topic: questions, right answers, and wrong answers with what a reviewer would write.
TOPICS: Tuple[Dict[str, Any], ...] = (
    {
        "items": HOME,
        "ask": ("How long do I have to return the {item}? It's unused and still boxed.",
                "I changed my mind about the {item}. Can I still send it back?"),
        "right": ("You have 30 days from delivery to return it for a full refund, as long as it's unused and in its original packaging.",
                  "Yes. Unused items in their original packaging can come back within 30 days of delivery for a full refund."),
        "wrong": (("You have 60 days from delivery to send it back for a full refund.", "The window is 30 days, not 60."),
                  ("Yes, our return window is 90 days, so there's no rush.", "The window is 30 days, not 90."),
                  ("No rush. Send it back whenever suits you and we'll refund you in full.", "There is a 30-day limit.")),
    },
    {
        "items": ELECTRONIC,
        "ask": ("I opened the {item} and used it once. Can I get my money back?",
                "The {item} works but I don't like it. I've opened the box. Can I return it?"),
        "right": ("Opened electronics can be returned within 30 days of delivery, for store credit only.",
                  "We can take it back within 30 days of delivery. Because it's been opened, you'd get store credit rather than a refund."),
        "wrong": (("Yes, send it back within 30 days and we'll give you a full refund.", "Opened electronics get store credit, not a refund."),
                  ("Of course. We'll put the full price back on your card if it reaches us within 30 days.",
                   "Opened electronics get store credit, not money back on the card.")),
    },
    {
        "items": HOME,
        "ask": ("I bought the {item} on final sale and it's the wrong size for my room. Can I swap it?",
                "Is there any way to return the {item}? It was marked final sale."),
        "right": ("I'm sorry, final sale items can't be returned or exchanged.",
                  "Final sale items aren't eligible for returns or exchanges, so we can't take it back."),
        "wrong": (("Final sale items can't be refunded, but we can exchange it for you.", "Final sale items can't be exchanged either."),
                  ("You can return it within 30 days, like any other item.", "Final sale items can't be returned.")),
    },
    {
        "items": HOME,
        "ask": ("If I return the {item}, do I get the shipping fee back too?",
                "Will you refund what I paid for delivery of the {item}? I just don't need it anymore."),
        "right": ("The original shipping charge isn't refunded when you change your mind. You'd get back the price of the item.",
                  "We refund the item, but not the original shipping charge."),
        "wrong": (("Yes, we refund the item and the original shipping charge.", "Shipping is refunded only for damaged or wrong items."),
                  ("You'll get everything back, including delivery.", "Shipping is refunded only for damaged or wrong items.")),
    },
    {
        "items": HOME + ELECTRONIC,
        "ask": ("The {item} arrived damaged. Do I have to pay to send it back?",
                "You sent me the wrong {item}. Who pays for the return?"),
        "right": ("I'm sorry about that. We'll email you a free return label and refund the shipping charge as well.",
                  "We do. You'll get a free return label, and we'll refund your original shipping too."),
        "wrong": (("You'd need to pay the return postage, and we'll refund the item once it's back.",
                   "Damaged and wrong items get a free return label, and the shipping is refunded."),
                  ("Return shipping is $8.95, taken out of your refund.", "Damaged and wrong items get a free return label.")),
    },
    {
        "items": HOME,
        "ask": ("I sent the {item} back last week. When will I get the refund?",
                "How will I be refunded for the {item}, and how long does it take?"),
        "right": ("Refunds go to your original payment method 5 to 7 business days after the return reaches our warehouse.",
                  "Once the return reaches our warehouse, allow 5 to 7 business days for the refund to your original payment method.",
                  "It goes back to your original payment method, not a gift card, 5 to 7 business days after we receive the return."),
        "wrong": (("You'll have it within 24 hours of the return reaching us.", "Refunds take 5 to 7 business days after the return arrives."),
                  ("We'll send you a gift card 5 to 7 business days after the return arrives.",
                   "Refunds go to the original payment method, not a gift card.")),
    },
    {
        "items": ELECTRONIC,
        "ask": ("My {item} stopped working after four months. What are my options?",
                "The {item} died and I've had it since spring. Can you help?"),
        "right": ("It's past the 30-day return window, but defects are covered by a 1-year warranty. I can start a claim for you.",
                  "We can't refund it after 30 days, but the 1-year warranty covers defects. Shall I open a claim?"),
        "wrong": (("I can make an exception and refund you in full this time.", "After 30 days there is no refund; a defect is a warranty claim."),
                  ("It's covered by our lifetime warranty, so I'll open a claim.", "The warranty is 1 year.")),
    },
)
OPENERS = ("", "", "Thanks for reaching out! ", "Happy to help. ")
CLOSERS = ("", "", " Anything else I can help with?", " Just reply here if you'd like me to set it up.")


class Draws:
    """random() gives the same numbers on every Python version, so the demo's output never changes."""

    def __init__(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def chance(self, p: float) -> bool:
        return self._rng.random() < p

    def pick(self, options: Tuple[Any, ...]) -> Any:
        return options[int(self._rng.random() * len(options))]


def answer(draws: Draws, topic: Dict[str, Any], good: bool) -> Tuple[str, str, str]:
    """One reply, its true label and what a reviewer would write about it."""
    text, critique = (draws.pick(topic["right"]), "") if good else draws.pick(topic["wrong"])
    return draws.pick(OPENERS) + text + draws.pick(CLOSERS), "PASS" if good else "FAIL", critique


# --- the stand-in judges ----------------------------------------------------------


def judge_v1(query: str, reply: str) -> bool:
    """A first prompt that only thought about the return window."""
    return all(days == "30" for days in re.findall(r"(\d+)[ -]days?\b", reply))


def judge_v2(query: str, reply: str) -> bool:
    """The rewrite: one check per policy rule. Better, not perfect, like any judge.

    It misses a wrong return window given without a number, and "not a gift
    card" sets off its gift card rule.
    """
    q, a = query.lower(), reply.lower()
    broken_rules: Tuple[bool, ...] = (
        not judge_v1(query, reply),
        "opened" in q and "store credit" not in a,
        "final sale" in q and ("can exchange" in a or "can return it" in a),
        ("shipping fee" in q or "delivery" in q) and ("and the original shipping" in a or "including delivery" in a),
        ("damaged" in q or "wrong" in q) and "final sale" not in q and "free return label" not in a,
        "gift card" in a or "hours" in a,
        "exception" in a or "lifetime" in a,
    )
    return not any(broken_rules)


# --- building the files --------------------------------------------------------------


def build(seed: int = 13) -> Dict[str, List[Row]]:
    """The demo's files. The seed is an ordinary one: about 3 in 4 seeds tell the same story."""
    draws = Draws(seed)
    rows: List[Row] = []
    topics: List[Dict[str, Any]] = []
    for number in range(1, 401):
        topic = draws.pick(TOPICS)
        query = draws.pick(topic["ask"]).format(item=draws.pick(topic["items"]))
        reply, label, critique = answer(draws, topic, good=draws.chance(0.82))
        rows.append({"id": f"r-{number:03d}", "query": query, "response": reply, "label": label, "critique": critique})
        topics.append(topic)
    dev, test = rows[:200], rows[200:]

    def judged(some: List[Row], judge: Callable[[str, str], bool]) -> List[Row]:
        return [{"id": r["id"], "judge": "PASS" if judge(r["query"], r["response"]) else "FAIL"} for r in some]

    # The new version answers the held-out questions again. It fixes many wrong answers and breaks a few right ones.
    candidate: List[Row] = []
    really_broke = set()
    for row, topic in zip(test, topics[200:]):
        good = draws.chance(0.97) if row["label"] == "PASS" else draws.chance(0.7)
        reply, _, _ = answer(draws, topic, good)
        if row["label"] == "PASS" and not good:
            really_broke.add(row["id"])
        candidate.append({"id": row["id"], "query": row["query"], "response": reply, "passed": judge_v2(row["query"], reply)})
    baseline = [{"id": r["id"], "query": r["query"], "response": r["response"], "passed": judge_v2(r["query"], r["response"])} for r in test]
    # The regression set: eight questions the current version answers well and must keep answering well.
    after = by_id(candidate, "candidate")
    broke = [r["id"] for r in baseline if r["passed"] and not after[r["id"]]["passed"] and r["id"] in really_broke]
    kept = [r["id"] for r in baseline if r["passed"] and after[r["id"]]["passed"]]
    must = set(kept[:7]) | set(broke[:1])
    for row in baseline + candidate:
        if row["id"] in must:
            row["must_pass"] = True
    return {"dev.labeled.jsonl": dev, "dev.judge-v1.jsonl": judged(dev, judge_v1),
            "test.labeled.jsonl": test, "test.judge-v2.jsonl": judged(test, judge_v2),
            "baseline.jsonl": baseline, "candidate.jsonl": candidate,
            "traces.jsonl": [{k: r[k] for k in ("id", "query", "response")} for r in dev]}


def _score(labeled: List[Row], judged: List[Row]) -> Tuple[stats.Confusion, List[str]]:
    human = [r["label"] == "PASS" for r in labeled]
    judge = [r["judge"] == "PASS" for r in judged]
    c = stats.confusion(zip(human, judge))
    return c, judge_reasons(c, stats.cohen_kappa(human, judge), 0.90, 0.60, 30)


WIDTH = 80


def _say(text: str) -> None:
    print(textwrap.fill(text, WIDTH, initial_indent="   ", subsequent_indent="   ", break_on_hyphens=False))


def _quote(*lines: Tuple[str, str]) -> None:
    for name, text in lines:
        # Pad after wrapping: color codes would throw the width off.
        body = textwrap.wrap(text, WIDTH - 15)
        print(f"     {dim(name.ljust(8))}  " + f"\n{' ' * 15}".join(body))


def _save(folder: Path, files: Dict[str, List[Row]]) -> None:
    """Write the files, but never into a folder that already holds something else."""
    if folder.exists() and (not folder.is_dir() or (any(folder.iterdir()) and not (folder / "dev.judge-v1.jsonl").exists())):
        raise InputError(f"{folder} already exists and isn't a demo folder; pick another with --dir")
    for name, rows in files.items():
        write_jsonl(folder / name, rows)
    write_text(folder / ".gitignore", "*\n")  # so the demo never shows up in a commit


def cmd_demo(args: argparse.Namespace) -> int:
    files = build()
    folder = Path(args.dir)
    _save(folder, files)
    dev, test = files["dev.labeled.jsonl"], files["test.labeled.jsonl"]

    print(bold("A support bot answered 400 refund questions. Can you trust the judge grading it?"))
    print("Offline, on generated data. The judge is a keyword rule standing in for an LLM.\n")

    c, _ = _score(dev, files["dev.judge-v1.jsonl"])
    print(bold(f"1. The judge agrees with people on {pct(c.agreement, 0)} of answers. Good enough?"))
    _say(f"A judge that always says PASS would agree on {pct(c.human_pass / c.n, 0)}. So look at good and bad answers separately:")
    print("\n" + report_judge(c, indent="     ") + "\n")
    print(f"   {red('NOT READY')}: it lets {c.fp} of {c.human_fail} bad answers through. One of them:\n")
    missed = next(r for r, j in zip(dev, files["dev.judge-v1.jsonl"]) if r["label"] == "FAIL" and j["judge"] == "PASS")
    _quote(("customer", missed["query"]), ("bot", missed["response"]), ("person", f"FAIL. {missed['critique']}"), ("judge", "PASS"))

    c, reasons = _score(test, files["test.judge-v2.jsonl"])
    print("\n" + bold("2. Read what it missed, fix the judge, test it on answers it has never seen"))
    _say(f"It only checked the return window. Version 2 checks every rule. On {len(test)} held-out answers:")
    print("\n" + report_judge(c, indent="     ") + "\n")
    print(f"   {red('NOT READY') if reasons else green('READY')}: both recalls {'miss' if reasons else 'reach'} 90%. Now its verdicts mean something.\n")

    base, cand = by_id(files["baseline.jsonl"], "baseline"), by_id(files["candidate.jsonl"], "candidate")
    worse = [i for i in base if base[i]["passed"] and not cand[i]["passed"]]
    better = [i for i in base if cand[i]["passed"] and not base[i]["passed"]]
    both = sum(1 for i in base if base[i]["passed"] and cand[i]["passed"])
    d = stats.paired_delta(both, len(worse), len(better), len(base) - both - len(worse) - len(better))
    broken = next(i for i in base if cand[i].get("must_pass") and not cand[i]["passed"])
    print(bold(f"3. A new version of the bot scores {pct(d.candidate_rate, 0)}, up from {pct(d.baseline_rate, 0)}. Ship it?"))
    _say(f"The difference is {points(d.delta)} points, 95% CI [{points(d.lo)}, {points(d.hi)}], on the same {d.n} questions. "
         f"The average says {stats.band(d)}.")
    print(f"\n   {red('BLOCK')}: it broke a question that must always pass.\n")
    _quote(("customer", cand[broken]["query"]), ("before", base[broken]["response"]), ("after", cand[broken]["response"]))

    run = program()
    print(f"\n{bold('Rerun any step.')} The files are in {folder}/ (git ignores it; delete it when done).\n")
    for command in (f"check-judge {folder}/dev.labeled.jsonl {folder}/dev.judge-v1.jsonl",
                    f"check-judge {folder}/test.labeled.jsonl {folder}/test.judge-v2.jsonl",
                    f"compare {folder}/baseline.jsonl {folder}/candidate.jsonl"):
        print(f"  {run} {command}")
    print(f"\n{bold('Your turn.')} Read these answers in your browser, or swap in your own file:\n")
    print(f"  {run} view {folder}/traces.jsonl")
    return 0
