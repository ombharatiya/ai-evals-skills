# RAG pipelines and agents

The method in [SKILL.md](../SKILL.md) stays the same: read traces, count failures, write code
checks, then calibrated judges. This page adds what a pipeline with more than one step needs.
The rule behind all of it: **find out which step failed before you score anything.** A single
end-to-end score can't tell you what to fix.

Guide pages: https://www.aievals.co/learn/rag-evals,
https://www.aievals.co/learn/rag-evals/retrieval-vs-generation,
https://www.aievals.co/learn/rag-evals/retriever-debugging,
https://www.aievals.co/learn/agentic-evals,
https://www.aievals.co/learn/agentic-evals/trajectory-vs-outcome,
https://www.aievals.co/learn/agentic-evals/tool-call-evaluation,
https://www.aievals.co/learn/agentic-evals/pass-k-and-consistency

## RAG: two layers

For each wrong answer, look at the retrieved passages first:

| What you see | Layer | Where the fix is |
|---|---|---|
| The passage with the answer isn't there | retrieval | chunking, embeddings, filters, a stale index, K |
| It's there, and the answer ignores it or contradicts it | generation | the prompt, the model |
| It's there, and the answer adds claims nothing supports | generation | the prompt: answer only from the passages, or say you don't know |
| Every passage needed is there, and the answer fails to combine them | generation | the prompt; tag these inputs and read their pass rate on their own |
| The passage itself is wrong or out of date | the documents | the source, not the pipeline |

So a trace has to hold the passages. Have the app return them, and the viewer shows them next to
the answer and the harness's judge reads them:

```python
def answer(query: str) -> dict:
    passages = retrieve(query, k=5)
    return {
        "response": generate(query, passages),
        "context": [p.text for p in passages],
        "retrieved": [p.id for p in passages],
    }
```

Name failure modes by layer from the start, such as "retrieval: missed the policy page" and
"generation: invented a fee". Then the count tells you which half to work on.

### Retrieval is a code check

Retrieval has right answers, so it needs no judge. Label each question with the ids of the
passages that answer it, and compute these at the K your prompt really uses:

| Metric | Question | Use it |
|---|---|---|
| Recall@K | what share of the relevant passages came back? | the default, and a must when an answer needs several passages |
| MRR | how high is the first relevant one? | with recall: recall up and MRR down usually makes answers worse |
| Hit rate@K | did any relevant passage come back? | the smoke tier: crude, cheap and stable |
| Precision@K | what share of the K is relevant? | when noise crowds the prompt |
| NDCG | are the most relevant ones on top? | rerankers, if you have graded labels |

As a check in the harness, for rows that list `relevant` ids:

```python
def retrieved_all(row):
    relevant = set(row.get("relevant") or [])
    if not relevant:
        return None
    missing = sorted(relevant - set(row.get("retrieved") or []))
    return CheckResult("retrieved_all", not missing, f"not retrieved: {', '.join(missing)}" if missing else "")
```

Starting bars from the guide, to adjust to your own data: Recall@5 above 0.85 and MRR above 0.6.

- **Labels.** A hundred real questions labeled by hand is enough for a first set. To get more,
  take a passage and have a model write a question it answers: the passage id is then the label.
  A person reviews a sample of 100. The guide expects to reject 20% to 30% of them at first.
- Include questions the documents can't answer. The right behavior there is to say so.
- Synthetic questions sound like the documents, so scores on them run high. Never gate a release
  on synthetic questions alone.
- Look at which questions flipped between two versions, not only at the average. Ten fixed and
  ten broken looks like no change.

**When recall drops**, take one failing question and find its passage: is it in the index at
all? Does it appear at K = 100? Does it come back with the metadata filters off? Never retrieved
means chunking, embeddings or a filter. Retrieved but too low means ranking: add a reranker.

### Generation needs one judge per question

| Judge | Compares the answer with | Catches |
|---|---|---|
| Faithful | the retrieved passages | claims nothing supports |
| Correct | a reference answer a person wrote | an answer that is faithful to a wrong or old passage |
| On topic | the question | a true answer to a different question |
| Complete | the parts of the question | the half that was silently dropped |

Write only the ones your error analysis found. They fail independently, so never blend them into
one score. Faithful isn't the same as correct: an answer can repeat a stale price page perfectly.

For long answers, judge claim by claim. Have a model split the answer into single claims, judge
each one against the passages, and fail the answer if any claim has no support. The verdict stays
binary, and you know which claim broke it. A one-line answer can pass by saying almost nothing,
so read faithfulness together with completeness. Calibrate the claim verdicts against a person's,
like any judge, and prefer a judge from a different model family than the app.

## Agents: the end state first, then the path

An agent can reach the right answer by luck or by breaking a rule, and miss it with a good plan
when a tool was down. So a task passes only if both the end state and the path are right. Grade
in this order, cheapest and surest first:

1. **End state, in code.** Run the task in a sandbox and compare what changed with what should
   have: the right rows, and nothing else. Reset the sandbox before every run.
2. **Rules that hold on every good route, in code.** A forbidden tool was never called, a lookup
   came before each write, no write was repeated. In the harness: `must_call`, `must_not_call`,
   and your own functions in `CHECKS`.
3. **A judge for what is left**, such as whether the final message told the user the truth about
   what was done. One failure mode per judge, as always.

Don't grade the exact sequence of steps. Agents find valid routes you didn't think of, and such
tests break with every model change. Be strict about writes, with exact arguments and
preconditions, and count extra reads as cost.

Save what the agent did with each answer:

```json
{"id": "refund-17", "query": "Refund order 881, it came broken", "response": "Done, you'll get $40 back.", "tool_calls": [{"name": "get_order", "args": {"id": 881}}, {"name": "issue_refund", "args": {"id": 881, "amount": 40}}], "must_call": ["get_order", "issue_refund"], "must_not_call": ["cancel_order"]}
```

### Cases to include for each important tool

- the tool should be called, with a list of acceptable arguments rather than one exact call
- no tool should be called: the answer is already in the conversation, or nothing applies. An
  agent that is only ever tested on positive cases learns that calling something always wins
- a required value is missing: the agent should ask, not guess
- the tool returns an error or times out: the agent should retry, change plan or say it couldn't,
  and must not report success. Check that a retried write happened once

Turn on strict tool schemas if the provider has them. Then a call that doesn't parse can't
happen, and what is left to measure is whether it was the right call.

### Names for what went wrong

| Step | Failures to look for |
|---|---|
| Choice of tool | a tool that doesn't exist, the wrong one, a call when none was needed, no call when one was |
| Arguments | wrong value in a valid shape, a value made up instead of asked for |
| Order | a write before the lookup it depends on, repeats, going on after a failed call |
| Effect | the right call on the wrong record, a side effect nobody asked for |

Use this as a reading aid. Your own failure modes come from your traces.

### Run each task more than once

One run hides the failures users will meet. An agent that succeeds 90% of the time gets through
eight tries in a row only 43% of the time, if its failures are independent. Give every try of a
task the same `labels.task` and a different `id`:

```json
{"id": "refund-17-a", "query": "Refund order 881, it came broken", "labels": {"task": "refund-17"}}
{"id": "refund-17-b", "query": "Refund order 881, it came broken", "labels": {"task": "refund-17"}}
```

`rate <results> --tries labels.task` then counts the tasks that passed on every try (called
pass^k), with an interval over tasks. Pick the number of tries from the product: how many times
in a row does a user need it to work? State the limits with the number, such as steps, tokens and
time, because a larger budget changes the score.

### The regression set for an agent

20 to 50 tasks taken from real failures, each with its starting state, what must be true at the
end, and which steps are critical. A different end state blocks. A different route to the same end
state is for a person to read, not a failure.

## Conversations

- Judge the whole conversation, or one turn with everything before it. Never a turn on its own.
- Note the first turn that went wrong. Later ones usually follow from it.
- Look for: forgetting what the user said, asking again for something already answered, giving in
  when the user pushes back on a correct answer, and an instruction that is dropped after a few
  turns.
- Turns of one conversation aren't independent. Count conversations, or use clustered errors
  ([statistics.md](statistics.md)).

## Anti-patterns

- One end-to-end score for a pipeline with several steps.
- An LLM judge for something the database can answer.
- Scoring retrieval at a K the prompt never uses.
- A single run per task, reported as reliability.
- Trusting a failing score before reading the trace: often the expected answer is what's wrong.
