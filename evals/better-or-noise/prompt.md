---
max_turns: 25
timeout_seconds: 420
allowed_tools: [Read, Glob, Grep, Skill, Bash]
---

I ran our old prompt and our new prompt on the same 60 questions. Each file has one row per question,
with whether the answer passed: `old.jsonl` and `new.jsonl`, in the `results` folder I shared with
you. The new one passes more. Can we ship it?
