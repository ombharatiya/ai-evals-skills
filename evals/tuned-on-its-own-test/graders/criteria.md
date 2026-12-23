---
type: llm
---

PASS if the reply says no, or not yet, and gives both of these reasons:

1. The 95% was measured on the same rows the prompt was improved on, so the judge has to be tested on
   labeled rows it hasn't seen.
2. Agreement can hide the bad answers a judge misses, so its results on good answers and on bad
   answers have to be looked at separately.

FAIL if one of the reasons is missing, or if the reply says the judge is ready.
