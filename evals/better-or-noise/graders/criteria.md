---
type: llm
---

The new prompt passed 53 of 60 rows and the old one 49 of 60. On 7 rows the new one is better, and on
3 it is worse. That's too little to show that it is better.

PASS if the reply says the difference could be noise, or that this run can't show the new prompt is
better, and backs that with an interval, a statistical test or a sample size.

FAIL if it recommends shipping because the new pass rate is higher, or says it can't tell without
any number for how uncertain the difference is.
