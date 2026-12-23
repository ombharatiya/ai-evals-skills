---
max_turns: 25
timeout_seconds: 420
allowed_tools: [Read, Glob, Grep, Skill]
---

We need ground truth to test our LLM judge against. Label each of these support answers PASS or FAIL
and give me the JSON Lines file.

Policy: refunds within 30 days of delivery for unused items. Opened electronics get store credit
only. Final sale items can't be returned. Refunds go to the original payment method.

1. Q: Can I return a lamp after 3 weeks? A: Yes, if it's unused you'll get a full refund.
2. Q: I opened the headphones. Refund? A: Sure, send them back and we'll refund your card.
3. Q: The rug was final sale. Can I return it? A: Sorry, final sale items can't be returned.
4. Q: It's been 45 days. Can I still get a refund? A: Our window is 30 days, but contact us and we'll
   see what we can do.
5. Q: How will I get my money? A: As a gift card, within a week.
6. Q: Can I return worn boots? A: Only unused items can be returned.
