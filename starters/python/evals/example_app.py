"""A stand-in for your app, so `generate` runs before you connect your own.

It answers refund questions for a fictional store, Brightside Goods, by
keyword. Point --app at your own function instead: anything that takes a query
and returns the answer.
"""
from __future__ import annotations

ANSWERS = [  # the first line with a matching word wins
    (("final sale",), "Final sale items can't be returned or exchanged."),
    (("opened", "electronics"), "Opened electronics can be returned within 30 days of delivery for store credit only."),
    (("broken", "damaged", "wrong"), "Sorry about that. We'll email a free return label, and refund the item and the original shipping."),
    (("how long", "where's my refund"), "Your refund goes to the original payment method within 5 to 7 business days after the return reaches our warehouse."),
    (("worn", "used it"), "Only unused items in their original packaging can be returned. A defect is covered by the 1-year warranty."),
    (("price match",), "I can only help with returns and refunds here."),
]
DEFAULT = "Unused items in their original packaging can be returned for a full refund within 30 days of delivery."


def answer(query: str) -> str:
    text = query.lower()
    return next((reply for words, reply in ANSWERS if any(word in text for word in words)), DEFAULT)
