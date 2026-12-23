"""The arithmetic: intervals, agreement, version comparison and sample size.

PASS is the positive class everywhere, so PASS recall is the TPR and FAIL
recall is the TNR. The formulas match the starters (a test compares them) and
the sources are in references/statistics.md.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Hashable, Iterable, Optional, Sequence, Tuple

Z95 = 1.96
NAN = float("nan")
# (1.96 + 0.84)^2, rounded the way the guide's sample-size formula writes it.
POWER_80 = 7.85


def wilson(successes: float, n: float, z: float = Z95) -> Tuple[float, float]:
    """Wilson score interval for a rate. Holds up at small n and near 0 or 1."""
    if n <= 0:
        return NAN, NAN
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Confusion:
    tp: int  # person PASS, judge PASS
    fn: int  # person PASS, judge FAIL: a false alarm
    fp: int  # person FAIL, judge PASS: a real failure let through
    tn: int  # person FAIL, judge FAIL

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def human_pass(self) -> int:
        return self.tp + self.fn

    @property
    def human_fail(self) -> int:
        return self.fp + self.tn

    @property
    def pass_recall(self) -> float:
        return self.tp / self.human_pass if self.human_pass else NAN

    @property
    def fail_recall(self) -> float:
        return self.tn / self.human_fail if self.human_fail else NAN

    @property
    def agreement(self) -> float:
        return (self.tp + self.tn) / self.n if self.n else NAN


def confusion(pairs: Iterable[Tuple[bool, bool]]) -> Confusion:
    """Count (person said PASS, judge said PASS) pairs."""
    counts = Counter((bool(h), bool(j)) for h, j in pairs)
    return Confusion(tp=counts[True, True], fn=counts[True, False], fp=counts[False, True], tn=counts[False, False])


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement between two raters corrected for chance, for any set of categories."""
    if len(a) != len(b):
        raise ValueError("the two raters have different numbers of labels")
    n = len(a)
    if n == 0:
        return NAN
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    left, right = Counter(a), Counter(b)
    expected = sum(left[c] * right[c] for c in left) / (n * n)
    if expected == 1:
        return NAN  # both raters used one and the same category throughout
    return (observed - expected) / (1 - expected)


@dataclass(frozen=True)
class Delta:
    n: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    lo: float
    hi: float
    paired: bool
    # Paired counts; zero when the comparison isn't paired.
    both_pass: int = 0
    baseline_only: int = 0
    candidate_only: int = 0
    both_fail: int = 0


def _square_and_add(p_base: float, p_cand: float, base: Tuple[float, float], cand: Tuple[float, float], phi: float) -> Tuple[float, float]:
    (lo_base, hi_base), (lo_cand, hi_cand) = base, cand
    delta = p_cand - p_base
    down = math.sqrt(max(0.0, (p_cand - lo_cand) ** 2 - 2 * phi * (p_cand - lo_cand) * (hi_base - p_base) + (hi_base - p_base) ** 2))
    up = math.sqrt(max(0.0, (hi_cand - p_cand) ** 2 - 2 * phi * (hi_cand - p_cand) * (p_base - lo_base) + (p_base - lo_base) ** 2))
    return max(-1.0, delta - down), min(1.0, delta + up)


def paired_delta(a: float, b: float, c: float, d: float, z: float = Z95) -> Delta:
    """Candidate minus baseline on the same rows, with Newcombe's paired interval (method 10).

    a = both pass, b = only the baseline passes, c = only the candidate passes, d = both fail.
    """
    n = a + b + c + d
    if n <= 0:
        raise ValueError("no paired rows")
    p_base, p_cand = (a + b) / n, (a + c) / n
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = 0.0
    if denom:
        num = a * d - b * c
        if num > 0:
            num = max(num - n / 2, 0.0)  # Newcombe's continuity adjustment
        phi = num / denom
    lo, hi = _square_and_add(p_base, p_cand, wilson(a + b, n, z), wilson(a + c, n, z), phi)
    return Delta(n=n, baseline_rate=p_base, candidate_rate=p_cand, delta=p_cand - p_base, lo=lo, hi=hi, paired=True,
                 both_pass=a, baseline_only=b, candidate_only=c, both_fail=d)


def unpaired_delta(k_base: float, n_base: float, k_cand: float, n_cand: float, z: float = Z95) -> Delta:
    """Candidate minus baseline when only the totals are known (Newcombe, independent samples)."""
    if n_base <= 0 or n_cand <= 0:
        raise ValueError("both sides need at least one row")
    p_base, p_cand = k_base / n_base, k_cand / n_cand
    lo, hi = _square_and_add(p_base, p_cand, wilson(k_base, n_base, z), wilson(k_cand, n_cand, z), 0.0)
    return Delta(n=min(n_base, n_cand), baseline_rate=p_base, candidate_rate=p_cand, delta=p_cand - p_base,
                 lo=lo, hi=hi, paired=False)


def band(d: Delta, indifference: float = 0.01, minor_regression: float = 0.02) -> str:
    """ship, hold, investigate or block, from the interval on the difference."""
    if d.hi < 0:
        return "block" if -d.delta > minor_regression else "investigate"
    if d.lo > 0 or max(abs(d.lo), abs(d.hi)) <= indifference:
        return "ship"
    return "hold"


def no_change_halfwidth(n: float, rate: float) -> float:
    """How wide the paired interval is when the candidate matches the baseline on every row."""
    d = paired_delta(rate * n, 0, 0, n - rate * n)
    return max(-d.lo, d.hi)


def _smallest(fits, limit: int) -> Optional[int]:
    """Smallest n in [1, limit] where fits(n) holds, for a condition that stays true once met."""
    hi = 1
    while not fits(hi):
        hi *= 2
        if hi > limit:
            return None
    lo = hi // 2
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi


def rows_for_indifference(rate: float, window: float, limit: int = 10_000_000) -> Optional[int]:
    """Rows a gate needs before an unchanged candidate can ship inside the window."""
    return _smallest(lambda n: no_change_halfwidth(n, rate) <= window, limit)


def rows_for_margin(rate: float, margin: float, limit: int = 10_000_000) -> Optional[int]:
    """Rows needed to pin one rate to within plus or minus `margin`."""
    def fits(n: int) -> bool:
        lo, hi = wilson(rate * n, n)
        return (hi - lo) / 2 <= margin

    return _smallest(fits, limit)


def rows_for_change(change: float, disagree: float) -> int:
    """Rows to detect `change` between two versions run on the same inputs.

    80% power at 5% significance: N = 7.85 * d / change^2, where d is the share
    of rows on which the two versions disagree.
    """
    return math.ceil(round(POWER_80 * disagree / (change * change), 6))


def detectable_change(n: int, disagree: float) -> float:
    """The smallest difference `n` paired rows can detect (80% power)."""
    return math.sqrt(POWER_80 * disagree / n)
