"""Judge options and error messages shared by calibrate and run_eval."""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Callable

from .judge import DEFAULT_EFFORT, DEFAULT_MODEL, JudgeConfig, SetupError, anthropic
from .openai_compatible import clean_base_url
from .runner import Budget


def add_judge_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("judge")
    g.add_argument("--model", default=None, help="judge model (default: $JUDGE_MODEL or claude-opus-5-5)")
    g.add_argument("--effort", default=None, help="judge effort (default: $JUDGE_EFFORT or medium; with --base-url, not sent unless set)")
    g.add_argument("--base-url", default=None, metavar="URL",
                   help="use a model on an OpenAI-compatible server instead of Claude, such as "
                        "https://api.openai.com/v1 or http://localhost:11434/v1 (default: $JUDGE_BASE_URL). "
                        "The key comes from JUDGE_API_KEY")
    g.add_argument("--price", default=None, metavar="IN,OUT",
                   help="USD per million input and output tokens, for a model evals/judge.py has no price for "
                        "(default: $JUDGE_PRICE). Needed with EVAL_BUDGET_USD")


def _price(raw: str | None) -> tuple[float, float] | None:
    if not raw or not raw.strip():
        return None
    try:
        price_in, price_out = (float(part) for part in raw.split(","))
    except ValueError:
        price_in = price_out = -1.0
    if not (math.isfinite(price_in) and math.isfinite(price_out) and price_in >= 0 and price_out >= 0):
        raise ValueError(f"--price takes two numbers, USD per million input and output tokens, like 0.25,2; got {raw!r}")
    return price_in, price_out


def judge_config(args: argparse.Namespace, rubric: str) -> JudgeConfig:
    """The judge the flags and the environment ask for. Raises ValueError on a bad one."""
    price = _price(args.price or os.environ.get("JUDGE_PRICE"))
    base_url = args.base_url or os.environ.get("JUDGE_BASE_URL")
    if not base_url:
        return JudgeConfig(rubric=rubric, model=args.model or DEFAULT_MODEL, effort=args.effort or DEFAULT_EFFORT, price=price)
    model = args.model or os.environ.get("JUDGE_MODEL")
    if not model:
        raise ValueError("--base-url needs a model on that server: pass --model or set JUDGE_MODEL")
    return JudgeConfig(rubric=rubric, model=model, effort=args.effort or os.environ.get("JUDGE_EFFORT") or None,
                       base_url=clean_base_url(base_url), price=price)


def check_budget(budget: Budget, config: JudgeConfig) -> None:
    """A cap can't be kept without a price, so say so instead of running uncapped."""
    if budget.limit_usd is not None and not config.price_known:
        raise ValueError(f"EVAL_BUDGET_USD is set but there's no price for {config.model}. "
                         "Pass --price IN,OUT in USD per million tokens (0,0 for a model you host).")


def setup_problem(exc: Exception) -> str | None:
    """What to print for an error that would fail every row. None means a real bug: let it surface."""
    if isinstance(exc, SetupError):
        return f"Can't run the judge: {exc}"
    if anthropic is None:
        return None
    # A wrong key or model raises an API error. A missing key raises a TypeError in
    # the SDK, matched by its message so real TypeErrors still surface.
    if isinstance(exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                        anthropic.NotFoundError, anthropic.BadRequestError)) or (
            isinstance(exc, TypeError) and "authentication" in str(exc).lower()):
        return (f"Can't run the judge: {exc}\n"
                "Set ANTHROPIC_API_KEY (or run `ant auth login`) and check --model. "
                "To judge with another provider's model, see --base-url.")
    return None


def run(main: Callable[[], int]) -> None:
    """Exit with main()'s code, and without a traceback on Ctrl+C."""
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped before the run finished. Nothing was saved.", file=sys.stderr)
        sys.exit(130)
