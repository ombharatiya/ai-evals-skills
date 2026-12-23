"""Terminal output: color when the terminal shows it, plain text everywhere else."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

REPO = "https://github.com/ombharatiya/ai-evals-skills"
UVX = f"uvx --from git+{REPO} ai-evals"


def _color() -> bool:
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb" or not sys.stdout.isatty():
        return False
    return os.name != "nt" or bool(os.environ.get("WT_SESSION"))


def _paint(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _color() else text


def bold(text: str) -> str:
    return _paint("1", text)


def dim(text: str) -> str:
    return _paint("2", text)


def red(text: str) -> str:
    return _paint("31;1", text)


def green(text: str) -> str:
    return _paint("32;1", text)


def yellow(text: str) -> str:
    return _paint("33;1", text)


def setup_streams() -> None:
    """Never crash on a character the terminal can't show (Windows code pages)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def one_line(text: str, width: int = 100) -> str:
    """Text from the user's data, safe to print: one line, no control characters."""
    flat = " ".join("".join(c if c.isprintable() else " " for c in str(text)).split())
    return flat if len(flat) <= width else flat[:width - 3].rstrip() + "..."


def on_path(name: str) -> bool:
    """Whether the user's next shell will find this program. uvx puts a throwaway environment first on PATH,
    with a `python` and an `ai-evals` that are gone once it exits."""
    folders = os.environ.get("PATH", "").split(os.pathsep)
    lasting = [f for f in folders if f and not re.search(r"(?:archive|builds|environments)-v\d|/\.cache/uv/|/uv/cache/", f.replace("\\", "/"))]
    return bool(lasting) and shutil.which(name, path=os.pathsep.join(lasting)) is not None


def program() -> str:
    """How to run this program again from the same shell, for the hints it prints."""
    script = Path(sys.argv[0])
    if script.name == "evals.py":
        python = "py" if os.name == "nt" else "python3"
        try:
            path = os.path.relpath(script)
        except ValueError:  # on Windows, a script on another drive has no relative path
            path = ".."
        path = str(script.resolve()) if path.startswith("..") else path
        return f'{python} "{path}"' if " " in path else f"{python} {path}"
    if on_path("ai-evals"):
        return "ai-evals"
    if script.name == "__main__.py":
        return "python3 -m ai_evals_cli"
    return UVX


def shell_arg(text: str) -> str:
    """One argument, quoted when it needs to be, for a command someone will copy."""
    return subprocess.list2cmdline([text]) if os.name == "nt" else shlex.quote(text)


def pct(x: float, digits: int = 1) -> str:
    return "n/a" if x != x else f"{100 * x:.{digits}f}%"


def points(x: float) -> str:
    return f"{100 * x:+.1f}"


def table(rows: List[List[str]], indent: str = "  ") -> str:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join((indent + "  ".join(cell.ljust(w) for cell, w in zip(r, widths))).rstrip() for r in rows)
