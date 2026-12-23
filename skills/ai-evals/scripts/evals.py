#!/usr/bin/env python3
"""Run the ai-evals tools: python3 evals.py --help

Python 3.9 or newer, no dependencies, nothing to install.
"""
import sys

if sys.version_info < (3, 9):
    sys.exit("ai-evals needs Python 3.9 or newer; this is " + sys.version.split()[0])

from ai_evals_cli.main import main

if __name__ == "__main__":
    sys.exit(main())
