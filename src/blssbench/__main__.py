"""Score a submission.

    python -m blssbench stocks.csv [--boundary boundary.csv] [--model NAME]
"""
from __future__ import annotations

import argparse

import pandas as pd

from .score import score, to_markdown


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="blssbench")
    p.add_argument("stocks"); p.add_argument("--boundary"); p.add_argument("--model", default="submission")
    a = p.parse_args(argv)
    boundary = pd.read_csv(a.boundary) if a.boundary else None
    results = score(pd.read_csv(a.stocks), boundary)
    print(to_markdown(results, a.model))
    return 0 if bool(results["passed"].all()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
