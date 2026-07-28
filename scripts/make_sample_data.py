#!/usr/bin/env python
"""Write a miniature stand-in for the raw dataset.

Used by CI so the pipeline smoke test runs without pulling the 2.5 GB
DVC-tracked data, and handy locally for exercising a stage quickly:

    uv run python scripts/make_sample_data.py --rows 800 --output /tmp/mini-raw
"""

from __future__ import annotations

import argparse
import logging

from home_credit.data.synthetic import write_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=800, help="Training applications to generate")
    parser.add_argument("--test-rows", type=int, default=200, help="Test applications to generate")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", default="data/raw", help="Directory to write the CSVs into")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = write_dataset(args.output, n_train=args.rows, n_test=args.test_rows, seed=args.seed)
    print(f"Sample dataset written to {path}")


if __name__ == "__main__":
    main()
