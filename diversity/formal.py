"""Run all approved formal conditions and save their statistics and figures."""

import argparse
from pathlib import Path

from .experiment import run
from .plots import plot_results
from .sampling import formal_subsets
from .settings import FORMAL_REPEATS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/formal"))
    args = parser.parse_args()
    run(args.output, "formal", FORMAL_REPEATS, formal_subsets, plot_results)


if __name__ == "__main__":
    main()
