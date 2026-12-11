"""Run the 13 Pilot conditions and save the sample and score ledgers."""

import argparse
from pathlib import Path

from . import experiment
from .sampling import pilot_subsets
from .settings import PILOT_REPEATS


def run(output):
    experiment.run(output, "pilot", PILOT_REPEATS, pilot_subsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/pilot"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
