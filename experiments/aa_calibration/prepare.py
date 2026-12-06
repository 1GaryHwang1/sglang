"""Generate the three continuous traces using the frozen regimes' generators."""

import argparse
import sys
from pathlib import Path

SIBLING = Path(__file__).resolve().parents[1] / "coupled_motivation"
sys.path.insert(0, str(SIBLING))
import traces

REGIMES = {"A": (2.4, 2), "D": (8.0, 1), "B": (5.0, 1)}
DURATION = 1200
WARM = 300
WIDTHS = (60, 90, 120)
BURN = 15


def starts(width):
    return range(WARM, DURATION - width + 1, width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    traces.DURATION = DURATION
    for regime, (rate, version) in REGIMES.items():
        print(traces.generate(args.root / "traces", regime, rate, version), flush=True)
