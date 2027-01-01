"""Check the release layout and split sizes without loading pickle files."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from milpbench_io import FAMILIES, assert_official_counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for family in FAMILIES:
        print(family, assert_official_counts(args.root, family))
