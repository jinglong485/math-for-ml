"""
Run the Machine Learning test suite and print your score.

Usage:
    python grade.py                  all ML assignments
    python grade.py m08              only Assignment M08
    python grade.py m09 -v           Assignment M09, with full failure messages
    python grade.py m10 m11 -x       M10 and M11, stopping at the first failure
    python grade.py -k pca -v        only tests matching "pca"
"""
import argparse
import glob
import os
import sys

import pytest

VALID_ASSIGNMENTS = ("m08", "m09", "m10", "m11", "m12")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run Machine Learning (Ch. 8-12) assignment tests and print your score.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "assignments",
        nargs="*",
        help=f"Optional assignment IDs to run ({', '.join(VALID_ASSIGNMENTS)}). Defaults to all.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show full failure tracebacks.")
    parser.add_argument("-x", "--exitfirst", action="store_true", help="Stop on the first failure.")
    parser.add_argument("-k", dest="keyword", default=None, help="Only run tests matching this pytest expression.")
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)

    selected = [a.lower() for a in args.assignments]
    unknown = [a for a in selected if a not in VALID_ASSIGNMENTS]
    if unknown:
        parser.error(
            f"Unknown assignment(s): {', '.join(unknown)}. "
            f"Valid choices: {', '.join(VALID_ASSIGNMENTS)}"
        )

    files = []
    for a in selected:
        files += sorted(glob.glob(os.path.join("tests", f"test_{a}_*.py")))

    options = ["--tb=short", "-q"] if args.verbose else ["--tb=no", "-q", "--no-header", "-rN"]
    if args.exitfirst:
        options.append("-x")
    if args.keyword:
        options += ["-k", args.keyword]

    return pytest.main(options + ["-p", "no:cacheprovider"] + (files or ["tests"]))


if __name__ == "__main__":
    sys.exit(main())
