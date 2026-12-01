"""
Test-suite configuration: a time limit per test and a score report per assignment.
"""
import os
import signal
import sys

import pytest

sys.path.insert(0, os.path.dirname(__file__))          # make _helpers importable

WEIGHTS = {
    "m08": ("M08  When Models Meet Data", 15),
    "m09": ("M09  Linear Regression", 25),
    "m10": ("M10  Principal Component Analysis", 20),
    "m11": ("M11  Gaussian Mixture Models", 20),
    "m12": ("M12  Support Vector Machines", 20),
}
_results = {}


@pytest.fixture(autouse=True)
def time_limit():
    if not hasattr(signal, "SIGALRM"):
        yield
        return
    def handler(signum, frame):
        raise TimeoutError("test took longer than 60 s -- is there an infinite loop?")
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(60)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _assignment_of(nodeid):
    base = os.path.basename(nodeid.split("::")[0])
    for key in WEIGHTS:
        if base.startswith(f"test_{key}_"):
            return key
    return None


def pytest_runtest_logreport(report):
    key = _assignment_of(report.nodeid)
    if key is None:
        return
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        r = _results.setdefault(key, {"passed": 0, "failed": 0, "todo": 0})
        if report.passed:
            r["passed"] += 1
        elif "NotImplementedError" in str(report.longrepr):
            r["todo"] += 1
        else:
            r["failed"] += 1


def pytest_terminal_summary(terminalreporter):
    if not _results:
        return
    tr = terminalreporter
    tr.write_sep("=", "Machine-learning assignments: score report")
    tr.write_line(f"{'Assignment':38s}{'passed':>8s}{'failed':>8s}{'not done':>10s}{'points':>14s}")
    total = maximum = 0.0
    for key, (title, weight) in WEIGHTS.items():
        if key not in _results:
            continue
        r = _results[key]
        n = r["passed"] + r["failed"] + r["todo"]
        pts = weight * r["passed"] / n if n else 0.0
        total += pts
        maximum += weight
        tr.write_line(f"{title:38s}{r['passed']:>8d}{r['failed']:>8d}{r['todo']:>10d}{pts:>9.1f} / {weight:<3d}")
    tr.write_line("-" * 78)
    tr.write_line(f"{'TOTAL':38s}{'':26s}{total:>9.1f} / {maximum:<3.0f}")
    if maximum < 100:
        tr.write_line("(only some assignments were run; run plain `pytest` for the full score)")
