"""Run Machine Learning lab demo scripts and capture output in out/<name>.txt (figures go to figs/).

Usage:
    python run_demos.py              run all demos
    python run_demos.py d10          run all demos matching prefix "d10"
    python run_demos.py d11_gmm      run a specific demo
"""
import glob
import os
import subprocess
import sys
import time


def main(argv=None):
    filters = [a.removesuffix(".py").lower() for a in (argv if argv is not None else sys.argv[1:])]
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(here, "out"), exist_ok=True)
    env = dict(os.environ, PYTHONPATH=here)

    all_paths = sorted(glob.glob(os.path.join(here, "demos", "d*.py")))
    if filters:
        paths = [
            p for p in all_paths
            if any(os.path.splitext(os.path.basename(p))[0].lower().startswith(f) for f in filters)
        ]
        if not paths:
            available = ", ".join(os.path.splitext(os.path.basename(p))[0] for p in all_paths)
            print(f"No demos matched {filters}. Available: {available}", file=sys.stderr)
            return 2
    else:
        paths = all_paths

    failed = 0
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        t0 = time.time()
        r = subprocess.run([sys.executable, path], cwd=here, env=env, capture_output=True, text=True)
        with open(os.path.join(here, "out", name + ".txt"), "w", encoding="utf-8") as f:
            f.write(r.stdout.rstrip() + "\n")
        status = "ok" if r.returncode == 0 else "FAILED"
        print(f"{name:24s} {status}  ({time.time() - t0:.1f}s)")
        if r.returncode:
            failed += 1
            if r.stderr:
                print(r.stderr)

    passed = len(paths) - failed
    print(f"\nDemos: {passed}/{len(paths)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
