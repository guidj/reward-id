"""Run the tests, the four experiments, and regenerate the figures and LaTeX numbers.

    python -m reward_id            # full run (about three minutes with numba)
    python -m reward_id --quick    # ten times fewer repetitions, written to results_quick/
    python -m reward_id --only exp2,exp3
"""
import argparse
import time

from . import io
from ._numba import HAVE_NUMBA

FULL = dict(exp1=5000, exp2=5000, exp3=5000, exp4=2000)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="ten times fewer repetitions")
    ap.add_argument("--only", default="", help="comma-separated subset of: tests,exp1,exp2,exp3,exp4,figures,numbers")
    args = ap.parse_args(argv)
    todo = set(filter(None, args.only.split(","))) or {"tests", "exp1", "exp2", "exp3", "exp4", "figures", "numbers"}
    runs = {k: (max(v // 10, 50) if args.quick else v) for k, v in FULL.items()}
    if args.quick:  # never overwrite the shipped results
        io.RESULTS_DIR = io.ROOT / "results_quick"
        io.FIGURES_DIR = io.ROOT / "figures_quick"
    print(f"numba available: {HAVE_NUMBA}; results -> {io.RESULTS_DIR}")
    t0 = time.time()

    def stage(name, fn):
        if name in todo:
            t = time.time()
            fn()
            print(f"--- {name} done in {time.time() - t:.1f}s")

    def tests():
        import importlib.util

        path = io.ROOT / "tests" / "test_claims.py"
        if not path.exists():
            raise SystemExit(f"the claim tests ship with the repository, not the package: {path} missing")
        spec = importlib.util.spec_from_file_location("test_claims", path)
        tc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tc)
        for t in tc.TESTS:
            t()
        print(f"{len(tc.TESTS)} claim tests passed")

    def experiments():
        from .experiments import exp1_failure_repair, exp2_periodicity
        from .experiments import exp3_identification_time, exp4_noise

        return dict(exp1=exp1_failure_repair, exp2=exp2_periodicity,
                    exp3=exp3_identification_time, exp4=exp4_noise)

    stage("tests", tests)
    mods = experiments()
    for name in ("exp1", "exp2", "exp3", "exp4"):
        stage(name, lambda name=name: mods[name].run(runs[name]))

    def figures():
        from . import figures

        figures.main()

    def numbers():
        from . import numbers

        numbers.main()

    stage("figures", figures)
    stage("numbers", numbers)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
