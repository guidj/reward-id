"""Run the tests, the four experiments, and regenerate the figures and paper numbers.

    python run_all.py            # full run (about three minutes with numba)
    python run_all.py --quick    # ten times fewer repetitions, written to results_quick/
    python run_all.py --only exp2,exp3
"""
import argparse
import os
import time

import exp1_failure_repair
import exp2_periodicity
import exp3_identification_time
import exp4_noise
import idsim as ids

FULL = dict(exp1=5000, exp2=5000, exp3=5000, exp4=2000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="ten times fewer repetitions")
    ap.add_argument("--only", default="", help="comma-separated subset of: tests,exp1,exp2,exp3,exp4,figures,numbers")
    args = ap.parse_args()
    todo = set(filter(None, args.only.split(","))) or {"tests", "exp1", "exp2", "exp3", "exp4", "figures", "numbers"}
    runs = {k: (max(v // 10, 50) if args.quick else v) for k, v in FULL.items()}
    if args.quick:  # never overwrite the results the paper is built from
        ids.RESULTS_DIR = os.path.join(ids.HERE, "results_quick")
        ids.FIGURES_DIR = os.path.join(ids.HERE, "figures_quick")
    print(f"numba available: {ids.HAVE_NUMBA}; results -> {ids.RESULTS_DIR}")
    t0 = time.time()

    def stage(name, fn):
        if name in todo:
            t = time.time()
            fn()
            print(f"--- {name} done in {time.time() - t:.1f}s")

    def tests():
        import tests.test_claims as tc

        for t in tc.TESTS:
            t()
        print(f"{len(tc.TESTS)} claim tests passed")

    stage("tests", tests)
    stage("exp1", lambda: exp1_failure_repair.run(runs["exp1"]))
    stage("exp2", lambda: exp2_periodicity.run(runs["exp2"]))
    stage("exp3", lambda: exp3_identification_time.run(runs["exp3"]))
    stage("exp4", lambda: exp4_noise.run(runs["exp4"]))

    def figures():
        import make_figures

        make_figures.main()

    def numbers():
        import make_numbers

        make_numbers.main()

    stage("figures", figures)
    stage("numbers", numbers)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
