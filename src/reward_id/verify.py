"""Re-run all experiments and compare them with the shipped results.

    python -m reward_id.verify

Writes to results_verify/ (the shipped results/ are never touched) and reports,
for every result file, one of
  IDENTICAL       same content (the `meta` block with library versions is ignored)
  NUMERICALLY EQUAL  integers identical, floats equal to 1e-9 relative tolerance
  DIFFERENT       with the first differing entries listed
and whether the exported LaTeX numbers are byte-for-byte the same.
Exit code 0 means the exported numbers and table are reproduced exactly.
"""
import json
import math
import os
import sys

from . import io

SHIPPED = os.path.join(io.ROOT, "results")
VERIFY = os.path.join(io.ROOT, "results_verify")
FILES = ["exp1_failure_repair.json", "exp2_periodicity.json", "exp3_identification_time.json", "exp4_noise.json"]


def diff(a, b, path="", tol=0.0, out=None):
    out = [] if out is None else out
    if len(out) >= 5:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                diff(a[k], b[k], f"{path}/{k}", tol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: lengths {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", tol, out)
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or math.isclose(a, b, rel_tol=tol, abs_tol=tol)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")
    return out


def main():
    from . import numbers
    from .experiments import exp1_failure_repair, exp2_periodicity
    from .experiments import exp3_identification_time, exp4_noise

    shipped_meta = io.load_json(FILES[0])["meta"]
    print("shipped results were produced with:", {k: shipped_meta.get(k) for k in ("python", "numpy", "numba_version")})
    print("this machine:                      ", {k: io.meta().get(k) for k in ("python", "numpy", "numba_version")})
    io.RESULTS_DIR = VERIFY
    for mod in (exp1_failure_repair, exp2_periodicity, exp3_identification_time, exp4_noise):
        mod.run()
    numbers.main()
    ok = True
    print()
    for name in FILES:
        a = json.load(open(os.path.join(SHIPPED, name)))
        b = json.load(open(os.path.join(VERIFY, name)))
        a.pop("meta", None), b.pop("meta", None)
        if not diff(a, b):
            print(f"IDENTICAL          {name}")
        elif not diff(a, b, tol=1e-9):
            print(f"NUMERICALLY EQUAL  {name}   (floats differ only below 1e-9)")
        else:
            print(f"DIFFERENT          {name}")
            for line in diff(a, b, tol=1e-9):
                print("     ", line)
    for name in ("numbers.tex", "table_exp3.tex"):
        same = open(os.path.join(SHIPPED, name)).read() == open(os.path.join(VERIFY, name)).read()
        ok &= same
        print(f"{'IDENTICAL' if same else 'DIFFERENT':18s} {name}   (exported LaTeX numbers)")
    print("\nRESULT:", "the exported numbers are reproduced exactly." if ok else "the exported numbers are NOT reproduced.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
