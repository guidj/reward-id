"""Optional numba import.

The kernels are correct without numba; compiling them only makes them about 100x
faster, and the random numbers are drawn outside them, so results are identical
either way.
"""
try:
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - exercised only when numba is absent
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f
