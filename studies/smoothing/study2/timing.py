"""Runtime of the smoothers and of the selection rules per fit, one thread.

Input: none (seed 0, 20 simulated triangles with 59 and with 119 factors).
Output: milliseconds per fit on stdout (part C of the report). The numbers
depend on the machine. Runtime: about half a minute.
"""

import paths2

paths2.single_thread()

import time

import engine2 as E
import numpy as np
import patterns as Pt


def timeit(fn, n=20):
    t = time.perf_counter()
    for i in range(n):
        fn(i)
    return 1000 * (time.perf_counter() - t) / n


def measure(n_years: int) -> dict[str, float]:
    par = Pt.mack_params("liab15" if n_years == 15 else "liab30", n_years, 0.3)
    rng = np.random.default_rng(0)
    tris = [Pt.observed(Pt.simulate_mack(rng, par, n_years)) for _ in range(20)]
    raws = [E.raw_factors(t) for t in tris]
    spec = {"skip": 3}
    fams = [E.Family(r, spec) for r in raws]
    stab = [E.stabilised_sigma2(r, 3) for r in raws]
    return {
        "raw factors": timeit(lambda i: E.raw_factors(tris[i])),
        "scipy WH, fixed lamb": timeit(
            lambda i: E.whittaker_henderson(
                raws[i]["f"][3:], lamb=1.0, weights=raws[i]["volume"][3:]
            )
        ),
        "scipy WH, REML": timeit(lambda i: E.reml_scipy(raws[i], 3)),
        "eigen-decomposition (dense, for the grid rules)": timeit(
            lambda i: E.Family(raws[i], spec)
        ),
        "gcv on 41 values": timeit(lambda i: fams[i].lin.gcv()),
        "loo on 41 values": timeit(lambda i: fams[i].lin.loo()),
        "cp on 41 values": timeit(
            lambda i: fams[i].lin.cp((stab[i] / raws[i]["volume"])[fams[i].part])
        ),
        "reml on 129 values": timeit(lambda i: fams[i].lin.reml()),
        "link cv, 5 folds, 41 values": timeit(lambda i: E.link_cv(tris[i], spec, None)),
        "diagonal cv, 3 splits, 41 values": timeit(
            lambda i: E.diag_cv(tris[i], spec, None, 4)
        ),
        "isotonic": timeit(lambda i: E.smooth_isotonic(raws[i], 3)),
        "unimodal": timeit(lambda i: E.smooth_unimodal(raws[i], 3)),
        "convex (nnls)": timeit(lambda i: E.smooth_convex(raws[i], 3)),
        "pool16": timeit(lambda i: E.smooth_pool(raws[i], 3, 16)),
        "local linear 32": timeit(lambda i: E.smooth_pool(raws[i], 3, 32, True)),
    }


def main() -> None:
    args = paths2.parser(__doc__).parse_args()
    for n_years in (15,) if args.smoke else (15, 30):
        out = measure(n_years)
        print(
            f"\n{n_years} origin years, {4 * n_years - 1} factors: milliseconds per fit"
        )
        for k, v in out.items():
            print(f"  {k:48s} {v:8.3f}")


if __name__ == "__main__":
    main()
