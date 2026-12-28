"""Can a user choose lamb with GridSearchCV and DiagonalSplit?

One simulated triangle (paid liability, 15 origin years, quarterly lags).
``GridSearchCV`` over ``smoother__lamb`` with
``DiagonalSplit(n_splits=3, test_size=4, origin_length=4)`` and the gamma
deviance must choose the same lamb as the diagonal cross-validation of the
engine (``engine2.diag_cv``), which the simulation uses.

Input: none (seed 3). Output: stdout (part D of the report).
Runtime: a few seconds; --smoke is accepted and changes nothing.
"""

import time

import engine2 as E
import numpy as np
import paths2
import patterns as Pt
import polars as pl
from sklearn.metrics import mean_gamma_deviance
from sklearn.model_selection import GridSearchCV

import reserving as rs


def main() -> None:
    paths2.parser(__doc__).parse_args()
    par = Pt.mack_params("liab15", 15, 0.3)
    tri = Pt.observed(Pt.simulate_mack(np.random.default_rng(3), par, 15))
    i, j = np.nonzero(np.isfinite(tri))
    X = pl.DataFrame({"origin": i.astype(np.int64), "dev": (j + 1).astype(np.int64)})
    y = pl.Series(tri[i, j])
    grid = [float(x) for x in E.SEL]
    est = rs.ChainLadder(
        origin_length=4, smoother=rs.WhittakerHenderson(lamb=1.0, start_dev=5)
    )
    cv = rs.DiagonalSplit(n_splits=3, test_size=4, origin_length=4)
    gs = GridSearchCV(
        est,
        {"smoother__lamb": grid},
        cv=cv,
        scoring=rs.make_scorer(mean_gamma_deviance, greater_is_better=False),
        refit=False,
    )
    t = time.perf_counter()
    gs.fit(X, y)
    print(
        f"GridSearchCV over {len(grid)} values, 3 splits:"
        f" {time.perf_counter() - t:.1f} s; best {gs.best_params_}"
    )
    mine = E.diag_cv(tri, {"skip": 3}, None, 4)
    print("engine diag_cv:", mine)
    sc = np.array(gs.cv_results_["mean_test_score"])
    print(
        "score at package best / at engine choice / worst:",
        sc.max(),
        sc[grid.index(mine)],
        sc.min(),
    )
    assert np.isclose(mine, gs.best_params_["smoother__lamb"])


if __name__ == "__main__":
    main()
