"""Backtests of study 2 on the triangles of R ChainLadder.

The triangle is cut back by 1, 2, ... whole origin periods (up to 6 cuts for
qpaid and qincurred with quarterly lags, up to 3 for the 22 yearly triangles).
Every cell observed after the cut is predicted from the latest cell before it,
with the factors of the main candidates of the simulation.

Leading factors left as estimated: 3 with quarterly lags (start at lag 5) and
1 with yearly lags; with --late 7 (start after two origin years) and 2.

Input: ../study1/data/<triangle>.csv of study 1's export_data.R.
Output: output/real_backtest.parquet or output/real_backtest_late.parquet,
one row per variant, cut and test cell; read by report_real.py.
Runtime: about a minute; --smoke: 5 triangles.
"""

from __future__ import annotations

import engine2 as E
import numpy as np
import paths2
import polars as pl

realdata = paths2.study1("realdata")
SMOKE = ("GenIns", "RAA", "MW2014", "qpaid", "qincurred")
LAMBS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def build_real(tri: np.ndarray, per: int, k: int) -> dict[str, np.ndarray]:
    """Factor vectors of the main candidates; k = leading factors left as estimated."""
    raw = E.raw_factors(tri)
    f = raw["f"]
    out = {"raw": f}
    stab = E.stabilised_sigma2(raw, k)
    for label, spec in (
        ("wh", {"skip": k}),
        ("wh_loglag", {"skip": k, "pen": "loglag"}),
        ("wh_s0", {"skip": 0}),
    ):
        fam = E.Family(raw, spec)
        rules = ("reml", "gcv", "cp_stab", "linkcv", "diagcv", "edf4", "edf8")
        if not fam.ok:
            for t in [f"{x:g}" for x in LAMBS] + list(rules):
                out[f"{label}|{t}"] = f
            continue
        lin = fam.lin
        for lam in LAMBS:
            out[f"{label}|{lam:g}"] = fam.at([lam])[0]
        chosen = {
            "reml": lin.reml(),
            "gcv": lin.gcv(),
            "cp_stab": lin.cp((stab / raw["volume"])[fam.part]),
            "linkcv": E.link_cv(tri, spec, None)[0],
            "diagcv": E.diag_cv(tri, spec, None, per),
            "edf4": lin.lamb_for_edf(4.0),
            "edf8": lin.lamb_for_edf(8.0),
        }
        for r, lam in chosen.items():
            out[f"{label}|{r}"] = fam.at([lam])[0] if np.isfinite(lam) else f
    out["scipy_reml|s0"] = E.reml_scipy(raw, 0)[0]
    out[f"scipy_reml|s{k}"] = (
        E.reml_scipy(raw, k)[0] if np.isfinite(f[k:]).sum() > 3 else f
    )
    n_part = np.isfinite(f).sum() - k
    if n_part >= 3:
        out["iso"] = E.smooth_isotonic(raw, k)
        out["unimodal"] = E.smooth_unimodal(raw, k)
        out["convex"] = E.smooth_convex(raw, k)
        for m in (4, 8, 16, 32):
            out[f"pool{m}"] = E.smooth_pool(raw, k, m)
        for m in (8, 16, 32):
            out[f"loclin{m}"] = E.smooth_pool(raw, k, m, local_linear=True)
    else:
        for nm in (
            "iso",
            "unimodal",
            "convex",
            "pool4",
            "pool8",
            "pool16",
            "pool32",
            "loclin8",
            "loclin16",
            "loclin32",
        ):
            out[nm] = f
    return out


def backtest(tri: np.ndarray, per: int, k: int, max_cuts: int) -> list[dict]:
    """One row per variant, cut and test cell (all cells observed after the cut)."""
    li_full = E.latest_index(tri)
    rows = []
    for s in range(1, max_cuts + 1):
        train = E.cut_back(tri, per * s)
        li = E.latest_index(train)
        if np.isfinite(E.raw_factors(train)["f"]).sum() < max(k + 4, 4):
            break
        with np.errstate(invalid="ignore", divide="ignore"):
            variants = build_real(train, per, k)
        for name, F in variants.items():
            ok = np.isfinite(F)
            L = np.concatenate(
                [
                    [0.0],
                    np.cumsum(
                        np.where(
                            ok,
                            np.log(np.clip(np.where(ok, F, 1.0), 1e-6, None)),
                            np.nan,
                        )
                    ),
                ]
            )
            for i in np.flatnonzero(li >= 0):
                for h in range(1, li_full[i] - li[i] + 1):
                    c = li[i] + h
                    pred = train[i, li[i]] * np.exp(L[c] - L[li[i]])
                    act = tri[i, c]
                    if np.isfinite(pred) and np.isfinite(act):
                        rows.append(
                            {
                                "cut": s,
                                "variant": name,
                                "origin": int(i),
                                "li_train": int(li[i]),
                                "h": h,
                                "far": bool(c == li_full[i]),
                                "pred": float(pred),
                                "act": float(act),
                            }
                        )
    return rows


def main() -> None:
    p = paths2.parser(__doc__)
    p.add_argument("--late", action="store_true", help="later start, see above")
    args = p.parse_args()
    kq, ky = (7, 2) if args.late else (3, 1)  # leading factors left as estimated
    rows = []
    for name in SMOKE if args.smoke else realdata.TRIANGLES:
        df, kind, per = realdata.load(name)
        tri = realdata.to_array(df)
        r = backtest(tri, 4, kq, 6) if per == 4 else backtest(tri, 1, ky, 3)
        for x in r:
            x.update(triangle=name, kind=kind, per=per)
        rows += r
        cuts = max((x["cut"] for x in r), default=0)
        print(f"{name:28s} {kind:8s} {per} {tri.shape} cuts {cuts}", flush=True)
    name = "real_backtest_late.parquet" if args.late else "real_backtest.parquet"
    pl.DataFrame(rows).write_parquet(paths2.output_dir(args.smoke) / name)


if __name__ == "__main__":
    main()
