"""Real-data part of study 1: backtests and effects on the full triangles.

1. Backtest with ``rs.DiagonalSplit``: for every split, the raw factors of the
   training cells (``rs.ChainLadder``) are smoothed by every variant of
   ``engine.variants()`` and the latest test cell of every origin is predicted
   from the latest training cell. Horizons: 1 origin period (up to 4 splits)
   and 3 origin periods (up to 3 splits). For three variants, the prediction
   is checked against ``rs.ChainLadder`` with the smoothed factors as
   ``factors``; for raw chain ladder against ``rs.make_scorer``.
2. Effects on the full triangles: moves of the first factors, factors below 1,
   change of the reserve, in-sample balance, penalty chosen by REML.

Input: data/<triangle>.csv of export_data.R (24 triangles).
Output: output/backtest.parquet and output/full.parquet, read by
analyse_real.py and report.py.
Runtime: about 2 minutes with 7 processes; --smoke: 5 triangles.
"""

from __future__ import annotations

import warnings
from functools import partial
from multiprocessing import Pool

import engine
import numpy as np
import paths
import polars as pl
from realdata import TRIANGLES, load, to_array
from sklearn.metrics import mean_squared_error

import reserving as rs

SMOKE = ("GenIns", "RAA", "MW2014", "MCLincurred", "qpaid")
# Variants whose predictions are also computed by the package itself.
CHECKED = ("wh|f|volume|skip0|reml", "wh|log1|inv_se2|skip1|10.0", "expdecay|skip2")


def factors_of(cl) -> tuple[np.ndarray, dict]:
    fac = cl.factors_.sort("dev")
    raw = {
        "f": fac["f_raw"].to_numpy().astype(float),
        "volume": fac["volume"].to_numpy().astype(float),
        "se": fac["se"].to_numpy().astype(float),
    }
    return fac["dev"].to_numpy(), raw


def backtest(
    name: str,
    variants=engine.variants,
    apply_variant=engine.apply_variant,
    checked=CHECKED,
) -> list[dict]:
    """Rows per split and variant; extension.py passes its own variants."""
    df, kind, ol = load(name)
    X, y = df.select("origin", "dev"), df["claims"]
    rows = []
    vs = variants()
    for horizon, test_size, n_splits in (("1 period", ol, 4), ("3 periods", 3 * ol, 3)):
        splits = None
        for n in range(n_splits, 0, -1):
            try:
                cv = rs.DiagonalSplit(n, test_size=test_size, origin_length=ol)
                splits = list(cv.split(X))
                break
            except ValueError:
                continue
        if splits is None:
            continue
        for s_i, (train, test) in enumerate(splits):
            Xtr, ytr = X[train], y[train]
            test_frame = (
                X[test]
                .with_columns(actual=y[test])
                .filter(pl.col("dev") == pl.col("dev").max().over("origin"))
            )
            if test_frame.height == 0:
                continue
            Xte, actual = (
                test_frame.select("origin", "dev"),
                test_frame["actual"].to_numpy(),
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                base = rs.ChainLadder(origin_length=ol).fit(Xtr, ytr)
                dev, raw = factors_of(base)
                check = rs.make_scorer(mean_squared_error, cells="latest")(
                    base, X[test], y[test]
                )
            # Latest training cell of the origin of every compared test cell.
            start = (
                Xtr.with_columns(value=ytr)
                .filter(pl.col("dev") == pl.col("dev").max().over("origin"))
                .select("origin", start_dev="dev", start_value="value")
            )
            cells = Xte.join(start, on="origin", how="left", maintain_order="left")
            start_dev, start_value = (
                cells["start_dev"].to_numpy(),
                cells["start_value"].to_numpy(),
            )
            test_dev = cells["dev"].to_numpy()
            # steps[c, k]: cell c needs the factor of lag dev[k]
            steps = (dev[None, :] > start_dev[:, None]) & (
                dev[None, :] <= test_dev[:, None]
            )
            for v in vs:
                fh, lamb, done = apply_variant(v, raw)
                ok = np.isfinite(fh)
                row = {
                    "triangle": name,
                    "kind": kind,
                    "horizon": horizon,
                    "split": s_i,
                    "variant": v["name"],
                    "done": done,
                    "lamb": lamb,
                    "n": len(actual),
                }
                if np.any(fh[ok] <= 0):
                    rows.append(row | {"failed": True})
                    continue
                pred = start_value * np.prod(np.where(steps, fh[None, :], 1.0), axis=1)
                assert np.all(np.isfinite(pred)), (name, v["name"])
                if v["kind"] == "raw":
                    assert np.isclose(
                        -check, np.mean((pred - actual) ** 2), rtol=1e-9
                    ), name
                if v["name"] in checked:
                    # The same prediction through the package, with the factors as overrides.
                    over = pl.DataFrame({"dev": dev[ok], "f": fh[ok]})
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        p2 = (
                            rs.ChainLadder(origin_length=ol, factors=over)
                            .fit(Xtr, ytr)
                            .predict(Xte)
                        )
                    assert np.allclose(pred, p2, rtol=1e-10), (name, v["name"])
                rel = (pred - actual) / actual
                rows.append(
                    row
                    | {
                        "failed": False,
                        "sum_rel_sq": float(np.sum(rel**2)),
                        "sum_sq": float(np.sum((pred - actual) ** 2)),
                        "sum_act_sq": float(np.sum(actual**2)),
                        "sum_gamma": float(
                            np.sum(2 * (actual / pred - 1 - np.log(actual / pred)))
                        )
                        if np.all(pred > 0)
                        else np.nan,
                        "sum_pred": float(pred.sum()),
                        "sum_act": float(actual.sum()),
                    }
                )
    return rows


def full(
    name: str, variants=engine.variants, apply_variant=engine.apply_variant
) -> list[dict]:
    """Effects of every variant on the factors and the reserve of a triangle."""
    df, kind, ol = load(name)
    X, y = df.select("origin", "dev"), df["claims"]
    tri = to_array(df)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cl = rs.ChainLadder(origin_length=ol).fit(X, y)
    _, raw = factors_of(cl)
    latest_idx = np.array([np.flatnonzero(np.isfinite(r))[-1] for r in tri])
    latest = tri[np.arange(len(tri)), latest_idx]
    S, f = raw["volume"], raw["f"]
    insample = np.sum(S * f)
    rows, r_raw = [], None
    for v in variants():
        fh, lamb, done = apply_variant(v, raw)
        cdf = np.concatenate([np.cumprod(fh[::-1])[::-1], [1.0]])
        reserve = float(np.sum(latest * cdf[latest_idx]) - latest.sum())
        if v["kind"] == "raw":
            r_raw = reserve
            ult = cl.predict_ultimate()
            assert np.isclose(reserve, ult["reserve"].sum(), rtol=1e-9), name
        rows.append(
            {
                "triangle": name,
                "kind": kind,
                "variant": v["name"],
                "done": done,
                "lamb": lamb,
                "n_factors": len(f),
                "f_first_raw": float(f[0]),
                "f_first": float(fh[0]),
                "first_move": float(fh[0] / f[0] - 1),
                "max_move_first3": float(np.max(np.abs(fh[:3] / f[:3] - 1))),
                "n_below_new": int(np.sum((fh < 1) & (f > 1))),
                "n_below_raw": int(np.sum(f <= 1)),
                "reserve_raw": r_raw,
                "reserve": reserve,
                "reserve_change": reserve / r_raw - 1,
                "balance_pct_insample": float(np.sum(S * (fh - f)) / insample * 100),
                "balance_pct_reserve": float(np.sum(S * (fh - f)) / abs(r_raw) * 100),
                "youngest_ult_change": float(
                    cdf[latest_idx[-1]] / np.prod(f[latest_idx[-1] :]) - 1
                ),
            }
        )
    return rows


def run(names, out, prefix: str, jobs: int, **kwargs) -> None:
    """Backtest and full-triangle effects of the triangles, as parquet files."""
    checked = kwargs.pop("checked", CHECKED)
    with Pool(jobs) as pool:
        bt = pool.map(partial(backtest, checked=checked, **kwargs), names)
        fl = pool.map(partial(full, **kwargs), names)
    bt = [r for rows in bt for r in rows]
    fl = [r for rows in fl for r in rows]
    pl.DataFrame(bt, infer_schema_length=None).write_parquet(
        out / f"{prefix}backtest.parquet"
    )
    pl.DataFrame(fl, infer_schema_length=None).write_parquet(
        out / f"{prefix}full.parquet"
    )
    print(f"{len(names)} triangles: {len(bt)} backtest rows, {len(fl)} rows of effects")


def main() -> None:
    args = paths.parser(__doc__, jobs=True).parse_args()
    names = list(SMOKE) if args.smoke else list(TRIANGLES)
    run(names, paths.output_dir(args.smoke), "", args.jobs)


if __name__ == "__main__":
    main()
