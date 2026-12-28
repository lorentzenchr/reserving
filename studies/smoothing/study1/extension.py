"""Extension of study 1: choose the penalty with the known standard errors.

The REML of scipy's whittaker_henderson estimates one noise level for all lags
from the factors themselves. Here the standard errors se_j of the factors are
taken as known and lamb minimises an unbiased estimate of the precision-weighted
risk (Mallows' Cp / SURE):  sum_j (f_j - x_j)^2 / se_j^2 + 2 trace(H).

Variants
- sure|f|volume : WH on f with volume weights (keeps the in-sample balance)
- sure|f|inv_se2: WH on f with weights 1 / se^2
- sure|log      : penalised least squares with log link, f = 1 + exp(eta),
                  weights 1 / se^2, penalty on the differences of eta (P-IRLS).
                  No retransformation, factors <= 1 take part in the fit.

The simulation and the backtest of the main study are run again with these
variants (same scenarios and seeds, fewer replicates).

Input: data/<triangle>.csv of export_data.R for the real part.
Output: output/ext/sim_<scenario>.npz, output/ext_sim.parquet,
output/ext_backtest.parquet, output/ext_full.parquet, read by
report_extension.py.
Runtime: about 15 minutes with 7 processes (300 replicates, 100 for J = 40);
--smoke: 10 replicates (4 for J = 40) and 5 triangles, about a minute.
"""

from __future__ import annotations

import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import backtest
import engine
import numpy as np
import paths
import polars as pl
import simulate
from analyse_sim import ratio_with_se
from realdata import TRIANGLES

GRID = 10.0 ** np.arange(-4, 8.01, 0.5)


def _penalty(n: int, order: int = 2) -> np.ndarray:
    D = np.diff(np.eye(n), n=order, axis=0)
    return D.T @ D


def smooth_sure(f, volume, se, *, mode: str, skip: int):
    out = f.copy()
    finite = np.isfinite(f)
    if not finite.any():
        return out, np.nan, False
    first = np.flatnonzero(finite)[0] + skip
    last = np.flatnonzero(finite)[-1]
    if last - first + 1 <= 3:
        return out, np.nan, False
    part = slice(first, last + 1)
    fp, vol, sep = f[part], volume[part], se[part]
    valid = np.isfinite(fp)
    prec = np.where(
        valid & np.isfinite(sep) & (sep > 0),
        1.0 / np.where(sep > 0, sep, 1.0) ** 2,
        np.nan,
    )
    if not np.isfinite(prec[valid]).any():
        return out, np.nan, False
    # se = 0 or unknown: as precise as the most precise other factor
    prec = np.where(valid, np.where(np.isfinite(prec), prec, np.nanmax(prec)), 0.0)
    n = len(fp)
    P = _penalty(n)
    y = np.where(valid, fp, 1.0)
    best = (np.inf, None, np.nan)
    if mode in ("f|volume", "f|inv_se2"):
        w = np.where(valid, vol, 0.0) if mode == "f|volume" else prec
        w = w * (valid.sum() / w.sum())
        W = np.diag(w)
        for lamb in GRID:
            try:
                A = np.linalg.solve(W + lamb * P + 1e-12 * np.eye(n), W)
            except np.linalg.LinAlgError:
                continue
            x = A @ y
            crit = np.sum(prec * (y - x) ** 2) + 2 * np.trace(A)
            if crit < best[0]:
                best = (crit, x, lamb)
    elif mode == "log":
        scale = valid.sum() / prec.sum()
        eta0 = np.log(
            np.maximum(y - 1.0, np.maximum(0.5 * np.where(valid, sep, 0.0), 1e-8))
        )
        for lamb in GRID:
            eta = eta0.copy()
            for _ in range(100):
                d = np.exp(eta)
                om = prec * d**2 * scale
                z = eta + (y - 1.0 - d) / d
                Om = np.diag(om)
                try:
                    new = np.linalg.solve(Om + lamb * P + 1e-12 * np.eye(n), om * z)
                except np.linalg.LinAlgError:
                    break
                new = np.clip(0.5 * eta + 0.5 * new, -40.0, 5.0)  # damped step
                done = np.max(np.abs(new - eta)) < 1e-9
                eta = new
                if done:
                    break
            d = np.exp(eta)
            om = prec * d**2 * scale
            try:
                A = np.linalg.solve(
                    np.diag(om) + lamb * P + 1e-12 * np.eye(n), np.diag(om)
                )
            except np.linalg.LinAlgError:
                continue
            crit = np.sum(prec * (y - 1.0 - d) ** 2) + 2 * np.trace(A)
            if np.isfinite(crit) and crit < best[0]:
                best = (crit, 1.0 + d, lamb)
    else:
        raise ValueError(mode)
    if best[1] is None:
        return out, np.nan, False
    out[part] = np.where(valid, best[1], fp)
    return out, float(best[2]), True


def variants() -> list[dict]:
    """Raw, the variant with REML of the main study, and the SURE variants."""
    out = [
        {"name": "raw", "kind": "raw"},
        {
            "name": "wh|f|volume|skip0|reml",
            "kind": "wh",
            "scale": "f",
            "weights": "volume",
            "skip": 0,
            "lamb": "reml",
        },
    ]
    for mode in ("f|volume", "f|inv_se2", "log"):
        for skip in (0, 1, 2):
            out.append(
                {
                    "name": f"sure|{mode}|skip{skip}",
                    "kind": "sure",
                    "mode": mode,
                    "skip": skip,
                }
            )
    return out


def apply_variant(v, raw):
    if v["kind"] == "sure":
        return smooth_sure(
            raw["f"], raw["volume"], raw["se"], mode=v["mode"], skip=v["skip"]
        )
    return engine.apply_variant(v, raw)


# Variants whose backtest predictions are also computed by the package itself.
CHECKED = ("sure|f|volume|skip0", "sure|log|skip1")
OWN = {"variants": variants, "apply_variant": apply_variant}


def sim_summary(folder: Path) -> pl.DataFrame:
    """Ratios against raw per scenario and variant, as analyse_sim.py."""
    rows = []
    for p in sorted(folder.glob("sim_*.npz")):
        d = np.load(p)
        res, names, metrics = d["res"], list(d["names"]), list(d["metrics"])
        m = {k: res[:, :, i] for i, k in enumerate(metrics)}
        for v, name in enumerate(names):
            row = {"scenario": p.stem[4:], "variant": name}
            for key, label in (
                ("e_tot_true", "total"),
                ("e_young", "youngest"),
                ("e_tot_real", "realised"),
            ):
                r, se = ratio_with_se(m[key][:, v] ** 2, m[key][:, 0] ** 2)
                row[label], row[f"{label}_se"] = r, se
            for key, label in (("msre_origin", "origins"), ("mse_logf", "factors")):
                r, se = ratio_with_se(m[key][:, v], m[key][:, 0])
                row[label], row[f"{label}_se"] = r, se
            row["bias_pct"] = float(m["e_tot_true"][:, v].mean() * 100)
            row["imbalance_pct"] = float(np.mean(np.abs(m["balance"][:, v])) * 100)
            row["d_reserve_pct"] = float(np.mean(np.abs(m["res_change"][:, v])) * 100)
            row["p95_move_f1_pct"] = float(
                np.quantile(np.abs(m["first_move"][:, v]), 0.95) * 100
            )
            row["new_below1_pct"] = float(np.mean(m["n_below"][:, v] > 0) * 100)
            lamb = m["lamb"][:, v]
            row["lamb_at_min_pct"] = float(np.mean(lamb <= GRID[0]) * 100)
            row["lamb_at_max_pct"] = float(np.mean(lamb >= GRID[-1]) * 100)
            rows.append(row)
    return pl.DataFrame(rows)


def main() -> None:
    p = paths.parser(__doc__, jobs=True)
    p.add_argument("part", nargs="?", default="all", choices=("all", "sim", "real"))
    args = p.parse_args()
    out = paths.output_dir(args.smoke)
    if args.part in ("all", "sim"):
        (out / "ext").mkdir(exist_ok=True)
        scs = simulate.scenarios()
        for s in scs:
            if args.smoke:
                s["reps"] = 4 if s["J"] == 40 else 10
            else:
                s["reps"] = 100 if s["J"] == 40 else 300
        t = time.perf_counter()
        with Pool(args.jobs) as pool:
            work = simulate.jobs(scs, out / "ext")
            for name in pool.imap_unordered(partial(simulate.run, **OWN), work):
                print(f"{time.perf_counter() - t:7.1f}s {name}", flush=True)
        sim_summary(out / "ext").write_parquet(out / "ext_sim.parquet")
    if args.part in ("all", "real"):
        names = list(backtest.SMOKE) if args.smoke else list(TRIANGLES)
        backtest.run(names, out, "ext_", args.jobs, checked=CHECKED, **OWN)


if __name__ == "__main__":
    main()
