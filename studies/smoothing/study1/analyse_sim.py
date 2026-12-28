"""Summarise the simulation of study 1: one row per scenario and variant.

Ratios of mean squared errors against raw chain ladder with their standard
errors (paired, delta method), bias, in-sample balance, change of the reserve
and the penalties chosen by REML.

Input: output/sim_<scenario>.npz of simulate.py.
Output: output/sim_summary.parquet and .csv, read by report.py.
Runtime: seconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import paths
import polars as pl


def ratio_with_se(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """mean(a) / mean(b) for paired samples, with its standard error."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    r = a.mean() / b.mean()
    se = np.std(a - r * b, ddof=1) / np.sqrt(len(a)) / b.mean()
    return float(r), float(se)


def summarise(path: Path) -> list[dict]:
    d = np.load(path)
    res, names, metrics = d["res"], list(d["names"]), list(d["metrics"])
    m = {k: res[:, :, i] for i, k in enumerate(metrics)}
    scenario = Path(path).stem[4:]
    pattern, J, kappa = scenario.split("_")
    rows = []
    for v, name in enumerate(names):
        parts = name.split("|")
        row = {
            "scenario": scenario,
            "pattern": pattern,
            "J": int(J[1:]),
            "kappa": float(kappa[1:]),
            "variant": name,
            "kind": parts[0],
            "scale": parts[1] if parts[0] == "wh" else None,
            "weights": parts[2] if parts[0] == "wh" else None,
            "skip": int(parts[-2][4:])
            if parts[0] == "wh"
            else (int(parts[1][4:]) if parts[0] == "expdecay" else None),
            "lamb": parts[-1] if parts[0] == "wh" else None,
            "reserve_share": float(d["reserve_share"].mean()),
            "redraws": int(d["redraws"]),
            "reps": res.shape[0],
        }
        for key, label in (
            ("e_tot_true", "tot_true"),
            ("e_tot_real", "tot_real"),
            ("e_young", "young"),
            ("e_logcdf", "logcdf"),
        ):
            e, e0 = m[key][:, v], m[key][:, 0]
            r, se = ratio_with_se(e**2, e0**2)
            row[f"rmse_{label}"] = float(np.sqrt(np.mean(e**2)))
            row[f"mse_ratio_{label}"] = r
            row[f"mse_ratio_{label}_se"] = se
            row[f"bias_{label}"] = float(e.mean())
            row[f"bias_{label}_se"] = float(e.std(ddof=1) / np.sqrt(len(e)))
        for key in ("msre_origin", "mse_logf"):
            r, se = ratio_with_se(m[key][:, v], m[key][:, 0])
            row[f"ratio_{key}"] = r
            row[f"ratio_{key}_se"] = se
        row["balance_abs_mean"] = float(np.mean(np.abs(m["balance"][:, v])))
        row["balance_mean"] = float(np.mean(m["balance"][:, v]))
        row["res_change_mean"] = float(np.mean(m["res_change"][:, v]))
        row["res_change_abs_mean"] = float(np.mean(np.abs(m["res_change"][:, v])))
        row["res_change_abs_p95"] = float(
            np.quantile(np.abs(m["res_change"][:, v]), 0.95)
        )
        row["first_move_mean"] = float(np.mean(m["first_move"][:, v]))
        row["first_move_abs_p95"] = float(
            np.quantile(np.abs(m["first_move"][:, v]), 0.95)
        )
        row["share_new_below1"] = float(np.mean(m["n_below"][:, v] > 0))
        row["done"] = float(np.mean(m["done"][:, v]))
        lamb = m["lamb"][:, v]
        if parts[0] == "wh" and parts[-1] == "reml":
            ok = np.isfinite(lamb)
            row["lamb_median"] = float(np.median(lamb[ok])) if ok.any() else None
            row["lamb_lt_1e-3"] = float(np.mean(lamb[ok] < 1e-3)) if ok.any() else None
            row["lamb_gt_1e4"] = float(np.mean(lamb[ok] > 1e4)) if ok.any() else None
        rows.append(row)
    return rows


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    out = paths.output_dir(args.smoke)
    rows = [r for p in sorted(out.glob("sim_*.npz")) for r in summarise(p)]
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(out / "sim_summary.parquet")
    df.write_csv(out / "sim_summary.csv")
    print(f"{df.height} rows, {df['scenario'].n_unique()} scenarios")


if __name__ == "__main__":
    main()
