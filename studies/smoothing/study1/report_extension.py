"""Tables of the extension of study 1 (E1-E6).

E1-E4: the SURE variants of extension.py in the simulation and on the real
triangles. E5-E6: small fixed penalties on the f scale against REML, from the
results of the main study.

Input: output/ext_sim.parquet, output/ext_backtest.parquet and
output/ext_full.parquet (extension.py); output/sim_summary.parquet
(analyse_sim.py) and output/backtest_summary.csv (analyse_real.py).
Output: output/report_extension.txt, also printed. The recorded full run is
results/report_extension.txt. Runtime: seconds.
"""

from __future__ import annotations

import contextlib
import itertools
from pathlib import Path

import paths
import polars as pl
from analyse_real import by_triangle, summary
from extension import GRID
from report import gmean, sig

# Variants of the main study shown in E5 and E6.
SMALL = [
    *(f"wh|f|none|skip{s}|{g}" for s, g in itertools.product((0, 2), ("0.1", "1.0"))),
    *(
        f"wh|f|volume|skip{s}|{g}"
        for s, g in itertools.product((0, 1, 2, 3), ("0.1", "1.0", "reml"))
    ),
    "wh|log1|none|skip0|0.1",
    "wh|log1|none|skip2|0.1",
]


def wins(prefix: str) -> pl.Expr:
    return pl.format("{}-{}", f"{prefix}_wins", f"{prefix}_losses")


def extension_tables(out: Path) -> None:
    s = pl.read_parquet(out / "ext_sim.parquet").filter(pl.col("variant") != "raw")
    s = s.with_columns(pattern=pl.col("scenario").str.split("_").list.get(0))
    pl.Config.set_float_precision(2)
    print(
        f"[E1] Simulation: ratios of mean squared errors against raw, geometric"
        f" mean over {s['scenario'].n_unique()} scenarios"
    )
    print(
        s.group_by("variant")
        .agg(
            gmean("total"),
            *sig("total"),
            pl.col("total").max().alias("worst"),
            pl.col("total").min().alias("best"),
            gmean("origins"),
            gmean("youngest"),
            gmean("factors"),
            gmean("realised"),
            pl.col("bias_pct").mean(),
            pl.col("imbalance_pct").mean(),
            pl.col("d_reserve_pct").mean(),
            pl.col("p95_move_f1_pct").mean(),
            pl.col("new_below1_pct").mean(),
            pl.col("lamb_at_min_pct").mean(),
            pl.col("lamb_at_max_pct").mean(),
        )
        .sort("variant")
    )
    for label, col, title in (
        ("E2", "total", "total ultimate"),
        ("E2b", "youngest", "youngest origin"),
    ):
        print(f"[{label}] Simulation: MSE ratio of the {title} by true pattern")
        t = s.group_by("variant", "pattern").agg(gmean(col).alias("r"))
        t = t.pivot(on="pattern", index="variant", values="r").sort("variant")
        print(t.select("variant", *sorted(c for c in t.columns if c != "variant")))

    bt = pl.read_parquet(out / "ext_backtest.parquet")
    print("failed:", bt.filter(pl.col("failed")).height)
    t = summary(by_triangle(bt)).filter(pl.col("variant") != "raw")
    print(
        f"[E3] Real data backtest: loss ratio against raw (geometric mean over"
        f" {t['n_triangles'].max()} triangles, t value, wins-losses, worst)"
    )
    print(
        t.select(
            "horizon",
            "variant",
            "rel_sq_gmean",
            "rel_sq_t",
            wins("rel_sq").alias("w-l"),
            "rel_sq_worst",
            "gamma_gmean",
            "gamma_t",
            "total_gmean",
            "total_t",
            wins("total").alias("total w-l"),
        ).sort("horizon", "variant")
    )
    f = pl.read_parquet(out / "ext_full.parquet").filter(pl.col("variant") != "raw")
    print("[E4] Real data, full triangles")
    print(
        f.group_by("variant")
        .agg(
            (pl.col("first_move").abs().median() * 100).alias("median |move f1| %"),
            (pl.col("first_move").abs().max() * 100).alias("max |move f1| %"),
            (pl.col("reserve_change").abs().median() * 100).alias(
                "median |d reserve| %"
            ),
            (pl.col("reserve_change").abs().max() * 100).alias("max |d reserve| %"),
            (pl.col("youngest_ult_change").abs().max() * 100).alias(
                "max |d ult youngest| %"
            ),
            (pl.col("n_below_new") > 0).sum().alias("triangles new f<1"),
            pl.col("balance_pct_insample")
            .abs()
            .max()
            .alias("max |imbalance| % in-sample"),
            (pl.col("lamb") <= GRID[0]).sum().alias("lamb at grid min"),
            (pl.col("lamb") >= GRID[-1]).sum().alias("lamb at grid max"),
        )
        .sort("variant")
    )
    # Triangles where the log link moves the reserve by more than 5 %.
    print(
        f.filter(
            (pl.col("variant") == "sure|log|skip0")
            & (pl.col("reserve_change").abs() > 0.05)
        )
        .select(
            "triangle",
            "variant",
            "lamb",
            "f_first_raw",
            "f_first",
            "reserve_change",
            "youngest_ult_change",
        )
        .sort("triangle")
    )


def small_penalty_tables(out: Path) -> None:
    pl.Config.set_float_precision(3)
    s = pl.read_parquet(out / "sim_summary.parquet").filter(
        pl.col("variant").is_in(SMALL)
    )
    print(
        f"[E5] Main simulation, fixed small penalties on the f scale against REML"
        f" (geometric mean over {s['scenario'].n_unique()} scenarios)"
    )
    print(
        s.group_by("variant")
        .agg(
            gmean("mse_ratio_tot_true").alias("total"),
            *sig("mse_ratio_tot_true"),
            pl.col("mse_ratio_tot_true").max().alias("worst"),
            pl.col("mse_ratio_tot_true").min().alias("best"),
            gmean("ratio_msre_origin").alias("origins"),
            gmean("mse_ratio_young").alias("youngest"),
            gmean("ratio_mse_logf").alias("factors"),
            (pl.col("bias_tot_true").mean() * 100).alias("bias %"),
            (pl.col("res_change_abs_mean").mean() * 100).alias("|d reserve| %"),
            (pl.col("share_new_below1").mean() * 100).alias("new f<1 %"),
        )
        .sort("variant")
    )
    t = pl.read_csv(out / "backtest_summary.csv").filter(pl.col("variant").is_in(SMALL))
    print("[E6] Real data backtest for the same variants")
    print(
        t.select(
            "horizon",
            "variant",
            "rel_sq_gmean",
            "rel_sq_t",
            wins("rel_sq").alias("w-l"),
            "rel_sq_worst",
            "total_gmean",
            "total_t",
        ).sort("horizon", "variant")
    )


def main() -> None:
    args = paths.parser(__doc__).parse_args()
    out = paths.output_dir(args.smoke)
    path = out / "report_extension.txt"
    with path.open("w") as fh, contextlib.redirect_stdout(fh):
        extension_tables(out)
        small_penalty_tables(out)
    print(path.read_text())


if __name__ == "__main__":
    main()
