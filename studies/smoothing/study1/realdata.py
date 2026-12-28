"""Load the triangles exported from R ChainLadder as long polars frames.

A module, not a script. Input: data/<triangle>.csv of export_data.R. 24
triangles are used: 22 with yearly lags and qpaid / qincurred with yearly
origin periods and quarterly lags (origin_length 4).
"""

from __future__ import annotations

import numpy as np
import polars as pl
from paths import DATA

# name -> (kind, origin_length, incremental in R)
TRIANGLES = {
    "GenIns": ("paid", 1, False),
    "Mortgage": ("paid", 1, False),
    "ABC": ("paid", 1, False),
    "MW2008": ("paid", 1, False),
    "MW2014": ("paid", 1, False),
    "UKMotor": ("paid", 1, False),
    "M3IR5": ("paid", 1, True),
    "MCLpaid": ("paid", 1, False),
    "USAApaid": ("paid", 1, False),
    "MedMal_MedMalPaid": ("paid", 1, False),
    "AutoBI_AutoBIPaid": ("paid", 1, False),
    "auto_PersonalAutoPaid": ("paid", 1, False),
    "auto_CommercialAutoPaid": ("paid", 1, False),
    "liab_GeneralLiab": ("paid", 1, False),
    "liab_AutoLiab": ("paid", 1, False),
    "qpaid": ("paid", 4, False),
    "RAA": ("incurred", 1, False),
    "MCLincurred": ("incurred", 1, False),
    "USAAincurred": ("incurred", 1, False),
    "MedMal_MedMalReported": ("incurred", 1, False),
    "auto_PersonalAutoIncurred": ("incurred", 1, False),
    "qincurred": ("incurred", 4, False),
    "AutoBI_AutoBIClosed": ("count", 1, False),
    "AutoBI_AutoBIReportedCounts": ("count", 1, False),
}


def load(name: str) -> tuple[pl.DataFrame, str, int]:
    """Cumulative triangle as a long frame, its kind and its origin_length."""
    kind, origin_length, incremental = TRIANGLES[name]
    if not (DATA / f"{name}.csv").exists():
        msg = f"{DATA / (name + '.csv')} is missing: run export_data.R first."
        raise FileNotFoundError(msg)
    df = (
        pl.read_csv(DATA / f"{name}.csv")
        .select(
            origin=pl.col("origin_idx").cast(pl.Int64),
            dev=pl.col("dev_idx").cast(pl.Int64),
            claims=pl.col("value").cast(pl.Float64),
        )
        .sort("origin", "dev")
    )
    if incremental:
        df = df.with_columns(claims=pl.col("claims").cum_sum().over("origin"))
    return df, kind, origin_length


def to_array(df: pl.DataFrame) -> np.ndarray:
    """Triangle as an array (origins, lags) with NaN for cells not observed."""
    n_o, n_d = df["origin"].max(), df["dev"].max()
    tri = np.full((n_o, n_d), np.nan)
    tri[df["origin"].to_numpy() - 1, df["dev"].to_numpy() - 1] = df["claims"].to_numpy()
    return tri
