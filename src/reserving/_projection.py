"""Projection of the latest observed cells to future development lags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from reserving._keys import Keys
from reserving._utils import describe_rows, to_int


@dataclass(frozen=True)
class Projection:
    """Result of `project`.

    Attributes
    ----------
    cells : polars.DataFrame
        One row per future cell with the key columns, `cumulative` and, if
        requested, `std`.
    totals : polars.DataFrame or None
        If standard errors were requested: one row per group with the group
        columns and `std`, the standard error of the sum of all ultimates of the
        group. It is not the sum of the standard errors per origin, because all
        origins share the same estimated factors.
    """

    cells: pl.DataFrame
    totals: pl.DataFrame | None


def project(
    latest: pl.DataFrame,
    factors: pl.DataFrame,
    keys: Keys,
    *,
    alpha: float,
    return_std: bool,
) -> Projection:
    """Apply development factors recursively, starting at the latest cells.

    The mean of a future cell is the factor of its lag times the previous cell.
    Standard errors follow the recursion of Mack (1999),

        se(C_j)^2 = C_{j-1}^2 * (sigma_j^2 / C_{j-1}^alpha + se(f_j)^2)
                    + se(C_{j-1})^2 * f_j^2,

    starting with zero at the latest observed cell. For the total of a group
    the same recursion is run on the sum over the origin periods.

    Parameters
    ----------
    latest : polars.DataFrame
        One row per origin period with the group columns, the origin column,
        `latest_dev` and `latest`.
    factors : polars.DataFrame
        One row per group and development lag with the group columns, the lag
        column, `f`, `sigma` and `se`. The factor of a lag develops the previous
        lag to this lag. The last lag with a factor is the end of development of
        its group.
    keys : Keys
        Names of the key columns.
    alpha : float
        Variance exponent.
    return_std : bool
        Whether to compute standard errors.

    Raises
    ------
    ValueError
        If a factor that is needed for a future cell is missing, or, with
        `return_std=True`, its sigma or standard error.
    """
    # The recursion is sequential in the development lag but independent across
    # origin periods and groups. It is therefore run on dense arrays of shape
    # (origin periods, lags) and (groups, lags), with one loop over the lags.
    dev_dtype = factors.schema[keys.dev]
    groups = _group_index(latest, factors, keys)
    latest = _with_group_index(latest, groups, keys).sort("_group", keys.origin)
    factors = _with_group_index(factors, groups, keys).filter(pl.col("f").is_not_null())
    n_groups = groups.height

    first_dev = to_int(latest["latest_dev"].min()) if latest.height > 0 else 0
    factors = factors.filter(pl.col(keys.dev) > first_dev)
    n_lags = (
        to_int(factors[keys.dev].max()) - first_dev + 1 if factors.height > 0 else 1
    )

    group = latest["_group"].to_numpy().astype(np.intp)
    start = latest["latest_dev"].to_numpy().astype(np.int64) - first_dev
    start_value = latest["latest"].to_numpy().astype(np.float64)
    n_series = group.shape[0]

    factor_group = factors["_group"].to_numpy().astype(np.intp)
    factor_lag = factors[keys.dev].to_numpy().astype(np.int64) - first_dev
    f = np.full((n_groups, n_lags), np.nan)
    f[factor_group, factor_lag] = factors["f"].to_numpy()
    # Last lag of each group, i.e. its end of development.
    end = np.zeros(n_groups, dtype=np.int64)
    np.maximum.at(end, factor_group, factor_lag)

    mean = np.full((n_series, n_lags), np.nan)
    if return_std:
        sigma2 = np.full((n_groups, n_lags), np.nan)
        se2 = np.full((n_groups, n_lags), np.nan)
        sigma2[factor_group, factor_lag] = factors["sigma"].to_numpy() ** 2
        se2[factor_group, factor_lag] = factors["se"].to_numpy() ** 2
        variance = np.full((n_series, n_lags), np.nan)
        total_variance = np.zeros(n_groups)

    for lag in range(1, n_lags):
        active = (start < lag) & (lag <= end[group])
        is_first_step = start == lag - 1
        previous = np.where(is_first_step, start_value, mean[:, lag - 1])
        f_lag = f[group, lag]
        mean[active, lag] = (f_lag * previous)[active]
        if return_std:
            previous_variance = np.where(is_first_step, 0.0, variance[:, lag - 1])
            # sigma^2 * C^2 / C^alpha, written without division.
            with np.errstate(divide="ignore", invalid="ignore"):
                process = sigma2[group, lag] * np.abs(previous) ** (2.0 - alpha)
            estimation = se2[group, lag] * previous**2
            variance[active, lag] = (
                process + estimation + previous_variance * f_lag**2
            )[active]
            # Same recursion for the sum over the origin periods of a group. The
            # estimation error of the factor is shared by all of them.
            process_sum = np.bincount(
                group[active], weights=process[active], minlength=n_groups
            )
            previous_sum = np.bincount(
                group[active], weights=previous[active], minlength=n_groups
            )
            total_variance = np.where(
                lag <= end,
                total_variance * f[:, lag] ** 2
                + process_sum
                + previous_sum**2 * se2[:, lag],
                total_variance,
            )

    lags = np.arange(n_lags)
    is_future = (lags[None, :] > start[:, None]) & (
        lags[None, :] <= end[group][:, None]
    )
    series_index, lag_index = np.nonzero(is_future)
    cells = latest.select(keys.series)[series_index].with_columns(
        pl.Series(keys.dev, lag_index + first_dev).cast(dev_dtype),
        cumulative=pl.Series(mean[series_index, lag_index]),
    )
    _raise_if_missing(
        cells, keys, column="cumulative", what="a development factor (column 'f')"
    )
    if not return_std:
        return Projection(cells=cells, totals=None)

    cells = cells.with_columns(
        std=pl.Series(np.sqrt(variance[series_index, lag_index]))
    )
    _raise_if_missing(
        cells,
        keys,
        column="std",
        what="'sigma' and 'se', which are needed for standard errors",
    )
    totals = groups.with_columns(std=pl.Series(np.sqrt(total_variance))).drop("_group")
    return Projection(cells=cells, totals=totals)


def _group_index(
    latest: pl.DataFrame, factors: pl.DataFrame, keys: Keys
) -> pl.DataFrame:
    """Frame of all groups with a running index in column `_group`."""
    if not keys.groups:
        return pl.DataFrame({"_group": [0]}, schema={"_group": pl.UInt32})
    return (
        pl.concat([latest.select(keys.groups), factors.select(keys.groups)])
        .unique()
        .sort(keys.groups)
        .with_row_index("_group")
    )


def _with_group_index(
    df: pl.DataFrame, groups: pl.DataFrame, keys: Keys
) -> pl.DataFrame:
    if not keys.groups:
        return df.with_columns(_group=pl.lit(0, dtype=pl.UInt32))
    return df.join(groups, on=keys.groups, how="left")


def _raise_if_missing(
    cells: pl.DataFrame, keys: Keys, *, column: str, what: str
) -> None:
    """Raise if a projected value is missing and name the lags that caused it."""
    missing = cells.filter(pl.col(column).is_null() | pl.col(column).is_nan())
    if missing.height == 0:
        return
    # The first missing lag per group is the cause, later ones only follow.
    lags = (
        missing.group_by(keys.groups).agg(pl.col(keys.dev).min())
        if keys.groups
        else (missing.select(pl.col(keys.dev).min()))
    )
    msg = (
        f"The prediction needs {what} for every development lag up to the end of "
        "development. It is missing or not estimable for the following lag (and "
        f"possibly later ones):{describe_rows(lags.sort(keys.lag))}"
    )
    raise ValueError(msg)
