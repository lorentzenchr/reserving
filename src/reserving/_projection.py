"""Projection of the latest observed cells to future development lags."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from reserving._keys import Keys
from reserving._utils import aggregate, describe_rows, to_int

# Columns of standard errors: the standard error of prediction and its two
# parts, with std^2 = std_process^2 + std_parameter^2.
STD_COLUMNS = ("std", "std_process", "std_parameter")


@dataclass(frozen=True)
class Projection:
    """Result of `project`.

    Attributes
    ----------
    cells : polars.DataFrame
        One row per future cell with the key columns and

        - `cumulative`: the predicted value, null if a development factor that
          it needs is missing,
        - `std`, if requested: its standard error of prediction,
        - `std_process`, if requested: the part of `std` from the random
          variation of the future claims,
        - `std_parameter`, if requested: the part of `std` from the estimation
          error of the factors, with std^2 = std_process^2 + std_parameter^2.

        `std_process` is null if a `sigma` that it needs is missing,
        `std_parameter` if an `se` is missing, and `std` if one of the two is.
        All three are NaN if they are not defined because the latest observed
        value is not positive.
    totals : polars.DataFrame or None
        If standard errors were computed: one row per group with the group
        columns and the same three columns for the sum of all ultimates of the
        group, null as for the cells. The process errors of the origin
        periods are independent, so their variances add up. The parameter
        errors do not, because all origins share the same estimated factors.
        Origin periods with a latest observed value of zero are left out of
        this sum. It is NaN if a latest observed value is negative.
    """

    cells: pl.DataFrame
    totals: pl.DataFrame | None


def project(
    latest: pl.DataFrame,
    factors: pl.DataFrame,
    keys: Keys,
    *,
    observed_end: pl.DataFrame,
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

    The recursion is run separately for its two parts, which add up to the
    above: the process variance with the term of sigma_j, and the parameter
    variance with the term of se(f_j).

    The end of development of a group is the later of its last observed lag
    of the training data, `observed_end`, and its last lag with a factor. It
    does not depend on the cells to start from: an origin period that starts
    beyond it has no future cells. Missing factors in between do not raise
    here: the cells that need them are null, see `Projection`, and the caller
    decides with `check_complete` which of them matter.

    Parameters
    ----------
    latest : polars.DataFrame
        The cells to start from: one row per origin period with the group
        columns, the origin column, `latest_dev` and `latest`. These may be
        other cells than the latest ones of the training data, and only some
        of the origin periods.
    factors : polars.DataFrame
        One row per group and development lag with the group columns, the lag
        column, `f`, `sigma` and `se`. The factor of a lag develops the previous
        lag to this lag.
    keys : Keys
        Names of the key columns.
    observed_end : polars.DataFrame
        Last observed development lag of the training data per group, with
        the group columns and `latest_dev`, see `last_observed_lag`.
    alpha : float
        Variance exponent.
    return_std : bool
        Whether to compute standard errors.
    """
    # The recursion is sequential in the development lag but independent across
    # origin periods and groups. It is therefore run on dense arrays of shape
    # (origin periods, lags) and (groups, lags), with one loop over the lags.
    grid = _make_grid(latest, factors, keys, observed_end)
    factors = grid.factors
    groups, n_groups, n_lags = grid.groups, grid.n_groups, grid.n_lags
    group, start, start_value, end = grid.group, grid.start, grid.start_value, grid.end
    factor_group, factor_lag, f = grid.factor_group, grid.factor_lag, grid.f
    n_series = group.shape[0]

    mean = np.full((n_series, n_lags), np.nan)
    if return_std:
        sigma2 = np.full((n_groups, n_lags), np.nan)
        se2 = np.full((n_groups, n_lags), np.nan)
        sigma2[factor_group, factor_lag] = factors["sigma"].to_numpy() ** 2
        se2[factor_group, factor_lag] = factors["se"].to_numpy() ** 2
        process_variance = np.full((n_series, n_lags), np.nan)
        parameter_variance = np.full((n_series, n_lags), np.nan)
        total_process_variance = np.zeros(n_groups)
        total_parameter_variance = np.zeros(n_groups)
        # An origin period at zero stays at zero, and the variance of the model
        # says nothing about it. It is left out of the total of its group.
        in_total = start_value != 0

    for lag in range(1, n_lags):
        active = (start < lag) & (lag <= end[group])
        is_first_step = start == lag - 1
        previous = np.where(is_first_step, start_value, mean[:, lag - 1])
        f_lag = f[group, lag]
        mean[active, lag] = (f_lag * previous)[active]
        if return_std:
            # sigma^2 * C^2 / C^alpha, written without division.
            with np.errstate(divide="ignore", invalid="ignore"):
                process = sigma2[group, lag] * np.abs(previous) ** (2.0 - alpha)
            estimation = se2[group, lag] * previous**2
            for variance, step in (
                (process_variance, process),
                (parameter_variance, estimation),
            ):
                previous_variance = np.where(is_first_step, 0.0, variance[:, lag - 1])
                variance[active, lag] = (step + previous_variance * f_lag**2)[active]
            # Same recursion for the sum over the origin periods of a group. The
            # process errors of the origin periods are independent, the
            # estimation error of the factor is shared by all of them. A group
            # only takes part at the lags that one of its origin periods needs:
            # the factors of other lags may be missing without harm.
            counted = active & in_total
            process_sum = np.bincount(
                group[counted], weights=process[counted], minlength=n_groups
            )
            previous_sum = np.bincount(
                group[counted], weights=previous[counted], minlength=n_groups
            )
            group_is_active = np.bincount(group[counted], minlength=n_groups) > 0
            total_process_variance = np.where(
                group_is_active,
                total_process_variance * f[:, lag] ** 2 + process_sum,
                total_process_variance,
            )
            total_parameter_variance = np.where(
                group_is_active,
                total_parameter_variance * f[:, lag] ** 2
                + previous_sum**2 * se2[:, lag],
                total_parameter_variance,
            )

    series_index, lag_index = grid.future()
    cells = grid.cells(series_index, lag_index, mean[series_index, lag_index], keys)
    if not return_std:
        return Projection(cells=cells, totals=None)

    # The variance of the model is proportional to a power of the previous
    # value. It says nothing about an origin period that starts at zero or below.
    undefined = ~(start_value > 0)
    cells = cells.with_columns(
        _std_columns(
            process_variance[series_index, lag_index],
            parameter_variance[series_index, lag_index],
            undefined[series_index],
        )
    )
    # The total leaves out the origin periods at zero. Below zero, neither
    # the variance nor the sum with the other origin periods has a meaning.
    is_negative = (start_value < 0) & (start < end[group])
    group_undefined = np.bincount(group[is_negative], minlength=n_groups) > 0
    totals = groups.with_columns(
        _std_columns(total_process_variance, total_parameter_variance, group_undefined)
    ).drop("_group")
    return Projection(cells=cells, totals=totals)


def last_observed_lag(cells: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """Last development lag of the training cells per group, the `observed_end`.

    A cell whose value is unknown counts as well: the rows define the
    triangle, and the development must not end earlier because the value of
    the only cell at the last lag is unknown.

    Parameters
    ----------
    cells : polars.DataFrame
        The training cells, with the key columns.
    keys : Keys
        Names of the key columns.

    Returns
    -------
    polars.DataFrame
        One row per group with the group columns and the lag in `latest_dev`.
    """
    return aggregate(cells, keys.groups, pl.col(keys.dev).max().alias("latest_dev"))


def share_developed(
    latest: pl.DataFrame,
    factors: pl.DataFrame,
    keys: Keys,
    *,
    observed_end: pl.DataFrame,
) -> pl.DataFrame:
    """Share of the ultimate that an origin period has developed so far.

    According to the factors, the share developed at lag j is

        z_j = 1 / (f_{j+1} * ... * f_end),

    with the end of development as in `project`. It is 1 at the end and
    beyond. It may exceed 1 if later factors are below 1, as for incurred
    claims.

    Parameters
    ----------
    latest : polars.DataFrame
        The cells to start from, as in `project`.
    factors : polars.DataFrame
        One row per group and development lag with the group columns, the lag
        column and `f`.
    keys : Keys
        Names of the key columns.
    observed_end : polars.DataFrame
        Last observed development lag of the training data per group, as in
        `project`.

    Returns
    -------
    polars.DataFrame
        One row per origin period with the group columns, the origin column and

        - `developed`: the share at the lag of the cell to start from. It is
          null if a later lag has no positive factor, which leaves no share.
        - `_missing_dev`: the first such lag, null if there is none.
    """
    grid = _make_grid(latest, factors, keys, observed_end)
    share = _shares(grid)[grid.group, grid.start]
    unusable = grid.is_future() & ~(grid.f[grid.group] > 0)
    # The first later lag without a usable factor, if there is one.
    first = np.argmax(unusable, axis=1)
    return grid.latest.select(keys.series).with_columns(
        developed=pl.Series(share, dtype=pl.Float64).fill_nan(None),
        _missing_dev=pl.when(pl.Series(unusable.any(axis=1), dtype=pl.Boolean)).then(
            pl.Series(first + grid.first_dev).cast(grid.dev_dtype)
        ),
    )


def project_direct(
    latest: pl.DataFrame,
    factors: pl.DataFrame,
    keys: Keys,
    *,
    observed_end: pl.DataFrame,
) -> Projection:
    """Spread a given amount over the future lags by the development pattern.

    With the share developed z_j of `share_developed`, a future cell is

        C_j = latest + (z_j - z_latest) * level.

    The ultimate is therefore `latest + (1 - z_latest) * level`. This is the
    projection of the methods that take the level of an origin period from
    outside the triangle, e.g. the prior of Bornhuetter-Ferguson. Unlike in
    `project`, the latest value is not multiplied: the future increments do
    not depend on it.

    Parameters
    ----------
    latest : polars.DataFrame
        The cells to start from, as in `project`, with the column `_level`.
    factors : polars.DataFrame
        One row per group and development lag with the group columns, the lag
        column and `f`.
    keys : Keys
        Names of the key columns.
    observed_end : polars.DataFrame
        Last observed development lag of the training data per group, as in
        `project`.

    Returns
    -------
    Projection
        Without standard errors. `cumulative` is null for all future cells of
        an origin period whose level is null or whose share developed is not
        defined, see `share_developed`.
    """
    grid = _make_grid(latest, factors, keys, observed_end)
    share = _shares(grid)[grid.group]
    share_start = share[np.arange(grid.group.shape[0]), grid.start]
    level = grid.latest["_level"].cast(pl.Float64).to_numpy()
    mean = grid.start_value[:, None] + (share - share_start[:, None]) * level[:, None]
    series_index, lag_index = grid.future()
    cells = grid.cells(series_index, lag_index, mean[series_index, lag_index], keys)
    return Projection(cells=cells, totals=None)


@dataclass(frozen=True)
class _Grid:
    """Origin periods and factors as dense arrays.

    Lags are counted from the first lag of the cells to start from, which has
    the index 0.

    Attributes
    ----------
    latest : polars.DataFrame
        The cells to start from, sorted by group and origin. All arrays over
        origin periods are in this order.
    groups : polars.DataFrame
        The groups with their index in column `_group`.
    factors : polars.DataFrame
        The rows of the factors that have a factor and a lag after the first.
    dev_dtype : polars.DataType
        Type of the lag column.
    first_dev : int
        The lag with index 0.
    group : ndarray of shape (n_series,)
        Index of the group of an origin period.
    start : ndarray of shape (n_series,)
        Index of the lag of the cell to start from.
    start_value : ndarray of shape (n_series,)
        Value of the cell to start from.
    end : ndarray of shape (n_groups,)
        Index of the end of development of a group: the later of its last
        observed lag of the training data and its last lag with a factor. A
        lag in between may lack a factor. It does not depend on `latest`: an
        origin period may start beyond it, and the index may be negative.
    factor_group, factor_lag : ndarray of shape (n_factors,)
        Index of group and lag of the rows of `factors`.
    f : ndarray of shape (n_groups, n_lags)
        Factor of a lag, NaN if missing.
    """

    latest: pl.DataFrame
    groups: pl.DataFrame
    factors: pl.DataFrame
    dev_dtype: pl.DataType
    first_dev: int
    group: np.ndarray
    start: np.ndarray
    start_value: np.ndarray
    end: np.ndarray
    factor_group: np.ndarray
    factor_lag: np.ndarray
    f: np.ndarray

    @property
    def n_groups(self) -> int:
        return self.groups.height

    @property
    def n_lags(self) -> int:
        return self.f.shape[1]

    def is_future(self) -> np.ndarray:
        """Whether a cell is a future one, of shape (n_series, n_lags)."""
        lags = np.arange(self.n_lags)
        return (lags[None, :] > self.start[:, None]) & (
            lags[None, :] <= self.end[self.group][:, None]
        )

    def future(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices of origin period and lag of all future cells."""
        return np.nonzero(self.is_future())

    def cells(
        self,
        series_index: np.ndarray,
        lag_index: np.ndarray,
        cumulative: np.ndarray,
        keys: Keys,
    ) -> pl.DataFrame:
        """Frame of cells with the key columns and `cumulative`, null for NaN."""
        return self.latest.select(keys.series)[series_index].with_columns(
            pl.Series(keys.dev, lag_index + self.first_dev).cast(self.dev_dtype),
            cumulative=pl.Series(cumulative, dtype=pl.Float64).fill_nan(None),
        )


def _make_grid(
    latest: pl.DataFrame, factors: pl.DataFrame, keys: Keys, observed_end: pl.DataFrame
) -> _Grid:
    dev_dtype = factors.schema[keys.dev]
    groups = _group_index(latest, factors, observed_end, keys)
    latest = _with_group_index(latest, groups, keys).sort("_group", keys.origin)
    factors = _with_group_index(factors, groups, keys).filter(pl.col("f").is_not_null())
    observed_end = _with_group_index(observed_end, groups, keys)
    n_groups = groups.height

    first_dev = to_int(latest["latest_dev"].min()) if latest.height > 0 else 0
    factors = factors.filter(pl.col(keys.dev) > first_dev)

    group = latest["_group"].to_numpy().astype(np.intp)
    start = latest["latest_dev"].to_numpy().astype(np.int64) - first_dev
    start_value = latest["latest"].to_numpy().astype(np.float64)

    factor_group = factors["_group"].to_numpy().astype(np.intp)
    factor_lag = factors[keys.dev].to_numpy().astype(np.int64) - first_dev
    # A group without observed lag and without factor has no development.
    end = np.full(n_groups, -1, dtype=np.int64)
    observed_group = observed_end["_group"].to_numpy().astype(np.intp)
    observed_lag = observed_end["latest_dev"].to_numpy().astype(np.int64) - first_dev
    np.maximum.at(end, observed_group, observed_lag)
    np.maximum.at(end, factor_group, factor_lag)
    # The arrays also cover an origin period that starts beyond the end.
    n_lags = int(max(end.max(initial=0), start.max(initial=0))) + 1
    f = np.full((n_groups, n_lags), np.nan)
    f[factor_group, factor_lag] = factors["f"].to_numpy()
    return _Grid(
        latest=latest,
        groups=groups,
        factors=factors,
        dev_dtype=dev_dtype,
        first_dev=first_dev,
        group=group,
        start=start,
        start_value=start_value,
        end=end,
        factor_group=factor_group,
        factor_lag=factor_lag,
        f=f,
    )


def _shares(grid: _Grid) -> np.ndarray:
    """Share developed per group and lag, NaN where it is not defined."""
    f = grid.f.copy()
    # A factor that is not positive leaves no share, like a missing one.
    f[~(f > 0)] = np.nan
    # There is no development beyond the end of a group.
    f[np.arange(grid.n_lags)[None, :] > grid.end[:, None]] = 1.0
    # Product of the factors of all later lags. A missing factor leaves NaN
    # in the share of all earlier lags.
    remaining = np.ones_like(f)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        remaining[:, :-1] = np.cumprod(f[:, ::-1], axis=1)[:, ::-1][:, 1:]
        share = 1.0 / remaining
    # A product that is out of the range of floating point numbers.
    share[~(np.isfinite(share) & (share > 0))] = np.nan
    return share


def _std_columns(
    process_variance: np.ndarray, parameter_variance: np.ndarray, undefined: np.ndarray
) -> list[pl.Series]:
    """The columns `STD_COLUMNS`: null where missing and NaN where undefined."""
    variances = (
        process_variance + parameter_variance,
        process_variance,
        parameter_variance,
    )
    # A missing sigma or se has left NaN in the variance.
    columns = {
        name: pl.Series(np.sqrt(variance), dtype=pl.Float64).fill_nan(None)
        for name, variance in zip(STD_COLUMNS, variances, strict=True)
    }
    return (
        pl.DataFrame(columns)
        .with_columns(_undefined=pl.Series(undefined, dtype=pl.Boolean))
        .select(
            pl.when("_undefined")
            .then(pl.lit(float("nan")))
            .otherwise(pl.col(STD_COLUMNS))
            .name.keep()
        )
        .get_columns()
    )


def check_complete(
    cells: pl.DataFrame,
    keys: Keys,
    *,
    return_std: bool,
    requested: pl.DataFrame | None = None,
) -> None:
    """Raise if projected cells lack a value or a requested standard error.

    Parameters
    ----------
    cells : polars.DataFrame
        Cells of a `Projection`.
    keys : Keys
        Names of the key columns.
    return_std : bool
        Whether the standard errors are needed as well.
    requested : polars.DataFrame or None
        Frame with the key columns of the cells that are needed. None means all
        cells.

    Raises
    ------
    ValueError
        If a factor that a needed cell depends on is missing, or, with
        `return_std=True`, its sigma or standard error. The message names the
        first such lag of every group.
    """
    columns = {"cumulative": "a development factor (column 'f')"}
    if return_std:
        columns["std"] = "'sigma' and 'se', which are needed for standard errors"
    for column, what in columns.items():
        missing = cells.filter(pl.col(column).is_null())
        if requested is not None:
            # The cause is the first lag without value of the origin periods
            # that are asked for, which may be before the requested cells.
            affected = (
                missing.join(requested, on=keys.cell, how="semi")
                .select(keys.series)
                .unique()
            )
            missing = missing.join(affected, on=keys.series, how="semi")
        if missing.height == 0:
            continue
        lags = (
            missing.group_by(keys.groups).agg(pl.col(keys.dev).min())
            if keys.groups
            else missing.select(pl.col(keys.dev).min())
        )
        msg = (
            f"The prediction needs {what} for every development lag from the "
            "latest observed cell to the predicted one. The end of development "
            "is the later of the last lag of the training data and the last lag "
            "with a factor. The following lag (and possibly later ones) has "
            "none or it cannot be estimated, e.g. because the values that its "
            f"links need are unknown:{describe_rows(lags.sort(keys.lag))}\n"
            "Factors, 'sigma' and 'se' can be supplied with the parameter "
            "`factors`."
        )
        raise ValueError(msg)


def _group_index(
    latest: pl.DataFrame, factors: pl.DataFrame, observed_end: pl.DataFrame, keys: Keys
) -> pl.DataFrame:
    """Frame of all groups with a running index in column `_group`."""
    if not keys.groups:
        return pl.DataFrame({"_group": [0]}, schema={"_group": pl.UInt32})
    frames = (latest, factors, observed_end)
    return (
        pl.concat([frame.select(keys.groups) for frame in frames])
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
