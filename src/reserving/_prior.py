"""Priors of the ultimate claims, as Bornhuetter-Ferguson needs them."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator

from reserving._keys import Keys
from reserving._utils import describe_rows, group_slices, is_real, join
from reserving._validation import cast_keys


class BasePrior(BaseEstimator, ABC):
    """Base class of priors that are an exposure times a loss ratio.

    A prior is a parameter object of `BornhuetterFerguson`. It holds no fitted
    state: what it estimates is stored by the estimator in `prior_`. Subclasses
    store the parameter `exposure` and implement `_loss_ratio`.
    """

    exposure: str

    def _check_params(self) -> None:
        if not isinstance(self.exposure, str):
            msg = f"exposure must be a column name (str), got {self.exposure!r}."
            raise TypeError(msg)

    @abstractmethod
    def _loss_ratio(self, origins: pl.DataFrame, keys: Keys) -> pl.DataFrame:
        """Loss ratio of the origin periods.

        Parameters
        ----------
        origins : polars.DataFrame
            One row per origin period of the training data, sorted, with the
            group columns, the origin column and

            - `latest`: latest observed value as Float64,
            - `developed`: share developed, null if not defined,
            - `exposure`: null if the origin period has none.
        keys : Keys
            Names of the key columns.

        Returns
        -------
        polars.DataFrame
            The group columns, the origin column and `loss_ratio`. An origin
            period without a row, or with null, has no loss ratio.
        """


class LossRatio(BasePrior):
    """Prior of the ultimate claims as an exposure times a given loss ratio.

    The prior of an origin period is its exposure, e.g. the premium, times a
    loss ratio that is known from outside the triangle, e.g. from pricing.

    Parameters
    ----------
    loss_ratio : float or polars.DataFrame
        Expected ultimate claims per unit of exposure, not negative. A number
        applies to all origin periods. A frame gives one value per origin
        period: it needs the origin column and the column `loss_ratio`. If it
        has group columns, a value applies to these groups, otherwise to all.
        An origin period without a row, or with null, has no prior.
    exposure : str
        Column of `X` with the exposure of the origin period, e.g. the premium.
        It has to be positive and the same in all rows of an origin period.
        Null means that the origin period has no exposure and therefore no
        prior.

    See Also
    --------
    BornhuetterFerguson : The estimator that uses the prior.
    CapeCod : Prior with a loss ratio estimated from the triangle.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_wuthrich_merz
    >>> df = load_wuthrich_merz()
    >>> X, y = df.select("origin", "dev", "premium"), df["claims"]
    >>> prior = rs.LossRatio(0.7, exposure="premium")
    >>> bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior).fit(X, y)
    >>> bf.prior_.tail(2)
    shape: (2, 5)
    ┌────────┬─────────────┬────────────┬──────────┬───────────┐
    │ origin ┆ exposure    ┆ loss_ratio ┆ prior    ┆ developed │
    │ ---    ┆ ---         ┆ ---        ┆ ---      ┆ ---       │
    │ i64    ┆ f64         ┆ f64        ┆ f64      ┆ f64       │
    ╞════════╪═════════════╪════════════╪══════════╪═══════════╡
    │ 8      ┆ 1.4461781e7 ┆ 0.7        ┆ 1.0123e7 ┆ 0.879976  │
    │ 9      ┆ 1.5210363e7 ┆ 0.7        ┆ 1.0647e7 ┆ 0.589585  │
    └────────┴─────────────┴────────────┴──────────┴───────────┘
    """

    def __init__(self, loss_ratio: float | pl.DataFrame, *, exposure: str) -> None:
        self.loss_ratio = loss_ratio
        self.exposure = exposure

    def _check_params(self) -> None:
        super()._check_params()
        if isinstance(self.loss_ratio, pl.DataFrame):
            return
        if not is_real(self.loss_ratio):
            msg = (
                "loss_ratio must be a number or a polars.DataFrame, got "
                f"{self.loss_ratio!r}."
            )
            raise TypeError(msg)
        value = float(self.loss_ratio)
        if not (value >= 0 and math.isfinite(value)):
            msg = (
                "loss_ratio must be a non-negative finite number, got "
                f"{self.loss_ratio!r}."
            )
            raise ValueError(msg)

    def _loss_ratio(self, origins: pl.DataFrame, keys: Keys) -> pl.DataFrame:
        if isinstance(self.loss_ratio, pl.DataFrame):
            return check_origin_values(
                self.loss_ratio, keys, origins, column="loss_ratio"
            )
        return origins.select(
            *keys.series, loss_ratio=pl.lit(float(self.loss_ratio), dtype=pl.Float64)
        )


class CapeCod(BasePrior):
    r"""Prior of the ultimate claims with a loss ratio estimated from the triangle.

    The Cape Cod method estimates one loss ratio for all origin periods of a
    group: the latest observed claims divided by the part of the exposure that
    is used up according to the development pattern,

    $$
    \hat\kappa = \frac{\sum_i C_{i,\text{latest}}}{\sum_i z_i \, e_i} ,
    $$

    with the exposure $e_i$ and the share developed $z_i$ of origin period
    $i$. The prior of an origin period is $\hat\kappa \, e_i$.

    With `decay` below 1, every origin period gets its own loss ratio, for
    which the other origin periods count less the further away they are,

    $$
    \hat\kappa_i = \frac{\sum_k d^{|i-k|} \, C_{k,\text{latest}}}
    {\sum_k d^{|i-k|} \, z_k \, e_k} .
    $$

    Parameters
    ----------
    exposure : str
        Column of `X` with the exposure of the origin period, e.g. the premium.
        It has to be positive and the same in all rows of an origin period.
        The loss ratio is only meaningful if the exposures of the origin
        periods are comparable, e.g. premiums at the same rate level. An origin
        period with null has no prior and does not enter the estimate.
    decay : float, default=1.0
        Weight $d$ of an origin period that is one period away, between 0 and
        1.

        - 1: one loss ratio for all origin periods of a group, the method of
          Bühlmann and Stanard.
        - 0: only the origin period itself counts. Its prior is then its chain
          ladder ultimate, and so is the prediction.

    See Also
    --------
    BornhuetterFerguson : The estimator that uses the prior.
    LossRatio : Prior with a given loss ratio.

    Notes
    -----
    Every origin period with an exposure enters the estimate, so the share
    developed has to be defined for all of them: `fit` raises if a development
    factor is missing that one of them needs.

    The estimated loss ratio refers to the end of development of the fitted
    pattern. Without a tail, it is the loss ratio at the last development lag.

    References
    ----------
    Bühlmann, H. (1983). Estimation of IBNR reserves by the methods chain
    ladder, Cape Cod and complementary loss ratio. International Summer School
    1983, unpublished.

    Gluck, S. M. (1997). Balancing development and trend in loss reserve
    analysis. Proceedings of the Casualty Actuarial Society 84, 482-532.

    Stanard, J. N. (1985). A simulation test of prediction errors of loss
    reserve estimation techniques. Proceedings of the Casualty Actuarial
    Society 72, 124-148.

    Examples
    --------
    >>> import reserving as rs
    >>> from reserving.datasets import load_wuthrich_merz
    >>> df = load_wuthrich_merz()
    >>> X, y = df.select("origin", "dev", "premium"), df["claims"]
    >>> prior = rs.CapeCod(exposure="premium")
    >>> bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior).fit(X, y)
    >>> bf.prior_.tail(2)
    shape: (2, 5)
    ┌────────┬─────────────┬────────────┬──────────┬───────────┐
    │ origin ┆ exposure    ┆ loss_ratio ┆ prior    ┆ developed │
    │ ---    ┆ ---         ┆ ---        ┆ ---      ┆ ---       │
    │ i64    ┆ f64         ┆ f64        ┆ f64      ┆ f64       │
    ╞════════╪═════════════╪════════════╪══════════╪═══════════╡
    │ 8      ┆ 1.4461781e7 ┆ 0.672838   ┆ 9.7304e6 ┆ 0.879976  │
    │ 9      ┆ 1.5210363e7 ┆ 0.672838   ┆ 1.0234e7 ┆ 0.589585  │
    └────────┴─────────────┴────────────┴──────────┴───────────┘
    """

    def __init__(self, *, exposure: str, decay: float = 1.0) -> None:
        self.exposure = exposure
        self.decay = decay

    def _check_params(self) -> None:
        super()._check_params()
        if not (is_real(self.decay) and 0 <= float(self.decay) <= 1):
            msg = f"decay must be a number between 0 and 1, got {self.decay!r}."
            raise ValueError(msg)

    def _loss_ratio(self, origins: pl.DataFrame, keys: Keys) -> pl.DataFrame:
        used = origins.filter(pl.col("exposure").is_not_null()).sort(keys.series)
        undefined = used.filter(pl.col("developed").is_null())
        if undefined.height > 0:
            msg = (
                "Cape Cod estimates the loss ratio from all origin periods with "
                "an exposure, so it needs the share developed of each of them. "
                "It is not defined for the following ones, because a "
                "development lag after their latest observed lag has no "
                "factor, or a factor of zero:"
                f"{describe_rows(undefined.select(keys.series))}\n"
                "Factors can be supplied with the parameter `factors` of the "
                "estimator."
            )
            raise ValueError(msg)
        origin = used[keys.origin].cast(pl.Int64).to_numpy()
        claims = used["latest"].to_numpy()
        used_up = (used["developed"] * used["exposure"]).to_numpy()
        loss_ratio = np.full(used.height, np.nan)
        for _, rows in group_slices(used, keys.groups):
            if self.decay == 1:
                # One loss ratio for the group, the same to the last digit.
                loss_ratio[rows] = claims[rows].sum() / used_up[rows].sum()
                continue
            distance = np.abs(origin[rows, None] - origin[None, rows])
            # A decay of 0 leaves the origin period itself: 0 ** 0 is 1.
            weight = float(self.decay) ** distance
            loss_ratio[rows] = (weight @ claims[rows]) / (weight @ used_up[rows])
        return used.select(
            *keys.series, loss_ratio=pl.Series(loss_ratio, dtype=pl.Float64)
        )


def check_origin_values(
    values: pl.DataFrame,
    keys: Keys,
    origins: pl.DataFrame,
    *,
    column: str,
) -> pl.DataFrame:
    """Validate a frame with one value per origin period.

    Parameters
    ----------
    values : polars.DataFrame
        Frame with the origin column and `column`, optionally with group
        columns. Other columns are ignored. Values without group columns apply
        to all groups. A null in `column` means that there is no value.
    keys : Keys
        Names of the key columns.
    origins : polars.DataFrame
        The origin periods of the training data. They define the types of the
        key columns. All rows of `values` are validated. Those of other
        origin periods are ignored afterwards.
    column : str
        Column with the value. The parameter that takes the frame has the
        same name.

    Returns
    -------
    polars.DataFrame
        One row per origin period of `origins` that has a value, with the group
        columns, the origin column and `column` as Float64.
    """
    missing = [c for c in (keys.origin, column) if c not in values.columns]
    if missing:
        msg = (
            f"The frame {column} is missing the columns {missing}. It needs the "
            f"origin column {keys.origin!r} and the column {column!r}, "
            f"optionally the group columns {keys.groups}. It has "
            f"{values.columns}."
        )
        raise ValueError(msg)
    on_groups = [g for g in keys.groups if g in values.columns]
    on = [*on_groups, keys.origin]
    converted_keys = cast_keys(
        values,
        {c: origins.schema[c] for c in on},
        name=f"the frame {column}",
        reference="the training data",
    )
    dtype = values.schema[column]
    # A column of nulls only has the type Null if it was built without one.
    if not (dtype.is_numeric() or dtype == pl.Null):
        msg = (
            f"The column {column!r} of the frame {column} must be numeric, got "
            f"dtype {dtype}."
        )
        raise TypeError(msg)
    value = values.select(pl.col(column).cast(pl.Float64))
    values = pl.concat([converted_keys, value], how="horizontal")

    invalid = values.filter(
        ~(pl.col(column).is_finite() & (pl.col(column) >= 0))
        | pl.any_horizontal(pl.col(on).is_null())
    )
    if invalid.height > 0:
        msg = (
            f"The frame {column} must have non-negative finite values or null "
            f"in the column {column!r}, and no null in the key columns. Invalid "
            f"rows:{describe_rows(invalid)}"
        )
        raise ValueError(msg)
    duplicates = values.filter(pl.struct(on).is_duplicated())
    if duplicates.height > 0:
        msg = (
            f"The frame {column} has several rows for the same {on}:"
            f"{describe_rows(duplicates.sort(on))}"
        )
        raise ValueError(msg)
    values = values.filter(pl.col(column).is_not_null())
    if keys.groups:
        # Values without (some) group columns apply to all groups.
        groups = origins.select(keys.groups).unique()
        values = join(groups, values, on=on_groups, how="inner")
    return origins.select(keys.series).join(values, on=keys.series, how="inner")


def exposure_per_origin(X: pl.DataFrame, column: str, keys: Keys) -> pl.DataFrame:
    """The exposure of every origin period from a column of the training data.

    Returns
    -------
    polars.DataFrame
        One row per origin period of `X` with the group columns, the origin
        column and `exposure` as Float64, null if the origin period has none.
    """
    if column not in X.columns:
        msg = (
            f"X is missing the exposure column {column!r} that the prior "
            f"names. It has {X.columns}."
        )
        raise ValueError(msg)
    if column in keys.cell:
        msg = f"The exposure column {column!r} is a key column of the estimator."
        raise ValueError(msg)
    if not X.schema[column].is_numeric():
        msg = (
            f"The exposure column {column!r} must be numeric, got dtype "
            f"{X.schema[column]}."
        )
        raise TypeError(msg)
    per_origin = (
        X.select(*keys.series, exposure=pl.col(column).cast(pl.Float64))
        .group_by(keys.series)
        .agg(_n=pl.col("exposure").n_unique(), exposure=pl.col("exposure").first())
        .sort(keys.series)
    )
    varying = per_origin.filter(pl.col("_n") > 1)
    if varying.height > 0:
        msg = (
            f"The exposure column {column!r} must have the same value in all "
            "rows of an origin period. It is the exposure of the whole origin "
            "period, e.g. its ultimate premium, not of a development lag. It "
            f"varies for:{describe_rows(varying.select(keys.series))}"
        )
        raise ValueError(msg)
    invalid = per_origin.filter(
        ~(pl.col("exposure").is_finite() & (pl.col("exposure") > 0))
    )
    if invalid.height > 0:
        msg = (
            f"The exposure column {column!r} must be positive and finite, or "
            f"null for no exposure. Invalid:{describe_rows(invalid.drop('_n'))}"
        )
        raise ValueError(msg)
    return per_origin.drop("_n")
