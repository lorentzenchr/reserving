"""Estimation of development rates from links.

A *link* is the step of one origin period from one development lag to the next.
In the notation of the design document, the increment of a link is proportional
to its exposure,

    E[increment] = rate * exposure,
    Var[increment] = sigma^2 * exposure^(2 - alpha) / weight.

Chain ladder is the special case where the exposure is the previous cumulative
value, with development factor f = 1 + rate. The functions in this module only
know exposures, so that estimators with other exposures can reuse them.

All functions work on a frame of links with the columns

- the key columns of the cell the link leads to,
- `increment`: value of the cell minus the previous value,
- `exposure`: the exposure of the link,
- `weight`: the user weight of the link, zero excludes it.
"""

from __future__ import annotations

import polars as pl

from reserving._keys import Keys, calendar_position
from reserving._utils import describe_rows, over


def restrict_to_last_diagonals(
    cells: pl.DataFrame, keys: Keys, *, last_n: int, origin_length: int
) -> pl.DataFrame:
    """Set the weight to zero for all cells before the latest `last_n` diagonals.

    The latest diagonal is determined per group.
    """
    position = calendar_position(keys, origin_length)
    latest = over(position.max(), keys.groups)
    return cells.with_columns(
        weight=pl.when(position > latest - last_n).then("weight").otherwise(0.0)
    )


def build_links(cells: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """Turn cells into links by adding the previous value of the same origin.

    `cells` must be a valid triangle, see `check_cells`. The first cell of every
    origin period has no previous value and is dropped. The weight of a cell is
    the weight of the link that leads to it.
    """
    return (
        cells.sort(keys.cell)
        .with_columns(previous=pl.col("value").shift(1).over(keys.series))
        .filter(pl.col("previous").is_not_null())
    )


def check_exposure(links: pl.DataFrame, keys: Keys, *, what: str) -> None:
    """Raise if a link with positive weight has a non-positive exposure."""
    invalid = links.filter((pl.col("weight") > 0) & (pl.col("exposure") <= 0))
    if invalid.height > 0:
        msg = (
            f"{what} must be positive for every link with positive weight. "
            "Otherwise the link ratio or its variance is not defined:"
            f"{describe_rows(invalid.select(*keys.cell, 'exposure', 'weight'))}\n"
            "A sample_weight of 0 on these cells excludes the links. Note that "
            "this biases the factor of the lag: the claims that follow a value of "
            "zero are left out of the estimation, but they will occur again. "
            "Alternatives are longer origin periods, fewer groups, or a later "
            "first development lag."
        )
        raise ValueError(msg)


def estimate_rates(links: pl.DataFrame, keys: Keys, *, alpha: float) -> pl.DataFrame:
    """Estimate rate, sigma and standard error per development lag.

    Returns
    -------
    polars.DataFrame
        One row per group and development lag that is the target of at least
        one link, sorted by group and lag, with the columns

        - `n_links`: number of links with positive weight,
        - `volume`: sum of weight * exposure^alpha,
        - `rate`: weighted mean of increment / exposure, null if `n_links` is 0,
        - `sigma`: estimate of sigma, null where it cannot be estimated,
        - `se`: standard error of `rate`.
    """
    active = pl.col("weight") > 0
    links = links.with_columns(
        _ratio=pl.when(active).then(pl.col("increment") / pl.col("exposure")),
        _volume=pl.when(active)
        .then(pl.col("weight") * pl.col("exposure").pow(alpha))
        .otherwise(0.0),
    )
    rate = (pl.col("_volume") * pl.col("_ratio")).sum() / pl.col("_volume").sum()
    squared_error = (pl.col("_volume") * (pl.col("_ratio") - rate) ** 2).sum()
    rates = (
        links.group_by(keys.lag)
        .agg(
            n_links=active.sum().cast(pl.Int64),
            volume=pl.col("_volume").sum(),
            rate=rate,
            _squared_error=squared_error,
        )
        .sort(keys.lag)
        .with_columns(
            rate=pl.when(pl.col("n_links") > 0).then("rate"),
            sigma2=pl.when(pl.col("n_links") > 1).then(
                pl.col("_squared_error") / (pl.col("n_links") - 1)
            ),
        )
    )
    rates = _extrapolate_sigma2(rates, keys)
    return rates.select(
        *keys.lag,
        "n_links",
        "volume",
        "rate",
        sigma=pl.col("sigma2").sqrt(),
        se=(pl.col("sigma2") / pl.col("volume")).sqrt(),
    )


def check_finite(rates: pl.DataFrame, keys: Keys, *, alpha: float) -> None:
    """Raise if the estimation overflowed, e.g. for an extreme alpha.

    A NaN would otherwise travel on silently into predictions and standard
    errors.
    """
    columns = ["volume", "rate", "sigma", "se"]
    not_finite = rates.filter(
        pl.any_horizontal(pl.col(c).is_nan() | pl.col(c).is_infinite() for c in columns)
    )
    if not_finite.height > 0:
        msg = (
            "The development factors or their standard errors cannot be "
            f"computed with alpha={alpha:g}: the numbers are too large or too "
            "small for floating point arithmetic. The volume of a link is its "
            "previous value to the power of alpha. Affected lags:"
            f"{describe_rows(not_finite.select(*keys.lag, *columns))}"
        )
        raise ValueError(msg)


def _extrapolate_sigma2(rates: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """Fill sigma^2 of lags with a single link by the rule of Mack (1993).

    With one link, sigma cannot be estimated. Mack (1993), p. 217, extrapolates
    from the two preceding lags k-1 and k-2:

        sigma2_k = min(sigma2_{k-1}^2 / sigma2_{k-2}, sigma2_{k-2}, sigma2_{k-1})

    The rule is applied repeatedly, so that several such lags in a row are
    filled one after the other. Lags without two preceding values stay null.
    `rates` must be sorted by group and lag.
    """
    # `rates` has no row for a lag that no link leads to, so the rows before
    # are not necessarily the lags before.
    lag = pl.col(keys.dev).cast(pl.Int64)
    one_before = over(
        pl.when(lag.shift(1) == lag - 1).then(pl.col("sigma2").shift(1)), keys.groups
    )
    two_before = over(
        pl.when(lag.shift(2) == lag - 2).then(pl.col("sigma2").shift(2)), keys.groups
    )
    rule = (
        pl.when(two_before == 0)
        .then(0.0)
        .otherwise(
            pl.min_horizontal(one_before**2 / two_before, one_before, two_before)
        )
    )
    fillable = (
        pl.col("sigma2").is_null()
        & (pl.col("n_links") == 1)
        & one_before.is_not_null()
        & two_before.is_not_null()
    )
    while True:
        filled = rates.with_columns(
            sigma2=pl.when(fillable).then(rule).otherwise("sigma2")
        )
        if filled["sigma2"].null_count() == rates["sigma2"].null_count():
            return filled
        rates = filled


def standardised_residuals(
    links: pl.DataFrame, rates: pl.DataFrame, keys: Keys, *, alpha: float
) -> pl.Series:
    """Standardised residuals of the links as a column aligned with `links`.

    The residual of a link is

        (increment / exposure - rate) * sqrt(weight * exposure^alpha) / sigma.

    It is null for excluded links and where sigma is null or zero.
    """
    joined = links.join(
        rates.select(*keys.lag, "rate", "sigma"),
        on=keys.lag,
        how="left",
        maintain_order="left",
    )
    volume = pl.col("weight") * pl.col("exposure").pow(alpha)
    residual = (
        (pl.col("increment") / pl.col("exposure") - pl.col("rate"))
        * volume.sqrt()
        / pl.col("sigma")
    )
    usable = (pl.col("weight") > 0) & (pl.col("sigma") > 0)
    return joined.select(residual=pl.when(usable).then(residual))["residual"]
