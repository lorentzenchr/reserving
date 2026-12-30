"""Estimation of development rates from links.

A *link* is the step of one origin period from one development lag to the next.
In the notation of the design document, the increment of a link is proportional
to its exposure,

    E[increment] = rate * exposure,
    Var[increment] = sigma^2 * exposure^(2 - alpha) / weight.

Chain ladder is the special case where the exposure is the previous cumulative
value, with development factor f = 1 + rate. The functions in this module only
know exposures, so that estimators with other exposures can reuse them.

An exposure of zero has no ratio increment / exposure. A link with an exposure
and an increment of zero carries no information and is not used. A link *from
zero* has an exposure of exactly zero and another increment:

- Rate: the link contributes the limit of an exposure that tends to zero. Its
  term in the numerator is weight * exposure^(alpha - 1) * increment. So it
  enters the rate with its increment for alpha = 1, has no influence for
  alpha > 1 and leaves no finite rate for alpha < 1.
- Sigma: its term is weight * exposure^(alpha - 2) * increment^2. This is a
  rule, not a limit: the link enters sigma only for alpha = 2, the only case
  in which the variance of the model is positive and finite at an exposure of
  zero. For alpha < 2 the variance is zero there and the term is infinite, for
  alpha > 2 the variance is infinite.

See `estimate_rates` and `check_exposure`.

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

    `cells` must be a valid triangle, see `check_cells`. The weight of a cell is
    the weight of the link that leads to it.

    A link needs both of its values. The first cell of every origin period has
    no previous value and is dropped, and so are the links into and out of a
    cell whose value is unknown, i.e. null.
    """
    return (
        cells.sort(keys.cell)
        .with_columns(previous=pl.col("value").shift(1).over(keys.series))
        .filter(pl.col("previous").is_not_null() & pl.col("value").is_not_null())
    )


def _has_positive_exposure() -> pl.Expr:
    """Links that are used and have a positive exposure."""
    return (pl.col("weight") > 0) & (pl.col("exposure") > 0)


def _has_negative_exposure() -> pl.Expr:
    """Links with positive weight and a negative exposure."""
    return (pl.col("weight") > 0) & (pl.col("exposure") < 0)


def _is_from_zero() -> pl.Expr:
    """Links that are used and lead from an exposure of zero to an increment."""
    return (
        (pl.col("weight") > 0) & (pl.col("exposure") == 0) & (pl.col("increment") != 0)
    )


def _is_unusable(alpha: float) -> pl.Expr:
    """Links with positive weight from which no rate can be estimated.

    `check_exposure` raises for exactly these links.
    """
    if alpha < 1:
        return _has_negative_exposure() | _is_from_zero()
    return _has_negative_exposure()


def exclude_unusable_links(
    links: pl.DataFrame, given: pl.DataFrame, keys: Keys, *, alpha: float
) -> pl.DataFrame:
    """Set the weight of unusable links to zero where the rate is given.

    `given` has one row per group and development lag whose rate does not come
    from the estimation. The links into such a lag are not needed, so a link
    that `check_exposure` would refuse is left out instead.
    """
    given = given.select(*keys.lag, _given=pl.lit(value=True))
    return (
        links.join(given, on=keys.lag, how="left", maintain_order="left")
        .with_columns(
            weight=pl.when(_is_unusable(alpha) & pl.col("_given").is_not_null())
            .then(0.0)
            .otherwise("weight")
        )
        .drop("_given")
    )


def check_exposure(links: pl.DataFrame, keys: Keys, *, alpha: float, what: str) -> None:
    """Raise if a rate cannot be estimated from a link with positive weight.

    This is the case for a negative exposure, and for a link from zero if
    alpha < 1, see the docstring of the module.
    """
    unusable = links.filter(_is_unusable(alpha)).select(
        *keys.cell, "exposure", "increment", "weight"
    )
    negative = unusable.filter(pl.col("exposure") < 0)
    if negative.height > 0:
        msg = (
            f"{what} must not be negative for a link with positive weight. "
            "Neither the link ratio nor its variance is meaningful then:"
            f"{describe_rows(negative)}\n"
            "A sample_weight of 0 on these cells excludes the links."
        )
        raise ValueError(msg)
    if unusable.height > 0:
        msg = (
            f"{what} is zero for links with positive weight that lead to a "
            f"value that is not zero. With alpha={alpha!r}, i.e. below 1, their "
            "infinite link ratios leave no finite development factor:"
            f"{describe_rows(unusable)}\n"
            "With alpha=1, such a link enters the factor through the sums of "
            "the claims. Otherwise give the factor of the lag with the "
            "parameter factors, or exclude the links with a sample_weight of 0 "
            "on these cells. Note that excluding them leaves the claims that "
            "follow a value of zero out of the estimation, but they will occur "
            "again."
        )
        raise ValueError(msg)


def links_from_zero(links: pl.DataFrame, keys: Keys) -> pl.DataFrame:
    """The links from zero, with the key columns of the cells they lead to."""
    return links.filter(_is_from_zero()).select(keys.cell).sort(keys.cell)


def estimate_rates(links: pl.DataFrame, keys: Keys, *, alpha: float) -> pl.DataFrame:
    """Estimate rate, sigma and standard error per development lag.

    The links must have passed `check_exposure`. A link from zero enters the
    rate and sigma as described in the docstring of the module. The residuals
    of sigma are those against the estimated rate, also if a link from zero
    has moved it away from the weighted mean of the other links. sigma^2 is
    the sum of the squared residuals divided by their number minus 1.

    Returns
    -------
    polars.DataFrame
        One row per group and development lag that is the target of at least
        one link, sorted by group and lag, with the columns

        - `n_links`: number of links that enter the rate or sigma: those with
          positive weight and positive exposure, and for alpha = 1 and
          alpha = 2 the links from zero,
        - `volume`: sum of weight * exposure^alpha,
        - `rate`: weighted mean of increment / exposure, null without a link
          with positive exposure,
        - `sigma`: estimate of sigma, null where it cannot be estimated,
        - `se`: standard error of `rate`.
    """
    positive, from_zero = _has_positive_exposure(), _is_from_zero()
    links = links.with_columns(
        _ratio=pl.when(positive).then(pl.col("increment") / pl.col("exposure")),
        _volume=pl.when(positive)
        .then(pl.col("weight") * pl.col("exposure").pow(alpha))
        .otherwise(0.0),
        # Weighted increment of the links from zero, zero for all others.
        _jump=pl.when(from_zero)
        .then(pl.col("weight") * pl.col("increment"))
        .otherwise(0.0),
    )
    # What the links from zero add to the sums, see the docstring of the module.
    in_rate = positive | from_zero if alpha == 1 else positive
    in_sigma = positive | from_zero if alpha == 2 else positive
    numerator = (pl.col("_volume") * pl.col("_ratio")).sum()
    if alpha == 1:
        numerator += pl.col("_jump").sum()
    rate = numerator / pl.col("_volume").sum()
    squared_error = (pl.col("_volume") * (pl.col("_ratio") - rate) ** 2).sum()
    if alpha == 2:
        squared_error += (pl.col("_jump") * pl.col("increment")).sum()
    rates = (
        links.group_by(keys.lag)
        .agg(
            n_links=(in_rate | in_sigma).sum().cast(pl.Int64),
            _n_positive=positive.sum(),
            # Number of links whose residual enters sigma.
            _n_sigma=in_sigma.sum().cast(pl.Int64),
            volume=pl.col("_volume").sum(),
            rate=rate,
            _squared_error=squared_error,
        )
        .sort(keys.lag)
        .with_columns(
            rate=pl.when(pl.col("_n_positive") > 0).then("rate"),
            sigma2=pl.when((pl.col("_n_positive") > 0) & (pl.col("_n_sigma") > 1)).then(
                pl.col("_squared_error") / (pl.col("_n_sigma") - 1)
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

    With one link in sigma (`_n_sigma`), sigma cannot be estimated. Mack (1993),
    p. 217, extrapolates from the two preceding lags k-1 and k-2:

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
        & (pl.col("_n_sigma") == 1)
        & (pl.col("_n_positive") > 0)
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

    It is null for the links that do not enter sigma, see `estimate_rates`, and
    where sigma is null or zero. For alpha = 2, the residual of a link from
    zero is increment * sqrt(weight) / sigma.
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
    jump = pl.col("increment") * pl.col("weight").sqrt() / pl.col("sigma")
    has_sigma = pl.col("sigma") > 0
    return joined.select(
        residual=pl.when(_has_positive_exposure() & has_sigma)
        .then(residual)
        .when(_is_from_zero() & has_sigma & (alpha == 2))
        .then(jump)
    )["residual"]
