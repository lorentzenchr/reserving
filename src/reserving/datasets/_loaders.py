"""Loaders of the data sets shipped with the package."""

from __future__ import annotations

from importlib import resources

import polars as pl


def _load(filename: str, *, per_origin: tuple[str, ...] = ()) -> pl.DataFrame:
    """Read a data set with the columns origin, dev, claims and `per_origin`."""
    path = resources.files("reserving.datasets") / "data" / filename
    schema = {"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64}
    with path.open("rb") as file:
        return pl.read_csv(
            file, schema={**schema, **dict.fromkeys(per_origin, pl.Float64)}
        )


def load_taylor_ashe() -> pl.DataFrame:
    """Load the run-off triangle of Taylor and Ashe (1983).

    This is the first example of Mack (1993), Table 1, and probably the most
    used triangle in the reserving literature. It has 10 origin periods and 10
    development lags. Mack numbers the origin periods and gives no years.

    Returns
    -------
    polars.DataFrame
        Long frame with the columns `origin` (1 to 10), `dev` (development lag,
        1 to 10) and `claims` (cumulative claims).

    References
    ----------
    Mack, T. (1993). Distribution-free calculation of the standard error of chain
    ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.

    Examples
    --------
    >>> from reserving.datasets import load_taylor_ashe
    >>> load_taylor_ashe().head(3)
    shape: (3, 3)
    ┌────────┬─────┬────────────┐
    │ origin ┆ dev ┆ claims     │
    │ ---    ┆ --- ┆ ---        │
    │ i64    ┆ i64 ┆ f64        │
    ╞════════╪═════╪════════════╡
    │ 1      ┆ 1   ┆ 357848.0   │
    │ 1      ┆ 2   ┆ 1.124788e6 │
    │ 1      ┆ 3   ┆ 1.73533e6  │
    └────────┴─────┴────────────┘
    """
    return _load("taylor_ashe.csv")


def load_mortgage() -> pl.DataFrame:
    """Load the run-off triangle of a mortgage guarantee business.

    This is the second example of Mack (1993), Table 4, compiled from a
    competition presented by Sanders (1990). Mack (1999) uses it to illustrate
    tail factors. It has 9 origin periods and 9 development lags. It is less
    regular than the triangle of Taylor and Ashe. Mack numbers the origin
    periods and gives no years.

    Returns
    -------
    polars.DataFrame
        Long frame with the columns `origin` (1 to 9), `dev` (development lag,
        1 to 9) and `claims` (cumulative claims).

    References
    ----------
    Mack, T. (1993). Distribution-free calculation of the standard error of chain
    ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.

    Mack, T. (1999). The standard error of chain ladder reserve estimates:
    recursive calculation and inclusion of a tail factor. ASTIN Bulletin 29(2),
    361-366.

    Examples
    --------
    >>> from reserving.datasets import load_mortgage
    >>> load_mortgage().shape
    (45, 3)
    """
    return _load("mortgage.csv")


def load_raa() -> pl.DataFrame:
    """Load the run-off triangle of the Reinsurance Association of America (RAA).

    The data are from the Historical Loss Development Study (1991) of the RAA,
    for automatic facultative general liability, excluding asbestos and
    environmental claims. The triangle was used by Mack (1994) and is Table 1
    of England and Verrall (2002), who print it as incremental claims. It has 10
    origin periods and 10 development lags.

    The origin periods are the accident years 1981 to 1990, as printed by
    Barnett and Zehnwirth (2000), who also state that the claims are incurred
    losses. England and Verrall number them from 1 to 10.

    It is a demanding triangle: the accident years differ a lot, the first
    value of 1982 is very small, and the cumulative claims of 1982 decrease
    from lag 6 to lag 7.

    Returns
    -------
    polars.DataFrame
        Long frame with the columns `origin` (accident year, 1981 to 1990),
        `dev` (development lag, 1 to 10) and `claims` (cumulative claims).

    References
    ----------
    Barnett, G. and Zehnwirth, B. (2000). Best estimates for reserves.
    Proceedings of the Casualty Actuarial Society 87, 245-321.

    England, P. D. and Verrall, R. J. (2002). Stochastic claims reserving in
    general insurance. British Actuarial Journal 8(3), 443-518.

    Mack, T. (1994). Measuring the variability of chain ladder reserve
    estimates. Casualty Actuarial Society Forum, Spring 1994, 101-182.

    Examples
    --------
    >>> from reserving import to_incremental
    >>> from reserving.datasets import load_raa
    >>> df = load_raa()
    >>> to_incremental(df, value="claims").filter(origin=1982, dev=7)
    shape: (1, 3)
    ┌────────┬─────┬────────┐
    │ origin ┆ dev ┆ claims │
    │ ---    ┆ --- ┆ ---    │
    │ i64    ┆ i64 ┆ f64    │
    ╞════════╪═════╪════════╡
    │ 1982   ┆ 7   ┆ -103.0 │
    └────────┴─────┴────────┘
    """
    return _load("raa.csv")


def load_wuthrich_merz() -> pl.DataFrame:
    """Load the run-off triangle of Wüthrich and Merz (2008) with premium and prior.

    This is the running example of the book of Wüthrich and Merz (2008),
    Table 2.2, a triangle of cumulative payments with 10 accident years and 10
    development years. Unlike the other data sets, it comes with what the
    methods beyond chain ladder need: a prior estimate of the ultimate claims
    per accident year (Table 2.4) for Bornhuetter-Ferguson, and the premium
    per accident year (Table 4.3) for Cape Cod.

    Accident years and development years are counted from 0 to 9 as in the
    book, so that results compare directly with its tables. The other data
    sets start with development lag 1.

    Returns
    -------
    polars.DataFrame
        Long frame with the columns `origin` (0 to 9), `dev` (development lag,
        0 to 9), `claims` (cumulative claims) and, with the same value in all
        rows of an origin period, `premium` and `prior` (prior estimate of the
        ultimate claims).

    References
    ----------
    Wüthrich, M. V., Merz, M. (2008). Stochastic claims reserving methods in
    insurance. Wiley.

    Examples
    --------
    >>> from reserving.datasets import load_wuthrich_merz
    >>> load_wuthrich_merz().head(3)
    shape: (3, 5)
    ┌────────┬─────┬─────────────┬─────────────┬─────────────┐
    │ origin ┆ dev ┆ claims      ┆ premium     ┆ prior       │
    │ ---    ┆ --- ┆ ---         ┆ ---         ┆ ---         │
    │ i64    ┆ i64 ┆ f64         ┆ f64         ┆ f64         │
    ╞════════╪═════╪═════════════╪═════════════╪═════════════╡
    │ 0      ┆ 0   ┆ 5.946975e6  ┆ 1.5473558e7 ┆ 1.1653101e7 │
    │ 0      ┆ 1   ┆ 9.668212e6  ┆ 1.5473558e7 ┆ 1.1653101e7 │
    │ 0      ┆ 2   ┆ 1.0563929e7 ┆ 1.5473558e7 ┆ 1.1653101e7 │
    └────────┴─────┴─────────────┴─────────────┴─────────────┘
    """
    return _load("wuthrich_merz.csv", per_origin=("premium", "prior"))
