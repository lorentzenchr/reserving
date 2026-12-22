"""Loaders of the data sets shipped with the package."""

from __future__ import annotations

from importlib import resources

import polars as pl


def _load(filename: str) -> pl.DataFrame:
    path = resources.files("reserving.datasets") / "data" / filename
    with path.open("rb") as file:
        return pl.read_csv(
            file, schema={"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64}
        )


def load_taylor_ashe() -> pl.DataFrame:
    """Load the run-off triangle of Taylor and Ashe (1983).

    This is the first example of Mack (1993), Table 1, and probably the most
    used triangle in the reserving literature. It has 10 origin periods and 10
    development lags.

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
    regular than the triangle of Taylor and Ashe.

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
