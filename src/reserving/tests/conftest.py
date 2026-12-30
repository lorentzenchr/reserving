import polars as pl
import pytest

from reserving.datasets import load_mortgage, load_raa, load_taylor_ashe

from ._helpers import stack


@pytest.fixture
def taylor_ashe():
    """X and y of the triangle of Taylor and Ashe, Table 1 of Mack (1993)."""
    df = load_taylor_ashe()
    return df.select("origin", "dev"), df["claims"]


@pytest.fixture
def mortgage():
    """X and y of the mortgage guarantee triangle, Table 4 of Mack (1993)."""
    df = load_mortgage()
    return df.select("origin", "dev"), df["claims"]


@pytest.fixture
def raa():
    """X and y of the RAA triangle, Table 1 of England and Verrall (2002).

    The origin periods are the accident years 1981 to 1990.
    """
    df = load_raa()
    return df.select("origin", "dev"), df["claims"]


@pytest.fixture
def two_lobs():
    """Two triangles as groups, with a premium and a prior per origin period."""
    df = stack(
        motor=load_taylor_ashe(),
        mortgage=load_mortgage().with_columns(pl.col("origin") + 2000),
    ).with_columns(
        premium=pl.when(lob="motor").then(8e6).otherwise(2.5e6)
        + 1e4 * (pl.col("origin") % 100)
    )
    prior = (
        df.select("lob", "origin", prior=0.8 * pl.col("premium"))
        .unique()
        .sort("lob", "origin")
    )
    return df.drop("claims"), df["claims"], prior
