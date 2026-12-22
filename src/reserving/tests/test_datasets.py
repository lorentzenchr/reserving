import polars as pl
import pytest

from reserving import validate_triangle
from reserving.datasets import load_mortgage, load_taylor_ashe


@pytest.mark.parametrize(("load", "n"), [(load_taylor_ashe, 10), (load_mortgage, 9)])
def test_load(load, n):
    """The data sets are complete triangles in the documented format."""
    df = load()
    assert df.schema == {"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64}
    assert df.height == n * (n + 1) // 2
    validate_triangle(df, value="claims")
    latest = df.group_by("origin").agg(pl.col("dev").max()).sort("origin")
    assert latest["origin"].to_list() == list(range(1, n + 1))
    assert (latest["origin"] + latest["dev"] == n + 1).all()
    assert load().equals(df)


def test_taylor_ashe_values():
    """Corner cells and latest diagonal of Table 1 of Mack (1993)."""
    df = load_taylor_ashe()
    cells = {(i, j): c for i, j, c in df.iter_rows()}
    assert cells[(1, 1)] == 357848
    assert cells[(1, 10)] == 3901463
    assert cells[(10, 1)] == 344014
    latest = df.filter(pl.col("origin") + pl.col("dev") == 11)["claims"].sum()
    assert latest == 34358090


def test_mortgage_values():
    """Corner cells of Table 4 of Mack (1993)."""
    df = load_mortgage()
    cells = {(i, j): c for i, j, c in df.iter_rows()}
    assert cells[(1, 1)] == 58046
    assert cells[(1, 9)] == 1950105
    assert cells[(9, 1)] == 13121
