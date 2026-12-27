import datetime
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from sklearn.metrics import mean_squared_error

import reserving
from reserving import (
    ChainLadder,
    DiagonalSplit,
    Tail,
    WhittakerHenderson,
    link_ratios,
    make_scorer,
    to_wide,
    validate_triangle,
)
from reserving._keys import RESERVED_NAMES, make_keys
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import stack


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "lob": ["a", "a", "a", "b"],
            "origin": [1, 1, 2, 1],
            "dev": [1, 2, 1, 1],
            "paid": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_valid_triangle_passes(df):
    assert validate_triangle(df, group_by="lob", value="paid") is None
    assert validate_triangle(df, group_by=["lob"]) is None
    # Lags may start anywhere and be negative, as long as they are consecutive.
    shifted = df.with_columns(pl.col("dev") - 2)
    assert validate_triangle(shifted, group_by="lob") is None
    # Any integer type is fine.
    small = df.with_columns(
        pl.col("origin").cast(pl.UInt16), pl.col("dev").cast(pl.Int8)
    )
    assert validate_triangle(small, group_by="lob") is None


def test_not_a_polars_frame(df):
    with pytest.raises(TypeError, match=r"df must be a polars\.DataFrame, got dict"):
        validate_triangle(df.to_dict())
    with pytest.raises(TypeError, match=r"got LazyFrame"):
        validate_triangle(df.lazy())


def test_missing_key_column(df):
    with pytest.raises(ValueError, match=r"df is missing the columns \['region'\]"):
        validate_triangle(df, group_by=["lob", "region"])
    with pytest.raises(ValueError, match=r"missing the columns \['year'\]"):
        validate_triangle(df, origin="year", group_by="lob")


@pytest.mark.parametrize(
    "column",
    [
        pl.col("origin").cast(pl.Float64),
        pl.col("origin").cast(pl.String),
        pl.lit(datetime.date(2020, 1, 1)).alias("origin"),
        pl.col("dev").cast(pl.Float64),
    ],
)
def test_origin_and_dev_must_be_integer(df, column):
    with pytest.raises(TypeError, match="must have an integer dtype"):
        validate_triangle(df.with_columns(column), group_by="lob")


@pytest.mark.parametrize("column", ["lob", "origin", "dev"])
def test_null_in_key_column(df, column):
    df = df.with_columns(pl.when(pl.col("paid") != 3).then(column).alias(column))
    with pytest.raises(ValueError, match=rf"key columns \['{column}'\] of df contain"):
        validate_triangle(df, group_by="lob")


def test_duplicate_cells(df):
    # Without the group column, cell (1, 1) appears twice.
    with pytest.raises(ValueError, match="duplicate cells") as excinfo:
        validate_triangle(df)
    assert "{'origin': 1, 'dev': 1}" in str(excinfo.value)


def test_gap_in_development_lags(df):
    df = df.with_columns(
        pl.when(pl.col("dev") == 2).then(3).otherwise("dev").alias("dev")
    )
    with pytest.raises(ValueError, match="must be consecutive integers") as excinfo:
        validate_triangle(df, group_by="lob")
    assert "{'lob': 'a', 'origin': 1, 'dev': 3, 'previous': 1}" in str(excinfo.value)


def test_value_column(df):
    with pytest.raises(ValueError, match="missing the column 'incurred'"):
        validate_triangle(df, group_by="lob", value="incurred")
    with pytest.raises(TypeError, match="paid must be numeric"):
        validate_triangle(
            df.with_columns(pl.col("paid").cast(pl.String)),
            group_by="lob",
            value="paid",
        )
    for bad in (None, float("nan"), float("inf")):
        invalid = df.with_columns(
            pl.when(pl.col("paid") == 3)
            .then(pl.lit(bad, dtype=pl.Float64))
            .otherwise("paid")
            .alias("paid")
        )
        with pytest.raises(ValueError, match="must not contain null, NaN or infinite"):
            validate_triangle(invalid, group_by="lob", value="paid")


def test_make_keys():
    keys = make_keys("origin", "dev", None)
    assert (keys.groups, keys.series, keys.lag, keys.cell) == (
        [],
        ["origin"],
        ["dev"],
        ["origin", "dev"],
    )
    keys = make_keys("year", "lag", ["lob", "region"])
    assert keys.groups == ["lob", "region"]
    assert keys.series == ["lob", "region", "year"]
    assert keys.lag == ["lob", "region", "lag"]
    assert keys.cell == ["lob", "region", "year", "lag"]
    assert make_keys("year", "lag", "lob") == make_keys("year", "lag", ("lob",))


def test_make_keys_errors():
    with pytest.raises(TypeError, match="origin must be a column name"):
        make_keys(1, "dev", None)
    with pytest.raises(TypeError, match="dev must be a column name"):
        make_keys("origin", None, None)
    with pytest.raises(TypeError, match="group_by must be column names"):
        make_keys("origin", "dev", ["lob", 2])
    with pytest.raises(ValueError, match="must be different columns"):
        make_keys("origin", "origin", None)
    with pytest.raises(ValueError, match="must be different columns"):
        make_keys("origin", "dev", ["lob", "dev"])


@pytest.mark.parametrize("name", sorted(RESERVED_NAMES))
def test_reserved_names(name):
    """Key columns cannot use names of output columns."""
    for arguments in (
        (name, "dev", None),
        ("origin", name, None),
        ("origin", "dev", name),
    ):
        with pytest.raises(ValueError, match=rf"\['{name}'\] are reserved"):
            make_keys(*arguments)


def test_names_with_leading_underscore_are_reserved():
    """They are used for internal helper columns."""
    for name in ("_group", "_weight", "_"):
        with pytest.raises(ValueError, match=rf"\['{name}'\] are reserved"):
            make_keys("origin", "dev", name)
    make_keys("origin_", "dev_", "lob_")


def _names_in_the_source() -> list[str]:
    """All string literals of the package that could be column names."""
    names: set[str] = set()
    for path in Path(reserving.__file__).parent.glob("_*.py"):
        names.update(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', path.read_text("utf-8")))
    return sorted(names - {"origin", "dev", "claims"})


def _results(name: str) -> dict[str, pl.DataFrame]:
    """Run about everything on two triangles with the group column `name`."""
    df = stack(motor=load_taylor_ashe(), mortgage=load_mortgage()).rename({"lob": name})
    X, y = df.drop("claims"), df["claims"]
    weight = pl.Series(np.linspace(0.5, 2.0, df.height))
    validate_triangle(df, group_by=name, value="claims")
    overrides = pl.DataFrame({name: ["motor"], "dev": [4], "f": [1.4]})
    cl = ChainLadder(
        group_by=name,
        last_n=6,
        smoother=WhittakerHenderson(lamb=1.0),
        factors=overrides,
        tail=Tail(1.02, se=0.01, sigma=5.0),
    ).fit(X, y, sample_weight=weight)
    train, test = next(iter(DiagonalSplit(n_splits=2, group_by=name).split(X)))
    model = ChainLadder(group_by=name).fit(X[train], y[train])
    scorer = make_scorer(mean_squared_error, scale="incremental", weighted=True)
    score = scorer(model, X[test], y[test], sample_weight=weight[test])
    by_group = make_scorer(mean_squared_error, cells="latest", by=[name])
    results = {
        "factors": cl.factors_,
        "links": cl.links_,
        "development": cl.predict_development(return_std=True),
        "ultimate": cl.predict_ultimate(return_std=True),
        "total": cl.predict_ultimate(total=True, return_std=True),
        "cashflow": cl.predict_cashflow(),
        "predict": pl.DataFrame(cl.predict(X, return_std=True)),
        "split": pl.DataFrame({"test": test}),
        "scores": pl.DataFrame({"s": [score, by_group(model, X[test], y[test])]}),
        "link_ratios": link_ratios(df, "claims", group_by=name),
        "wide": to_wide(df, "claims", group_by=name),
    }
    return {
        key: frame.rename({name: "lob"}) if name in frame.columns else frame
        for key, frame in results.items()
    }


@pytest.fixture(scope="module")
def reference_results():
    return _results("lob")


@pytest.mark.parametrize("name", _names_in_the_source())
def test_names_used_in_the_source_do_not_collide(name, reference_results):
    """A key column with a name of the source is refused or works as any other.

    Internal column names must not collide with the key columns of the user.
    This guards against a new internal name that is not reserved.
    """
    try:
        make_keys("origin", "dev", name)
    except ValueError:
        df = stack(motor=load_taylor_ashe()).rename({"lob": name})
        with pytest.raises(ValueError, match="are reserved for this package"):
            ChainLadder(group_by=name).fit(df.drop("claims"), df["claims"])
        return
    results = _results(name)
    assert results.keys() == reference_results.keys()
    for key, expected in reference_results.items():
        assert_frame_equal(results[key], expected)


@pytest.mark.parametrize("origin_length", [0, -1, 1.5, True, "1", None])
def test_origin_length_must_be_a_positive_integer(df, origin_length):
    with pytest.raises(ValueError, match="origin_length must be a positive integer"):
        validate_triangle(df, group_by="lob", origin_length=origin_length)
    X, y = df.drop("paid"), df["paid"]
    with pytest.raises(ValueError, match="origin_length must be a positive integer"):
        ChainLadder(group_by="lob", origin_length=origin_length).fit(X, y)
    with pytest.raises(ValueError, match="origin_length must be a positive integer"):
        list(DiagonalSplit(1, group_by="lob", origin_length=origin_length).split(X))


def test_origin_periods_end_on_the_latest_diagonal():
    """Annual origin periods with half-yearly development."""
    df = pl.DataFrame(
        {
            "origin": [2022] * 6 + [2023] * 4 + [2024] * 2,
            "dev": [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 1, 2],
        }
    )
    assert validate_triangle(df, origin_length=2) is None
    with pytest.raises(ValueError, match="must all be observed up to the l") as excinfo:
        validate_triangle(df)
    message = str(excinfo.value)
    assert "{'origin': 2023, 'last_dev': 4, 'expected_dev': 5}" in message
    assert "{'origin': 2024, 'last_dev': 2, 'expected_dev': 4}" in message
    assert "origin_length=1 is not the number of development periods" in message
    # A missing latest cell.
    is_latest = (pl.col("origin") == 2023) & (pl.col("dev") == 4)
    with pytest.raises(ValueError, match="'last_dev': 3, 'expected_dev': 4"):
        validate_triangle(df.filter(~is_latest), origin_length=2)
    # An origin period at the last development lag may have ended earlier: it
    # cannot be told apart from one that is not followed any longer.
    older = pl.DataFrame({"origin": [2020] * 6, "dev": [1, 2, 3, 4, 5, 6]})
    assert validate_triangle(pl.concat([older, df]), origin_length=2) is None
