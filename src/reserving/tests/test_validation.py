import datetime
import re
import warnings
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
    triangle_summary,
    validate_triangle,
)
from reserving._keys import RESERVED_NAMES, make_keys
from reserving._validation import machine_epsilon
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


@pytest.mark.parametrize("column", ["origin", "dev"])
def test_origin_and_dev_must_fit_into_64_bits(df, column):
    """No raw error of polars, and no silent wrap around of the calendar."""
    with pytest.raises(TypeError, match="integer dtype of at most 64 bits"):
        validate_triangle(df.with_columns(pl.col(column).cast(pl.Int128)))
    too_large = df.with_columns(pl.col(column).cast(pl.UInt64) + 2**63)
    with pytest.raises(ValueError, match="are too large"):
        validate_triangle(too_large, group_by="lob")
    with pytest.raises(ValueError, match="are too large"):
        ChainLadder(group_by="lob").fit(too_large.drop("paid"), too_large["paid"])
    with pytest.raises(ValueError, match="are too large"):
        list(DiagonalSplit(1, group_by="lob").split(too_large))
    # The limit depends on origin_length.
    large = df.with_columns(pl.col("origin") + 2**60)
    validate_triangle(large, group_by="lob")
    with pytest.raises(ValueError, match="are too large"):
        validate_triangle(large, group_by="lob", origin_length=4)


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
    for bad in (float("nan"), float("inf")):
        invalid = df.with_columns(
            pl.when(pl.col("paid") == 3)
            .then(pl.lit(bad, dtype=pl.Float64))
            .otherwise("paid")
            .alias("paid")
        )
        with pytest.raises(ValueError, match="paid must not contain NaN or infinite"):
            validate_triangle(invalid, group_by="lob", value="paid")


def test_value_that_is_unknown():
    """A null is a cell of the triangle whose value is unknown."""
    ta = load_taylor_ashe()

    def with_null(*cells):
        is_cell = pl.any_horizontal(
            (pl.col("origin") == origin) & (pl.col("dev") == dev)
            for origin, dev in cells
        )
        return ta.with_columns(claims=pl.when(is_cell).then(None).otherwise("claims"))

    # Anywhere up to the latest diagonal, also on it.
    assert validate_triangle(with_null((3, 4), (5, 6), (1, 10)), value="claims") is None
    assert validate_triangle(with_null((2, 1), (2, 2)), value="claims") is None
    # Not on a latest diagonal that is unknown altogether: it is no diagonal
    # of the triangle then.
    diagonal = [(1 + i, 10 - i) for i in range(10)]
    with pytest.raises(ValueError, match="after the latest diagonal with a known") as e:
        validate_triangle(with_null(*diagonal), value="claims")
    assert str(e.value).startswith("claims is null, i.e. unknown, for cells after")
    assert "{'origin': 1, 'dev': 10}" in str(e.value)
    # Every origin period needs a known value.
    with pytest.raises(ValueError, match="for all cells of the following origin") as e:
        validate_triangle(with_null((10, 1)), value="claims")
    assert str(e.value).endswith("drop their rows:\n  {'origin': 10}")
    # The latest diagonal with a known value is that of the group.
    both = stack(a=with_null((5, 6)), b=with_null(*diagonal))
    with pytest.raises(ValueError, match="after the latest diagonal with a known") as e:
        validate_triangle(both, group_by="lob", value="claims")
    assert "'lob': 'b'" in str(e.value)
    assert "'lob': 'a'" not in str(e.value)
    # With origin_length, a diagonal has several cells of an origin period.
    quarterly = pl.DataFrame(
        {
            "origin": [1, 1, 1, 1, 1, 1, 2, 2],
            "dev": [1, 2, 3, 4, 5, 6, 1, 2],
            "claims": [1.0, 2.0, 3.0, 4.0, 5.0, None, 1.0, 2.0],
        }
    )
    assert validate_triangle(quarterly, origin_length=4, value="claims") is None
    later = quarterly.with_columns(
        claims=pl.when(pl.col("dev") == 2, origin=2).then(None).otherwise("claims")
    )
    with pytest.raises(ValueError, match="after the latest diagonal with a known") as e:
        validate_triangle(later, origin_length=4, value="claims")
    assert str(e.value).endswith(
        "unpivoted:\n  {'origin': 1, 'dev': 6}\n  {'origin': 2, 'dev': 2}"
    )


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
    for group_by in (["lob", 2], 3, {"lob"}, iter(["lob"])):
        with pytest.raises(TypeError, match="group_by must be a column name"):
            make_keys("origin", "dev", group_by)
    assert make_keys("origin", "dev", ("lob",)) == make_keys("origin", "dev", "lob")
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
    overrides = pl.DataFrame(
        {name: ["motor"], "dev": [4], "f": [1.4], "sigma": [150.0], "se": [0.04]}
    )
    cl = ChainLadder(
        group_by=name,
        last_n=6,
        smoother=WhittakerHenderson(lamb=1.0),
        factors=overrides,
        tail=Tail(1.02, se=0.01, sigma=5.0),
    ).fit(X, y, sample_weight=weight)
    cv = DiagonalSplit(n_splits=2, group_by=name, diagonals="calendar")
    train, test = next(iter(cv.split(X)))
    model = ChainLadder(group_by=name).fit(X[train], y[train])
    scorer = make_scorer(mean_squared_error, scale="incremental", weighted=True)
    score = scorer(model, X[test], y[test], sample_weight=weight[test])
    by_group = make_scorer(mean_squared_error, cells="latest", by=[name])
    assert cl.smoothing_ is not None
    results = {
        "factors": cl.factors_,
        "smoothing": cl.smoothing_,
        "links": cl.links_,
        "development": cl.predict_development(return_std=True),
        "ultimate": cl.predict_ultimate(return_std=True),
        "total": cl.predict_ultimate(total=True, return_std=True),
        "cashflow": cl.predict_cashflow(),
        "predict": pl.DataFrame(cl.predict(X, return_std=True)),
        "split": pl.DataFrame({"test": test}),
        "scores": pl.DataFrame({"s": [score, by_group(model, X[test], y[test])]}),
        "link_ratios": link_ratios(df, "claims", group_by=name),
        "summary": triangle_summary(
            df.with_columns(w=weight), group_by=name, value="claims", weight="w"
        ),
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


# ----------------------------------------------------------------------------
# triangle_summary
# ----------------------------------------------------------------------------
def _triangles_with_problems() -> pl.DataFrame:
    """Taylor/Ashe in several variants, each with one problem, as groups."""
    ta = load_taylor_ashe()
    is_cell = lambda origin, dev: (pl.col("origin") == origin) & (pl.col("dev") == dev)
    variants = {
        "fine": ta,
        "single diagonal": ta.filter(pl.col("dev") == 1),
        "single cell": ta.head(1),
        "duplicates": pl.concat([ta, ta.head(2)]),
        "gap": ta.filter(~is_cell(3, 4)),
        "short origin": ta.filter(~is_cell(5, 6)),
        "previous value of zero": ta.with_columns(
            claims=pl.when(is_cell(9, 1)).then(0.0).otherwise("claims")
        ),
        "negative previous value": ta.with_columns(
            claims=pl.when(is_cell(9, 1)).then(-1.0).otherwise("claims")
        ),
        "origin period of zeros": ta.with_columns(
            claims=pl.when(pl.col("origin") == 1).then(0.0).otherwise("claims")
        ),
        "first lag of zeros": ta.with_columns(
            claims=pl.when((pl.col("dev") == 1) & (pl.col("origin") < 10))
            .then(0.0)
            .otherwise("claims")
        ),
        "rounding error of zero": ta.with_columns(
            claims=pl.when(is_cell(9, 1)).then(1e-9).otherwise("claims")
        ),
        "triangle of zeros": ta.with_columns(claims=pl.lit(0.0)),
        "no link into the last lag": ta,
        "unknown value": ta.with_columns(
            claims=pl.when(is_cell(3, 4)).then(None).otherwise("claims")
        ),
        "unknown latest value": ta.with_columns(
            claims=pl.when(is_cell(5, 6)).then(None).otherwise("claims")
        ),
        "unknown value at the last lag": ta.with_columns(
            claims=pl.when(is_cell(1, 10)).then(None).otherwise("claims")
        ),
        "unknown youngest origin period": ta.with_columns(
            claims=pl.when(is_cell(10, 1)).then(None).otherwise("claims")
        ),
    }
    variants["excluded link from zero"] = variants["previous value of zero"]
    df = stack(**variants)
    is_lob = lambda lob: pl.col("lob") == lob
    excluded = (is_lob("no link into the last lag") & (pl.col("dev") == 10)) | (
        is_lob("excluded link from zero") & is_cell(9, 2)
    )
    return df.with_columns(w=pl.when(excluded).then(0.0).otherwise(1.0))


def test_triangle_summary():
    df = _triangles_with_problems()
    summary = triangle_summary(df, group_by="lob", value="claims", weight="w")
    assert summary["lob"].to_list() == sorted(df["lob"].unique())
    assert summary.columns == [
        *["lob", "n_origins", "n_cells", "first_dev", "last_dev"],
        *["n_duplicates", "n_gaps", "n_short_origins"],
        *["n_links", "n_factors", "n_missing_factors"],
        *["n_null", "n_negative", "n_from_zero"],
    ]
    rows = {row["lob"]: row for row in summary.iter_rows(named=True)}
    counts = ["n_duplicates", "n_gaps", "n_short_origins"]
    counts += ["n_missing_factors", "n_null", "n_negative", "n_from_zero"]
    fine = rows["fine"]
    assert fine == {
        "lob": "fine",
        "n_origins": 10,
        "n_cells": 55,
        "first_dev": 1,
        "last_dev": 10,
        "n_links": 45,
        "n_factors": 9,
        **dict.fromkeys(counts, 0),
    }
    # Every other group differs from it in the count of its problem.
    expected = {
        "single diagonal": {
            "n_cells": 10,
            "last_dev": 1,
            "n_links": 0,
            "n_factors": 0,
        },
        "single cell": {
            "n_origins": 1,
            "n_cells": 1,
            "last_dev": 1,
            "n_links": 0,
            "n_factors": 0,
        },
        "gap": {"n_cells": 54, "n_gaps": 1, "n_links": 43},
        "short origin": {"n_cells": 54, "n_short_origins": 1, "n_links": 44},
        "previous value of zero": {"n_from_zero": 1},
        "rounding error of zero": {"n_from_zero": 1},
        "excluded link from zero": {"n_links": 44},
        "negative previous value": {"n_negative": 1},
        # Its links lead from zero to zero. The last lag has no other link.
        "origin period of zeros": {"n_factors": 8, "n_missing_factors": 1},
        # No link into the second lag starts from a positive value.
        "first lag of zeros": {
            "n_from_zero": 9,
            "n_factors": 8,
            "n_missing_factors": 1,
        },
        # There are links, but none of them gives a factor.
        "triangle of zeros": {"n_factors": 0, "n_missing_factors": 9},
        "no link into the last lag": {
            "n_links": 44,
            "n_factors": 8,
            "n_missing_factors": 1,
        },
        # The links into and out of the cell do not count.
        "unknown value": {"n_null": 1, "n_links": 43},
        "unknown latest value": {"n_null": 1, "n_links": 44},
        "unknown value at the last lag": {
            "n_null": 1,
            "n_links": 44,
            "n_factors": 8,
            "n_missing_factors": 1,
        },
        "unknown youngest origin period": {"n_null": 1},
    }
    for lob, difference in expected.items():
        assert rows[lob] == {**fine, "lob": lob, **difference}
    assert rows["duplicates"]["n_duplicates"] == 4

    # Without groups, values and weights.
    plain = triangle_summary(load_taylor_ashe())
    assert plain.row(0, named=True) == {
        key: value
        for key, value in fine.items()
        if key not in ("lob", "n_null", "n_negative", "n_from_zero")
    }
    # A dtype without rounding errors has no rounding error of zero.
    cents = df.with_columns((pl.col("claims") * 1e11).round().cast(pl.Int64))
    exact = triangle_summary(cents, group_by="lob", value="claims", weight="w")
    assert exact.filter(lob="rounding error of zero")["n_from_zero"].item() == 0
    # Without values, every link counts for a factor.
    without_values = triangle_summary(df, group_by="lob", weight="w")
    assert without_values.filter(lob="triangle of zeros")["n_factors"].item() == 9
    assert without_values.filter(n_factors=0)["lob"].to_list() == [
        "single cell",
        "single diagonal",
    ]
    # The type of the lag is kept.
    small = df.with_columns(pl.col("dev").cast(pl.UInt8))
    assert triangle_summary(small, group_by="lob").schema["last_dev"] == pl.UInt8


def test_triangle_summary_agrees_with_the_estimator():
    """The counts tell what `fit` and `predict_ultimate` do with a group."""
    df = _triangles_with_problems()
    summary = triangle_summary(df, group_by="lob", value="claims", weight="w")

    def fit(group: pl.DataFrame) -> ChainLadder:
        X, y = group.select("lob", "origin", "dev"), group["claims"]
        return ChainLadder(group_by="lob").fit(X, y, sample_weight=group["w"])

    def fit_and_check_warnings(group: pl.DataFrame, **expected: int) -> ChainLadder:
        """Fit, and check that `fit` warns about exactly the counts given."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cl = fit(group)
        messages = [str(w.message) for w in caught]
        starts = {
            "n_from_zero": f"{expected['n_from_zero']} link(s) start from a value of",
            "n_null": f"y contains null, i.e. cells whose value is unknown: "
            f"{expected['n_null']} cell(s)",
        }
        assert sorted(messages) == sorted(
            next(m for m in messages if m.startswith(start))
            for name, start in starts.items()
            if expected[name]
        )
        return cl

    for row in summary.iter_rows(named=True):
        group = df.filter(lob=row["lob"])
        invalid = row["n_duplicates"] + row["n_gaps"] + row["n_short_origins"]
        # The count of nulls does not tell where they are.
        invalid += row["lob"] == "unknown youngest origin period"
        if invalid or row["n_factors"] == 0 or row["n_negative"]:
            with pytest.raises(ValueError):
                fit(group)
            continue
        cl = fit_and_check_warnings(
            group, n_from_zero=row["n_from_zero"], n_null=row["n_null"]
        )
        if row["n_missing_factors"]:
            with pytest.raises(ValueError, match="needs a development factor"):
                cl.predict_ultimate()
        else:
            assert cl.predict_ultimate().height == row["n_origins"]

    # Leave out the groups that `fit` would refuse.
    counts = ["n_duplicates", "n_gaps", "n_short_origins", "n_negative"]
    good = summary.filter(
        (pl.sum_horizontal(counts) == 0)
        & (pl.col("n_factors") > 0)
        & (pl.col("lob") != "unknown youngest origin period")
    )
    assert good["lob"].to_list() == [
        "excluded link from zero",
        "fine",
        "first lag of zeros",
        "no link into the last lag",
        "origin period of zeros",
        "previous value of zero",
        "rounding error of zero",
        "unknown latest value",
        "unknown value",
        "unknown value at the last lag",
    ]
    cl = fit_and_check_warnings(
        df.join(good, on="lob", how="semi"), n_from_zero=11, n_null=3
    )
    assert cl.factors_["lob"].n_unique() == 10


def test_triangle_summary_starts_at_the_latest_known_value():
    """The lags that a projection needs follow the latest known value."""
    df = pl.DataFrame(
        {
            "origin": [1, 1, 1, 2, 2],
            "dev": [1, 2, 3, 1, 2],
            "claims": [None, 5.0, 6.0, 3.0, None],
        }
    )
    # No link leads into lag 2, which origin period 2 needs from its lag 1.
    row = triangle_summary(df, value="claims").row(0, named=True)
    assert row["n_null"] == 2
    assert row["n_links"] == row["n_factors"] == 1
    assert row["n_missing_factors"] == 1
    with pytest.warns(UserWarning, match="'origin': 2, 'latest_dev': 1"):
        cl = ChainLadder().fit(df.select("origin", "dev"), df["claims"])
    assert cl.factors_["dev"].to_list() == [3]
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict_ultimate()
    # With its latest value, it only needs lag 3.
    known = df.with_columns(pl.col("claims").fill_null(4.0))
    assert triangle_summary(known, value="claims")["n_missing_factors"].item() == 0


def test_machine_epsilon():
    """The dtype tells how large a rounding error of zero can be."""
    eps_32, eps_64 = float(np.finfo(np.float32).eps), float(np.finfo(float).eps)
    floats = [1.0, 2.5]
    for values in (floats, np.array(floats), pl.Series(floats)):
        assert machine_epsilon(values) == eps_64
    for values in (
        np.array(floats, dtype=np.float32),
        pl.Series(floats, dtype=pl.Float32),
    ):
        assert machine_epsilon(values) == eps_32
    exact = [[1, 2], np.array([1, 2]), pl.Series([1, 2]), [True, False]]
    exact += [pl.Series(floats).cast(pl.Decimal(10, 2))]
    # Half precision resolves 0.1%, which is no precision for claims.
    exact += [np.array(floats, dtype=np.float16)]
    for values in exact:
        assert machine_epsilon(values) == 0.0


def test_triangle_summary_errors(df):
    with pytest.raises(ValueError, match=r"df is missing the columns \['lob'\]"):
        triangle_summary(df.drop("lob"), group_by="lob")
    with pytest.raises(TypeError, match="must have an integer dtype"):
        triangle_summary(df.with_columns(pl.col("dev").cast(pl.Float64)))
    with pytest.raises(ValueError, match="origin_length must be a positive integer"):
        triangle_summary(df, origin_length=0)
    for argument in ("value", "weight"):
        with pytest.raises(ValueError, match="df is missing the column 'claims'"):
            triangle_summary(df, **{argument: "claims"})
        with pytest.raises(TypeError, match="lob must be numeric"):
            triangle_summary(df, **{argument: "lob"})
    with pytest.raises(ValueError, match="paid must not contain NaN or infinite"):
        triangle_summary(df.with_columns(paid=pl.lit(float("nan"))), value="paid")
    with pytest.raises(ValueError, match="paid must not contain null, NaN"):
        triangle_summary(df.with_columns(paid=pl.lit(None, pl.Float64)), weight="paid")
    with pytest.raises(ValueError, match="Column 'paid' must not be negative"):
        triangle_summary(df.with_columns(-pl.col("paid")), weight="paid")
