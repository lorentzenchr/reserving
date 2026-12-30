import pickle
import warnings

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal
from sklearn.base import clone
from sklearn.exceptions import NotFittedError, SkipTestWarning
from sklearn.utils import estimator_checks

from reserving import (
    ChainLadder,
    ExponentialDecay,
    Tail,
    WhittakerHenderson,
    link_ratios,
    validate_triangle,
)
from reserving.datasets import load_mortgage, load_taylor_ashe

from ._helpers import (
    STD,
    assert_std_is_the_sum_of_its_parts,
    manual_fit,
    random_triangle,
    stack,
    to_array,
)

RTOL = 1e-12


def xy(df):
    return df.drop("claims"), df["claims"]


@pytest.fixture
def triangle():
    return random_triangle(np.random.default_rng(0), 7)


@pytest.fixture
def two_lobs():
    """Two triangles of different size and scale as groups of one frame."""
    motor = load_taylor_ashe()
    mortgage = load_mortgage().with_columns(pl.col("origin") + 2000)
    return stack(motor=motor, mortgage=mortgage)


# ----------------------------------------------------------------------------
# Estimation of the factors
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [0, 0.5, 1, 1.0, 2, 3.5, -1])
def test_factors_are_weighted_averages_of_link_ratios(triangle, alpha):
    cl = ChainLadder(alpha=alpha).fit(*xy(triangle))
    expected = manual_fit(to_array(triangle), alpha)
    factors = cl.factors_
    assert factors["dev"].to_list() == list(range(2, 8))
    assert factors["n_links"].to_list() == expected["n_links"]
    assert_allclose(factors["volume"], expected["volume"], rtol=RTOL)
    assert_allclose(factors["f"], expected["f"], rtol=RTOL)
    assert_allclose(factors["f_raw"], expected["f"], rtol=RTOL)
    # The last lag has a single link, its sigma is extrapolated.
    assert_allclose(factors["sigma"][:-1], expected["sigma"][:-1], rtol=1e-9)
    assert_allclose(
        factors["se"], factors["sigma"] / factors["volume"].sqrt(), rtol=RTOL
    )
    assert factors["f_smooth"].null_count() == factors.height
    assert factors["source"].unique().to_list() == ["estimated"]


def test_alpha_special_cases(triangle):
    """alpha = 0 is the simple average, alpha = 2 is least squares."""
    array = to_array(triangle)
    for k in range(array.shape[1] - 1):
        used = np.isfinite(array[:, k + 1])
        c0, c1 = array[used, k], array[used, k + 1]
        dev = k + 2
        simple = ChainLadder(alpha=0).fit(*xy(triangle)).factors_.row(k, named=True)
        assert simple["dev"] == dev
        assert_allclose(simple["f"], np.mean(c1 / c0), rtol=RTOL)
        ols = ChainLadder(alpha=2).fit(*xy(triangle)).factors_.row(k, named=True)
        slope = np.linalg.lstsq(c0[:, None], c1, rcond=None)[0][0]
        assert_allclose(ols["f"], slope, rtol=RTOL)


def test_sigma_extrapolation_over_several_lags():
    """Mack's rule is applied repeatedly if several lags have a single link."""
    df = random_triangle(np.random.default_rng(1), 6)
    # Exclude all links into the last three lags but one each.
    weight = (
        df.with_columns(
            weight=pl.when((pl.col("dev") >= 4) & (pl.col("origin") > 1))
            .then(0.0)
            .otherwise(1.0)
        )
    )["weight"]
    cl = ChainLadder().fit(*xy(df), sample_weight=weight)
    assert cl.factors_["n_links"].to_list() == [5, 4, 1, 1, 1]
    variance = (cl.factors_["sigma"] ** 2).to_list()
    for k in (2, 3, 4):
        expected = min(
            variance[k - 1] ** 2 / variance[k - 2], variance[k - 2], variance[k - 1]
        )
        assert_allclose(variance[k], expected, rtol=RTOL)


def test_fitted_attributes(two_lobs):
    cl = ChainLadder(group_by="lob").fit(*xy(two_lobs))
    assert cl.factors_.schema == {
        "lob": pl.String,
        "dev": pl.Int64,
        "n_links": pl.Int64,
        "volume": pl.Float64,
        "f_raw": pl.Float64,
        "f_smooth": pl.Float64,
        "f": pl.Float64,
        "sigma": pl.Float64,
        "se": pl.Float64,
        "source": pl.String,
    }
    assert cl.factors_.height == 9 + 8
    assert cl.factors_.equals(cl.factors_.sort("lob", "dev"))

    assert cl.links_.columns == [
        *["lob", "origin", "dev"],
        *["previous", "link_ratio", "weight", "residual"],
    ]
    assert cl.links_.height == two_lobs.filter(pl.col("dev") > 1).height

    assert cl.cells_.columns == ["lob", "origin", "dev", "value"]
    assert_frame_equal(
        cl.cells_, two_lobs.rename({"claims": "value"}).sort("lob", "origin", "dev")
    )
    assert cl.latest_.columns == ["lob", "origin", "latest_dev", "latest"]
    assert cl.latest_.height == 10 + 9
    latest = cl.latest_.filter(lob="motor")
    assert (latest["origin"] + latest["latest_dev"] == 11).all()


def test_links_agree_with_helper_function(two_lobs):
    """The attribute `links_` and `link_ratios` show the same links."""
    cl = ChainLadder(group_by="lob").fit(*xy(two_lobs))
    expected = (
        link_ratios(two_lobs, "claims", group_by="lob")
        .drop_nulls("previous")
        .sort("lob", "origin", "dev")
    )
    columns = ["lob", "origin", "dev", "previous", "link_ratio"]
    assert_frame_equal(cl.links_.select(columns), expected.select(columns))


def test_residuals_are_standardised(taylor_ashe):
    cl = ChainLadder().fit(*taylor_ashe)
    by_lag = (
        cl.links_.group_by("dev")
        .agg(sum_of_squares=(pl.col("residual") ** 2).sum(), n=pl.len())
        .sort("dev")
    )
    # sigma^2 is the sum of squared raw residuals divided by n - 1.
    assert_allclose(by_lag["sum_of_squares"], by_lag["n"] - 1, rtol=1e-9, atol=1e-9)
    # Volume-weighted residuals sum to zero for alpha = 1.
    weighted = cl.links_.group_by("dev").agg(
        (pl.col("residual") * pl.col("previous").sqrt()).sum()
    )
    assert_allclose(weighted["residual"], 0, atol=1e-6)


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
def test_predict_returns_observed_values_for_training_cells(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    assert_allclose(cl.predict(X), y, rtol=0)
    shuffled = X.with_columns(y=y).sample(fraction=1.0, shuffle=True, seed=3)
    y_pred, y_std = cl.predict(shuffled, return_std=True)
    assert isinstance(y_pred, np.ndarray)
    assert isinstance(y_std, np.ndarray)
    assert_allclose(y_pred, shuffled["y"], rtol=0)
    assert_allclose(y_std, 0, atol=0)
    assert cl.score(X, y) == 1.0


def test_predict_is_consistent_with_predict_development(two_lobs):
    cl = ChainLadder(group_by="lob").fit(*xy(two_lobs))
    development = cl.predict_development(return_std=True)
    assert development.columns == [
        *["lob", "origin", "dev", "calendar", "observed"],
        *["cumulative", "incremental", "std", "std_process", "std_parameter"],
    ]
    assert development.equals(development.sort("lob", "origin", "dev"))
    # Every origin period is developed to the last lag of its group.
    assert development.filter(lob="motor").height == 10 * 10
    assert development.filter(lob="mortgage").height == 9 * 9
    assert development["observed"].sum() == two_lobs.height
    assert_frame_equal(
        development.drop(STD), cl.predict_development(), check_exact=True
    )

    query = development.sample(fraction=1.0, shuffle=True, seed=5)
    y_pred, y_std = cl.predict(query.select("dev", "lob", "origin"), return_std=True)
    assert_allclose(y_pred, query["cumulative"], rtol=0)
    assert_allclose(y_std, query["std"], rtol=0)
    assert_allclose(cl.predict(query), query["cumulative"], rtol=0)

    future = development.filter(~pl.col("observed"))
    observed = development.filter("observed")
    for column in STD:
        assert (future[column] > 0).all()
        assert (observed[column] == 0).all()
    assert_std_is_the_sum_of_its_parts(development)


def test_predict_is_the_recursive_one_step_prediction(taylor_ashe):
    cl = ChainLadder().fit(*taylor_ashe)
    f = dict(cl.factors_.select("dev", "f").iter_rows())
    development = cl.predict_development()
    previous = pl.col("cumulative").shift(1).over("origin", order_by="dev")
    future = development.with_columns(previous=previous).filter(~pl.col("observed"))
    expected = [f[dev] * prev for dev, prev in future.select("dev", "previous").rows()]
    assert_allclose(future["cumulative"], expected, rtol=RTOL)


def test_predict_ultimate(two_lobs):
    cl = ChainLadder(group_by="lob").fit(*xy(two_lobs))
    result = cl.predict_ultimate(return_std=True)
    assert result.columns == [
        *["lob", "origin", "latest_dev", "latest", "ultimate", "reserve"],
        *["std", "std_process", "std_parameter"],
    ]
    assert result.height == 10 + 9
    assert result.equals(result.sort("lob", "origin"))
    assert_frame_equal(result.drop(STD), cl.predict_ultimate(), check_exact=True)
    assert_allclose(result["reserve"], result["ultimate"] - result["latest"])

    development = cl.predict_development(return_std=True)
    last = development.filter(pl.col("dev") == pl.col("dev").max().over("lob"))
    assert_allclose(result["ultimate"], last["cumulative"], rtol=0)
    for column in STD:
        assert_allclose(result[column], last[column], rtol=0)
    assert_std_is_the_sum_of_its_parts(result)

    # The oldest origin period of each group is fully developed.
    oldest = result.filter(pl.col("origin").is_in([1, 2001]))
    assert oldest["reserve"].to_list() == [0.0, 0.0]
    for column in STD:
        assert oldest[column].to_list() == [0.0, 0.0]

    total = cl.predict_ultimate(total=True, return_std=True)
    assert total.columns == ["lob", "latest", "ultimate", "reserve", *STD]
    assert total["lob"].to_list() == ["mortgage", "motor"]
    sums = result.group_by("lob").agg(pl.col("latest", "ultimate", "reserve").sum())
    assert_frame_equal(total.drop(STD), sums.sort("lob"), rel_tol=RTOL)
    assert_frame_equal(
        total.drop(STD), cl.predict_ultimate(total=True), check_exact=True
    )
    assert_std_is_the_sum_of_its_parts(total)
    by_lob = result.group_by("lob")
    root_sum_of_squares = by_lob.agg((pl.col(STD) ** 2).sum().sqrt()).sort("lob")
    plain_sum = by_lob.agg(pl.col(STD).sum()).sort("lob")
    # The process errors of the origin periods are independent.
    assert_allclose(total["std_process"], root_sum_of_squares["std_process"], rtol=RTOL)
    # Origin periods share the estimated factors and are positively correlated.
    for column in ("std", "std_parameter"):
        assert (total[column] > root_sum_of_squares[column]).all()
        assert (total[column] < plain_sum[column]).all()


@pytest.mark.parametrize("tail", [None, Tail(1.03, se=0.01, sigma=20.0)])
def test_increments_and_cash_flows_add_up(two_lobs, tail):
    cl = ChainLadder(group_by="lob", tail=tail).fit(*xy(two_lobs))
    development = cl.predict_development()
    ultimate = cl.predict_ultimate()

    by_origin = development.group_by("lob", "origin").agg(pl.col("incremental").sum())
    assert_allclose(
        by_origin.sort("lob", "origin")["incremental"], ultimate["ultimate"]
    )
    future = development.filter(~pl.col("observed"))
    by_origin = future.group_by("lob", "origin").agg(pl.col("incremental").sum())
    reserves = ultimate.filter(pl.col("reserve") != 0)
    assert_allclose(by_origin.sort("lob", "origin")["incremental"], reserves["reserve"])

    cashflow = cl.predict_cashflow()
    assert cashflow.columns == ["lob", "calendar", "incremental"]
    assert cashflow.equals(cashflow.sort("lob", "calendar"))
    total = cl.predict_ultimate(total=True)
    by_lob = cashflow.group_by("lob").agg(pl.col("incremental").sum()).sort("lob")
    assert_allclose(by_lob["incremental"], total["reserve"])
    # Cash flows start in the calendar period after the latest diagonal.
    n_future = 9 if tail is None else 10
    motor = cashflow.filter(lob="motor")
    assert motor["calendar"].to_list() == list(range(11, 11 + n_future))


def test_calendar(taylor_ashe):
    """The first lag of origin period 0 has calendar position 0."""
    cl = ChainLadder().fit(*taylor_ashe)
    development = cl.predict_development()
    expected = development["origin"] + development["dev"] - 1
    assert development["calendar"].equals(expected.alias("calendar"))
    # The latest diagonal separates observed and future cells.
    assert development.filter("observed")["calendar"].max() == 10
    assert development.filter(~pl.col("observed"))["calendar"].min() == 11


def test_predict_errors(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder()
    for method in (cl.predict_development, cl.predict_ultimate, cl.predict_cashflow):
        with pytest.raises(NotFittedError):
            method()
    with pytest.raises(NotFittedError):
        cl.predict(X)

    cl.fit(X, y)
    with pytest.raises(ValueError, match="origin periods that are not in the training"):
        cl.predict(pl.DataFrame({"origin": [3, 11], "dev": [1, 1]}))
    with pytest.raises(ValueError, match="neither in the training data nor") as excinfo:
        cl.predict(pl.DataFrame({"origin": [3, 3, 3], "dev": [0, 5, 11]}))
    assert "{'origin': 3, 'dev': 0}" in str(excinfo.value)
    assert "{'origin': 3, 'dev': 11}" in str(excinfo.value)
    assert "'dev': 5" not in str(excinfo.value)
    with pytest.raises(ValueError, match=r"X is missing the columns \['dev'\]"):
        cl.predict(X.select("origin"))
    with pytest.raises(TypeError, match=r"X must be a polars\.DataFrame"):
        cl.predict(X.to_numpy())
    with pytest.raises(TypeError, match="must have an integer dtype"):
        cl.predict(X.with_columns(pl.col("dev").cast(pl.Float64)))
    # A string such as "no" would count as True.
    with pytest.raises(TypeError, match="return_std must be True or False, got 'no'"):
        cl.predict(X, return_std="no")
    with pytest.raises(TypeError, match="return_std must be True or False"):
        cl.predict_development(return_std=1)
    with pytest.raises(TypeError, match="return_std must be True or False"):
        cl.predict_ultimate(return_std="yes")
    with pytest.raises(TypeError, match="total must be True or False"):
        cl.predict_ultimate(total="no")

    # Group columns must be convertible to the types of the training data.
    grouped = X.with_columns(lob=pl.lit(1))
    cl = ChainLadder(group_by="lob").fit(grouped, y)
    assert_allclose(cl.predict(grouped.with_columns(pl.col("lob").cast(pl.Int8))), y)
    # Only conversions that cannot change a value are done.
    with pytest.raises(TypeError, match="'lob' of X has dtype String, but the tr"):
        cl.predict(grouped.with_columns(lob=pl.lit("1")))
    with pytest.raises(TypeError, match="'lob' of X has dtype Float64, but the"):
        cl.predict(grouped.with_columns(lob=pl.lit(1.7)))
    with pytest.raises(TypeError, match="'lob' of X has dtype Boolean, but the"):
        cl.predict(grouped.with_columns(lob=pl.lit(value=True)))
    with pytest.raises(ValueError, match="values that cannot be converted to the"):
        cl.predict(grouped.with_columns(lob=pl.lit(2**40)))


# ----------------------------------------------------------------------------
# Invariances
# ----------------------------------------------------------------------------
def test_row_order_does_not_matter(two_lobs):
    rng = np.random.default_rng(11)
    weighted = two_lobs.with_columns(
        weight=pl.Series(rng.uniform(0.5, 2, two_lobs.height))
    )
    shuffled = weighted.sample(fraction=1.0, shuffle=True, seed=7)
    tail = Tail(1.01, se=0.01, sigma=5.0)
    kwargs = {"group_by": "lob", "last_n": 6, "tail": tail}
    a = ChainLadder(**kwargs).fit(weighted, weighted["claims"], weighted["weight"])
    b = ChainLadder(**kwargs).fit(shuffled, shuffled["claims"], shuffled["weight"])
    assert_frame_equal(a.factors_, b.factors_, rel_tol=RTOL)
    assert_frame_equal(a.links_, b.links_, rel_tol=1e-9)
    assert_frame_equal(
        a.predict_ultimate(return_std=True),
        b.predict_ultimate(return_std=True),
        rel_tol=RTOL,
    )


def test_groups_are_fitted_independently(two_lobs):
    tail = Tail(1.02, se=0.01, sigma=30.0)
    kwargs = {"last_n": 7, "tail": tail, "smoother": WhittakerHenderson(lamb=10)}
    together = ChainLadder(group_by="lob", **kwargs).fit(*xy(two_lobs))
    for lob in ("motor", "mortgage"):
        part = two_lobs.filter(lob=lob).drop("lob")
        alone = ChainLadder(**kwargs).fit(*xy(part))

        def of_group(df, lob=lob):
            return df.filter(lob=lob).drop("lob")

        assert_frame_equal(of_group(together.factors_), alone.factors_, rel_tol=RTOL)
        assert_frame_equal(of_group(together.links_), alone.links_, rel_tol=1e-9)
        for kw in ({"return_std": True}, {"total": True, "return_std": True}):
            assert_frame_equal(
                of_group(together.predict_ultimate(**kw)),
                alone.predict_ultimate(**kw),
                rel_tol=RTOL,
            )
        assert_frame_equal(
            of_group(together.predict_development(return_std=True)).drop("calendar"),
            alone.predict_development(return_std=True).drop("calendar"),
            rel_tol=RTOL,
        )
        assert_frame_equal(
            of_group(together.predict_cashflow()).drop("calendar"),
            alone.predict_cashflow().drop("calendar"),
            rel_tol=RTOL,
        )


@pytest.mark.parametrize("alpha", [0, 1, 2])
def test_scale_equivariance(triangle, alpha):
    """Claims in another currency give the same factors and scaled results."""
    X, y = xy(triangle)
    a = ChainLadder(alpha=alpha).fit(X, y)
    b = ChainLadder(alpha=alpha).fit(X, y * 1000)
    assert_allclose(b.factors_["f"], a.factors_["f"], rtol=RTOL)
    assert_allclose(b.factors_["se"], a.factors_["se"], rtol=1e-9)
    assert_frame_equal(
        a.links_, b.links_.with_columns(pl.col("previous") / 1000), rel_tol=1e-8
    )
    for column in ("ultimate", "reserve", *STD):
        assert_allclose(
            b.predict_ultimate(return_std=True)[column],
            a.predict_ultimate(return_std=True)[column] * 1000,
            rtol=1e-9,
        )


def test_shifted_keys_give_the_same_results():
    """Only differences of origin periods and of lags matter."""
    rng = np.random.default_rng(5)
    a = random_triangle(rng, 5)
    b = a.with_columns(pl.col("origin") + 2019, pl.col("dev") - 1)
    cl_a = ChainLadder().fit(*xy(a))
    cl_b = ChainLadder().fit(*xy(b))
    assert cl_b.factors_["dev"].to_list() == [1, 2, 3, 4]
    assert_frame_equal(cl_a.factors_.drop("dev"), cl_b.factors_.drop("dev"))
    assert_frame_equal(
        cl_a.predict_ultimate(return_std=True).drop("origin", "latest_dev"),
        cl_b.predict_ultimate(return_std=True).drop("origin", "latest_dev"),
    )
    assert cl_b.predict_development()["calendar"].min() == 2020


# ----------------------------------------------------------------------------
# Column names and types
# ----------------------------------------------------------------------------
def test_column_names_and_types(taylor_ashe):
    X, y = taylor_ashe
    reference = ChainLadder().fit(X, y)
    renamed = X.select(
        pl.lit("x").alias("line"),
        pl.lit(7, dtype=pl.Int16).alias("region"),
        pl.col("origin").cast(pl.Int32).alias("accident_year"),
        pl.col("dev").cast(pl.UInt8).alias("lag"),
        unused=pl.lit("ignored"),
    )
    cl = ChainLadder(
        origin="accident_year", dev="lag", group_by=["line", "region"], tail=1.1
    ).fit(renamed, y.to_numpy())
    keys = {
        "line": pl.String,
        "region": pl.Int16,
        "accident_year": pl.Int32,
        "lag": pl.UInt8,
    }
    assert dict(cl.cells_.schema) == {**keys, "value": pl.Float64}
    ultimate = cl.predict_ultimate(return_std=False)
    assert ultimate.columns[:3] == ["line", "region", "accident_year"]
    assert ultimate.schema["latest_dev"] == pl.UInt8
    development = cl.predict_development()
    assert {c: development.schema[c] for c in keys} == keys
    assert cl.factors_["lag"].to_list() == list(range(2, 12))
    assert cl.factors_.schema["lag"] == pl.UInt8
    assert_allclose(
        ultimate["ultimate"], reference.predict_ultimate()["ultimate"] * 1.1
    )
    assert cl.predict_cashflow().columns == [
        "line",
        "region",
        "calendar",
        "incremental",
    ]
    total = cl.predict_ultimate(total=True)
    assert total.columns == ["line", "region", "latest", "ultimate", "reserve"]
    # Cells to predict may come with other integer types.
    query = pl.DataFrame({"line": "x", "region": 7, "accident_year": [10], "lag": [11]})
    assert_allclose(cl.predict(query), ultimate["ultimate"][-1])


@pytest.mark.parametrize(
    "convert", [list, np.asarray, pl.Series, lambda y: y.cast(pl.Int64)]
)
def test_y_and_sample_weight_as_array_like(taylor_ashe, convert):
    X, y = taylor_ashe
    reference = ChainLadder().fit(X, y, sample_weight=np.ones(X.height))
    cl = ChainLadder().fit(
        X, convert(y), sample_weight=convert(pl.Series([1] * X.height))
    )
    assert_frame_equal(cl.factors_, reference.factors_)


# ----------------------------------------------------------------------------
# Weights and last_n
# ----------------------------------------------------------------------------
def test_sample_weight(triangle):
    rng = np.random.default_rng(3)
    weight = rng.uniform(0.2, 3, triangle.height)
    weight[rng.choice(triangle.height, size=6, replace=False)] = 0
    df = triangle.with_columns(weight=pl.Series(weight))
    for alpha in (0, 1, 2):
        cl = ChainLadder(alpha=alpha).fit(df, df["claims"], sample_weight=df["weight"])
        expected = manual_fit(to_array(df), alpha, to_array(df, "weight"))
        assert cl.factors_["n_links"].to_list() == expected["n_links"]
        estimable = np.isfinite(expected["f"])
        assert_allclose(cl.factors_["f"].fill_null(np.nan), expected["f"], rtol=RTOL)
        assert cl.factors_["f"].is_not_null().to_list() == estimable.tolist()
        assert_allclose(cl.factors_["volume"], expected["volume"], rtol=RTOL)
        has_sigma = np.isfinite(expected["sigma"])
        assert_allclose(
            cl.factors_["sigma"].to_numpy()[has_sigma],
            np.asarray(expected["sigma"])[has_sigma],
            rtol=1e-9,
        )
    assert_frame_equal(
        cl.links_.select("origin", "dev", "weight"),
        df.filter(pl.col("dev") > 1).select("origin", "dev", "weight"),
    )
    excluded = cl.links_.filter(pl.col("weight") == 0)
    assert excluded["residual"].null_count() == excluded.height


def test_excluded_cell_is_still_used_as_previous_and_latest(taylor_ashe):
    X, y = taylor_ashe
    weight = X.select(
        w=pl.when(pl.col("origin") + pl.col("dev") == 11).then(0.0).otherwise(1.0)
    )["w"]
    cl = ChainLadder().fit(X, y, sample_weight=weight)
    reference = ChainLadder().fit(X, y)
    # The latest diagonal does not enter the factors, but is still the start
    # of the projection.
    assert cl.factors_["n_links"].to_list() == [8, 7, 6, 5, 4, 3, 2, 1, 0]
    assert_frame_equal(cl.latest_, reference.latest_)
    assert cl.factors_["f"][0] != reference.factors_["f"][0]


def test_weight_of_first_cell_has_no_effect(taylor_ashe):
    X, y = taylor_ashe
    weight = X.select(w=pl.when(pl.col("dev") == 1).then(0.0).otherwise(1.0))["w"]
    assert_frame_equal(
        ChainLadder().fit(X, y, sample_weight=weight).factors_,
        ChainLadder().fit(X, y).factors_,
    )


def test_scaling_all_weights(taylor_ashe):
    """Factors do not depend on the scale of the weights, sigma does."""
    X, y = taylor_ashe
    a = ChainLadder().fit(X, y)
    b = ChainLadder().fit(X, y, sample_weight=np.full(X.height, 4.0))
    assert_allclose(b.factors_["f"], a.factors_["f"], rtol=RTOL)
    assert_allclose(b.factors_["se"], a.factors_["se"], rtol=RTOL)
    assert_allclose(b.factors_["sigma"], 2 * a.factors_["sigma"], rtol=RTOL)
    assert_frame_equal(a.links_.drop("weight"), b.links_.drop("weight"), rel_tol=1e-9)


def test_weights_stay_with_their_cells(taylor_ashe):
    """A weight belongs to a cell, also when the triangle grows by a diagonal."""
    X, y = taylor_ashe
    df = X.with_columns(
        claims=y,
        weight=pl.when((pl.col("origin") == 2) & (pl.col("dev") == 3))
        .then(0.0)
        .otherwise(1.0),
    )
    grown = ChainLadder().fit(df, df["claims"], sample_weight=df["weight"])
    earlier = df.filter(pl.col("origin") + pl.col("dev") <= 10)
    before = ChainLadder().fit(
        earlier, earlier["claims"], sample_weight=earlier["weight"]
    )
    assert_frame_equal(
        before.links_.drop("residual"),
        grown.links_.join(before.links_, on=["origin", "dev"], how="semi").drop(
            "residual"
        ),
    )
    excluded = grown.links_.filter(pl.col("weight") == 0)
    assert excluded.select("origin", "dev").rows() == [(2, 3)]


@pytest.mark.parametrize("last_n", [1, 3, 9, 20])
def test_last_n_is_a_sample_weight(taylor_ashe, last_n):
    X, y = taylor_ashe
    weight = X.select(
        w=(pl.col("origin") + pl.col("dev") > 11 - last_n).cast(pl.Float64)
    )["w"]
    cl = ChainLadder(last_n=last_n).fit(X, y)
    expected = ChainLadder().fit(X, y, sample_weight=weight)
    assert_frame_equal(cl.factors_, expected.factors_)
    assert_frame_equal(cl.links_, expected.links_)
    assert cl.factors_["n_links"].max() == min(last_n, 9)
    if last_n >= 9:
        assert_frame_equal(cl.factors_, ChainLadder().fit(X, y).factors_)


def test_last_n_combines_with_sample_weight(taylor_ashe):
    X, y = taylor_ashe
    rng = np.random.default_rng(2)
    weight = pl.Series(rng.uniform(0.5, 2, X.height))
    in_window = X.select(
        w=(pl.col("origin") + pl.col("dev") > 11 - 4).cast(pl.Float64)
    )["w"]
    cl = ChainLadder(last_n=4).fit(X, y, sample_weight=weight)
    expected = ChainLadder().fit(X, y, sample_weight=weight * in_window)
    assert_frame_equal(cl.factors_, expected.factors_)


def test_last_n_counts_from_the_latest_diagonal_of_each_group():
    rng = np.random.default_rng(8)
    old = random_triangle(rng, 6)  # latest diagonal: origin + dev = 7
    new = random_triangle(rng, 6, first_origin=4)  # latest diagonal: 10
    together = ChainLadder(group_by="lob", last_n=2).fit(*xy(stack(old=old, new=new)))
    for lob, df in (("old", old), ("new", new)):
        alone = ChainLadder(last_n=2).fit(*xy(df))
        assert_frame_equal(
            together.factors_.filter(lob=lob).drop("lob"), alone.factors_
        )
        assert alone.factors_["n_links"].to_list() == [2, 2, 2, 2, 1]


def test_origin_length():
    """Annual origin periods with quarterly development."""
    rng = np.random.default_rng(4)
    rows = []
    # 3 accident years, observed until the end of year 2, i.e. 12 quarters.
    for year in range(3):
        cumulative = 0.0
        for quarter in range(12 - 4 * year):
            cumulative += rng.uniform(50, 150) * 0.8**quarter
            rows.append((year, quarter, cumulative))
    df = pl.DataFrame(rows, schema=["origin", "dev", "claims"], orient="row")

    cl = ChainLadder(origin_length=4, last_n=4).fit(*xy(df))
    development = cl.predict_development()
    assert development["calendar"].equals(
        (4 * development["origin"] + development["dev"]).alias("calendar")
    )
    assert development.filter("observed")["calendar"].max() == 11
    assert development.filter(~pl.col("observed"))["calendar"].min() == 12
    assert development.height == 3 * 12
    # The last 4 diagonals are the last 4 quarters of every accident year.
    used = cl.links_.filter(pl.col("weight") > 0)
    assert (4 * used["origin"] + used["dev"] >= 8).all()
    # Year 2 has only 4 cells, i.e. 3 links.
    assert used.height == 4 + 4 + 3
    unused = cl.links_.filter(pl.col("weight") == 0)
    assert (4 * unused["origin"] + unused["dev"] < 8).all()
    # Year 2 has to be developed from quarter 3 to quarter 11.
    cashflow = cl.predict_cashflow()
    assert cashflow["calendar"].to_list() == list(range(12, 20))
    assert_allclose(
        cashflow["incremental"].sum(), cl.predict_ultimate(total=True)["reserve"]
    )

    # With origin_length=1, these cells are not on common diagonals.
    with pytest.raises(ValueError, match="origin_length=1 is not the number of"):
        ChainLadder(last_n=4).fit(*xy(df))


# ----------------------------------------------------------------------------
# Data that cannot be handled
# ----------------------------------------------------------------------------
def test_previous_value_must_not_be_negative(taylor_ashe):
    X, y = taylor_ashe
    claims = _with_value(X, y, origin=4, dev=2, value=-5.0)
    with pytest.raises(
        ValueError, match="previous cumulative value must not be negative"
    ) as excinfo:
        ChainLadder().fit(X, claims)
    assert "{'origin': 4, 'dev': 3, 'exposure': -5.0," in str(excinfo.value)
    # The link out of this cell can be excluded.
    cl = ChainLadder().fit(X, claims, sample_weight=_without_link(X, origin=4, dev=3))
    assert cl.factors_["n_links"][1] == 7


# ----------------------------------------------------------------------------
# Cumulative values of zero
# ----------------------------------------------------------------------------
def _with_value(X, y, *, origin, dev, value):
    """y with the value of one cell replaced."""
    is_cell = (pl.col("origin") == origin) & (pl.col("dev") == dev)
    return X.select(y=pl.when(is_cell).then(value).otherwise(y))["y"]


def _without_link(X, *, origin, dev):
    """Weights that exclude the link into one cell."""
    is_cell = (pl.col("origin") == origin) & (pl.col("dev") == dev)
    return X.select(w=pl.when(is_cell).then(0.0).otherwise(1.0))["w"]


def _lag_2(cl):
    return cl.factors_.filter(dev=2).row(0, named=True)


def test_link_from_zero_enters_the_factor_by_sums(raa):
    """alpha=1: the factor is the ratio of the column sums, zeros included."""
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    with pytest.warns(UserWarning, match="1 link.s. start from a value of zero") as w:
        cl = ChainLadder().fit(X, claims)
    assert len(w) == 1
    assert "through the sums" in str(w[0].message)
    assert "{'origin': 1984, 'dev': 2}" in str(w[0].message)

    # The nine origin periods 1981 to 1989 are observed at the lags 1 and 2.
    lags = to_array(X.with_columns(claims=claims))[:9, :2]
    previous, value = lags[:, 0], lags[:, 1]
    assert previous[3] == 0
    assert value[3] == 11555
    lag_2 = _lag_2(cl)
    assert lag_2["n_links"] == 9
    assert_allclose(lag_2["volume"], previous.sum(), rtol=RTOL)
    assert_allclose(lag_2["f"], value.sum() / previous.sum(), rtol=RTOL)
    # The fitted values of the lag add up to the observed ones.
    assert_allclose((lag_2["f"] * previous).sum(), value.sum(), rtol=RTOL)

    # sigma: the other eight links, with their residuals against this factor.
    used = previous > 0
    squared_error = previous[used] * (value[used] / previous[used] - lag_2["f"]) ** 2
    sigma = np.sqrt(squared_error.sum() / (used.sum() - 1))
    assert_allclose(lag_2["sigma"], sigma, rtol=RTOL)
    assert_allclose(lag_2["se"], sigma / np.sqrt(previous.sum()), rtol=RTOL)
    links = cl.links_.filter(dev=2)
    assert links.filter(origin=1984).select("link_ratio", "residual").row(0) == (
        None,
        None,
    )
    assert links["residual"].null_count() == 1
    assert_allclose((links["residual"] ** 2).sum(), used.sum() - 1, rtol=RTOL)

    # Without the link, the claims after the zero are missing in the factor.
    excluded = ChainLadder().fit(
        X, claims, sample_weight=_without_link(X, origin=1984, dev=2)
    )
    assert_allclose(
        _lag_2(excluded)["f"], (value.sum() - 11555) / previous.sum(), rtol=RTOL
    )
    assert _lag_2(excluded)["f"] < 0.85 * lag_2["f"]
    # The other lags do not notice, and the standard errors are defined.
    assert_frame_equal(
        cl.factors_.filter(pl.col("dev") > 2),
        ChainLadder().fit(X, y).factors_.filter(pl.col("dev") > 2),
        rel_tol=RTOL,
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert total["std"].item() > 0
    assert_std_is_the_sum_of_its_parts(total)


@pytest.mark.parametrize("alpha", [1, 1.5, 2, 3])
def test_link_from_zero_is_the_limit_of_a_small_value(raa, alpha):
    """Richman and Wüthrich (2026), eq. (2.16), and its analogue for alpha > 1."""
    X, y = raa
    fits = []
    for value in (0.0, 1e-12):
        claims = _with_value(X, y, origin=1984, dev=1, value=value)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fits.append(ChainLadder(alpha=alpha).fit(X, claims))
    assert_allclose(fits[0].factors_["f"], fits[1].factors_["f"], rtol=1e-7)
    assert_allclose(fits[0].factors_["volume"], fits[1].factors_["volume"], rtol=1e-7)


def _zero_tolerance(y, dtype):
    """Largest absolute value that counts as a rounding error of zero."""
    epsilon = np.finfo(np.float32 if dtype == pl.Float32 else np.float64).eps
    return 100 * float(epsilon) * y.abs().max()


@pytest.mark.parametrize("dtype", [pl.Float64, pl.Float32])
@pytest.mark.parametrize("sign", [1, -1])
def test_rounding_error_of_zero_counts_as_zero(raa, dtype, sign):
    """E.g. 0.1 + 0.2 - 0.3 = 5.6e-17 as the sum of amounts that cancel."""
    X, y = raa
    # The values of the triangle are integers below 2^24, so exact as Float32.
    y = y.cast(dtype)
    tolerance = _zero_tolerance(y, dtype)
    assert tolerance == pytest.approx(
        6.0e-10 if dtype == pl.Float64 else 0.32, rel=0.01
    )
    with pytest.warns(UserWarning, match="1 link.s. start from a value of zero"):
        zero = ChainLadder().fit(X, _with_value(X, y, origin=1984, dev=1, value=0.0))
    for value in (5.6e-17, 0.99 * tolerance):
        claims = _with_value(X, y, origin=1984, dev=1, value=sign * value).cast(dtype)
        with pytest.warns(UserWarning, match="1 link.s. start from a value of zero"):
            cl = ChainLadder().fit(X, claims)
        assert_frame_equal(cl.factors_, zero.factors_)
        assert_frame_equal(cl.links_, zero.links_)
        assert_frame_equal(cl.cells_, zero.cells_)

    # A value above the tolerance is a value: a regular link, or an error.
    claims = _with_value(X, y, origin=1984, dev=1, value=sign * 1.01 * tolerance)
    if sign == -1:
        with pytest.raises(ValueError, match="must not be negative"):
            ChainLadder().fit(X, claims.cast(dtype))
        return
    cl = ChainLadder().fit(X, claims.cast(dtype))  # no warning
    assert _lag_2(cl)["n_links"] == 9
    assert cl.links_.filter(origin=1984, dev=2)["link_ratio"].item() > 1e4
    assert _lag_2(cl)["sigma"] > 10 * _lag_2(zero)["sigma"]


def test_rounding_error_of_zero_depends_on_the_input(raa):
    """A dtype without rounding errors has none, as have other units."""
    X, y = raa
    # In units of 1e-10, a value of 1 is below what Float64 resolves at the
    # largest value of the triangle. As an integer, it is a value.
    large = (y.cast(pl.Int64) * 10**10).rename("claims")
    claims = _with_value(X, large, origin=1984, dev=1, value=1)
    assert claims.dtype == pl.Int64
    as_int = [claims, claims.cast(pl.Decimal(38, 0)), claims.to_numpy()]
    for exact in [*as_int, claims.to_list()]:
        cl = ChainLadder().fit(X, exact)  # no warning
        assert _lag_2(cl)["n_links"] == 9
        assert cl.cells_.filter(origin=1984, dev=1)["value"].item() == 1.0
    as_float = [
        claims.cast(pl.Float64),
        [float(c) for c in claims],
        claims.to_numpy() * 1.0,
    ]
    as_float += [claims.cast(pl.Float32), claims.to_numpy().astype(np.float32)]
    for rounded in as_float:
        with pytest.warns(UserWarning, match="1 link.s. start from a value of zero"):
            cl = ChainLadder().fit(X, rounded)
        assert cl.cells_.filter(origin=1984, dev=1)["value"].item() == 0.0

    # Zero is relative to the largest value of the group: the result does not
    # depend on the unit, nor on the other groups.
    small = _with_value(X, y, origin=1984, dev=1, value=1e-3)
    tiny = _with_value(X, y, origin=1984, dev=1, value=1e-12)
    regular = ChainLadder().fit(X, small)
    both = stack(
        a=X.with_columns(claims=small),
        b=X.with_columns(claims=tiny * 1e12),
        c=X.with_columns(claims=tiny * 1e-30),
    )
    with pytest.warns(UserWarning, match="2 link.s. start from a value") as w:
        cl = ChainLadder(group_by="lob").fit(*xy(both))
    assert "'lob': 'a'" not in str(w[0].message)
    factors = cl.factors_.partition_by("lob", as_dict=True, include_key=False)
    assert_frame_equal(factors[("a",)], regular.factors_, rel_tol=RTOL)
    assert_allclose(factors[("b",)]["f"], factors[("c",)]["f"], rtol=RTOL)
    assert factors[("b",)]["n_links"].to_list() == factors[("c",)]["n_links"].to_list()


def test_decimal_y_keeps_its_dtype(raa):
    """The observed claims stay exact, the estimation runs in Float64."""
    X, y = raa
    # Amounts in cents, and rows in another order than the stored cells.
    df = X.with_columns(claims=(y + 0.1).round(2)).sample(fraction=1, seed=1)
    dtype = pl.Decimal(38, 2)
    exact = df["claims"].cast(dtype)
    cl = ChainLadder().fit(df.drop("claims"), exact)
    reference = ChainLadder().fit(*xy(df))

    assert cl.cells_.schema["value"] == cl.latest_.schema["latest"] == dtype
    assert_frame_equal(
        cl.cells_,
        df.sort("origin", "dev")
        .select("origin", "dev", value=exact.name)
        .cast({"value": dtype}),
    )
    as_float = pl.col(pl.Decimal).cast(pl.Float64)
    assert_frame_equal(cl.cells_.with_columns(as_float), reference.cells_)
    assert_frame_equal(cl.latest_.with_columns(as_float), reference.latest_)
    assert_frame_equal(cl.factors_, reference.factors_)
    assert_frame_equal(cl.links_, reference.links_)

    # Observed claims are exact, predictions are Float64.
    ultimate = cl.predict_ultimate(return_std=True)
    assert ultimate.schema["latest"] == dtype
    assert set(ultimate.drop("origin", "latest_dev", "latest").dtypes) == {pl.Float64}
    assert_frame_equal(
        ultimate.with_columns(as_float), reference.predict_ultimate(return_std=True)
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert total["latest"].item() == sum(cl.latest_["latest"].to_list())
    assert_frame_equal(
        total.with_columns(as_float),
        reference.predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )
    assert_frame_equal(
        cl.predict_development(return_std=True),
        reference.predict_development(return_std=True),
    )
    assert_frame_equal(cl.predict_cashflow(), reference.predict_cashflow())
    predicted = cl.predict(X)
    assert predicted.dtype == np.float64
    assert_allclose(predicted, reference.predict(X), rtol=RTOL)

    # Every other dtype is stored as the estimation uses it.
    for other in (pl.Float32, pl.Int64):
        cl = ChainLadder().fit(X, y.cast(other))
        assert cl.cells_.schema["value"] == cl.latest_.schema["latest"] == pl.Float64
    # A latest value of zero is reported as it is.
    is_cell = (pl.col("origin") == 1990) & (pl.col("dev") == 1)
    claims = X.select(y=pl.when(is_cell).then(0.0).otherwise(y).cast(dtype))["y"]
    with pytest.warns(UserWarning, match=r"'latest': Decimal\('0.00'\)"):
        ChainLadder().fit(X, claims)


@pytest.mark.parametrize("alpha", [1.5, 2, 3])
def test_link_from_zero_has_no_influence_for_alpha_above_one(raa, alpha):
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    with pytest.warns(UserWarning, match="has no influence on the") as w:
        cl = ChainLadder(alpha=alpha).fit(X, claims)
    assert len(w) == 1
    assert f"alpha={float(alpha)!r}, i.e. above 1" in str(w[0].message)
    assert ("enters sigma" in str(w[0].message)) == (alpha == 2)
    excluded = ChainLadder(alpha=alpha).fit(
        X, claims, sample_weight=_without_link(X, origin=1984, dev=2)
    )
    lag_2, lag_2_excluded = _lag_2(cl), _lag_2(excluded)
    # The link counts where it enters sigma.
    assert lag_2["n_links"] == (9 if alpha == 2 else 8)
    assert lag_2_excluded["n_links"] == 8
    for column in ("volume", "f"):
        assert_allclose(lag_2[column], lag_2_excluded[column], rtol=RTOL)
    residual = cl.links_.filter(origin=1984, dev=2)["residual"].item()
    if alpha == 2:
        # The variance of the model does not depend on the previous value, so
        # the link is an observation of sigma, with the residual 11555 - f * 0.
        assert_allclose(
            8 * lag_2["sigma"] ** 2,
            7 * lag_2_excluded["sigma"] ** 2 + 11555**2,
            rtol=RTOL,
        )
        assert_allclose(residual, 11555 / lag_2["sigma"], rtol=RTOL)
        assert_allclose((cl.links_.filter(dev=2)["residual"] ** 2).sum(), 8, rtol=RTOL)
    else:
        assert_allclose(lag_2["sigma"], lag_2_excluded["sigma"], rtol=RTOL)
        assert residual is None


@pytest.mark.parametrize("alpha", [0, 0.5, -1])
def test_link_from_zero_has_no_factor_for_alpha_below_one(raa, alpha):
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    with pytest.raises(
        ValueError, match="previous cumulative value is zero for links"
    ) as excinfo:
        ChainLadder(alpha=alpha).fit(X, claims)
    assert f"alpha={float(alpha)!r}, i.e. below 1" in str(excinfo.value)
    assert "{'origin': 1984, 'dev': 2, 'exposure': 0.0, 'increment': 11555.0," in str(
        excinfo.value
    )
    # The link can be excluded, as the message says.
    weight = _without_link(X, origin=1984, dev=2)
    excluded = ChainLadder(alpha=alpha).fit(X, claims, sample_weight=weight)
    assert _lag_2(excluded)["n_links"] == 8


@pytest.mark.parametrize(
    ("alpha", "value"), [(0, 0.0), (0.5, 0.0), (0, -5.0), (1, -5.0), (2, -5.0)]
)
def test_unusable_link_into_a_lag_with_given_factor(raa, alpha, value):
    """The estimate of the lag is not needed, so the link is left out."""
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=value)
    with pytest.raises(ValueError, match="previous cumulative value"):
        ChainLadder(alpha=alpha).fit(X, claims)
    given = pl.DataFrame({"dev": [2], "f": [3.5], "sigma": [150.0], "se": [1.0]})
    cl = ChainLadder(alpha=alpha, factors=given).fit(X, claims)  # no warning
    lag_2 = _lag_2(cl)
    assert (lag_2["f"], lag_2["sigma"], lag_2["source"]) == (3.5, 150.0, "override")
    link = cl.links_.filter(origin=1984, dev=2).row(0, named=True)
    assert (link["weight"], link["residual"]) == (0.0, None)
    # The estimate that stays visible is the one without the link.
    excluded = ChainLadder(alpha=alpha).fit(
        X, claims, sample_weight=_without_link(X, origin=1984, dev=2)
    )
    assert_allclose(lag_2["f_raw"], _lag_2(excluded)["f"], rtol=RTOL)
    assert cl.predict_ultimate(total=True, return_std=True)["std"].item() > 0

    # A factor that is given for another lag or another group does not help.
    other_lag = given.with_columns(dev=pl.lit(3))
    with pytest.raises(ValueError, match="previous cumulative value"):
        ChainLadder(alpha=alpha, factors=other_lag).fit(X, claims)
    both = stack(a=X.with_columns(claims=claims), b=X.with_columns(claims=claims))
    for_a = given.with_columns(lob=pl.lit("a"))
    with pytest.raises(ValueError, match="previous cumulative value") as excinfo:
        ChainLadder(alpha=alpha, group_by="lob", factors=for_a).fit(*xy(both))
    assert "'lob': 'b'" in str(excinfo.value)
    assert "'lob': 'a'" not in str(excinfo.value)
    ChainLadder(alpha=alpha, group_by="lob", factors=given).fit(*xy(both))


def test_no_warning_for_a_link_from_zero_into_a_lag_with_given_factor(raa):
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    given = pl.DataFrame({"dev": [2], "f": [3.5]})
    cl = ChainLadder(factors=given).fit(X, claims)
    # The link can be used, so it stays in the estimate.
    assert cl.links_.filter(origin=1984, dev=2)["weight"].item() == 1.0
    with pytest.warns(UserWarning, match="start from a value of zero"):
        estimated = ChainLadder().fit(X, claims)
    assert_allclose(_lag_2(cl)["f_raw"], _lag_2(estimated)["f"], rtol=RTOL)

    # A factor that is given for another group does not silence the warning.
    both = stack(a=X.with_columns(claims=claims), b=X.with_columns(claims=claims))
    for_a = given.with_columns(lob=pl.lit("a"))
    with pytest.warns(UserWarning, match="1 link.s. start from a value") as w:
        ChainLadder(group_by="lob", factors=for_a).fit(*xy(both))
    assert "'lob': 'b'" in str(w[0].message)
    assert "'lob': 'a'" not in str(w[0].message)


def test_no_warning_for_a_link_from_zero_outside_of_last_n(raa):
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    # The link into lag 2 of 1984 lies on the 5th diagonal of 10.
    with pytest.warns(UserWarning, match="start from a value of zero"):
        ChainLadder(last_n=6).fit(X, claims)
    cl = ChainLadder(last_n=5).fit(X, claims)
    assert cl.links_.filter(origin=1984, dev=2)["weight"].item() == 0.0
    assert _lag_2(cl)["n_links"] == 5


@pytest.mark.parametrize("alpha", [1, 2])
def test_weight_of_a_link_from_zero(raa, alpha):
    """The weight multiplies what the link adds to the factor and to sigma."""
    X, y = raa
    claims = _with_value(X, y, origin=1984, dev=1, value=0.0)
    is_link = (pl.col("origin") == 1984) & (pl.col("dev") == 2)
    weight = X.select(w=pl.when(is_link).then(2.5).otherwise(1.0))["w"]
    with pytest.warns(UserWarning, match="1 link.s. start from a value of zero"):
        cl = ChainLadder(alpha=alpha).fit(X, claims, sample_weight=weight)
    excluded = ChainLadder(alpha=alpha).fit(
        X, claims, sample_weight=_without_link(X, origin=1984, dev=2)
    )
    lag_2, lag_2_excluded = _lag_2(cl), _lag_2(excluded)
    residual = cl.links_.filter(is_link)["residual"].item()
    if alpha == 1:
        volume = lag_2_excluded["volume"]
        assert_allclose(
            lag_2["f"], lag_2_excluded["f"] + 2.5 * 11555 / volume, rtol=RTOL
        )
        assert residual is None
    else:
        assert_allclose(
            8 * lag_2["sigma"] ** 2,
            7 * lag_2_excluded["sigma"] ** 2 + 2.5 * 11555**2,
            rtol=RTOL,
        )
        assert_allclose(residual, 11555 * 2.5**0.5 / lag_2["sigma"], rtol=RTOL)


@pytest.mark.parametrize("alpha", [0, 1, 2])
def test_link_from_zero_to_zero_is_not_used(taylor_ashe, alpha):
    """An origin period without any claims changes nothing."""
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    nothing = pl.DataFrame(
        {"origin": [0] * 10, "dev": range(1, 11), "claims": [0.0] * 10}
    )
    cl = ChainLadder(alpha=alpha).fit(*xy(pl.concat([nothing, df])))  # no warning
    reference = ChainLadder(alpha=alpha).fit(X, y)
    assert_frame_equal(cl.factors_, reference.factors_, rel_tol=RTOL)
    links = cl.links_.filter(origin=0)
    assert links["link_ratio"].null_count() == links.height == 9
    assert links["residual"].null_count() == 9
    assert_frame_equal(
        cl.predict_ultimate(total=True, return_std=True),
        reference.predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )


@pytest.mark.parametrize("alpha", [1, 2])
def test_lag_whose_links_all_start_from_zero(alpha):
    """There is no factor, as for a lag without links."""
    df = pl.DataFrame(
        {
            "origin": [1, 1, 1, 1, 2, 2, 2, 3, 3, 4],
            "dev": [1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
            "claims": [0.0, 5.0, 9.0, 10.0, 0.0, 7.0, 14.0, 0.0, 6.0, 0.0],
        }
    )
    with pytest.warns(UserWarning) as w:
        cl = ChainLadder(alpha=alpha).fit(*xy(df))
    assert [str(warning.message)[:30] for warning in w] == [
        "3 link(s) start from a value o",
        "The latest observed value of 1",
    ]
    message = str(w[0].message)
    assert "This does not hold for the following lags. They have no factor" in message
    assert message.endswith("factors:\n  {'dev': 2}")
    lag_2 = _lag_2(cl)
    assert (lag_2["n_links"], lag_2["volume"], lag_2["f"]) == (3, 0.0, None)
    assert (lag_2["sigma"], lag_2["se"]) == (None, None)
    assert cl.links_.filter(dev=2)["residual"].null_count() == 3
    lag_3, lag_4 = cl.factors_.filter(pl.col("dev") > 2).iter_rows(named=True)
    assert lag_3["f"] == pytest.approx(23 / 12 if alpha == 1 else 143 / 74)
    # sigma of the last lag is not extrapolated from a lag without sigma.
    assert lag_3["sigma"] > 0
    assert (lag_4["f"], lag_4["sigma"]) == (pytest.approx(10 / 9), None)
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict_ultimate()
    # With the factor given, the warning is gone and the projection works.
    given = pl.DataFrame({"dev": [2], "f": [2.0]})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The latest observed value")
        cl = ChainLadder(alpha=alpha, factors=given).fit(*xy(df))
    assert cl.predict_ultimate()["ultimate"].to_list() == pytest.approx(
        [10.0, 14 * 10 / 9, 6 * lag_3["f"] * 10 / 9, 0.0]
    )
    # A triangle of zeros only has no factor at all.
    with pytest.raises(ValueError, match="starts from a positive value"):
        ChainLadder(alpha=alpha).fit(df.drop("claims"), [0.0] * df.height)


def test_sigma_extrapolation_counts_the_links_in_sigma(taylor_ashe):
    """One link with a positive previous value is a single link for sigma."""
    X, y = taylor_ashe
    claims = _with_value(X, y, origin=2, dev=8, value=0.0)
    with pytest.warns(UserWarning, match="start from a value of zero"):
        cl = ChainLadder().fit(X, claims)
    factors = cl.factors_.filter(pl.col("dev") >= 7)
    assert factors["n_links"].to_list() == [4, 3, 2, 1]
    sigma2 = (factors["sigma"] ** 2).to_list()
    for k in (2, 3):  # the lags 9 and 10
        expected = min(sigma2[k - 1] ** 2 / sigma2[k - 2], sigma2[k - 2], sigma2[k - 1])
        assert_allclose(sigma2[k], expected, rtol=RTOL)


def test_data_without_links():
    diagonal = pl.DataFrame({"origin": [1, 2, 3], "dev": [3, 2, 1]})
    with pytest.raises(
        ValueError, match=r"No development factor can be estimated.*positive value\.$"
    ):
        ChainLadder().fit(diagonal, [3.0, 2.0, 1.0])
    # A tail alone does not help: the lags before it have no factor.
    cl = ChainLadder(tail=1.5).fit(diagonal, [3.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict_ultimate()
    # It does, if all origin periods are at the last lag.
    last_lag = pl.DataFrame({"origin": [1, 2, 3], "dev": [3, 3, 3]})
    cl = ChainLadder(tail=1.5).fit(last_lag, [3.0, 2.0, 1.0])
    assert cl.predict_ultimate()["ultimate"].to_list() == [4.5, 3.0, 1.5]

    grouped = pl.DataFrame(
        {"lob": ["a", "a", "b"], "origin": [1, 1, 1], "dev": [1, 2, 1]}
    )
    with pytest.raises(ValueError, match="for the following groups") as excinfo:
        ChainLadder(group_by="lob").fit(grouped, [1.0, 2.0, 1.0])
    assert "{'lob': 'b'}" in str(excinfo.value)
    assert "{'lob': 'a'}" not in str(excinfo.value)
    # The same holds with a smoother or a tail from a curve.
    no_links = grouped.filter(pl.col("dev") == 1)
    cl = ChainLadder(group_by="lob", smoother=WhittakerHenderson())
    with pytest.raises(ValueError, match="No development factor can be estimated"):
        cl.fit(no_links, [1.0, 1.0])
    y = [100.0, 150.0, 165.0, 170.0, 80.0, 120.0, 132.0, 50.0, 75.0, 7.0]
    grouped = pl.DataFrame(
        {
            "lob": ["a"] * 9 + ["b"],
            "origin": [1, 1, 1, 1, 2, 2, 2, 3, 3, 1],
            "dev": [1, 2, 3, 4, 1, 2, 3, 1, 2, 1],
        }
    )
    cl = ChainLadder(group_by="lob", tail=Tail(ExponentialDecay()))
    with pytest.raises(
        ValueError, match="tail factor cannot be estimated for"
    ) as excinfo:
        cl.fit(grouped, y)
    assert "{'lob': 'b'}" in str(excinfo.value)


def test_missing_factor_is_reported_by_predict(taylor_ashe):
    X, y = taylor_ashe
    weight = X.select(w=pl.when(pl.col("dev") == 6).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder().fit(X, y, sample_weight=weight)
    row = cl.factors_.filter(dev=6).row(0, named=True)
    assert row["n_links"] == 0
    assert row["f"] is None
    assert row["volume"] == 0
    for method in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match="needs a development factor") as excinfo:
            method()
        assert "{'dev': 6}" in str(excinfo.value)
    assert "can be supplied with the parameter `factors`" in str(excinfo.value)


def test_missing_factor_only_matters_for_cells_that_need_it(two_lobs):
    """`predict` and `score` do not fail for cells that can be predicted."""
    X, y = two_lobs.drop("claims"), two_lobs["claims"]
    excluded = (pl.col("dev") == 6) & (pl.col("lob") == "mortgage")
    weight = X.select(w=pl.when(excluded).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder(group_by="lob").fit(X, y, sample_weight=weight)
    reference = ChainLadder(group_by="lob").fit(X, y)

    # Observed cells.
    assert_allclose(cl.predict(X), y)
    assert cl.score(X, y) == 1.0
    assert_allclose(cl.predict(X, return_std=True)[1], 0)

    def cells(lob, origin, dev):
        return pl.DataFrame({"lob": [lob], "origin": [origin], "dev": [dev]})

    # The other group is not affected at all.
    motor = cells("motor", 9, 10)
    assert_allclose(cl.predict(motor), reference.predict(motor), rtol=RTOL)
    assert_allclose(
        cl.predict(motor, return_std=True), reference.predict(motor, return_std=True)
    )
    # Origin 2002 of mortgage is at lag 8 and only needs the factor of lag 9, ...
    late = cells("mortgage", 2002, 9)
    assert_allclose(cl.predict(late), reference.predict(late), rtol=RTOL)
    # ... origin 2004 is at lag 6 and does not need the factor of lag 6 either, ...
    assert_allclose(
        cl.predict(cells("mortgage", 2004, 9)),
        reference.predict(cells("mortgage", 2004, 9)),
        rtol=RTOL,
    )
    # ... but origin 2005 is at lag 5 and does.
    for dev in (6, 9):
        with pytest.raises(ValueError, match="needs a development factor") as excinfo:
            cl.predict(cells("mortgage", 2005, dev))
        assert "{'lob': 'mortgage', 'dev': 6}" in str(excinfo.value)
    # Results for all origin periods need all factors.
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict_ultimate()


def test_trailing_lag_without_factor_does_not_end_the_development(taylor_ashe):
    """The end of development is the last observed lag, with or without factor."""
    X, y = taylor_ashe
    # The top right link ratio is the only one of lag 10.
    excluded = (pl.col("origin") == 1) & (pl.col("dev") == 10)
    weight = X.select(w=pl.when(excluded).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder().fit(X, y, sample_weight=weight)
    assert cl.factors_.filter(dev=10)["f"].item() is None
    for method in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match="needs a development factor") as excinfo:
            method()
        assert "{'dev': 10}" in str(excinfo.value)
    with pytest.raises(ValueError, match="needs a development factor"):
        cl.predict(pl.DataFrame({"origin": [2], "dev": [10]}))
    # Up to lag 9, everything can be predicted.
    reference = ChainLadder().fit(X, y)
    cells = pl.DataFrame({"origin": [2, 5], "dev": [9, 9]})
    assert_allclose(cl.predict(cells), reference.predict(cells), rtol=RTOL)

    # A given factor closes the gap, here the one that was excluded.
    f10 = reference.factors_.filter(dev=10).select("dev", "f", "sigma", "se")
    cl = ChainLadder(factors=f10).fit(X, y, sample_weight=weight)
    assert_frame_equal(
        cl.predict_ultimate(total=True, return_std=True),
        reference.predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )
    # Several trailing lags without factor.
    weight = X.select(w=pl.when(pl.col("dev") >= 9).then(0.0).otherwise(1.0))["w"]
    cl = ChainLadder().fit(X, y, sample_weight=weight)
    with pytest.raises(ValueError, match="needs a development factor") as excinfo:
        cl.predict_ultimate()
    assert "{'dev': 9}" in str(excinfo.value)


def test_origin_periods_must_reach_the_latest_diagonal(taylor_ashe):
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    # E.g. a database that returns no rows for periods without payments.
    sparse = df.filter(~((pl.col("origin") == 4) & (pl.col("dev") > 5)))
    with pytest.raises(ValueError, match="must all be observed up to the l") as excinfo:
        ChainLadder().fit(*xy(sparse))
    message = str(excinfo.value)
    assert "{'origin': 4, 'last_dev': 5, 'expected_dev': 7}" in message
    assert "Rows are missing" in message
    # Per group.
    both = stack(a=df, b=sparse)
    with pytest.raises(ValueError, match="must all be observed up to the l") as excinfo:
        ChainLadder(group_by="lob").fit(*xy(both))
    assert "{'lob': 'b', 'origin': 4, 'last_dev': 5, 'expected_dev': 7}" in str(
        excinfo.value
    )
    assert "'lob': 'a'" not in str(excinfo.value)

    # Origin periods that have reached the last development lag may end before
    # the latest diagonal: a triangle with more origin periods than lags.
    square = random_triangle(np.random.default_rng(5), 10)
    trapezoid = square.filter(pl.col("dev") <= 6)
    ultimate = ChainLadder().fit(*xy(trapezoid)).predict_ultimate()
    assert ultimate["latest_dev"].to_list() == [6, 6, 6, 6, 6, 5, 4, 3, 2, 1]
    assert ultimate["reserve"].head(5).to_list() == [0.0] * 5
    assert ultimate["reserve"].tail(5).min() > 0


def test_origin_must_be_a_consecutive_index():
    """Period codes such as 20244 and 20251 are not on common diagonals."""
    quarters = random_triangle(np.random.default_rng(3), 8, first_origin=0)
    code = {i: 10 * (2023 + i // 4) + i % 4 + 1 for i in range(8)}
    assert list(code.values())[3:5] == [20234, 20241]
    coded = quarters.with_columns(pl.col("origin").replace_strict(code))
    with pytest.raises(ValueError, match="is not a consecutive index of origin"):
        ChainLadder(last_n=4).fit(*xy(coded))
    with pytest.raises(ValueError, match="is not a consecutive index of origin"):
        validate_triangle(coded)
    # A consecutive index may start anywhere.
    shifted = quarters.with_columns(pl.col("origin") + 2023 * 4)
    assert_allclose(
        ChainLadder(last_n=4).fit(*xy(shifted)).factors_["f"],
        ChainLadder(last_n=4).fit(*xy(quarters)).factors_["f"],
        rtol=RTOL,
    )


@pytest.mark.parametrize("latest", [0.0, -5000.0])
def test_latest_value_that_is_not_positive(taylor_ashe, latest):
    """Chain ladder cannot develop it; this is said and not reported as certain."""
    X, y = taylor_ashe
    is_cell = (pl.col("origin") == 10) & (pl.col("dev") == 1)
    claims = X.select(y=pl.when(is_cell).then(latest).otherwise(y))["y"]
    with pytest.warns(UserWarning, match="latest observed value of 1 origin") as record:
        cl = ChainLadder().fit(X, claims)
    assert len(record) == 1
    assert f"{{'origin': 10, 'latest_dev': 1, 'latest': {latest}}}" in str(
        record[0].message
    )
    reference = ChainLadder().fit(X, y)

    ultimate = cl.predict_ultimate(return_std=True)
    row = ultimate.filter(origin=10).row(0, named=True)
    assert_allclose(row["ultimate"], latest * reference.factors_["f"].product())
    assert all(np.isnan(row[column]) for column in STD)
    # All other origin periods are as usual. The factors do not use this cell.
    assert_frame_equal(
        ultimate.filter(pl.col("origin") < 10),
        reference.predict_ultimate(return_std=True).filter(pl.col("origin") < 10),
        rel_tol=RTOL,
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    if latest == 0:
        # The total leaves the origin period out, and the warning says so.
        assert "leaves out the origin periods at zero" in str(record[0].message)
        older = X.with_columns(claims=y).filter(pl.col("origin") < 10)
        expected = (
            ChainLadder().fit(*xy(older)).predict_ultimate(total=True, return_std=True)
        )
        assert_frame_equal(total, expected, rel_tol=RTOL)
    else:
        assert all(np.isnan(total[column].item()) for column in STD)
    assert np.isfinite(cl.predict_ultimate(total=True)["reserve"].item())
    cells = pl.DataFrame({"origin": [9, 10, 10], "dev": [5, 1, 3]})
    std = cl.predict(cells, return_std=True)[1]
    assert std[0] > 0
    assert std[1] == 0  # observed
    assert np.isnan(std[2])
    development = cl.predict_development(return_std=True)
    for column in STD:
        assert development.filter(origin=10, observed=False)[column].is_nan().all()
        assert not development.filter(pl.col("origin") < 10)[column].is_nan().any()


@pytest.mark.parametrize("alpha", [0, 1, 2, 3])
def test_total_std_leaves_out_origin_periods_at_zero(taylor_ashe, alpha):
    """The total is the one of the triangle without these origin periods."""
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    is_cell = (pl.col("origin") == 10) & (pl.col("dev") == 1)
    older = df.filter(pl.col("origin") < 10)
    variants = stack(
        fine=df,
        zero=df.with_columns(claims=pl.when(is_cell).then(0.0).otherwise("claims")),
        negative=df.with_columns(
            claims=pl.when(is_cell).then(-1.0).otherwise("claims")
        ),
        older=older,
    )
    with pytest.warns(UserWarning, match="latest observed value of 2 origin"):
        cl = ChainLadder(alpha=alpha, group_by="lob").fit(*xy(variants))
    totals = cl.predict_ultimate(total=True, return_std=True)
    rows = {row["lob"]: row for row in totals.iter_rows(named=True)}
    for column in ("ultimate", *STD):
        assert_allclose(rows["zero"][column], rows["older"][column], rtol=RTOL)
        assert rows["zero"][column] > 0
        assert np.isnan(rows["negative"][column]) == (column != "ultimate")
    assert rows["fine"]["std"] > rows["zero"]["std"]
    # The standard error of the origin period itself stays undefined.
    ultimates = cl.predict_ultimate(return_std=True).filter(origin=10)
    assert ultimates["std"].is_nan().to_list() == [False, True, True]

    # A triangle whose origin periods with future cells are all at zero.
    young = pl.DataFrame(
        {"origin": [1, 1, 2], "dev": [1, 2, 1], "claims": [2.0, 3.0, 0.0]}
    )
    with pytest.warns(UserWarning, match="latest observed value of 1 origin"):
        cl = ChainLadder(alpha=alpha).fit(*xy(young))
    total = cl.predict_ultimate(total=True, return_std=True).row(0, named=True)
    assert (total["ultimate"], total["std"]) == (3.0, 0.0)


def test_no_warning_for_a_fully_developed_origin_that_is_not_positive(taylor_ashe):
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    nothing = pl.DataFrame(
        {"origin": [0] * 10, "dev": range(1, 11), "claims": [0.0] * 10}
    )
    weight = pl.Series([0.0] * 10 + [1.0] * df.height)
    cl = ChainLadder().fit(*xy(pl.concat([nothing, df])), sample_weight=weight)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_frame_equal(
        total,
        ChainLadder().fit(X, y).predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )


def test_total_does_not_depend_on_other_groups(taylor_ashe):
    """Lags that no origin period of a group needs may lack a factor or sigma."""
    X, y = taylor_ashe
    df = X.with_columns(claims=y)
    # Origins 1 to 4 are only known from lag 5 on: lags 2 to 5 have one link
    # each, from origin 5, and therefore no sigma. Origin 5 is beyond them.
    run_off = df.filter(pl.col("origin") <= 5).filter(
        (pl.col("origin") == 5) | (pl.col("dev") >= 5)
    )
    alone = ChainLadder().fit(*xy(run_off))
    assert alone.factors_.filter(pl.col("dev") <= 5)["sigma"].null_count() == 4
    expected = alone.predict_ultimate(total=True, return_std=True)
    assert expected["std"].item() > 0

    # One fully developed origin period: nothing to predict.
    closed = df.filter(origin=1)
    cl = ChainLadder(group_by="lob").fit(
        *xy(stack(motor=df, run_off=run_off, closed=closed))
    )
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_frame_equal(total.filter(lob="run_off").drop("lob"), expected, rel_tol=RTOL)
    assert total.filter(lob="closed").select("reserve", "std").row(0) == (0.0, 0.0)
    assert_frame_equal(
        total.filter(lob="motor").drop("lob"),
        ChainLadder().fit(X, y).predict_ultimate(total=True, return_std=True),
        rel_tol=RTOL,
    )


def test_sigma_is_only_extrapolated_from_the_two_lags_before():
    """Not from earlier lags, if the lags directly before have no link."""
    rng = np.random.default_rng(0)
    # Four young origin periods on the latest diagonal, and an old one whose
    # history is only known from lag 6 on. No link leads to the lags 5 and 6.
    cells = [(6, 1), (6, 2), (6, 3), (6, 4), (7, 1), (7, 2), (7, 3), (8, 1), (8, 2)]
    cells += [(9, 1), (0, 6), (0, 7)]
    X = pl.DataFrame(cells, schema=["origin", "dev"], orient="row")
    cl = ChainLadder().fit(X, rng.uniform(100, 200, size=X.height))
    factors = cl.factors_
    assert factors["dev"].to_list() == [2, 3, 4, 7]
    assert factors["n_links"].to_list() == [3, 2, 1, 1]
    # Lag 4 has the lags 2 and 3 before it, lag 7 has nothing.
    assert factors["sigma"].is_null().to_list() == [False, False, False, True]


def test_standard_errors_need_sigma():
    """Two origin periods give a factor, but no estimate of its uncertainty."""
    X = pl.DataFrame({"origin": [1, 1, 2], "dev": [1, 2, 1]})
    cl = ChainLadder().fit(X, [100.0, 150.0, 80.0])
    assert cl.factors_["f"].to_list() == [1.5]
    assert cl.factors_["sigma"].to_list() == [None]
    assert cl.predict_ultimate()["ultimate"].to_list() == [150.0, 120.0]
    with pytest.raises(ValueError, match="needs 'sigma' and 'se'") as excinfo:
        cl.predict_ultimate(return_std=True)
    assert "{'dev': 2}" in str(excinfo.value)


def test_predict_returns_arrays_of_its_own(taylor_ashe):
    """The caller may modify them, as with any scikit-learn estimator."""
    X, y = taylor_ashe
    cl = ChainLadder().fit(X, y)
    for array in (cl.predict(X), *cl.predict(X, return_std=True)):
        assert array.flags.writeable
        array[:] = -1.0
    assert_allclose(cl.predict(X), y)
    assert_allclose(cl.cells_["value"], y)


def test_tail_lag_must_fit_into_the_type_of_the_lag(taylor_ashe):
    X, y = taylor_ashe
    X = X.with_columns((pl.col("dev") + 117).cast(pl.Int8))
    assert X["dev"].max() == 127
    assert ChainLadder().fit(X, y).factors_["dev"].max() == 127
    with pytest.raises(ValueError, match="lag 128, which does not fit into the type"):
        ChainLadder(tail=1.05).fit(X, y)


def test_equal_link_ratios_give_zero_sigma():
    X = pl.DataFrame({"origin": [1, 1, 1, 2, 2, 3], "dev": [1, 2, 3, 1, 2, 1]})
    cl = ChainLadder().fit(X, [100.0, 150.0, 165.0, 80.0, 120.0, 50.0])
    assert cl.factors_["f"].to_list() == [1.5, 1.1]
    assert cl.factors_["sigma"][0] == 0
    # The residuals of a perfect fit are not defined.
    assert cl.links_["residual"].null_count() == 3


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({"alpha": "1"}, ValueError, "alpha must be a finite number"),
        ({"alpha": float("nan")}, ValueError, "alpha must be a finite number"),
        ({"alpha": True}, ValueError, "alpha must be a finite number"),
        ({"alpha": 200}, ValueError, "cannot be computed with alpha=200"),
        ({"alpha": -200}, ValueError, "cannot be computed with alpha=-200"),
        ({"last_n": 0}, ValueError, "last_n must be a positive integer or None"),
        ({"last_n": 2.5}, ValueError, "last_n must be a positive integer or None"),
        ({"last_n": True}, ValueError, "last_n must be a positive integer or None"),
        ({"origin_length": 0}, ValueError, "origin_length must be a positive integer"),
        ({"origin_length": None}, ValueError, "origin_length must be a positive"),
        ({"smoother": "whittaker"}, TypeError, "smoother must be a smoother"),
        # The class instead of an instance.
        ({"smoother": WhittakerHenderson}, TypeError, "smoother must be a smoother"),
        ({"tail": Tail}, TypeError, "tail must be a number, a Tail or None"),
        ({"tail": True}, TypeError, "tail must be a number, a Tail or None"),
        ({"tail": float("inf")}, ValueError, "must be positive and finite"),
        ({"factors": {"dev": [2], "f": [1.5]}}, TypeError, "factors must be a polars"),
        ({"tail": "1.05"}, TypeError, "tail must be a number, a Tail or None"),
        ({"tail": 0}, ValueError, "tail factor must be positive"),
        ({"tail": Tail(1.05, se=-1)}, ValueError, "se must be a non-negative finite"),
        ({"origin": "f"}, ValueError, "reserved"),
        ({"dev": "origin"}, ValueError, "must be different columns"),
        ({"group_by": 3}, TypeError, "group_by must be a column name"),
        # An iterator would be empty at its second use.
        ({"group_by": iter(["lob"])}, TypeError, "group_by must be a column name"),
    ],
)
def test_invalid_parameters(taylor_ashe, params, error, match):
    with pytest.raises(error, match=match):
        ChainLadder(**params).fit(*taylor_ashe)


def test_invalid_input(taylor_ashe):
    X, y = taylor_ashe
    cl = ChainLadder()
    with pytest.raises(TypeError, match=r"X must be a polars\.DataFrame, got ndarray"):
        cl.fit(X.to_numpy(), y)
    with pytest.raises(ValueError, match="X has no rows"):
        cl.fit(X.clear(), y.clear())
    with pytest.raises(ValueError, match="y has 54 elements, but X has 55 rows"):
        cl.fit(X, y[:-1])
    with pytest.raises(ValueError, match="sample_weight has 3 elements"):
        cl.fit(X, y, sample_weight=[1, 1, 1])
    with pytest.raises(ValueError, match="sample_weight must not be negative"):
        cl.fit(X, y, sample_weight=-np.ones(X.height))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="y must not contain NaN or infinite"):
            cl.fit(X, pl.Series([bad, *y.to_list()[1:]]))
    with pytest.raises(ValueError, match="sample_weight must not contain null, NaN"):
        cl.fit(X, y, sample_weight=np.full(X.height, np.nan))
    with pytest.raises(TypeError, match="y must be numeric"):
        cl.fit(X, y.cast(pl.String))
    with pytest.raises(TypeError, match="y could not be converted"):
        cl.fit(X, [[1.0, 2.0], [3.0]] * 27 + [[1.0]])
    with pytest.raises(ValueError, match=r"y must be one-dimensional.*\(55, 1\)"):
        cl.fit(X, y.to_numpy().reshape(-1, 1))
    with pytest.raises(ValueError, match="sample_weight must be one-dimensional"):
        cl.fit(X, y, sample_weight=np.ones((X.height, 1)))
    with pytest.raises(ValueError, match="duplicate cells"):
        cl.fit(pl.concat([X, X]), pl.concat([y, y]))
    with pytest.raises(ValueError, match="must be consecutive integers"):
        cl.fit(X.filter(pl.col("dev") != 4), y.filter(X["dev"] != 4))
    with pytest.raises(ValueError, match=r"X is missing the columns \['lob'\]"):
        ChainLadder(group_by="lob").fit(X, y)


# ----------------------------------------------------------------------------
# Values that are unknown (null)
# ----------------------------------------------------------------------------
NULL_WARNING = "y contains null, i.e. cells whose value is unknown"


def with_null(y, X, *cells):
    """`y` with null in the cells given as (origin, dev)."""
    is_cell = pl.any_horizontal(
        (pl.col("origin") == origin) & (pl.col("dev") == dev) for origin, dev in cells
    )
    return X.select(y=pl.when(is_cell).then(None).otherwise(y))["y"]


def fit_with_null(X, y, *, sample_weight=None, **params):
    with pytest.warns(UserWarning, match=NULL_WARNING):
        return ChainLadder(**params).fit(X, y, sample_weight=sample_weight)


@pytest.mark.parametrize("alpha", [0, 1, 2])
@pytest.mark.parametrize("last_n", [None, 4])
def test_null_leaves_out_the_links_into_and_out_of_its_cell(raa, alpha, last_n):
    """An unknown value is as a weight of 0 on the two links of its cell."""
    X, y = raa
    params = {"alpha": alpha, "last_n": last_n}
    is_link = (pl.col("origin") == 1984) & pl.col("dev").is_in([3, 4])
    weight = X.select(w=pl.when(is_link).then(0.0).otherwise(1.0))["w"]
    expected = ChainLadder(**params).fit(X, y, sample_weight=weight)
    cl = fit_with_null(X, with_null(y, X, (1984, 3)), **params)

    assert_frame_equal(cl.factors_, expected.factors_)
    assert cl.cells_.filter(origin=1984, dev=3)["value"].to_list() == [None]
    assert_frame_equal(cl.latest_, expected.latest_)
    # A link needs both of its values.
    assert_frame_equal(cl.links_, expected.links_.filter(~is_link))
    for total in (False, True):
        assert_frame_equal(
            cl.predict_ultimate(total=total, return_std=True),
            expected.predict_ultimate(total=total, return_std=True),
        )
    assert_frame_equal(cl.predict_cashflow(), expected.predict_cashflow())


def test_null_warning_names_the_cells(raa):
    X, y = raa
    with pytest.warns(UserWarning, match=NULL_WARNING) as record:
        ChainLadder().fit(X, with_null(y, X, (1984, 3), (1982, 2)))
    assert len(record) == 1
    message = str(record[0].message)
    assert "2 cell(s)" in message
    assert "{'origin': 1982, 'dev': 2}\n  {'origin': 1984, 'dev': 3}" in message
    assert "for a period without claims" in message
    assert "latest value" not in message
    # The weights of the links of such a cell do not matter.
    is_link = (pl.col("origin") == 1984) & pl.col("dev").is_in([3, 4])
    weight = X.select(w=pl.when(is_link).then(7.0).otherwise(1.0))["w"]
    y_null = with_null(y, X, (1984, 3))
    assert_frame_equal(
        fit_with_null(X, y_null, sample_weight=weight).factors_,
        fit_with_null(X, y_null).factors_,
    )


def test_null_before_the_latest_value_is_not_predicted(raa):
    X, y = raa
    cl = fit_with_null(X, with_null(y, X, (1984, 3)))
    cells = pl.DataFrame({"origin": [1984, 1984, 1984], "dev": [2, 3, 8]})
    with pytest.raises(ValueError, match="whose value is unknown") as excinfo:
        cl.predict(cells)
    assert str(excinfo.value).endswith("not predicted:\n  {'origin': 1984, 'dev': 3}")
    assert np.isfinite(cl.predict(cells.filter(pl.col("dev") != 3))).all()

    development = cl.predict_development(return_std=True)
    rows = development.filter(pl.col("dev").is_between(2, 5), origin=1984)
    assert rows["observed"].to_list() == [True, False, True, True]
    assert rows["cumulative"].to_list() == [11555.0, None, 21266.0, 23425.0]
    # Neither the increment into the cell nor the one out of it is known.
    assert rows["incremental"].to_list() == [5900.0, None, None, 2159.0]
    for column in STD:
        assert rows[column].to_list() == [0.0, None, 0.0, 0.0]
    # Everything else is as without the null.
    others = pl.col("cumulative").is_not_null() & pl.col("incremental").is_not_null()
    assert development.filter(~others).height == 2
    assert development.filter(others)["cumulative"].is_finite().all()
    # No cash flow in the calendar period of the cell.
    assert cl.predict_cashflow()["calendar"].min() == 1991


@pytest.mark.parametrize("alpha", [0, 1, 2])
def test_null_latest_value_is_developed_from_the_latest_known_one(raa, alpha):
    X, y = raa
    is_link = (pl.col("origin") == 1984) & (pl.col("dev") == 7)
    weight = X.select(w=pl.when(is_link).then(0.0).otherwise(1.0))["w"]
    reference = ChainLadder(alpha=alpha).fit(X, y, sample_weight=weight)
    with pytest.warns(UserWarning, match=NULL_WARNING) as record:
        cl = ChainLadder(alpha=alpha).fit(X, with_null(y, X, (1984, 7)))
    message = str(record[0].message)
    assert "The latest value of the following origin periods is unknown" in message
    assert message.endswith("since then:\n  {'origin': 1984, 'latest_dev': 6}")

    # The factors are those without the link into the cell.
    assert_frame_equal(cl.factors_, reference.factors_)
    assert cl.latest_.filter(origin=1984).row(0) == (1984, 6, 26083.0)
    factors = cl.factors_.filter(pl.col("dev") >= 7)["f"].to_numpy()
    result = cl.predict_ultimate(return_std=True)
    row = result.filter(origin=1984).row(0, named=True)
    assert row["latest_dev"] == 6
    assert row["latest"] == 26083.0
    assert_allclose(row["ultimate"], 26083.0 * factors.prod(), rtol=RTOL)
    assert_allclose(row["reserve"], row["ultimate"] - 26083.0, rtol=RTOL)
    # The other origin periods are as with a weight of 0 on the link.
    others = pl.col("origin") != 1984
    assert_frame_equal(
        result.filter(others),
        reference.predict_ultimate(return_std=True).filter(others),
    )
    # One lag more of process and parameter error than from the known value.
    assert (
        row["std"]
        > reference.predict_ultimate(return_std=True).filter(origin=1984)["std"].item()
    )
    assert_std_is_the_sum_of_its_parts(result)

    # The cell is predicted, in a calendar period of the past.
    development = cl.predict_development(return_std=True)
    cell = development.filter(origin=1984, dev=7).row(0, named=True)
    assert cell["observed"] is False
    assert_allclose(cell["cumulative"], 26083.0 * factors[0], rtol=RTOL)
    assert_allclose(cell["incremental"], 26083.0 * (factors[0] - 1), rtol=RTOL)
    assert cell["std"] > 0
    predicted, std = cl.predict(
        pl.DataFrame({"origin": [1984], "dev": [7]}), return_std=True
    )
    assert_allclose(predicted, cell["cumulative"], rtol=RTOL)
    assert_allclose(std, cell["std"], rtol=RTOL)
    cashflow = cl.predict_cashflow()
    assert cashflow["calendar"].to_list() == list(range(1990, 2000))
    assert_allclose(cashflow["incremental"][0], cell["incremental"], rtol=RTOL)
    # Latest value plus reserve is the ultimate, and the cash flows add up to
    # the reserve.
    total = cl.predict_ultimate(total=True, return_std=True)
    assert (
        total["latest"].item()
        == y.filter(X["dev"] + X["origin"] == 1991).sum() - 27067 + 26083
    )
    assert_allclose(total["reserve"], total["ultimate"] - total["latest"], rtol=RTOL)
    assert_allclose(cashflow["incremental"].sum(), total["reserve"], rtol=RTOL)


def test_null_latest_value_numbers(raa):
    """The numbers of the documentation."""
    X, y = raa
    cl = fit_with_null(X, with_null(y, X, (1984, 7)))
    row = cl.predict_ultimate(return_std=True).filter(origin=1984).row(0, named=True)
    assert_allclose(row["reserve"], 2792.797271, rtol=1e-9)
    assert_allclose(row["std"], 1792.158766, rtol=1e-9)
    assert_allclose(cl.predict_cashflow()["incremental"][0], 1146.813387, rtol=1e-9)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert total["latest"].item() == 160003.0
    assert_allclose(total["std"], 27356.513445, rtol=1e-9)


def test_null_at_the_start_of_an_origin_period(raa):
    """It is as an origin period whose first cells have no rows."""
    X, y = raa
    is_start = (pl.col("origin") == 1983) & (pl.col("dev") <= 2)
    y_null = X.select(y=pl.when(is_start).then(None).otherwise(y))["y"]
    cl = fit_with_null(X, y_null)
    expected = ChainLadder().fit(
        X.filter(~is_start), y.filter(X.select(~is_start).to_series())
    )
    assert_frame_equal(cl.factors_, expected.factors_)
    assert_frame_equal(cl.links_, expected.links_)
    for total in (False, True):
        assert_frame_equal(
            cl.predict_ultimate(total=total, return_std=True),
            expected.predict_ultimate(total=total, return_std=True),
        )
    rows = cl.predict_development().filter(pl.col("dev") <= 4, origin=1983)
    assert rows["cumulative"].to_list() == [None, None, 13873.0, 16141.0]
    assert rows["incremental"].to_list() == [None, None, None, 2268.0]


def test_null_at_the_last_lag_does_not_end_the_development_earlier(raa):
    """The rows define the triangle, also the one of the only cell of a lag."""
    X, y = raa
    y_null = with_null(y, X, (1981, 10))
    with pytest.warns(UserWarning, match="'origin': 1981, 'latest_dev': 9"):
        cl = ChainLadder().fit(X, y_null)
    assert cl.factors_["dev"].max() == 9
    for predict in (cl.predict_ultimate, cl.predict_development, cl.predict_cashflow):
        with pytest.raises(ValueError, match="needs a development factor") as excinfo:
            predict()
        assert "values that its links need are unknown:\n  {'dev': 10}" in str(
            excinfo.value
        )
    # With the factor, every origin period is developed to lag 10.
    factors = pl.DataFrame({"dev": [10], "f": [1.01]})
    cl = fit_with_null(X, y_null, factors=factors)
    expected = ChainLadder(factors=factors).fit(X, y)
    result, others = cl.predict_ultimate(), pl.col("origin") != 1981
    assert_frame_equal(
        result.filter(others), expected.predict_ultimate().filter(others)
    )
    assert result.filter(origin=1981).row(0) == pytest.approx(
        (1981, 9, 18662.0, 18662.0 * 1.01, 186.62)
    )
    # A tail starts after the last lag of the rows.
    with_tail = fit_with_null(X, y_null, factors=factors, tail=1.05)
    assert with_tail.factors_.filter(source="tail")["dev"].to_list() == [11]


def test_null_that_cannot_be_used(raa):
    X, y = raa
    cl = ChainLadder()
    # The future cells of an unpivoted wide triangle.
    square = X.select("origin").unique().join(X.select("dev").unique(), how="cross")
    square = square.join(X.with_columns(y=y), on=["origin", "dev"], how="left")
    square = square.sort("origin", "dev")
    with pytest.raises(
        ValueError, match="after the latest diagonal with a known"
    ) as excinfo:
        cl.fit(square.drop("y"), square["y"])
    message = str(excinfo.value)
    assert "Drop these rows" in message
    assert "{'origin': 1982, 'dev': 10}" in message
    assert "... and 40 more" in message
    # A latest diagonal that is unknown altogether is no diagonal of the triangle.
    diagonal = [(1981 + i, 10 - i) for i in range(10)]
    with pytest.raises(ValueError, match="after the latest diagonal with a known"):
        cl.fit(X, with_null(y, X, *diagonal))
    with pytest.raises(ValueError, match="after the latest diagonal with a known"):
        cl.fit(X, pl.Series([None] * X.height, dtype=pl.Float64))
    # An origin period without any known value.
    with pytest.raises(ValueError, match="for all cells of the following") as excinfo:
        cl.fit(X, with_null(y, X, (1990, 1)))
    assert str(excinfo.value).endswith("drop their rows:\n  {'origin': 1990}")
    with pytest.raises(ValueError, match="for all cells of the following"):
        cl.fit(X, with_null(y, X, (1989, 1), (1989, 2)))


def test_only_a_polars_series_has_null(raa):
    """NaN is the result of an invalid computation, not a value that is unknown."""
    X, y = raa
    cl = ChainLadder()
    y_nan = y.to_numpy().copy()
    y_nan[3] = np.nan
    for values in (y_nan, pl.Series(y_nan), y_nan.tolist()):
        with pytest.raises(ValueError, match="y must not contain NaN") as excinfo:
            cl.fit(X, values)
        assert "has to be null in a polars Series" in str(excinfo.value)
        assert "fill_nan(None)" in str(excinfo.value)
    fit_with_null(X, pl.Series(y_nan).fill_nan(None))
    with pytest.raises(
        TypeError, match="y must be numeric, got dtype Object"
    ) as excinfo:
        cl.fit(X, [None, *y.to_list()[1:]])
    assert "has to be null in a polars Series" in str(excinfo.value)
    masked = np.ma.masked_invalid(y_nan)
    with pytest.raises(TypeError, match="y must not be a masked array") as excinfo:
        cl.fit(X, masked)
    assert "has to be null in a polars Series" in str(excinfo.value)
    with pytest.raises(TypeError, match="sample_weight must not be a masked array"):
        cl.fit(X, y, sample_weight=masked)
    # A weight is never unknown.
    weight = pl.Series([None, *[1.0] * (X.height - 1)])
    with pytest.raises(ValueError, match="sample_weight must not contain null, NaN"):
        cl.fit(X, y, sample_weight=weight)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Int64, pl.Decimal(38, 2)])
def test_null_in_other_dtypes(raa, dtype):
    X, y = raa
    y_null = with_null(y, X, (1984, 3), (1985, 6))
    expected = fit_with_null(X, y_null)
    cl = fit_with_null(X, y_null.cast(dtype))
    assert_frame_equal(cl.factors_, expected.factors_)
    assert_frame_equal(
        cl.predict_ultimate(return_std=True).drop("latest"),
        expected.predict_ultimate(return_std=True).drop("latest"),
    )
    assert cl.cells_["value"].null_count() == 2
    kept = dtype if dtype.is_decimal() else pl.Float64
    assert cl.cells_.schema["value"] == cl.latest_.schema["latest"] == kept
    assert cl.latest_.filter(origin=1985)["latest_dev"].item() == 5


def test_null_in_one_group_does_not_touch_the_others(two_lobs):
    X, y = xy(two_lobs)
    lob, origin = X.row(0)[0], X["origin"].min()
    is_cell = (
        (pl.col("lob") == lob) & (pl.col("origin") == origin) & (pl.col("dev") == 2)
    )
    y_null = X.select(y=pl.when(is_cell).then(None).otherwise(y))["y"]
    with pytest.warns(UserWarning, match=NULL_WARNING) as record:
        cl = ChainLadder(group_by="lob").fit(X, y_null)
    assert f"{{'lob': '{lob}', 'origin': {origin}, 'dev': 2}}" in str(record[0].message)
    expected = ChainLadder(group_by="lob").fit(X, y)
    other = pl.col("lob") != lob
    assert_frame_equal(cl.factors_.filter(other), expected.factors_.filter(other))
    assert_frame_equal(
        cl.predict_ultimate(return_std=True).filter(other),
        expected.predict_ultimate(return_std=True).filter(other),
    )
    assert cl.factors_.filter(~other)["n_links"].sum() == (
        expected.factors_.filter(~other)["n_links"].sum() - 2
    )


# ----------------------------------------------------------------------------
# scikit-learn API
# ----------------------------------------------------------------------------
def test_get_and_set_params():
    cl = ChainLadder(smoother=WhittakerHenderson(), tail=Tail(1.05))
    params = cl.get_params()
    assert set(cl.get_params(deep=False)) == {
        *["origin", "dev", "group_by", "origin_length"],
        *["alpha", "last_n", "smoother", "factors", "tail"],
    }
    assert params["smoother__lamb"] == 0.03
    assert params["smoother__start_dev"] == "auto"
    assert params["tail__factor"] == 1.05
    cl.set_params(alpha=2, smoother__lamb=10.0, tail__se=0.01)
    assert cl.alpha == 2
    assert cl.smoother.lamb == 10.0
    assert cl.tail.se == 0.01


def test_fit_does_not_change_parameters(taylor_ashe):
    factors = pl.DataFrame({"dev": [2], "f": [3.0]})
    cl = ChainLadder(alpha=1, tail=1.05, factors=factors, group_by=None)
    before = cl.get_params()
    assert cl.fit(*taylor_ashe) is cl
    after = cl.get_params()
    assert all(after[name] is before[name] for name in before)
    assert isinstance(cl.alpha, int)
    assert cl.tail == 1.05


def test_clone_and_repr(taylor_ashe):
    factors = ChainLadder().fit(*taylor_ashe).factors_
    cl = ChainLadder(
        last_n=5, smoother=WhittakerHenderson(lamb=3), factors=factors, tail=Tail(1.1)
    ).fit(*taylor_ashe)
    cloned = clone(cl)
    assert not hasattr(cloned, "factors_")
    assert cloned.smoother is not cl.smoother
    assert cloned.factors is not cl.factors
    assert_frame_equal(cloned.factors, cl.factors)
    assert_frame_equal(cloned.fit(*taylor_ashe).factors_, cl.factors_)
    assert repr(ChainLadder(last_n=5, tail=Tail(1.1))) == (
        "ChainLadder(last_n=5, tail=Tail(factor=1.1))"
    )
    assert "factors=shape: (9, 9)" in repr(cl)
    assert "ChainLadder" in cl._repr_html_()


def test_refit_overwrites(taylor_ashe, mortgage):
    cl = ChainLadder().fit(*taylor_ashe)
    cl.fit(*mortgage)
    assert_frame_equal(cl.factors_, ChainLadder().fit(*mortgage).factors_)
    assert cl.predict_ultimate().height == 9


def test_pickle(two_lobs):
    cl = ChainLadder(
        group_by="lob",
        smoother=WhittakerHenderson(),
        tail=Tail(1.02, se=0.01, sigma=10.0),
    ).fit(*xy(two_lobs))
    restored = pickle.loads(pickle.dumps(cl))
    assert_frame_equal(restored.factors_, cl.factors_)
    assert_frame_equal(
        restored.predict_ultimate(return_std=True), cl.predict_ultimate(return_std=True)
    )


# Checks of scikit-learn that do not fit the estimator on arrays. They test the
# conventions for parameters, cloning and the unfitted state.
SKLEARN_CHECKS = [
    "check_do_not_raise_errors_in_init_or_set_params",
    "check_estimator_cloneable",
    "check_estimator_repr",
    "check_estimators_unfitted",
    "check_get_params_invariance",
    "check_mixin_order",
    "check_no_attributes_set_in_init",
    "check_parameters_default_constructible",
    "check_set_params",
    "check_valid_tag_types",
]


@pytest.mark.parametrize("name", SKLEARN_CHECKS)
@pytest.mark.parametrize(
    "estimator",
    [ChainLadder(), ChainLadder(smoother=WhittakerHenderson(), tail=Tail(1.05))],
    ids=["default", "with parameter objects"],
)
def test_conventions_of_scikit_learn(estimator, name):
    check = getattr(estimator_checks, name, None)
    if check is None:
        pytest.skip(f"This version of scikit-learn has no {name}.")
    check(type(estimator).__name__, estimator)


def test_check_estimator_of_scikit_learn():
    """X is a frame with named columns, so the checks on arrays do not apply.

    The tags say so, and `check_estimator` then skips these checks instead of
    failing. Without the tag, about 40 of them fail.
    """
    cl = ChainLadder()
    assert not cl.__sklearn_tags__().input_tags.two_d_array
    with pytest.warns(SkipTestWarning, match="Can't test estimator ChainLadder"):
        results = estimator_checks.check_estimator(cl, on_fail=None)
    assert [result["status"] for result in results] == ["passed"] * len(results)
