"""Property-based tests: statements that hold for every triangle."""

import warnings

import numpy as np
import polars as pl
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from reserving import BornhuetterFerguson, ChainLadder, Tail, triangle_summary

from ._helpers import (
    STD,
    assert_std_is_the_sum_of_its_parts,
    mack_1993,
    reference_chain_ladder,
    stack,
    to_array,
)

SETTINGS = settings(max_examples=50, deadline=None)


@st.composite
def triangles(draw, min_origins=4, max_origins=6):
    """Square triangles with positive, increasing cumulative claims.

    With less than 4 origin periods, the last sigma cannot be extrapolated, as
    this needs the sigma of two preceding lags.
    """
    n = draw(st.integers(min_value=min_origins, max_value=max_origins))
    increment = st.floats(min_value=1.0, max_value=1e4, allow_subnormal=False)
    rows = []
    for i in range(n):
        n_cells = n - i
        increments = draw(st.lists(increment, min_size=n_cells, max_size=n_cells))
        rows += [(i, j, c) for j, c in enumerate(np.cumsum(increments).tolist())]
    return pl.DataFrame(
        rows,
        schema={"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64},
        orient="row",
    )


def fit(df, **params):
    return ChainLadder(**params).fit(df, df["claims"])


@SETTINGS
@given(df=triangles())
def test_recursion_equals_closed_formula(df):
    """Mack (1999) is a reformulation of Mack (1993)."""
    expected = mack_1993(to_array(df))
    cl = fit(df)
    scale = df["claims"].max()
    assert_allclose(cl.factors_["f"], expected["f"], rtol=1e-10)
    result = cl.predict_ultimate(return_std=True)
    assert_allclose(result["ultimate"], expected["full"][:, -1], rtol=1e-10)
    tolerance = {"rtol": 1e-6, "atol": 1e-9 * scale}
    assert_allclose(result["std"], expected["se"], **tolerance)
    assert_allclose(result["std_process"], expected["process_se"], **tolerance)
    assert_allclose(result["std_parameter"], expected["parameter_se"], **tolerance)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["std"], expected["total_se"], **tolerance)
    assert_allclose(total["std_process"], expected["total_process_se"], **tolerance)
    assert_allclose(total["std_parameter"], expected["total_parameter_se"], **tolerance)


@SETTINGS
@given(df=triangles(), alpha=st.sampled_from([0, 1, 2]), tail=st.booleans())
def test_predictions_are_consistent(df, alpha, tail):
    cl = fit(df, alpha=alpha, tail=Tail(1.1, se=0.05, sigma=0.5) if tail else None)
    X, y = df.select("origin", "dev"), df["claims"]
    # Training cells are returned as observed.
    assert_allclose(cl.predict(X), y, rtol=0)

    development = cl.predict_development(return_std=True)
    ultimate = cl.predict_ultimate(return_std=True)
    total = cl.predict_ultimate(total=True, return_std=True)
    cashflow = cl.predict_cashflow()

    # All claims in the data increase, so the factors are above 1.
    assert (cl.factors_["f"] >= 1).all()
    assert (development["incremental"] >= 0).all()
    for column in STD:
        assert (development[column] >= 0).all()
    assert (ultimate["reserve"] >= 0).all()
    # The pieces add up.
    by_origin = development.group_by("origin").agg(pl.col("incremental").sum())
    assert_allclose(by_origin.sort("origin")["incremental"], ultimate["ultimate"])
    assert_allclose(total["reserve"], ultimate["reserve"].sum())
    assert_allclose(cashflow["incremental"].sum(), total["reserve"].item(), atol=1e-6)
    # The total is less uncertain than perfectly dependent origin periods, and
    # more than independent ones.
    slack = 1 + 1e-9
    for column in ("std", "std_parameter"):
        assert total[column].item() <= ultimate[column].sum() * slack
        assert total[column].item() * slack >= np.sqrt((ultimate[column] ** 2).sum())
    # The standard error is the sum of its parts, and the process errors of the
    # origin periods are independent.
    for result in (development, ultimate, total):
        assert_std_is_the_sum_of_its_parts(result)
    assert_allclose(
        total["std_process"].item(), np.sqrt((ultimate["std_process"] ** 2).sum())
    )


@SETTINGS
@given(
    df=triangles(),
    alpha=st.sampled_from([0, 1, 2]),
    scale=st.floats(min_value=1e-3, max_value=1e3),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_invariances(df, alpha, scale, seed):
    reference = fit(df, alpha=alpha).predict_ultimate(return_std=True)
    amounts = ["latest", "ultimate", "reserve", *STD]
    tolerance = 1e-9 * df["claims"].max()

    # The order of the rows does not matter.
    shuffled = fit(df.sample(fraction=1.0, shuffle=True, seed=seed), alpha=alpha)
    assert_frame_equal(
        shuffled.predict_ultimate(return_std=True), reference, abs_tol=tolerance
    )
    # The unit of the claims does not matter.
    scaled = fit(df.with_columns(pl.col("claims") * scale), alpha=alpha)
    assert_frame_equal(
        scaled.predict_ultimate(return_std=True).with_columns(pl.col(amounts) / scale),
        reference,
        rel_tol=1e-6,
        abs_tol=tolerance,
    )
    # Neither do the labels of origin periods and development lags.
    shifted = fit(
        df.with_columns(pl.col("origin") + 2000, pl.col("dev") + 1), alpha=alpha
    )
    assert_frame_equal(
        shifted.predict_ultimate(return_std=True).drop("origin", "latest_dev"),
        reference.drop("origin", "latest_dev"),
        abs_tol=tolerance,
    )


@SETTINGS
@given(a=triangles(), b=triangles())
def test_groups_are_independent(a, b):
    together = ChainLadder(group_by="lob").fit(
        stack(a=a, b=b), stack(a=a, b=b)["claims"]
    )
    result = together.predict_ultimate(return_std=True)
    totals = together.predict_ultimate(total=True, return_std=True)
    for lob, df in (("a", a), ("b", b)):
        alone = fit(df)
        tolerance = 1e-9 * df["claims"].max()
        assert_frame_equal(
            result.filter(lob=lob).drop("lob"),
            alone.predict_ultimate(return_std=True),
            abs_tol=tolerance,
        )
        assert_frame_equal(
            totals.filter(lob=lob).drop("lob"),
            alone.predict_ultimate(total=True, return_std=True),
            abs_tol=tolerance,
        )


# ----------------------------------------------------------------------------
# Triangles of any valid shape
# ----------------------------------------------------------------------------
@st.composite
def ragged_triangles(draw, zeros=False, unknown=False):
    """Several triangles of different shape, with weights, in one frame.

    Every triangle is valid: its origin periods end on the latest diagonal or
    at the last development lag. Apart from that,

    - there may be more origin periods than lags (trapezoid) or fewer,
    - origin periods may start after the first lag, i.e. their early history
      is missing,
    - the first lag and the first origin period differ by group,
    - claims may decrease,
    - weights are 0 (excluded), 1 or any positive number,
    - with `zeros`, some origin periods start with cells of zero. Their latest
      value is positive.
    - with `unknown`, some values are null, at any place that leaves every
      origin period with a known value that is not one of its zeros, so that
      its latest known value is positive. The youngest one has a single cell,
      so the latest diagonal has a known value as well.

    Returns a frame with the columns lob, origin, dev, claims and weight.
    """
    ratio = st.floats(min_value=0.6, max_value=3.0)
    # Mostly complete triangles with a weight of 1, so that many examples have
    # all factors and standard errors. The rest tests what is refused.
    weight = st.sampled_from([*[1.0] * 12, 0.0, 0.0, 0.25, 3.0])
    late_start = st.sampled_from([*[False] * 9, True])
    starts_with_zeros = st.sampled_from([False, False, zeros])
    is_unknown = st.sampled_from([*[False] * 4, True])
    rows = []
    for lob in range(draw(st.integers(min_value=1, max_value=2))):
        n_lags = draw(st.integers(min_value=2, max_value=6))
        n_origins = draw(st.integers(min_value=1, max_value=9))
        first_dev = draw(st.integers(min_value=0, max_value=2))
        first_origin = draw(st.sampled_from([0, 1, 2015]))
        for i in range(n_origins):
            # The youngest origin period has one cell, the next one two, ...
            n_cells = min(n_origins - i, n_lags)
            start = 0
            if draw(late_start):
                start = draw(st.integers(min_value=0, max_value=n_cells - 1))
            n_zeros = 0
            if draw(starts_with_zeros):
                n_zeros = draw(st.integers(min_value=0, max_value=n_cells - start - 1))
            value = draw(st.floats(min_value=1.0, max_value=1e4))
            known = None
            if unknown:
                known = draw(
                    st.integers(min_value=start + n_zeros, max_value=n_cells - 1)
                )
            for j in range(start, n_cells):
                if j > start + n_zeros:
                    value *= draw(ratio)
                cell = 0.0 if j < start + n_zeros else value
                if unknown and j != known and draw(is_unknown):
                    cell = None
                rows.append(
                    (f"lob {lob}", first_origin + i, first_dev + j, cell, draw(weight))
                )
    schema = {
        "lob": pl.String,
        "origin": pl.Int64,
        "dev": pl.Int64,
        "claims": pl.Float64,
        "weight": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row")


@settings(max_examples=300, deadline=None)
@given(df=ragged_triangles(), alpha=st.sampled_from([0, 1, 1.5, 2]))
def test_any_valid_triangle_against_the_reference(df, alpha):
    """Factors, ultimates and standard errors agree with plain loops.

    Where the reference lacks a factor or a sigma, the estimator refuses
    exactly the predictions that need it.
    """
    _check_against_the_reference(df, alpha)


@settings(max_examples=300, deadline=None)
@given(df=ragged_triangles(zeros=True), alpha=st.sampled_from([1, 1.5, 2]))
def test_any_triangle_with_zeros_against_the_reference(df, alpha):
    """The same with origin periods that start with cumulative values of zero."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "[0-9]+ link.s. start from a value of zero")
        _check_against_the_reference(df, alpha)


@settings(max_examples=300, deadline=None)
@given(
    df=ragged_triangles(zeros=True, unknown=True),
    alpha=st.sampled_from([1, 1.5, 2]),
)
def test_any_triangle_with_unknown_values_against_the_reference(df, alpha):
    """The same with values that are unknown, i.e. null, also at the latest lag.

    The reference leaves out the links of such a cell and develops an origin
    period from its latest known value.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "[0-9]+ link.s. start from a value of zero")
        warnings.filterwarnings("ignore", "y contains null")
        _check_against_the_reference(df, alpha)


def _check_against_the_reference(df, alpha):
    X, y, weight = df.select("lob", "origin", "dev"), df["claims"], df["weight"]
    expected = {
        key[0]: reference_chain_ladder(group.drop("lob").rows(), alpha)
        for key, group in df.group_by("lob")
    }
    summary = triangle_summary(df, group_by="lob", value="claims", weight="weight")
    n_null = df.group_by("lob").agg(pl.col("claims").null_count()).sort("lob")
    assert summary["n_null"].to_list() == n_null["claims"].to_list()
    cl = ChainLadder(group_by="lob", alpha=alpha)
    without_factor = sorted(k for k, ref in expected.items() if not ref["factors"])
    assert summary.filter(n_factors=0)["lob"].to_list() == without_factor
    if without_factor:
        with pytest.raises(ValueError, match="No development factor can be estimated"):
            cl.fit(X, y, sample_weight=weight)
        return
    cl.fit(X, y, sample_weight=weight)

    # Factors
    estimated = cl.factors_.filter(pl.col("f").is_not_null())
    for lob, reference in expected.items():
        rows = estimated.filter(lob=lob)
        factors = reference["factors"]
        assert rows["dev"].to_list() == sorted(factors)
        for name in ("f", "volume", "n_links"):
            assert_allclose(rows[name], [factors[lag][name] for lag in rows["dev"]])
        sigma2 = [factors[lag]["sigma2"] for lag in rows["dev"]]
        assert rows["sigma"].is_null().to_list() == [s is None for s in sigma2]
        known = rows.filter(pl.col("sigma").is_not_null())
        scale = max(rows["f"].max(), 1.0) ** 2 * rows["volume"].max()
        assert_allclose(
            known["sigma"] ** 2,
            [s for s in sigma2 if s is not None],
            rtol=1e-6,
            atol=1e-12 * scale,
        )

    # Ultimates: one cell per origin period at the last lag of its group.
    last = df.group_by("lob").agg(pl.col("dev").max())
    cells = cl.latest_.select("lob", "origin").join(last, on="lob")
    cells = cells.with_columns(
        ultimate=pl.Series(
            [expected[lob]["ultimate"][origin] for lob, origin, _ in cells.rows()],
            dtype=pl.Float64,
        ),
        variance=pl.Series(
            [expected[lob]["variance"][origin] for lob, origin, _ in cells.rows()],
            dtype=pl.Float64,
        ),
        process_variance=pl.Series(
            [
                expected[lob]["process_variance"][origin]
                for lob, origin, _ in cells.rows()
            ],
            dtype=pl.Float64,
        ),
    ).sort("lob", "origin")
    complete = cells["ultimate"].is_not_null().all()
    n_missing = dict(summary.select("lob", "n_missing_factors").rows())
    assert complete == (sum(n_missing.values()) == 0)
    if complete:
        assert_allclose(cl.predict_ultimate()["ultimate"], cells["ultimate"], rtol=1e-9)
    else:
        with pytest.raises(ValueError, match="needs a development factor"):
            cl.predict_ultimate()
    # `predict` works for every cell that does not need a missing factor.
    predictable = cells.filter(pl.col("ultimate").is_not_null())
    assert_allclose(cl.predict(predictable), predictable["ultimate"], rtol=1e-9)
    for row in cells.filter(pl.col("ultimate").is_null()).head(2).iter_slices(1):
        with pytest.raises(ValueError, match="needs a development factor"):
            cl.predict(row)

    # Standard errors
    with_variance = cells.filter(pl.col("variance").is_not_null())
    scale = df["claims"].max() * max(estimated["f"].max(), 1.0) ** 6
    tolerance = {"rtol": 1e-6, "atol": 1e-9 * scale}
    assert_allclose(
        cl.predict(with_variance, return_std=True)[1],
        with_variance["variance"].sqrt(),
        **tolerance,
    )
    if with_variance.height == cells.height:
        result = cl.predict_ultimate(return_std=True)
        assert_allclose(result["std"], cells["variance"].sqrt(), **tolerance)
        assert_allclose(
            result["std_process"], cells["process_variance"].sqrt(), **tolerance
        )
        assert_std_is_the_sum_of_its_parts(result)
        totals = cl.predict_ultimate(total=True, return_std=True)
        total_variance = [expected[lob]["total_variance"] for lob in totals["lob"]]
        assert_allclose(totals["std"], np.sqrt(total_variance), **tolerance)
        total_process_variance = [
            expected[lob]["total_process_variance"] for lob in totals["lob"]
        ]
        assert_allclose(
            totals["std_process"], np.sqrt(total_process_variance), **tolerance
        )
        assert_std_is_the_sum_of_its_parts(totals)
    else:
        with pytest.raises(ValueError, match="needs"):
            cl.predict_ultimate(return_std=True)


# ----------------------------------------------------------------------------
# Bornhuetter-Ferguson
# ----------------------------------------------------------------------------
@settings(max_examples=200, deadline=None)
@given(
    df=ragged_triangles(zeros=True, unknown=True),
    n_iter=st.sampled_from([1, 2, 3]),
    tail=st.sampled_from([None, 1.1]),
    every=st.sampled_from([1, 1, 2, 3]),
)
def test_bornhuetter_ferguson_against_plain_loops(df, n_iter, tail, every):
    """Share developed and ultimates agree with plain loops over the factors.

    Where a factor is missing after the latest lag of an origin period, the
    share developed is not defined and its prediction is refused. This does
    not depend on which origin periods have a prior: here every one, every
    second or every third.
    """
    X, y, weight = df.select("lob", "origin", "dev"), df["claims"], df["weight"]
    summary = triangle_summary(df, group_by="lob", value="claims", weight="weight")
    assume((summary["n_factors"] > 0).all())
    prior = (
        df.select("lob", "origin")
        .unique()
        .with_columns(prior=1000.0 + 10.0 * (pl.col("origin") % 7))
        .filter(pl.col("origin") % every == 0)
    )
    assume(prior.height > 0)
    bf = BornhuetterFerguson(
        ChainLadder(group_by="lob", tail=tail), prior=prior, n_iter=n_iter
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "[0-9]+ link.s. start from a value of zero")
        warnings.filterwarnings("ignore", "y contains null")
        bf.fit(X, y, sample_weight=weight)

    with_factor = bf.estimator_.factors_.filter(pl.col("f").is_not_null())
    factors = {
        (lob, dev): f for lob, dev, f in with_factor.select("lob", "dev", "f").rows()
    }
    end = {lob: dev for lob, dev in df.group_by("lob").agg(pl.col("dev").max()).rows()}
    for lob, dev in factors:
        end[lob] = max(end[lob], dev)
    priors = {(lob, origin): value for lob, origin, value in prior.rows()}

    expected = []
    for lob, origin, latest_dev, latest in bf.latest_.rows():
        later = [factors.get((lob, dev)) for dev in range(latest_dev + 1, end[lob] + 1)]
        if any(f is None for f in later):
            expected.append((lob, origin, end[lob], None, None))
            continue
        developed = 1.0 / float(np.prod(later))
        level = priors.get((lob, origin), np.nan)
        for _ in range(n_iter - 1):
            level = latest + (1 - developed) * level
        ultimate = latest + (1 - developed) * level
        expected.append((lob, origin, end[lob], developed, ultimate))

    assert bf.prior_.select("lob", "origin").rows() == [row[:2] for row in expected]
    tolerance = {"rtol": 1e-9, "atol": 1e-9 * df["claims"].max()}
    for (lob, origin, last, developed, ultimate), actual in zip(
        expected, bf.prior_["developed"], strict=True
    ):
        cell = pl.DataFrame(
            {"lob": [lob], "origin": [origin], "dev": [last]},
            schema=X.select("lob", "origin", "dev").schema,
        )
        if developed is None:
            assert actual is None
        else:
            assert_allclose(actual, developed, rtol=1e-9)
        if (lob, origin) not in priors:
            with pytest.raises(ValueError, match="origin periods without a prior"):
                bf.predict(cell)
        elif developed is None:
            with pytest.raises(ValueError, match="needs a positive development fact"):
                bf.predict(cell)
        else:
            assert_allclose(bf.predict(cell), ultimate, **tolerance)
    if every == 1 and all(row[3] is not None for row in expected):
        result = bf.predict_ultimate()
        assert_allclose(result["ultimate"], [row[4] for row in expected], **tolerance)
        cashflow = (
            bf.predict_cashflow().group_by("lob").agg(pl.col("incremental").sum())
        )
        totals = bf.predict_ultimate(total=True)
        if cashflow.height > 0:
            reserve = totals.join(cashflow, on="lob", how="left").fill_null(0.0)
            assert_allclose(reserve["incremental"], reserve["reserve"], **tolerance)


# ----------------------------------------------------------------------------
# Another start
# ----------------------------------------------------------------------------
@settings(max_examples=200, deadline=None)
@given(
    df=ragged_triangles(zeros=True),
    back=st.integers(min_value=1, max_value=4),
    tail=st.sampled_from([None, 1.1]),
)
def test_another_start_against_plain_loops(df, back, tail):
    """Predictions from an earlier diagonal agree with plain loops.

    The factors and the end of development are those of the full triangle,
    wherever the prediction starts. `as_of` and the same cells given as
    `latest` agree.
    """
    X, y, weight = df.select("lob", "origin", "dev"), df["claims"], df["weight"]
    summary = triangle_summary(df, group_by="lob", value="claims", weight="weight")
    assume((summary["n_factors"] > 0).all())
    position = df["origin"] + df["dev"] - df["dev"].min()
    as_of = int(position.max()) - back
    assume(as_of >= position.min())
    cl = ChainLadder(group_by="lob", tail=tail)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "[0-9]+ link.s. start from a value of zero")
        cl.fit(X, y, sample_weight=weight)

    with_factor = cl.factors_.filter(pl.col("f").is_not_null())
    factors = {
        (lob, dev): f for lob, dev, f in with_factor.select("lob", "dev", "f").rows()
    }
    end = {lob: dev for lob, dev in df.group_by("lob").agg(pl.col("dev").max()).rows()}
    for lob, dev in factors:
        end[lob] = max(end[lob], dev)
    start = (
        df.filter(position <= as_of)
        .sort("lob", "origin", "dev")
        .group_by("lob", "origin", maintain_order=True)
        .agg(latest_dev=pl.col("dev").last(), latest=pl.col("claims").last())
    )

    tolerance = {"rtol": 1e-9, "atol": 1e-9 * df["claims"].max()}
    ultimates = []
    for lob, origin, latest_dev, latest in start.rows():
        later = [factors.get((lob, dev)) for dev in range(latest_dev + 1, end[lob] + 1)]
        ultimate = None if None in later else latest * float(np.prod(later))
        ultimates.append(ultimate)
        cell = pl.DataFrame(
            {"lob": [lob], "origin": [origin], "dev": [end[lob]]},
            schema=X.schema,
        )
        for where in ({"as_of": as_of}, {"latest": start}):
            if ultimate is None:
                with pytest.raises(ValueError, match="needs a development factor"):
                    cl.predict(cell, **where)
            else:
                assert_allclose(cl.predict(cell, **where), ultimate, **tolerance)
    if None not in ultimates:
        result = cl.predict_ultimate(as_of=as_of)
        assert_frame_equal(result.select(start.columns), start)
        assert_allclose(result["ultimate"], ultimates, **tolerance)
        assert_frame_equal(result, cl.predict_ultimate(latest=start))
        future = pl.col("observed").not_()
        assert_frame_equal(
            cl.predict_development(as_of=as_of).filter(future),
            cl.predict_development(latest=start).filter(future),
        )
        assert_frame_equal(
            cl.predict_cashflow(as_of=as_of), cl.predict_cashflow(latest=start)
        )
    else:
        for where in ({"as_of": as_of}, {"latest": start}):
            with pytest.raises(ValueError, match="needs a development factor"):
                cl.predict_ultimate(**where)
