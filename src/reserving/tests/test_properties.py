"""Property-based tests: statements that hold for every triangle."""

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.testing import assert_allclose
from polars.testing import assert_frame_equal

from reserving import ChainLadder, Tail

from ._helpers import mack_1993, stack, to_array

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
    assert_allclose(result["std"], expected["se"], rtol=1e-6, atol=1e-9 * scale)
    total = cl.predict_ultimate(total=True, return_std=True)
    assert_allclose(total["std"], expected["total_se"], rtol=1e-6, atol=1e-9 * scale)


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
    assert (development["std"] >= 0).all()
    assert (ultimate["reserve"] >= 0).all()
    # The pieces add up.
    by_origin = development.group_by("origin").agg(pl.col("incremental").sum())
    assert_allclose(by_origin.sort("origin")["incremental"], ultimate["ultimate"])
    assert_allclose(total["reserve"], ultimate["reserve"].sum())
    assert_allclose(cashflow["incremental"].sum(), total["reserve"].item(), atol=1e-6)
    # The total is less uncertain than perfectly dependent origin periods, and
    # more than independent ones.
    slack = 1 + 1e-9
    assert total["std"].item() <= ultimate["std"].sum() * slack
    assert total["std"].item() * slack >= np.sqrt((ultimate["std"] ** 2).sum())


@SETTINGS
@given(
    df=triangles(),
    alpha=st.sampled_from([0, 1, 2]),
    scale=st.floats(min_value=1e-3, max_value=1e3),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_invariances(df, alpha, scale, seed):
    reference = fit(df, alpha=alpha).predict_ultimate(return_std=True)
    amounts = ["latest", "ultimate", "reserve", "std"]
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
