# Predict from another diagonal

A fitted model predicts from the latest cells of its training data. The
arguments `as_of` and `latest` of the `predict` methods start from other cells.
**Nothing is estimated again:** the development factors and everything else
that `fit` has estimated stay as they are, and so does the end of development.

| Argument | Starts from | Use it for |
|---|---|---|
| `as_of` | An earlier diagonal of the training data | How the model of today describes what has been observed since |
| `latest` | Cells that you give | A later diagonal than the one of the fit, other values, new origin periods |

Both exist on `predict`, `predict_development`, `predict_ultimate` and
`predict_cashflow`, for `ChainLadder` and `BornhuetterFerguson`.

```python exec="1" source="above" result="text" session="start"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
X, y = df.select("origin", "dev"), df["claims"]
cl = rs.ChainLadder().fit(X, y)
```

## Start from an earlier diagonal

`as_of` is a calendar period in the unit of the column `calendar` of
`predict_development`: `origin * origin_length` plus the number of lags since
the first one. The triangle of Taylor and Ashe has the origin periods 1 to 10,
so its latest diagonal is the calendar period 10. A later calendar period
raises: the cells of a later diagonal are [given](#start-from-given-cells).

```python exec="1" source="above" result="text" session="start"
print(cl.predict_ultimate(as_of=8))
```

An origin period starts from its last cell at or before `as_of`. Origin periods
that begin later, here 9 and 10, are left out. The cells after `as_of` are
predicted, also those of the training data. Compare them with what was observed:

```python exec="1" source="above" result="text" session="start"
development = cl.predict_development(as_of=8).filter(~pl.col("observed"))
comparison = development.join(df, on=["origin", "dev"]).select(
    "origin", "dev", "calendar", predicted="cumulative", observed="claims"
)
print(comparison.filter(pl.col("origin") >= 7))
```

!!! warning "This is not actual versus expected"

    The factors of today are estimated with the cells that are predicted here,
    so the deviations are smaller than what a model of that time would have
    shown. For the same reason, standard errors are not available with `as_of`:
    their formulas assume that the predicted cells are not part of the
    estimation, and would overstate the error.
    For a comparison of actual with expected claims, fit on the earlier
    triangle, see [Select a model by backtesting](model_selection.md).

With origin years and development quarters, `origin_length=4`, the calendar
period counts quarters. The fourth quarter of 2021 is `2021 * 4 + 3`.

A [value that is unknown](triangles.md#values-that-are-unknown), i.e. null in
`y`, is no cell to start from. An origin period starts from its latest known
value at or before `as_of`. This has two consequences:

- If that value lies before `as_of`, the cells up to `as_of` are predicted as
  well. The cash flow then has rows for `as_of` or earlier calendar periods.
- An origin period without a known value up to `as_of` is left out, like one
  that begins later. It is then also missing in the total.

## Start from given cells

`latest` takes a frame in the format of the attribute `latest_`: one row per
origin period with the origin column, `latest_dev` and `latest`, and the group
columns if there are any.

A typical case is a model whose factors are estimated once a year and applied
to the cells of the following quarters or years. Here the factors are those of
the triangle one year ago, and the cells are those of today:

```python exec="1" source="above" result="text" session="start"
last_year = (X["origin"] + X["dev"] - 1 <= 9).to_numpy()
model = rs.ChainLadder().fit(X.filter(last_year), y.filter(last_year))

today = df.filter(pl.col("origin") + pl.col("dev") - 1 == 10)
latest = today.select(
    "origin", latest_dev=pl.col("dev").clip(upper_bound=9), latest="claims"
)
print(
    model.predict_ultimate(latest=latest, return_std=True).select(
        "origin", "latest_dev", "latest", "ultimate", "std"
    )
)
```

- **An origin period need not be in the training data.** Origin period 10 is
  new. Its group has to be known, because the factors belong to a group.
- **A cell has to lie within the lags of the model.** The model of last year
  ends at lag 9 and knows nothing about the development after it. Origin
  period 1 is at lag 10 today, which raises. It is therefore given at lag 9,
  the last lag of the model, with `clip`. An origin period at the last lag is
  at the end of development: its ultimate is its value, times the tail factor
  if the model has one.
- **Standard errors are available.** They are those of the model, given these
  cells. They hold for cells that the factors are not estimated from, as
  here. For cells of the training data they overstate the error, as with
  `as_of`.

!!! note "What the model of last year cannot know"

    Origin period 2 is at lag 9 and gets a reserve of zero, although a fit on
    the triangle of today would develop it to lag 10. The longer a model is
    used, the more origin periods reach its last lag. A
    [tail factor](smoothing_and_tail.md#add-a-tail-factor) covers the development after it, as
    one step from the last lag.

The cells may also carry other values than the observed ones, e.g. to see what
a large claim in the latest origin period does to its ultimate:

```python exec="1" source="above" result="text" session="start"
what_if = pl.DataFrame({"origin": [10], "latest_dev": [1], "latest": [500_000.0]})
print(cl.predict_ultimate(latest=what_if))
```

## Bornhuetter-Ferguson

For `BornhuetterFerguson`, the factors, the priors and the loss ratio of Cape
Cod stay as fitted. Only the latest value and the share developed are those of
the cells to start from. Origin periods without a prior are not predicted.

An origin period that is not in the training data has no prior from `fit`. The
frame `latest` brings it, in one more column:

| Prior of the model | Column of `latest` | Prior of the origin period |
|---|---|---|
| A frame | `prior` | The given value |
| `LossRatio` or `CapeCod` | The exposure column, e.g. `premium` | The given exposure times the loss ratio of `fit` |

Where the column is null, an origin period keeps what `fit` has determined. A
value takes its place, also for an origin period of the training data.

In the example of Wüthrich and Merz, the model is fitted at the end of the
year with the accident years 0 to 9. One period later, accident year 10 has
its first claims:

```python exec="1" source="above" result="text" session="start"
from reserving.datasets import load_wuthrich_merz

wm = load_wuthrich_merz()
prior = wm.select("origin", "prior").unique()
bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior)
bf.fit(wm.select("origin", "dev"), wm["claims"])

new_year = pl.DataFrame(
    {"origin": [10], "latest_dev": [0], "latest": [6.1e6], "prior": [11.9e6]}
)
print(bf.predict_ultimate(latest=new_year))
```

The loss ratio of a new origin period is the given number or the row of the
frame of `LossRatio`, which may have rows for origin periods that are yet to
come. For `CapeCod` it is the estimate of `fit` for this origin period.
