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
so its latest diagonal is the calendar period 10.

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
    shown. For the same reason, standard errors are not available with `as_of`.
    For a comparison of actual with expected claims, fit on the earlier
    triangle, see [Select a model by backtesting](model_selection.md).

With origin years and development quarters, `origin_length=4`, the calendar
period counts quarters. The fourth quarter of 2021 is `2021 * 4 + 3`.

A [value that is unknown](triangles.md#values-that-are-unknown), i.e. null in
`y`, is no cell to start from. An origin period starts from its latest known
value at or before `as_of`, and is left out if it has none.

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
latest = today.select("origin", latest_dev="dev", latest="claims")
print(
    model.predict_ultimate(latest=latest, return_std=True).select(
        "origin", "latest_dev", "latest", "ultimate", "std"
    )
)
```

- **An origin period need not be in the training data.** Origin period 10 is
  new. Its group has to be known, because the factors belong to a group.
- **An origin period beyond the end of development is fully developed.** The
  model of last year has factors up to lag 9. Origin period 1 is at lag 10
  now, so its ultimate is its given value.
- **Standard errors are available.** They are those of the model, given these
  cells.

The cells may also carry other values than the observed ones, e.g. to see what
a large claim in the latest origin period does to its ultimate:

```python exec="1" source="above" result="text" session="start"
what_if = pl.DataFrame({"origin": [10], "latest_dev": [1], "latest": [500_000.0]})
print(cl.predict_ultimate(latest=what_if))
```

## Bornhuetter-Ferguson

For `BornhuetterFerguson`, the factors, the priors and the loss ratio of Cape
Cod stay as fitted. Only the latest value and the share developed are those of
the cells to start from. Origin periods without a prior are not predicted, and
this includes origin periods that are not in the training data.
