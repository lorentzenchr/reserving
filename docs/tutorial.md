# Tutorial: a first reserve

This tutorial takes one triangle from the raw data to the reserve with its
standard error. It uses the triangle of Taylor and Ashe as printed in Mack
(1993), which comes with the package. All code blocks are run when the
documentation is built, so the output shown is the real output.

```python exec="1" session="tutorial"
import polars as pl

pl.Config.set_tbl_width_chars(115)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

## The data

A triangle is a polars `DataFrame` with one row per cell. A cell is identified by
its origin period and its development lag, both integers.

```python exec="1" source="above" result="text" session="tutorial"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
print(df.head(4))
```

The lags are counted from 1: `dev = 1` is the first development year of an origin
year, i.e. its state at the end of that year. This is the numbering of the data
sets of the package and of this documentation. Your data may count from 0 or
from any other number, see
[Prepare and check a triangle](how_to/triangles.md#the-first-development-lag).

The familiar wide form is one function call away:

```python exec="1" source="above" result="text" session="tutorial"
wide = rs.to_wide(df.with_columns(pl.col("claims") / 1000), "claims")
print(wide.select("origin", "1", "2", "3", "9", "10"))
```

## Fit the chain ladder

`ChainLadder` is a scikit-learn compatible estimator. `X` holds the key columns of the
cells and `y` their cumulative claims.

```python exec="1" source="above" result="text" session="tutorial"
X, y = df.select("origin", "dev"), df["claims"]
cl = rs.ChainLadder().fit(X, y)
print(cl.factors_)
```

`factors_` has one row per development lag:

- `f` is the development factor that is used for prediction. **The factor of a lag
  develops the previous lag to this lag**: the row `dev = 2` holds the factor from
  lag 1 to lag 2.
- `n_links` and `volume` tell how much data the factor rests on.
- `f_raw` and `f_smooth` are the factor as estimated and as smoothed, and `source`
  says where `f` comes from. Here, nothing was changed.
- `sigma` and `se` are the two ingredients of the standard errors of Mack: the
  variability of the link ratios and the standard error of the factor.

## Ultimates and reserves

```python exec="1" source="above" result="text" session="tutorial"
print(cl.predict_ultimate(return_std=True))
```

`std` is the standard error of prediction of Mack (1993). It is the same for the
ultimate and for the reserve. `std_process` and `std_parameter` are its two
parts: the random variation of the future claims, and the estimation error of
the factors. For the total over all origin periods, the standard errors do not
simply add up, because all origin periods share the same estimated factors:

```python exec="1" source="above" result="text" session="tutorial"
print(cl.predict_ultimate(total=True, return_std=True))
```

This is the reserve of 18.7 million with a standard error of 2.4 million from
Mack (1993).

!!! note "What these numbers are"

    - `reserve` is the ultimate minus the latest observed value. For a triangle
      of paid claims, this is everything that is still to be paid. For a
      triangle of incurred claims, the case reserves are already part of the
      latest value, so it is the IBNR reserve only.
    - `std` measures the uncertainty over the whole remaining development. It
      is the square root of the mean squared error of prediction of the
      ultimate, not the uncertainty of the result of the next year.
    - `std_process` and `std_parameter` split it by source, with
      `std**2 == std_process**2 + std_parameter**2`.

    [Chain ladder and the standard errors of Mack](explanation/chain_ladder.md)
    has the model behind them.

## The completed triangle

`predict_development` returns every cell up to the end of development, observed
or predicted, with its increment and its calendar period.

```python exec="1" source="above" result="text" session="tutorial"
development = cl.predict_development(return_std=True)
print(development.filter(pl.col("origin") == 8))
```

```python exec="1" source="above" result="text" session="tutorial"
in_thousands = development.with_columns(
    (pl.col("cumulative") / 1000).round().cast(pl.Int64)
)
print(rs.to_wide(in_thousands, "cumulative"))
```

## Cash flows

The future payments per calendar period are the predicted increments, summed
along the diagonals.

```python exec="1" source="above" result="text" session="tutorial"
print(cl.predict_cashflow().head(4))
```

## Single cells

`predict` follows the convention of scikit-learn: one value per row of `X`. It
returns the observed value for a cell of the training data and the prediction for
a later cell.

```python exec="1" source="above" result="text" session="tutorial"
cells = pl.DataFrame({"origin": [8, 8, 8], "dev": [3, 4, 10]})
y_pred, y_std = cl.predict(cells, return_std=True)
print(cells.with_columns(prediction=y_pred, std=y_std))
```

## Where to go next

The how-to guides take it from here, each for one task:

- [Prepare and check a triangle](how_to/triangles.md) for your own data.
- [Control the development factors](how_to/factors.md): which data enters them,
  and factors set by judgement.
- [Smooth the factors and add a tail](how_to/smoothing_and_tail.md).
- [Fit many triangles at once](how_to/groups.md).
- [Select a model by backtesting](how_to/model_selection.md).
