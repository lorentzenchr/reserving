# Control the development factors

The development factors follow from three choices: which link ratios enter them,
how these are averaged, and whether single factors are replaced by judgement.

```python exec="1" session="factors"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" session="factors"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
X, y = df.select("origin", "dev"), df["claims"]
cl = rs.ChainLadder().fit(X, y)
```

## Which link ratios enter the factors

Three parameters control the estimation. None of them changes the data: all cells
are still used as the starting point of the projection.

| Parameter | Effect |
|---|---|
| `alpha` | How the link ratios are averaged: `1` volume-weighted (default), `0` simple average, `2` least squares regression through the origin |
| `last_n` | Use only the link ratios on the latest `n` diagonals |
| `sample_weight` in `fit` | Weight per link ratio; `0` excludes it |

```python exec="1" source="above" result="text" session="factors"
for params in ({}, {"last_n": 5}, {"alpha": 0}):
    total = (
        rs.ChainLadder(**params).fit(X, y).predict_ultimate(total=True, return_std=True)
    )
    print(params, total.select(pl.col("reserve", "std").round(0)).row(0))
```

## Exclude single link ratios

`links_` lists every link ratio with its standardised residual. Large residuals
point to link ratios that deserve a second look.

```python exec="1" source="above" result="text" session="factors"
print(cl.links_.sort(pl.col("residual").abs(), descending=True).head(3))
```

A weight belongs to the cell that the link leads *into*. To exclude the link ratio
of origin period 4 from lag 3 to lag 4, give the cell (4, 4) a weight of zero. The
cell itself stays in the data.

```python exec="1" source="above" result="text" session="factors"
weight = X.select(
    pl.when((pl.col("origin") == 4) & (pl.col("dev") == 4)).then(0.0).otherwise(1.0)
).to_series()
excluded = rs.ChainLadder().fit(X, y, sample_weight=weight)
print(excluded.factors_.filter(pl.col("dev") == 4).select("dev", "n_links", "f"))
```

Because the weight is a column of your data, it stays with its cell when the
triangle grows by the next diagonal.

A link that starts from a value of zero or below has no link ratio, and `fit`
refuses it. A weight of zero lets the fit run, but it is not a neutral repair:
the claims that follow a zero are then left out of the factor, which becomes too
low. Longer origin periods or fewer groups are the better remedy.


## Set factors by judgement

Factors selected by judgement, a market pattern, or the factors of another model
are passed as a frame with the columns `dev` and `f`. They replace the estimated
ones; the estimates stay visible in `f_raw`.

```python exec="1" source="above" result="text" session="factors"
selected = pl.DataFrame({"dev": [9, 10], "f": [1.06, 1.03]})
manual = rs.ChainLadder(factors=selected).fit(X, y)
print(manual.factors_.select("dev", "f_raw", "f", "source").tail(3))
```

A factor that is set this way has no `sigma` and `se`, unless the frame has these
columns as well: the estimated values belong to the estimated factor. Standard
errors are then refused for the origin periods that need the factor. To change a
factor and keep its estimated uncertainty, start from the `factors_` of a fit:

```python exec="1" source="above" result="text" session="factors"
selected = cl.factors_.with_columns(
    f=pl.when(pl.col("dev") == 9).then(1.06).otherwise("f")
)
manual = rs.ChainLadder(factors=selected).fit(X, y)
print(manual.predict_ultimate(total=True, return_std=True))
```

## Apply the pattern of another triangle

The `factors_` of a fitted model always has the right format. This applies the
pattern of the full triangle to a young portfolio with three diagonals:

```python exec="1" source="above" result="text" session="factors"
young = df.filter(pl.col("origin") >= 8)
applied = rs.ChainLadder(factors=cl.factors_).fit(
    young.select("origin", "dev"), young["claims"]
)
print(applied.predict_ultimate(return_std=True))
```

A borrowed pattern brings its `sigma` and `se` along. They only fit if the other
data has the same unit, e.g. the same currency, and was fitted with the same
`alpha`.

## The order of the steps

The steps are always applied in the same order: estimate,
[smooth](smoothing_and_tail.md), override,
[tail](smoothing_and_tail.md#add-a-tail-factor).
