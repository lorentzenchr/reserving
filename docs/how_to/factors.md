# Control the development factors

The development factors follow from three choices: which link ratios enter them,
how these are averaged, and whether single factors are replaced by judgement.

```python exec="1" session="factors"
import polars as pl

pl.Config.set_tbl_width_chars(115)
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

If the value of a cell itself is wrong or missing, the link out of it is
affected as well. Give the value as null then, see
[Values that are unknown](triangles.md#values-that-are-unknown).

## Cumulative claims of zero

Small or young portfolios often have origin periods without any claims at the
first lags. A link that starts from zero has no link ratio. The classical chain
ladder, `alpha=1`, does not need one: its factor is the sum of the claims at a lag
divided by the sum at the lag before, and such a link is part of both sums. The
example sets the first value of the accident year 1984 of the RAA triangle to zero:

```python exec="1" source="above" result="text" session="factors"
import warnings

from reserving.datasets import load_raa

is_cell = (pl.col("origin") == 1984) & (pl.col("dev") == 1)
raa = load_raa().with_columns(claims=pl.when(is_cell).then(0.0).otherwise("claims"))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    zero = rs.ChainLadder().fit(raa.select("origin", "dev"), raa["claims"])
print(caught[0].message)
print(zero.factors_.filter(pl.col("dev") == 2).select("dev", "n_links", "f", "sigma"))
```

- **`fit` warns**, because the link cannot enter `sigma`. The standard errors that
  need the factor of this lag do not reflect claims that emerge from zero and may
  be too low.
- **Excluding the link is not a neutral repair.** With a weight of zero on the
  cell (1984, 2), the 11,555 that follow the zero are left out of the factor,
  which drops from 4.05 to 3.33. Such claims will occur again.
- **Other values of `alpha` treat the link differently**, and `alpha < 1` cannot
  use it at all, see
  [Links that start from zero](../explanation/chain_ladder.md#links-that-start-from-zero).
- **A rounding error of zero is zero.** A floating point value such as 5.6e-17,
  left over by a sum of amounts that cancel, is treated like a value of zero.
  The limit is 100 times the machine epsilon of the dtype, relative to the
  largest value of the triangle. With an integer or decimal dtype, only zero is
  zero. This is one reason to use
  [Decimal or Float64, not Float32](triangles.md#the-rules-for-a-valid-triangle).
- **A link from zero to zero is not used.** An origin period without claims
  changes nothing.
- **A lag whose links all start from zero has no factor.** It has to be
  [given](#set-factors-by-judgement). If links from zero are frequent, longer
  origin periods, fewer groups or a later first lag are the better remedy.
- **A value below zero is refused** as the start of a link, unless the link is
  excluded or the factor of its lag is [given](#set-factors-by-judgement).
- **A latest value of zero stays zero.** Chain ladder develops by multiplication,
  so no factor helps an origin period that has no claims yet. `fit` warns. The
  standard error of this origin period is NaN, and the standard error of the
  total leaves it out, so it is too low.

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
