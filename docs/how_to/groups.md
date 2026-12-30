# Fit many triangles at once

```python exec="1" session="groups"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

Several triangles are stacked in one frame and told apart by one or more group
columns. Every group gets its own factors; nothing is shared.

```python exec="1" source="above" result="text" session="groups"
import polars as pl
import reserving as rs
from reserving.datasets import load_mortgage, load_taylor_ashe

df, mortgage = load_taylor_ashe(), load_mortgage()
both = pl.concat(
    [
        df.select(pl.lit("motor").alias("lob"), pl.all()),
        mortgage.select(pl.lit("mortgage").alias("lob"), pl.all()),
    ]
)
grouped = rs.ChainLadder(group_by="lob").fit(both.drop("claims"), both["claims"])
print(grouped.predict_ultimate(total=True, return_std=True))
```

All outputs carry the group columns, e.g. `grouped.factors_` has one row per line
of business and lag. Triangles of different size are fine. There is no total
across groups: its standard error would need an assumption about the dependence
between the triangles, which the model does not have.

## Find the triangles that cannot be fitted

Among hundreds of triangles, a few usually cannot be fitted, and `fit` then
raises for all of them. `rs.triangle_summary` describes every triangle in one
row, so that these can be found and left out or repaired first:

```python exec="1" source="above" result="text" session="groups"
summary = rs.triangle_summary(both, group_by="lob", value="claims")
print(summary.select("lob", "n_origins", "last_dev", "n_factors", "n_negative"))
```

A triangle with `n_factors` of 0 has no development factor, e.g. because it has a
single diagonal or only claims of zero. One with `n_negative` above 0 has a link
that starts from a negative value. `fit` refuses both. The other counts are
explained in the API reference.

## Several measures of one portfolio

The same mechanism handles several measures of one portfolio, such as paid and
incurred claims, or claim numbers and claim amounts: put the measure into a column
and add it to `group_by`.

For a backtest across groups, see
[Select a model by backtesting](model_selection.md).
