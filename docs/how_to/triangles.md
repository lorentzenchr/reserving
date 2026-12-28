# Prepare and check a triangle

A triangle is a polars `DataFrame` with one row per cell and three kinds of
columns: the origin period, the development lag and the values.

```python exec="1" session="triangles"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" result="text" session="triangles"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
print(df.head(3))
```

## The rules for a valid triangle

- The origin period and the development lag are integers. Dates have to be
  converted first, e.g. an accident date to its year, and a valuation date to the
  number of periods since the start of the origin period.
- The origin period is a consecutive index: the next period is 1 higher. Years
  such as 2023 and 2024 are fine, quarters coded as 20234 and 20241 are not.
- Every cell appears once.
- Within an origin period, the lags are consecutive. They may start at any
  number.
- All origin periods are observed up to the same valuation date, i.e. their
  latest cells are on one diagonal. Cumulative claims need a row for every lag
  up to that date, also for a period without any change: repeat the previous
  value. Only origin periods at the last development lag may end earlier.

## Check a triangle

`rs.validate_triangle` checks the rules and names the offending cells. The
estimators run the same check in `fit`.

```python exec="1" source="above" result="text" session="triangles"
broken = df.filter(~((pl.col("origin") == 3) & (pl.col("dev") == 4)))
try:
    rs.validate_triangle(broken, value="claims")
except ValueError as error:
    print(error)
```

!!! warning "Rows from a database"

    A query that sums claims transactions returns no row for a period without
    transactions. Fill these rows before fitting. Otherwise an origin period
    would look younger than it is, which is why this is an error.

`rs.triangle_summary` describes a triangle in one row instead of raising, see
[Fit many triangles at once](groups.md).

## Convert between long and wide, cumulative and incremental

```python exec="1" source="above" result="text" session="triangles"
wide = rs.to_wide(df.with_columns(pl.col("claims") / 1000), "claims")
print(wide.select("origin", "1", "2", "3", "9", "10"))
```

```python exec="1" source="above" result="text" session="triangles"
print(rs.to_long(wide, value="claims").equals(df.with_columns(pl.col("claims") / 1000)))
```

The estimators expect cumulative values. `rs.to_cumulative` and
`rs.to_incremental` convert between the two, and `rs.link_ratios` returns the
link ratios of a triangle.

```python exec="1" source="above" result="text" session="triangles"
incremental = rs.to_incremental(df, value="claims")
print(rs.to_cumulative(incremental, value="claims").equals(df))
```

## Origin periods that are longer than the development periods

If origin periods and development periods have different lengths, e.g. accident
years with quarterly development, set `origin_length` to the number of
development periods per origin period, here 4. It tells the model which cells are
on the same diagonal. This matters for the validation, for `last_n`, for the
calendar period of the cash flows and for the start of
[smoothing](smoothing_and_tail.md).

```python exec="1" source="above" result="text" session="triangles"
import numpy as np

rng = np.random.default_rng(0)
rows = []
for year in range(3):  # 3 accident years, observed for 12, 8 and 4 quarters
    cumulative = 0.0
    for quarter in range(12 - 4 * year):
        cumulative += 100 * 0.8**quarter * rng.uniform(0.9, 1.1)
        rows.append((year, quarter, cumulative))
quarterly = pl.DataFrame(rows, schema=["origin", "dev", "claims"], orient="row")

by_quarter = rs.ChainLadder(origin_length=4, last_n=4)
by_quarter.fit(quarterly.select("origin", "dev"), quarterly["claims"])
print(by_quarter.predict_cashflow().head(3))
```

Calendar period 12 is the first quarter after the latest diagonal.
