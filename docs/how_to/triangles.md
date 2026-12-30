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
  number, see [below](#the-first-development-lag).
- All origin periods are observed up to the same valuation date, i.e. their
  latest cells are on one diagonal. Cumulative claims need a row for every lag
  up to that date, also for a period without any change: repeat the previous
  value. Only origin periods at the last development lag may end earlier.
- A value may be null, if it is unknown. Its row stays, see
  [below](#values-that-are-unknown). NaN and infinite values are refused.

!!! warning "Use Decimal or Float64 for claims, not Float32"

    - **Decimal** (`pl.Decimal`) is exact, as amounts of money are: sums of
      amounts that cancel are zero, and totals agree with the ledger to the
      cent. The estimators compute in Float64, but they keep a decimal `y` as
      it is in `cells_` and `latest_`, and so in the column `latest` of
      `predict_ultimate`.
    - **Float64** resolves about 16 digits, which is enough for any triangle.
    - **Float32** resolves about 7 digits. Sums of claims in this dtype are
      visibly wrong for large triangles, and amounts that cancel leave values
      that are not zero. The estimators convert the values to Float64, but
      this does not bring back what was lost before. Float32 has no advantage
      here: a triangle is small.

    For this reason, the limit below which a value
    [counts as zero](factors.md#cumulative-claims-of-zero) is much wider for
    Float32: 0.0012% of the largest value of the triangle, which can be a real,
    small amount. For Decimal, only zero is zero.

## The first development lag

The package does not prescribe whether the lags start at 0 or at 1. It takes the
first lag from the data.

- **This documentation and the data sets of the package start at 1.** Lag 1 is
  the first development period of an origin period, lag 2 the second, and so
  on. If origin and development periods have the same length, lag 1 is the
  state at the end of the origin period. The exception is
  `load_wuthrich_merz`, which starts at 0 like the book it is taken from.
- **Any other start works as well**, e.g. 0, or a later lag if the first
  periods are not available. Only two things matter: the lags of an origin
  period are consecutive, and the same lag means the same age for all origin
  periods of a triangle.
- **Where you name a lag, it is in your numbering**: `start_dev` of a smoother,
  the column `dev` of a frame of `factors`, and the cells passed to `predict`.
- **The factor of a lag develops the previous lag to this lag.** With lags
  from 1 on, the first factor is that of lag 2. With lags from 0 on, it is that
  of lag 1.

The calendar period in the output of `predict_development` and
`predict_cashflow` does not depend on the numbering of the lags. It is
`origin * origin_length` plus the number of lags since the first one, so the
first cell of origin period 2020 has the calendar period 2020 for yearly lags.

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
    would look younger than it is, which is why this is an error. Fill them
    with the cumulative value of the previous lag, not with null: nothing
    happened in such a period, and that is known.

`rs.triangle_summary` describes a triangle in one row instead of raising, see
[Fit many triangles at once](groups.md).

## Values that are unknown

A cumulative value that is not available is given as null: a valuation that
was lost in a migration, or a value that is known to be wrong. The row stays,
because the cell belongs to the triangle. The example removes the value of
origin period 3 at lag 4, and the latest value of origin period 5:

```python exec="1" source="above" result="text" session="triangles"
import warnings

is_unknown = ((pl.col("origin") == 3) & (pl.col("dev") == 4)) | (
    (pl.col("origin") == 5) & (pl.col("dev") == 6)
)
holes = df.with_columns(claims=pl.when(is_unknown).then(None).otherwise("claims"))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    cl = rs.ChainLadder().fit(holes.select("origin", "dev"), holes["claims"])
print(caught[0].message)
```

```python exec="1" source="above" result="text" session="triangles"
print(cl.predict_ultimate().filter(pl.col("origin").is_in([3, 5])))
```

- **The links into and out of the cell are not used.** No link ratio can be
  computed without both of its values. This is more than a weight of zero on
  the cell, which only leaves out the link into it and still uses its value,
  see [Exclude single link ratios](factors.md#exclude-single-link-ratios).
- **Such a cell is not predicted** if a later value of its origin period is
  known. `predict_development` shows null for it and for the two increments
  next to it.
- **An unknown latest value is projected from the latest known one.** For
  origin period 5, `latest_dev` is 5. Its standard error covers one lag more,
  and its reserve includes the claims of the period between the two lags.
  `predict_cashflow` shows them in that calendar period, which is in the past.
- **`fit` warns**, because null is often not an unknown value. A join or a
  pivot returns null for a period without claims, where the cumulative value
  is that of the previous lag. Leaving out such links leaves out link ratios
  of 1, and the factors are too high. The same holds for any choice of cells
  that depends on their values, as for weights of zero.
- **A triangle ends at its latest diagonal with a known value.** A null after
  it is an error, as for the future cells of a wide triangle that was
  unpivoted: drop these rows. An origin period needs at least one known value.
- **Only a polars Series has null.** NaN is the result of an invalid
  computation and is refused. `y.fill_nan(None)` turns it into null.
- **`rs.triangle_summary`** counts the unknown values in `n_null`.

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

With [values that are unknown](#values-that-are-unknown), `rs.to_long` keeps a
null between two values of an origin period and drops those before the first
and after the last one. `rs.to_incremental` returns null for the two increments
next to an unknown cumulative value. `rs.to_cumulative` refuses a null: one
unknown increment leaves all later cumulative values unknown, so a null there
mostly stands for a period without claims, i.e. for zero.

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
    for quarter in range(1, 13 - 4 * year):  # the lags start at 1
        cumulative += 100 * 0.8**quarter * rng.uniform(0.9, 1.1)
        rows.append((year, quarter, cumulative))
quarterly = pl.DataFrame(rows, schema=["origin", "dev", "claims"], orient="row")

by_quarter = rs.ChainLadder(origin_length=4, last_n=4)
by_quarter.fit(quarterly.select("origin", "dev"), quarterly["claims"])
print(by_quarter.predict_cashflow().head(3))
```

The latest diagonal is calendar period 11, so calendar period 12 is the first
quarter after it.
