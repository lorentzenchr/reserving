# User guide

This guide walks through the package with the two triangles of Mack (1993). All
code blocks are run when the documentation is built, so the output shown is the
real output.

```python exec="1" session="guide"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

## Triangles are long frames

A triangle is a polars `DataFrame` with one row per cell. A cell is identified by
its origin period and its development lag, both integers.

```python exec="1" source="above" result="text" session="guide"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
print(df.head(4))
```

The familiar wide form is one function call away, and so is the way back.

```python exec="1" source="above" result="text" session="guide"
wide = rs.to_wide(df.with_columns(pl.col("claims") / 1000), "claims")
print(wide.select("origin", "1", "2", "3", "9", "10"))
```

```python exec="1" source="above" result="text" session="guide"
print(rs.to_long(wide, value="claims").equals(df.with_columns(pl.col("claims") / 1000)))
```

The rules for a valid triangle are few:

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

`rs.validate_triangle` checks them and names the offending cells. The estimators
run the same check in `fit`.

!!! warning "Rows from a database"

    A query that sums claims transactions returns no row for a period without
    transactions. Fill these rows before fitting. Otherwise an origin period
    would look younger than it is, which is why this is an error.

```python exec="1" source="above" result="text" session="guide"
broken = df.filter(~((pl.col("origin") == 3) & (pl.col("dev") == 4)))
try:
    rs.validate_triangle(broken, value="claims")
except ValueError as error:
    print(error)
```

The other helpers are `rs.to_cumulative`, `rs.to_incremental` and
`rs.link_ratios`.

## Chain ladder

`ChainLadder` is a scikit-learn estimator. `X` holds the key columns of the cells
and `y` their cumulative claims.

```python exec="1" source="above" result="text" session="guide"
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

### Ultimates and reserves

```python exec="1" source="above" result="text" session="guide"
print(cl.predict_ultimate(return_std=True))
```

`std` is the standard error of prediction of Mack (1993). It is the same for the
ultimate and for the reserve. For the total over all origin periods, the standard
errors do not simply add up, because all origin periods share the same estimated
factors:

```python exec="1" source="above" result="text" session="guide"
print(cl.predict_ultimate(total=True, return_std=True))
```

!!! note "What these numbers are"

    - `reserve` is the ultimate minus the latest observed value. For a triangle
      of paid claims, this is everything that is still to be paid. For a
      triangle of incurred claims, the case reserves are already part of the
      latest value, so it is the IBNR reserve only.
    - `std` measures the uncertainty over the whole remaining development. It
      is the square root of the mean squared error of prediction of the
      ultimate, not the uncertainty of the result of the next year.

### The completed triangle

`predict_development` returns every cell up to the end of development, observed
or predicted, with its increment and its calendar period.

```python exec="1" source="above" result="text" session="guide"
development = cl.predict_development(return_std=True)
print(development.filter(pl.col("origin") == 8))
```

```python exec="1" source="above" result="text" session="guide"
in_thousands = development.with_columns(
    (pl.col("cumulative") / 1000).round().cast(pl.Int64)
)
print(rs.to_wide(in_thousands, "cumulative"))
```

### Cash flows

The future payments per calendar period are the predicted increments, summed
along the diagonals.

```python exec="1" source="above" result="text" session="guide"
print(cl.predict_cashflow().head(4))
```

### Single cells

`predict` follows the convention of scikit-learn: one value per row of `X`. It
returns the observed value for a cell of the training data and the prediction for
a later cell.

```python exec="1" source="above" result="text" session="guide"
cells = pl.DataFrame({"origin": [8, 8, 8], "dev": [3, 4, 10]})
y_pred, y_std = cl.predict(cells, return_std=True)
print(cells.with_columns(prediction=y_pred, std=y_std))
```

## Which data enters the factors

Three parameters control the estimation. None of them changes the data: all cells
are still used as the starting point of the projection.

| Parameter | Effect |
|---|---|
| `alpha` | How the link ratios are averaged: `1` volume-weighted (default), `0` simple average, `2` least squares regression through the origin |
| `last_n` | Use only the link ratios on the latest `n` diagonals |
| `sample_weight` in `fit` | Weight per link ratio; `0` excludes it |

```python exec="1" source="above" result="text" session="guide"
for params in ({}, {"last_n": 5}, {"alpha": 0}):
    total = (
        rs.ChainLadder(**params).fit(X, y).predict_ultimate(total=True, return_std=True)
    )
    print(params, total.select(pl.col("reserve", "std").round(0)).row(0))
```

### Excluding single link ratios

`links_` lists every link ratio with its standardised residual. Large residuals
point to link ratios that deserve a second look.

```python exec="1" source="above" result="text" session="guide"
print(cl.links_.sort(pl.col("residual").abs(), descending=True).head(3))
```

A weight belongs to the cell that the link leads *into*. To exclude the link ratio
of origin period 4 from lag 3 to lag 4, give the cell (4, 4) a weight of zero. The
cell itself stays in the data.

```python exec="1" source="above" result="text" session="guide"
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

## Smoothing

Late development factors rest on few link ratios and are noisy. A smoother
replaces the estimated factors by a regular pattern. `WhittakerHenderson`
assumes no functional form, so it also follows factors that drop below 1. It
weights every factor with its volume, and `lamb` sets the amount of smoothing.

```python exec="1" source="above" result="text" session="guide"
smooth = rs.ChainLadder(smoother=rs.WhittakerHenderson()).fit(X, y)
print(smooth.factors_.select("dev", "f_raw", "f_smooth", "f", "source"))
```

The defaults are cautious:

- **Smoothing starts after two origin periods**, here at lag 3. The first
  factors are large and do not follow the pattern of the later ones, and a
  smoother distorts them. For yearly origin periods with quarterly lags, i.e.
  `origin_length=4`, the default start is lag 9. `start_dev` sets another lag,
  and `start_dev=None` smooths all lags.
- **The penalty `lamb=0.03` is small.** The suitable amount depends on the unit
  of the lags: quarterly lags tolerate values up to about 1, yearly lags do
  not.

Smoothed factors keep `sigma` and `se` of the estimated factors, which is an
approximation.

!!! note "What smoothing is good for"

    Smoothing mainly improves what depends on single factors: the timing of the
    cash flow and the factors of late lags. Ultimates gain little, because the
    product of many factors already averages their noise. In simulations, the
    mean squared error of the total ultimate went down by a few percent, more
    for noisy triangles and hardly at all for stable ones.

    A pattern that repeats within the origin period, e.g. more development in
    the last quarter of every year, is no noise. Do not smooth then.

`lamb="reml"` chooses the amount of smoothing from the data, and `smoothing_`
tells which value it chose. This needs a long sequence of factors, about 20 or
more. A small triangle has too few: REML then mostly chooses no smoothing at
all, as here, or smooths a real feature of the pattern away.

```python exec="1" source="above" result="text" session="guide"
chosen = rs.ChainLadder(smoother=rs.WhittakerHenderson(lamb="reml")).fit(X, y)
print(f"lamb = {chosen.smoothing_['lamb'].item():.1e}")
```

!!! warning "Check what a smoother does"

    Compare `f_raw` and `f` and the reserves with and without smoothing. A
    large `lamb` can push late factors below 1, and smoothing the first factors
    can change the youngest origin periods a lot.

## Tail factor

The second triangle of Mack (1993) is not fully developed after 9 years. Mack
(1999) adds a tail factor of 1.05 and sets its uncertainty by judgement.

```python exec="1" source="above" result="text" session="guide"
from reserving.datasets import load_mortgage

mortgage = load_mortgage()
tail = rs.Tail(1.05, se=0.02, sigma=71.0)
with_tail = rs.ChainLadder(tail=tail).fit(
    mortgage.select("origin", "dev"), mortgage["claims"]
)
print(with_tail.factors_.select("dev", "f", "sigma", "se", "source").tail(3))
```

The tail is one more development step. Even the oldest origin period now has a
reserve and a standard error:

```python exec="1" source="above" result="text" session="guide"
print(with_tail.predict_ultimate(return_std=True).head(3))
```

```python exec="1" source="above" result="text" session="guide"
print(with_tail.predict_ultimate(total=True, return_std=True))
```

These are the numbers of Table 2 of Mack (1999). Without `se` and `sigma`, the
predictions are the same, but standard errors are refused, since there is no data
to estimate the uncertainty of a tail.

A tail factor can also be extrapolated from the factors by a curve:
`rs.Tail(rs.ExponentialDecay(start_dev=4))`.

## Overriding factors

Factors selected by judgement, a market pattern, or the factors of another model
are passed as a frame with the columns `dev` and `f`. They replace the estimated
ones; the estimates stay visible in `f_raw`.

```python exec="1" source="above" result="text" session="guide"
selected = pl.DataFrame({"dev": [9, 10], "f": [1.06, 1.03]})
manual = rs.ChainLadder(factors=selected).fit(X, y)
print(manual.factors_.select("dev", "f_raw", "f", "source").tail(3))
```

A factor that is set this way has no `sigma` and `se`, unless the frame has these
columns as well: the estimated values belong to the estimated factor. Standard
errors are then refused for the origin periods that need the factor. To change a
factor and keep its estimated uncertainty, start from the `factors_` of a fit:

```python exec="1" source="above" result="text" session="guide"
selected = cl.factors_.with_columns(
    f=pl.when(pl.col("dev") == 9).then(1.06).otherwise("f")
)
manual = rs.ChainLadder(factors=selected).fit(X, y)
print(manual.predict_ultimate(total=True, return_std=True))
```

The `factors_` of a fitted model always has the right format. This applies the
pattern of the full triangle to a young portfolio with three diagonals:

```python exec="1" source="above" result="text" session="guide"
young = df.filter(pl.col("origin") >= 8)
applied = rs.ChainLadder(factors=cl.factors_).fit(
    young.select("origin", "dev"), young["claims"]
)
print(applied.predict_ultimate(return_std=True))
```

A borrowed pattern brings its `sigma` and `se` along. They only fit if the other
data has the same unit, e.g. the same currency, and was fitted with the same
`alpha`.

The steps are always applied in the same order: estimate, smooth, override, tail.

## Many triangles at once

Several triangles are stacked in one frame and told apart by one or more group
columns. Every group gets its own factors; nothing is shared.

```python exec="1" source="above" result="text" session="guide"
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

Among hundreds of triangles, a few usually cannot be fitted, and `fit` then
raises for all of them. `rs.triangle_summary` describes every triangle in one
row, so that these can be found and left out or repaired first:

```python exec="1" source="above" result="text" session="guide"
summary = rs.triangle_summary(both, group_by="lob", value="claims")
print(summary.select("lob", "n_origins", "last_dev", "n_links", "n_not_positive"))
```

A triangle with `n_links` of 0 has no development factor, e.g. because it has a
single diagonal. The other counts are explained in the API reference.

The same mechanism handles several measures of one portfolio, such as paid and
incurred claims, or claim numbers and claim amounts: put the measure into a column
and add it to `group_by`.

## Claim numbers and average claim sizes

A frequency-severity approach combines two models. One way that needs nothing but
`ChainLadder`: develop the claim numbers, develop the average claim size, and
multiply the two ultimates. For the average claim size, the natural weight of a
link ratio is the claim number, not the previous average: `alpha=0` switches the
volume weighting off, and `sample_weight` supplies the claim numbers.

The data sets have no claim numbers, so this example invents some.

```python exec="1" source="above" result="text" session="guide"
import numpy as np

rng = np.random.default_rng(0)
reported = np.array([0.55, 0.80, 0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 1.0])
ultimate_count = rng.integers(900, 1200, size=10)
count = [
    float(round(ultimate_count[i - 1] * reported[j - 1] * rng.uniform(0.97, 1.03)))
    for i, j in X.iter_rows()
]
data = df.with_columns(count=pl.Series(count))

numbers = rs.ChainLadder().fit(X, data["count"])
size = rs.ChainLadder(alpha=0).fit(
    X, data["claims"] / data["count"], sample_weight=data["count"]
)
combined = (
    numbers.predict_ultimate()
    .join(size.predict_ultimate(), on="origin", suffix="_size")
    .select(
        "origin",
        count="ultimate",
        size="ultimate_size",
        amount=pl.col("ultimate") * pl.col("ultimate_size"),
    )
)
print(combined.tail(4))
```

The product of two predictions has no analytic standard error.

!!! warning "Standard errors with weights"

    Do not use the standard errors of the model `size` either. A weight is
    also the precision of a link ratio, and future cells have a weight of 1.
    With claim numbers as weights, the model therefore treats every future
    average claim size as if it rested on a single claim. In general, with
    weights other than 0 and 1 the standard errors depend on the scale of the
    weights.

## Other period lengths

If origin periods and development periods have different lengths, e.g. accident
years with quarterly development, set `origin_length` to the number of
development periods per origin period, here 4. It tells the model which cells are
on the same diagonal. This matters for `last_n` and for the calendar period of the
cash flows.

```python exec="1" source="above" result="text" session="guide"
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

## Model selection

Is the simple average better than the volume-weighted one? Should the factors be
smoothed? A backtest answers such questions with data: fit on the triangle as it
was some diagonals ago and compare the predictions with what happened since.

`DiagonalSplit` produces these splits, `make_scorer` defines the prediction
error, and `GridSearchCV` of scikit-learn does the rest.

```python exec="1" source="above" result="text" session="guide"
from sklearn.metrics import mean_gamma_deviance
from sklearn.model_selection import GridSearchCV

search = GridSearchCV(
    rs.ChainLadder(group_by="lob"),
    param_grid={
        "alpha": [0, 1, 2],
        "last_n": [None, 5],
        "smoother": [None, rs.WhittakerHenderson()],
    },
    cv=rs.DiagonalSplit(n_splits=3, group_by="lob", diagonals="group"),
    scoring=rs.make_scorer(mean_gamma_deviance, cells="latest"),
)
search.fit(both.drop("claims"), both["claims"])

results = pl.DataFrame(search.cv_results_["params"], strict=False).with_columns(
    smoother=pl.col("smoother").is_not_null(),
    score=pl.Series(search.cv_results_["mean_test_score"]),
)
print(results.sort("score", descending=True).head(5))
```

scikit-learn maximises scores, so the scorer returns the negative error: the best
model is at the top. `search.best_estimator_` is that model, refitted on all data.

The two triangles end at different dates: the mortgage triangle has one diagonal
less. `DiagonalSplit` then asks how to align the splits. With
`diagonals="group"`, every split cuts each triangle relative to its own latest
diagonal, so both are tested in all splits. With `diagonals="calendar"`, every
split is one valuation date for all triangles, as for a portfolio that is valued
as a whole; the latest split would then test the motor triangle only.

The two triangles differ in size by a factor of about 100, so the metric has to
be a relative one. The Gamma deviance is one: it only depends on the ratio of
prediction and actual value. Unlike the mean absolute percentage error, it also
rewards the right target. Reserves are expected values, and the Gamma deviance,
like the squared error, is minimised by the expected value. Absolute and
percentage errors are minimised by a median-like value, which is too low for
claims.

The scorer offers several notions of error:

| Argument | Choices |
|---|---|
| `cells` | `"all"` test cells, or only the `"latest"` cell of every origin period, the best available proxy of the ultimate |
| `scale` | `"cumulative"` claims or `"incremental"` claims |
| `by` | Compare cell by cell (default), or sum first, e.g. `by=["origin"]` or `by=[]` for the total |
| `weighted` | All test cells count the same (default), or `weighted=True` to use the `sample_weight` passed to `search.fit`, e.g. to leave out cells with a weight of 0 |

!!! note "Read backtests with care"

    - A backtest uses truncated triangles, and a single triangle gives few test
      cells. The scores above differ by little and rest on two triangles. Model
      selection becomes convincing with many groups, not with many parameter
      values.
    - The ranking depends on the notion of error and on the splits. A model
      that is best for one choice need not be for another.
    - Only what the estimator estimates is refitted on every split. Fixed
      inputs such as `factors` or a tail factor are not. If they were derived
      from the whole triangle, the test cells have already been used.

## Saving a model

A fitted `ChainLadder` holds only polars frames and plain parameters. It can be
pickled, with the usual caveats: load a pickle only if you trust its source,
because loading can run code, and only with the same versions of the packages.
The fitted model contains the training cells, so a saved model is as
confidential as the data.

```python exec="1" source="above" result="text" session="guide"
import pickle

restored = pickle.loads(pickle.dumps(cl))
print(restored.predict_ultimate(total=True).equals(cl.predict_ultimate(total=True)))
```

## References

- Mack, T. (1993). Distribution-free calculation of the standard error of chain
  ladder reserve estimates. ASTIN Bulletin 23(2), 213-225.
- Mack, T. (1999). The standard error of chain ladder reserve estimates:
  recursive calculation and inclusion of a tail factor. ASTIN Bulletin 29(2),
  361-366.
