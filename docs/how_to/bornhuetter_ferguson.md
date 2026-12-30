# Use a prior: Bornhuetter-Ferguson, Benktander and Cape Cod

Chain ladder multiplies the latest value of an origin period. For a young origin
period this value is small and volatile, and so is its ultimate.
`BornhuetterFerguson` takes the level of the ultimate from a prior instead, e.g.
from pricing, and only the development pattern from the triangle. The
[explanation](../explanation/bornhuetter_ferguson.md) has the formulas.

```python exec="1" session="bf"
import polars as pl

pl.Config.set_tbl_width_chars(115)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
pl.Config.set_thousands_separator(",")
```

The example of Wüthrich and Merz (2008) comes with a premium and a prior of the
ultimate claims per origin period:

```python exec="1" source="above" result="text" session="bf"
import polars as pl
import reserving as rs
from reserving.datasets import load_wuthrich_merz

df = load_wuthrich_merz()
X, y = df.select("origin", "dev", "premium"), df["claims"]
prior = df.select("origin", "prior").unique().sort("origin")
print(prior.tail(3))
```

## Wrap a chain ladder model

`BornhuetterFerguson` wraps the estimator of the development pattern. Everything
about the factors stays where it is: smoothing, given factors, a tail, and the
weights passed to `fit`. The prior is a frame with one row per origin period.

```python exec="1" source="above" result="text" session="bf"
bf = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior)
bf.fit(X, y)
print(bf.predict_ultimate().tail(3))
```

One fit gives both predictions. `estimator_` is the fitted chain ladder model with
all its attributes and methods:

```python exec="1" source="above" result="text" session="bf"
print(bf.estimator_.predict_ultimate().tail(3))
```

`prior_` shows what the prediction is made of. `developed` is the share of the
ultimate that an origin period has developed so far according to the factors.
The reserve is the rest of the prior, `(1 - developed) * prior`, as long as
`n_iter` is 1.

```python exec="1" source="above" result="text" session="bf"
print(bf.prior_.tail(3))
```

`predict`, `predict_development`, `predict_ultimate` and `predict_cashflow` work
as for `ChainLadder`. Standard errors are not available yet.

## Give a prior for some origin periods only

A prior is often used for the latest one or two origin periods only. Origin
periods without a prior are not predicted. There is no silent fallback to chain
ladder.

```python exec="1" source="above" result="text" session="bf"
latest = rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior.tail(2)).fit(X, y)
print(latest.predict_ultimate())
```

A total and a cash flow need all origin periods of a triangle, so they raise.
With several triangles in one frame, a group without any prior is left out
instead.

```python exec="1" source="above" result="text" session="bf"
try:
    latest.predict_ultimate(total=True)
except ValueError as error:
    print(str(error).split("\n")[0])
```

To combine the methods, put their predictions next to each other and choose per
origin period:

```python exec="1" source="above" result="text" session="bf"
candidates = (
    latest.estimator_.predict_ultimate()
    .select("origin", chain_ladder="ultimate")
    .join(
        latest.predict_ultimate().select("origin", bornhuetter_ferguson="ultimate"),
        on="origin",
        how="left",
    )
)
print(
    candidates.with_columns(
        selected=pl.coalesce("bornhuetter_ferguson", "chain_ladder")
    ).tail(4)
)
```

## Compute the prior from premium and loss ratio

`LossRatio` multiplies an exposure column of `X` with a loss ratio. The loss
ratio is a number, or a frame with the columns `origin` and `loss_ratio`.

```python exec="1" source="above" result="text" session="bf"
by_premium = rs.BornhuetterFerguson(
    rs.ChainLadder(), prior=rs.LossRatio(0.75, exposure="premium")
).fit(X, y)
print(by_premium.prior_.tail(3))
```

The exposure belongs to the whole origin period, so it has the same value in all
of its rows. This also holds for a valuation during the year: with annual origin
periods and quarterly development, the pattern leads to the ultimate of the full
year, and the premium has to be the one of the full year, not the part earned so
far.

## Estimate the loss ratio: Cape Cod

`CapeCod` estimates the loss ratio from the triangle: the latest claims of all
origin periods divided by the premium that is used up according to the pattern.

```python exec="1" source="above" result="text" session="bf"
cape_cod = rs.BornhuetterFerguson(
    rs.ChainLadder(), prior=rs.CapeCod(exposure="premium")
)
cape_cod.fit(X, y)
print(cape_cod.prior_.tail(3))
```

With `decay` below 1, every origin period gets its own loss ratio, for which
the neighbouring origin periods count most. A decay of 0 uses only the origin
period itself, which gives chain ladder. Cape Cod assumes comparable premiums:
bring them to the same rate level first if the rates have changed.

## Iterate: Benktander

`n_iter=2` applies the method a second time, with the first result as prior.
This is the method of Benktander and Hovinen. For a share developed below 1,
it lies between Bornhuetter-Ferguson and chain ladder.

```python exec="1" source="above" result="text" session="bf"
models = {
    "chain_ladder": bf.estimator_,
    "benktander": rs.BornhuetterFerguson(rs.ChainLadder(), prior=prior, n_iter=2).fit(
        X, y
    ),
    "bornhuetter_ferguson": bf,
    "cape_cod": cape_cod,
}
print(
    pl.concat(
        model.predict_ultimate().select("origin", "reserve", method=pl.lit(name))
        for name, model in models.items()
    )
    .pivot("method", index="origin", values="reserve")
    .tail(4)
)
```

These are the reserves of Tables 2.4, 4.1 and 4.3 of Wüthrich and Merz (2008).

## Select a model by backtesting

`DiagonalSplit` and `make_scorer` work as for `ChainLadder`, see
[select a model by backtesting](model_selection.md). The parameters of the wrapped
estimator and of the prior are reached with two underscores, e.g.
`estimator__last_n` and `prior__decay`.

Two things differ from chain ladder:

- **A backtest needs a prior for every origin period that it tests.** A prior
  for the latest origin periods only gives no score. `LossRatio`, `CapeCod` or
  a frame for all origin periods work.
- **A backtest truncates the triangle,** so its pattern ends at an earlier lag.
  A loss ratio of Cape Cod is estimated with the same pattern and fits to it. A
  given prior does not: it stays the ultimate of the full development.
