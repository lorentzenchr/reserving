# Smooth the factors and add a tail

Two optional steps follow the estimation of the factors: a smoother replaces
noisy factors by a regular pattern, and a tail adds the development beyond the
last observed lag.

```python exec="1" session="smoothing"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" session="smoothing"
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
X, y = df.select("origin", "dev"), df["claims"]
```

## Smooth the factors

Late development factors rest on few link ratios and are noisy. A smoother
replaces the estimated factors by a regular pattern. `WhittakerHenderson`
assumes no functional form, so it also follows factors that drop below 1. It
weights every factor with its volume, and `lamb` sets the amount of smoothing.

```python exec="1" source="above" result="text" session="smoothing"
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

    [What smoothing can and cannot do](../explanation/smoothing.md) has the
    evidence.

`lamb="reml"` chooses the amount of smoothing from the data, and `smoothing_`
tells which value it chose. This needs a long sequence of factors, about 20 or
more. A small triangle has too few: REML then mostly chooses no smoothing at
all, as here, or smooths a real feature of the pattern away.

```python exec="1" source="above" result="text" session="smoothing"
chosen = rs.ChainLadder(smoother=rs.WhittakerHenderson(lamb="reml")).fit(X, y)
print(f"lamb = {chosen.smoothing_['lamb'].item():.1e}")
```

!!! warning "Check what a smoother does"

    Compare `f_raw` and `f` and the reserves with and without smoothing. A
    large `lamb` can push late factors below 1, and smoothing the first factors
    can change the youngest origin periods a lot.


## Add a tail factor

The second triangle of Mack (1993) is not fully developed after 9 years. Mack
(1999) adds a tail factor of 1.05 and sets its uncertainty by judgement.

```python exec="1" source="above" result="text" session="smoothing"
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

```python exec="1" source="above" result="text" session="smoothing"
print(with_tail.predict_ultimate(return_std=True).head(3))
```

```python exec="1" source="above" result="text" session="smoothing"
print(with_tail.predict_ultimate(total=True, return_std=True))
```

These are the numbers of Table 2 of Mack (1999). Without `se` and `sigma`, the
predictions are the same, but standard errors are refused, since there is no data
to estimate the uncertainty of a tail.

A tail factor can also be extrapolated from the factors by a curve:
`rs.Tail(rs.ExponentialDecay(start_dev=4))`.
