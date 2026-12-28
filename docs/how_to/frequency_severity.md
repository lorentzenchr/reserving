# Combine claim numbers and average claim sizes

```python exec="1" session="frequency"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

A frequency-severity approach combines two models. One way that needs nothing but
`ChainLadder`: develop the claim numbers, develop the average claim size, and
multiply the two ultimates. For the average claim size, the natural weight of a
link ratio is the claim number, not the previous average: `alpha=0` switches the
volume weighting off, and `sample_weight` supplies the claim numbers.

The data sets have no claim numbers, so this example invents some.

```python exec="1" source="above" result="text" session="frequency"
import numpy as np
import polars as pl
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
X = df.select("origin", "dev")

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
