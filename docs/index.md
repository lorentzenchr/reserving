# reserving

Claims reserving for non-life insurance in Python: chain ladder with the standard
errors of Mack, built on [polars](https://pola.rs) and
[scikit-learn](https://scikit-learn.org).

- **Triangles are long polars frames** with one row per cell. There is no triangle
  class to learn, and many triangles are just more rows.
- **Estimators follow scikit-learn.** `ChainLadder` has `fit` and `predict`, can be
  cloned and tuned with `GridSearchCV`, and is configured by parameters only.
- **Every step is visible.** The fitted model shows each development factor as
  estimated, as smoothed and as finally used, with the reason for the difference.
- **Results are reproducible.** The tests reproduce the tables of Mack (1993, 1999)
  to the printed digits, and `MackChainLadder` of the R package ChainLadder with
  `est.sigma="Mack"` to 10 significant digits.

## Installation

```
pip install reserving
```

## A first example

```python exec="1" session="index"
import polars as pl

pl.Config.set_tbl_width_chars(100)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" result="text" session="index"
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()  # columns: origin, dev, claims
cl = rs.ChainLadder().fit(df.select("origin", "dev"), df["claims"])
print(cl.predict_ultimate(total=True, return_std=True))
```

This is the reserve of 18.7 million with a standard error of 2.4 million from
Mack (1993). The [user guide](user_guide.md) continues from here.

## Where to go next

- [User guide](user_guide.md): worked examples, from a single triangle to model
  selection.
- [API reference](api.md): all classes and functions.
- [API design](api_design.md): why the package looks the way it does, and what is
  planned.
