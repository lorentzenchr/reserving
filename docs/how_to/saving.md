# Save a fitted model

```python exec="1" session="saving"
import polars as pl

pl.Config.set_tbl_width_chars(110)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(12)
pl.Config.set_float_precision(4)
```

```python exec="1" source="above" session="saving"
import reserving as rs
from reserving.datasets import load_taylor_ashe

df = load_taylor_ashe()
cl = rs.ChainLadder().fit(df.select("origin", "dev"), df["claims"])
```

A fitted `ChainLadder` holds only polars frames and plain parameters. It can be
pickled, with the usual caveats: load a pickle only if you trust its source,
because loading can run code, and only with the same versions of the packages.
The fitted model contains the training cells, so a saved model is as
confidential as the data.

```python exec="1" source="above" result="text" session="saving"
import pickle

restored = pickle.loads(pickle.dumps(cl))
print(restored.predict_ultimate(total=True).equals(cl.predict_ultimate(total=True)))
```


A format that is safe to load and independent of the package versions is
planned, see the [design of the API](../explanation/api_design.md).
