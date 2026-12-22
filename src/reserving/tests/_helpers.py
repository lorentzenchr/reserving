"""Helpers shared by the tests."""

from collections.abc import Sequence

import numpy as np
import polars as pl


def random_triangle(
    rng: np.random.Generator,
    n_origins: int = 6,
    *,
    first_origin: int = 1,
    first_dev: int = 1,
) -> pl.DataFrame:
    """Random square run-off triangle in long format.

    The cumulative claims in column `claims` are positive and increasing in the
    development lag. Origin period i has n_origins - i cells, i = 0, 1, ...
    """
    rows = []
    for i in range(n_origins):
        cumulative = 0.0
        for j in range(n_origins - i):
            cumulative += rng.uniform(50, 150) * 0.6**j
            rows.append((first_origin + i, first_dev + j, cumulative))
    return pl.DataFrame(
        rows,
        schema={"origin": pl.Int64, "dev": pl.Int64, "claims": pl.Float64},
        orient="row",
    )


def stack(**triangles: pl.DataFrame) -> pl.DataFrame:
    """Stack triangles as groups of one frame, identified by the column `lob`."""
    return pl.concat(
        [
            df.select(pl.lit(name).alias("lob"), pl.all())
            for name, df in triangles.items()
        ]
    )


def to_array(df: pl.DataFrame, value: str = "claims") -> np.ndarray:
    """Triangle as dense array of shape (origins, lags), NaN for missing cells."""
    wide = df.sort("origin", "dev").pivot(on="dev", index="origin", values=value)
    return wide.drop("origin").to_numpy().astype(np.float64)


def assert_rounds_to(actual: Sequence[float], printed: Sequence[str]) -> None:
    """Check that values agree with numbers as they are printed in a paper.

    The number of decimals is taken from the printed text, e.g. "27.0" has one.
    """
    rounded = []
    for value, text in zip(actual, printed, strict=True):
        decimals = len(text.partition(".")[2])
        rounded.append(f"{value:.{decimals}f}")
    assert rounded == list(printed)


def mack_1993(triangle: np.ndarray) -> dict:
    """Chain ladder with standard errors by the closed formulas of Mack (1993).

    This is an independent implementation for tests: plain loops over a square
    array, following the paper line by line. It covers alpha = 1 and no weights.

    Parameters
    ----------
    triangle : ndarray of shape (n, n)
        Cumulative claims, NaN below the latest diagonal.

    Returns
    -------
    dict
        f, sigma: arrays of shape (n - 1,);
        full: completed triangle;
        se: standard error of the ultimate per origin, Theorem 3;
        total_se: standard error of the sum of the ultimates, the Corollary.
    """
    n = triangle.shape[0]
    f = np.empty(n - 1)
    sigma2 = np.empty(n - 1)
    volume = np.empty(n - 1)
    for k in range(n - 1):
        rows = n - 1 - k
        c0, c1 = triangle[:rows, k], triangle[:rows, k + 1]
        volume[k] = c0.sum()
        f[k] = c1.sum() / volume[k]
        if rows > 1:
            sigma2[k] = (c0 * (c1 / c0 - f[k]) ** 2).sum() / (rows - 1)
        elif sigma2[k - 2] == 0:
            sigma2[k] = 0.0
        else:
            sigma2[k] = min(
                sigma2[k - 1] ** 2 / sigma2[k - 2], sigma2[k - 2], sigma2[k - 1]
            )

    full = triangle.copy()
    for i in range(1, n):
        for k in range(n - i, n):
            full[i, k] = full[i, k - 1] * f[k - 1]

    ultimate = full[:, -1]
    mse = np.zeros(n)
    total_mse = 0.0
    for i in range(1, n):
        lags = range(n - 1 - i, n - 1)
        mse[i] = ultimate[i] ** 2 * sum(
            sigma2[k] / f[k] ** 2 * (1 / full[i, k] + 1 / volume[k]) for k in lags
        )
        covariance = sum(2 * sigma2[k] / f[k] ** 2 / volume[k] for k in lags)
        total_mse += mse[i] + ultimate[i] * ultimate[i + 1 :].sum() * covariance
    return {
        "f": f,
        "sigma": np.sqrt(sigma2),
        "full": full,
        "se": np.sqrt(mse),
        "total_se": np.sqrt(total_mse),
    }


def manual_fit(
    triangle: np.ndarray, alpha: float, weights: np.ndarray | None = None
) -> dict:
    """Factor, volume, number of links and sigma per lag, computed by hand.

    Element k of each result belongs to the link from column k to column k + 1.
    `weights[i, k + 1]` is the weight of the link of row i into column k + 1.
    """
    result: dict[str, list[float]] = {"f": [], "volume": [], "n_links": [], "sigma": []}
    for k in range(triangle.shape[1] - 1):
        c0, c1 = triangle[:, k], triangle[:, k + 1]
        w = np.ones_like(c0) if weights is None else weights[:, k + 1]
        used = np.isfinite(c0) & np.isfinite(c1) & (w > 0)
        n_links = int(used.sum())
        volume = w[used] * c0[used] ** alpha
        ratio = c1[used] / c0[used]
        f = (volume * ratio).sum() / volume.sum() if n_links > 0 else np.nan
        sigma = (
            np.sqrt((volume * (ratio - f) ** 2).sum() / (n_links - 1))
            if n_links > 1
            else np.nan
        )
        result["f"].append(f)
        result["volume"].append(volume.sum())
        result["n_links"].append(n_links)
        result["sigma"].append(sigma)
    return result
