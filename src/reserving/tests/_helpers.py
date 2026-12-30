"""Helpers shared by the tests."""

from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.testing import assert_allclose

# The standard error of prediction and its two parts.
STD = ["std", "std_process", "std_parameter"]


def assert_std_is_the_sum_of_its_parts(df: pl.DataFrame) -> None:
    """Check std^2 = std_process^2 + std_parameter^2 in every row of a result."""
    parts = df["std_process"] ** 2 + df["std_parameter"] ** 2
    assert_allclose(df["std"] ** 2, parts, rtol=1e-12)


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
        total_se: standard error of the sum of the ultimates, the Corollary;
        process_se, parameter_se, total_process_se, total_parameter_se: the
        parts of se and total_se that are due to process and parameter error.
        In the formulas, the terms with 1 / C_ik are the process error and
        those with 1 / sum_j C_jk the parameter error.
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
    process_mse = np.zeros(n)
    parameter_mse = np.zeros(n)
    total_mse = 0.0
    total_parameter_mse = 0.0
    for i in range(1, n):
        lags = range(n - 1 - i, n - 1)
        mse[i] = ultimate[i] ** 2 * sum(
            sigma2[k] / f[k] ** 2 * (1 / full[i, k] + 1 / volume[k]) for k in lags
        )
        process_mse[i] = ultimate[i] ** 2 * sum(
            sigma2[k] / f[k] ** 2 / full[i, k] for k in lags
        )
        parameter_mse[i] = ultimate[i] ** 2 * sum(
            sigma2[k] / f[k] ** 2 / volume[k] for k in lags
        )
        covariance = sum(2 * sigma2[k] / f[k] ** 2 / volume[k] for k in lags)
        shared = ultimate[i] * ultimate[i + 1 :].sum() * covariance
        total_mse += mse[i] + shared
        total_parameter_mse += parameter_mse[i] + shared
    return {
        "f": f,
        "sigma": np.sqrt(sigma2),
        "full": full,
        "se": np.sqrt(mse),
        "total_se": np.sqrt(total_mse),
        "process_se": np.sqrt(process_mse),
        "parameter_se": np.sqrt(parameter_mse),
        "total_process_se": np.sqrt(process_mse.sum()),
        "total_parameter_se": np.sqrt(total_parameter_mse),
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


def reference_chain_ladder(
    cells: Sequence[tuple[int, int, float, float]], alpha: float
) -> dict:
    """Chain ladder with the recursion of Mack (1999) for one triangle of any shape.

    This is an independent implementation for tests with plain loops over
    dictionaries. Origin periods may start and end at any lag, and a weight of
    zero excludes a link. Values may be zero, but not negative: a link from
    zero to zero is not used, and one from zero to another value enters the
    factor for alpha = 1 and sigma for alpha = 2. A value of None is unknown:
    the links into and out of its cell are not used, and an origin period is
    developed from its latest known value.

    Parameters
    ----------
    cells : sequence of tuples (origin, lag, value, weight)
        The cells. The weight belongs to the link into the cell. Every origin
        period needs a value that is not None.
    alpha : float
        Variance exponent.

    Returns
    -------
    dict
        factors: mapping lag -> dict with f, sigma2 (None if unknown), volume
            and n_links, for every lag with a link of positive weight that
            starts from a positive value;
        ultimate: mapping origin -> ultimate, None if a factor is missing;
        variance: mapping origin -> variance of the ultimate, None if a factor
            or a sigma is missing;
        process_variance: mapping origin -> the part of variance that is due
            to process error, None as for variance. The rest is the parameter
            error;
        total_variance: variance of the sum of all ultimates, or None;
        total_process_variance: its part that is due to process error, or None.
    """
    observed: dict[int, dict[int, tuple[float, float]]] = {}
    for origin, lag, value, weight in cells:
        observed.setdefault(origin, {})[lag] = (value, weight)
    lags = sorted({lag for _, lag, _, _ in cells})
    first, last = lags[0], lags[-1]

    factors: dict[int, dict] = {}
    for lag in range(first + 1, last + 1):
        links = [
            (row[lag - 1][0], row[lag][0], row[lag][1])
            for row in observed.values()
            if lag in row and lag - 1 in row and row[lag][1] > 0
            if row[lag][0] is not None and row[lag - 1][0] is not None
        ]
        positive = [link for link in links if link[0] > 0]
        from_zero = [
            (value, w) for previous, value, w in links if previous == 0 != value
        ]
        if not positive:
            continue
        volume = sum(w * previous**alpha for previous, _, w in positive)
        numerator = sum(
            w * previous**alpha * value / previous for previous, value, w in positive
        )
        n_sigma = len(positive)
        if alpha == 1:
            numerator += sum(w * value for value, w in from_zero)
        f = numerator / volume
        sigma2 = sum(
            w * previous**alpha * (value / previous - f) ** 2
            for previous, value, w in positive
        )
        if alpha == 2:
            sigma2 += sum(w * value**2 for value, w in from_zero)
            n_sigma += len(from_zero)
        factors[lag] = {
            "f": f,
            "sigma2": sigma2 / (n_sigma - 1) if n_sigma > 1 else None,
            "volume": volume,
            "n_links": len(positive) + (len(from_zero) if alpha in (1, 2) else 0),
            "n_sigma": n_sigma,
        }
    # Mack (1993): sigma of a lag with one link from the two lags before.
    for lag in sorted(factors):
        one, two = factors.get(lag - 1), factors.get(lag - 2)
        if factors[lag]["n_sigma"] != 1 or one is None or two is None:
            continue
        if one["sigma2"] is None or two["sigma2"] is None:
            continue
        if two["sigma2"] == 0:
            factors[lag]["sigma2"] = 0.0
        else:
            factors[lag]["sigma2"] = min(
                one["sigma2"] ** 2 / two["sigma2"], one["sigma2"], two["sigma2"]
            )

    origins = sorted(observed)
    latest = {
        origin: max(lag for lag, (v, _) in observed[origin].items() if v is not None)
        for origin in origins
    }
    mean = {origin: observed[origin][latest[origin]][0] for origin in origins}
    has_mean = dict.fromkeys(origins, True)
    has_variance = dict.fromkeys(origins, True)
    # Covariance of the predictions of every pair of origin periods. The
    # process errors are independent, the estimation error of a factor is
    # shared by all origin periods that it develops.
    covariance = {(a, b): 0.0 for a in origins for b in origins}
    process_variance = dict.fromkeys(origins, 0.0)
    for lag in range(first + 1, last + 1):
        active = [origin for origin in origins if latest[origin] < lag]
        if not active:
            continue
        factor = factors.get(lag)
        if factor is None:
            for origin in active:
                has_mean[origin] = has_variance[origin] = False
            continue
        f, sigma2 = factor["f"], factor["sigma2"]
        if sigma2 is None:
            for origin in active:
                has_variance[origin] = False
        else:
            se2 = sigma2 / factor["volume"]
            for a in active:
                process_variance[a] *= f**2
                process_variance[a] += sigma2 * mean[a] ** (2 - alpha)
                for b in active:
                    process = sigma2 * mean[a] ** (2 - alpha) if a == b else 0.0
                    covariance[a, b] = (
                        covariance[a, b] * f**2 + process + se2 * mean[a] * mean[b]
                    )
        for origin in active:
            mean[origin] *= f

    developed = [origin for origin in origins if latest[origin] < last]
    total_known = all(has_variance[origin] for origin in developed)
    return {
        "factors": factors,
        "ultimate": {o: mean[o] if has_mean[o] else None for o in origins},
        "variance": {o: covariance[o, o] if has_variance[o] else None for o in origins},
        "process_variance": {
            o: process_variance[o] if has_variance[o] else None for o in origins
        },
        "total_variance": sum(covariance.values()) if total_known else None,
        "total_process_variance": (
            sum(process_variance.values()) if total_known else None
        ),
    }
