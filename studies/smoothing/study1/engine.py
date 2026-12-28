"""Engine of study 1: raw chain ladder on arrays, and the smoothers.

A module, not a script. The simulation needs millions of fits, so the study
works on numpy arrays; ``validate_engine.py``
checks the engine against the package.

Conventions as in the package: factor f_j develops lag j-1 to lag j, alpha = 1.
Arrays of factors have one entry per lag index 1..J-1 of a triangle with J lags
(position k holds the factor into column k + 1 of the triangle array).

Variants: Whittaker-Henderson (scipy) on three scales (f, log(f - 1), log f),
with three kinds of weights (volume, none, 1 / se^2), with 0 to 3 leading
factors left as estimated ("skip"), and with lamb by REML or fixed; and the
exponential decay curve of the package.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
from scipy.signal import whittaker_henderson

SCALES = ("f", "log1", "logf")  # f, log(f - 1), log(f)
WEIGHTS = ("volume", "none", "inv_se2")
LAMBS = ("reml", 0.1, 1.0, 10.0, 100.0, 1000.0)
SKIPS = (0, 1, 2, 3)  # number of leading factors left as estimated


def variants() -> list[dict]:
    out = [{"name": "raw", "kind": "raw"}]
    for scale, weights, skip, lamb in itertools.product(SCALES, WEIGHTS, SKIPS, LAMBS):
        out.append(
            {
                "name": f"wh|{scale}|{weights}|skip{skip}|{lamb}",
                "kind": "wh",
                "scale": scale,
                "weights": weights,
                "skip": skip,
                "lamb": lamb,
            }
        )
    for skip in SKIPS:
        out.append({"name": f"expdecay|skip{skip}", "kind": "exp", "skip": skip})
    return out


def raw_factors(tri: np.ndarray) -> dict[str, np.ndarray]:
    """Volume-weighted factors with Mack's sigma and se from a triangle array.

    tri has shape (n_origins, n_lags) with NaN for cells that are not observed.
    """
    prev, nxt = tri[:, :-1], tri[:, 1:]
    link = np.isfinite(prev) & np.isfinite(nxt)
    p = np.where(link, prev, 0.0)
    n = link.sum(axis=0)
    volume = p.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(link, nxt, 0.0).sum(axis=0) / volume
        ratio = np.where(link, nxt / np.where(link, prev, 1.0), 0.0)
        ss = (p * np.where(link, ratio - f, 0.0) ** 2).sum(axis=0)
        sigma2 = np.where(n > 1, ss / np.maximum(n - 1, 1), np.nan)
    f = np.where(n > 0, f, np.nan)
    # Mack (1993) extrapolation for lags with a single link.
    for k in range(len(f)):
        if (
            n[k] == 1
            and k >= 2
            and np.isfinite(sigma2[k - 1])
            and np.isfinite(sigma2[k - 2])
        ):
            a, b = sigma2[k - 1], sigma2[k - 2]
            sigma2[k] = min(a * a / b, min(a, b)) if b > 0 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(sigma2 / volume)
    return {"f": f, "volume": volume, "sigma": np.sqrt(sigma2), "se": se, "n": n}


def smooth_wh(
    f: np.ndarray,
    volume: np.ndarray,
    se: np.ndarray,
    *,
    scale: str,
    weights: str,
    lamb,
    skip: int,
    order: int = 2,
) -> tuple[np.ndarray, float, bool]:
    """Whittaker-Henderson smoothing of the factors on a chosen scale.

    Returns the factors (raw where not smoothed), the penalty used and a flag
    that tells whether smoothing was done at all.

    Treatment of f <= 1 on the scale log(f - 1): such factors get weight 0 in
    the smoothing and keep their estimated value.
    """
    out = f.copy()
    finite = np.isfinite(f)
    if not finite.any():
        return out, np.nan, False
    first = np.flatnonzero(finite)[0] + skip
    last = np.flatnonzero(finite)[-1]
    if first > last:
        return out, np.nan, False
    part = slice(first, last + 1)
    fp, vol, sep = f[part], volume[part], se[part]
    if scale == "f":
        valid = np.isfinite(fp)
        z = fp
        scale_se = sep
    elif scale == "log1":
        valid = np.isfinite(fp) & (fp > 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.log(np.where(valid, fp - 1.0, 1.0))
            scale_se = sep / np.where(valid, fp - 1.0, 1.0)
    elif scale == "logf":
        valid = np.isfinite(fp) & (fp > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.log(np.where(valid, fp, 1.0))
            scale_se = sep / np.where(valid, fp, 1.0)
    else:
        raise ValueError(scale)
    if valid.sum() <= order:
        return out, np.nan, False
    if weights == "volume":
        w = vol.astype(float).copy()
    elif weights == "none":
        w = np.ones_like(fp)
    elif weights == "inv_se2":
        with np.errstate(invalid="ignore", divide="ignore"):
            w = 1.0 / scale_se**2
        ok = np.isfinite(w) & valid
        if not ok.any():
            w = np.ones_like(fp)
        else:
            # se = 0 or unknown: as precise as the most precise other factor.
            w = np.where(np.isfinite(w), w, w[ok].max())
    else:
        raise ValueError(weights)
    w = np.where(valid & np.isfinite(w), w, 0.0)
    if not w.sum() > 0:
        return out, np.nan, False
    w = w * (valid.sum() / w.sum())
    signal = np.where(valid, z, 0.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = whittaker_henderson(signal, lamb=lamb, order=order, weights=w)
    except Exception:  # noqa: BLE001
        return out, np.nan, False
    x = res.x
    if not np.all(np.isfinite(x[valid])):
        return out, np.nan, False
    if scale == "f":
        back = x
    elif scale == "log1":
        back = 1.0 + np.exp(x)
    else:
        back = np.exp(x)
    out[part] = np.where(valid, back, fp)
    return out, float(res.lamb), True


def smooth_exp(f: np.ndarray, *, skip: int) -> tuple[np.ndarray, bool]:
    """Exponential decay curve as in the package's ExponentialDecay smoother.

    OLS of log(f - 1) on the lag for factors > 1 from the first smoothed lag on;
    all factors from there are replaced by the curve.
    """
    out = f.copy()
    finite = np.isfinite(f)
    if not finite.any():
        return out, False
    first = np.flatnonzero(finite)[0] + skip
    idx = np.arange(len(f))
    sel = finite & (idx >= first)
    usable = sel & (f > 1)
    if usable.sum() < 2:
        return out, False
    slope, intercept = np.polyfit(idx[usable], np.log(f[usable] - 1.0), deg=1)
    out[sel] = 1.0 + np.exp(intercept + slope * idx[sel])
    return out, True


def apply_variant(
    v: dict, raw: dict[str, np.ndarray]
) -> tuple[np.ndarray, float, bool]:
    if v["kind"] == "raw":
        return raw["f"].copy(), np.nan, True
    if v["kind"] == "wh":
        return smooth_wh(
            raw["f"],
            raw["volume"],
            raw["se"],
            scale=v["scale"],
            weights=v["weights"],
            lamb=v["lamb"],
            skip=v["skip"],
        )
    f, done = smooth_exp(raw["f"], skip=v["skip"])
    return f, np.nan, done
