"""Engine of study 2: chain ladder on arrays, smoothers and selection rules.

A module, not a script. validate2.py checks it against the package and scipy.

Conventions as in the package: alpha = 1; a triangle is an array (origins, lags)
with NaN for unobserved cells; the factor with index t develops column t to
column t + 1 (lag t + 1 to lag t + 2). Arrays of factors have length J - 1.

Contents:

- ``raw_factors``, ``stabilised_sigma2``: factors with Mack's sigma and se.
- ``Lin``: a penalised least-squares smoother through its eigen-decomposition,
  which gives the fit for a whole grid of lamb at once, and the criteria GCV,
  leave-one-out, Cp and REML. ``Family`` applies it to the factors from a
  start on, described by a dict with the keys skip (leading factors left as
  estimated), scale (f, logf), w (vol, none, se_raw, se_stab, se_true) and pen
  (o2, o3, loglag, sqrtlag, loglag8, exp, rel).
- ``reml_scipy``: scipy's whittaker_henderson with REML, as the package uses it.
- ``link_cv``, ``diag_cv``: cross-validation over origins and on diagonals.
- Smoothers without a penalty to choose: isotonic, unimodal, convex, pooling
  by the number of links, parametric curves.
- ``context``, ``evaluate``: the losses of a set of factor vectors.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import isotonic_regression, nnls
from scipy.signal import whittaker_henderson

GRID = 10.0 ** np.arange(-4, 6.01, 0.5)  # evaluation grid of lamb, 21 values
SEL = 10.0 ** np.arange(-4, 6.01, 0.25)  # grid of the selection rules, 41 values
EDFS = (3, 4, 6, 8, 12, 16, 24, 32)


# ----------------------------------------------------------------------------
# raw chain ladder
# ----------------------------------------------------------------------------
def raw_factors(tri: np.ndarray) -> dict[str, np.ndarray]:
    """Volume-weighted factors with Mack's sigma and se (as in study 1)."""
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
        se2 = sigma2 / volume
    return {"f": f, "volume": volume, "sigma2": sigma2, "se2": se2, "n": n}


def stabilised_sigma2(raw: dict, first: int) -> np.ndarray:
    """Log-linear fit of sigma^2 over the lag (lags with at least 3 links)."""
    s2, n = raw["sigma2"], raw["n"]
    t = np.arange(len(s2))
    ok = (t >= first) & (n >= 3) & np.isfinite(s2) & (s2 > 0)
    if ok.sum() < 3:
        return np.where(np.isfinite(s2) & (s2 > 0), s2, np.nanmax(s2))
    b, a = np.polyfit(t[ok], np.log(s2[ok]), 1)
    return np.exp(a + b * t)


# ----------------------------------------------------------------------------
# penalties
# ----------------------------------------------------------------------------
def pen_diff(n: int, order: int) -> np.ndarray:
    D = np.diff(np.eye(n), order, axis=0)
    return D.T @ D


def _same_trace(P: np.ndarray) -> np.ndarray:
    return P * (np.trace(pen_diff(len(P), 2)) / np.trace(P))


def pen_axis(u: np.ndarray) -> np.ndarray:
    """Integral of the squared second derivative with respect to the axis u."""
    n = len(u)
    D = np.zeros((n - 2, n))
    for j in range(1, n - 1):
        hl, hr = u[j] - u[j - 1], u[j + 1] - u[j]
        c = 2.0 / (hl + hr)
        row = np.array([c / hl, -c * (1 / hl + 1 / hr), c / hr])
        D[j - 1, j - 1 : j + 2] = row * np.sqrt((hl + hr) / 2)
    return _same_trace(D.T @ D)


def pen_exp(n: int, rho: float) -> np.ndarray:
    """Null space: constant + a * rho^t, i.e. the operator (E - 1)(E - rho)."""
    D = np.zeros((n - 2, n))
    for j in range(n - 2):
        D[j, j : j + 3] = [rho, -(1 + rho), 1.0]
    return _same_trace(D.T @ D)


def pen_rel(s: np.ndarray) -> np.ndarray:
    """Second differences of x / s."""
    D = np.diff(np.eye(len(s)), 2, axis=0) / s[None, :]
    return _same_trace(D.T @ D)


def exp_fit(f: np.ndarray, t: np.ndarray) -> tuple[float, float] | None:
    """OLS of log(f - 1) on t for f > 1 (as the package's ExponentialDecay)."""
    ok = np.isfinite(f) & (f > 1 + 1e-9)
    if ok.sum() < 3:
        return None
    b, a = np.polyfit(t[ok], np.log(f[ok] - 1.0), 1)
    return float(a), float(b)


# ----------------------------------------------------------------------------
# linear smoothers: argmin sum w (y - x)^2 + lamb x'Px, all lamb at once
# ----------------------------------------------------------------------------
class Lin:
    def __init__(self, y: np.ndarray, w: np.ndarray, P: np.ndarray):
        self.n = len(y)
        self.y = y
        self.w = w * (self.n / w.sum())  # mean weight 1, as in the package
        self.sw = np.sqrt(self.w)
        s, U = eigh(P / np.outer(self.sw, self.sw))
        self.s = np.clip(s, 0.0, None)
        self.s[self.s < 1e-10 * self.s.max()] = 0.0
        self.U = U
        self.c = U.T @ (self.sw * y)

    def shrink(self, lambs) -> np.ndarray:
        return 1.0 / (1.0 + np.outer(np.atleast_1d(lambs), self.s))

    def fit(self, lambs) -> np.ndarray:
        return ((self.shrink(lambs) * self.c) @ self.U.T) / self.sw

    def hat_diag(self, lambs) -> np.ndarray:
        return self.shrink(lambs) @ (self.U**2).T

    def edf(self, lambs) -> np.ndarray:
        return self.shrink(lambs).sum(axis=1)

    def lamb_for_edf(self, edf: float) -> float:
        lo, hi = -12.0, 14.0
        if edf >= self.n or edf <= (self.s == 0).sum():
            return np.nan
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.edf(10.0**mid)[0] > edf:
                lo = mid
            else:
                hi = mid
        return 10.0 ** (0.5 * (lo + hi))

    # --- selection criteria on the grid SEL; each returns the chosen lamb ---
    def rss(self, X) -> np.ndarray:
        return (self.w * (self.y - X) ** 2).sum(axis=1)

    def gcv(self, lambs=SEL):
        X = self.fit(lambs)
        crit = self.n * self.rss(X) / (self.n - self.edf(lambs)) ** 2
        return lambs[np.nanargmin(crit)]

    def loo(self, lambs=SEL):
        X, h = self.fit(lambs), self.hat_diag(lambs)
        crit = (self.w * ((self.y - X) / (1 - h)) ** 2).sum(axis=1)
        return lambs[np.nanargmin(crit)]

    def cp(self, var_y: np.ndarray, lambs=SEL):
        """Unbiased risk estimate with known variances of y."""
        X, h = self.fit(lambs), self.hat_diag(lambs)
        crit = self.rss(X) + 2 * (self.w * var_y * h).sum(axis=1)
        return lambs[np.nanargmin(crit)]

    def reml(self):
        """REML of the mixed model behind the penalty, lamb in [1e-8, 1e8]."""
        pos = self.s > 0
        s, c2 = self.s[pos], self.c[pos] ** 2
        m = pos.sum()
        ll = np.linspace(-8, 8, 129)
        lam = 10.0 ** ll[:, None]
        sig2 = (c2 * lam * s / (1 + lam * s)).sum(axis=1) / m
        crit = m * np.log(sig2) + np.log1p(1 / (lam * s)).sum(axis=1)
        return float(10.0 ** ll[np.nanargmin(crit)])


class Family:
    """A linear smoother applied to the factors from index `first` on."""

    def __init__(self, raw: dict, spec: dict, extra: dict | None = None):
        f, vol = raw["f"], raw["volume"]
        self.ok = False
        self.f = f
        finite = np.isfinite(f)
        if not finite.any():
            return
        first, last = spec["skip"], int(np.flatnonzero(finite)[-1])
        n = last + 1 - first
        if n < 6 or not finite[first : last + 1].all():
            return
        part = slice(first, last + 1)
        self.part, self.first, self.last = part, first, last
        t = np.arange(len(f))[part].astype(float)
        fp = f[part]
        self.scale = spec.get("scale", "f")
        if self.scale == "logf":
            if not (fp > 0).all():
                return
            y = np.log(fp)
        else:
            y = fp
        wk = spec.get("w", "vol")
        if wk == "vol":
            w = vol[part].astype(float)
        elif wk == "none":
            w = np.ones(n)
        else:
            if wk == "se_raw":
                s2 = raw["sigma2"][part]
            elif wk == "se_stab":
                s2 = stabilised_sigma2(raw, first)[part]
            elif wk == "se_true":
                s2 = extra["sigma2_true"][part]
            else:
                raise ValueError(wk)
            with np.errstate(invalid="ignore", divide="ignore"):
                w = vol[part] / s2
            good = np.isfinite(w) & (w > 0)
            if not good.any():
                return
            w = np.where(good, w, w[good].max())
        pk = spec.get("pen", "o2")
        if pk == "o2":
            P = pen_diff(n, 2)
        elif pk == "o3":
            P = pen_diff(n, 3)
        elif pk == "loglag":
            P = pen_axis(np.log(t + 2.0))  # lag the factor develops to
        elif pk == "sqrtlag":
            P = pen_axis(np.sqrt(t + 2.0))
        elif pk == "loglag8":
            P = pen_axis(np.log(t + 10.0))
        elif pk in ("exp", "rel"):
            ab = exp_fit(fp, t)
            if pk == "exp":
                rho = 1.0 if ab is None else float(np.clip(np.exp(ab[1]), 0.5, 1.0))
                P = pen_exp(n, rho)
            else:
                s = (
                    np.full(n, 0.002)
                    if ab is None
                    else np.maximum(np.exp(ab[0] + ab[1] * t), 0.002)
                )
                P = pen_rel(s)
        else:
            raise ValueError(pk)
        self.lin = Lin(y, w, P)
        self.var_scale = 1.0 / fp**2 if self.scale == "logf" else np.ones(n)
        self.ok = True

    def full(self, X: np.ndarray) -> np.ndarray:
        """Smoothed values (m, n) -> complete factor vectors (m, J - 1)."""
        X = np.atleast_2d(X)
        out = np.repeat(self.f[None, :], len(X), axis=0)
        out[:, self.part] = np.exp(X) if self.scale == "logf" else X
        return out

    def at(self, lambs) -> np.ndarray:
        return self.full(self.lin.fit(lambs))


def name_of(spec: dict) -> str:
    return f"{spec.get('scale', 'f')}|{spec.get('w', 'vol')}|{spec.get('pen', 'o2')}|s{spec['skip']}"


def reml_scipy(raw: dict, skip: int) -> tuple[np.ndarray, float]:
    """What the package does today: WH on f, volume weights, REML of scipy."""
    f, vol = raw["f"], raw["volume"]
    out = f.copy()
    finite = np.isfinite(f)
    last = int(np.flatnonzero(finite)[-1])
    part = slice(skip, last + 1)
    w = vol[part] * ((last + 1 - skip) / vol[part].sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = whittaker_henderson(f[part], lamb="reml", order=2, weights=w)
    if np.all(np.isfinite(res.x)):
        out[part] = res.x
        return out, float(res.lamb)
    return out, np.nan


# ----------------------------------------------------------------------------
# cross-validation
# ----------------------------------------------------------------------------
def link_cv(
    tri: np.ndarray,
    spec: dict,
    extra: dict | None,
    n_folds: int = 5,
    norm_sigma2: np.ndarray | None = None,
) -> tuple[float, float]:
    """Leave origins out: re-estimate, smooth, predict the held-out links.

    Loss: sum over held-out links of (C_next - x C_prev)^2 / C_prev; for the
    second returned value divided by sigma_t^2 of the lag (norm_sigma2).
    Returns the lamb chosen without and with this normalisation.
    """
    n_o = tri.shape[0]
    loss = np.zeros(len(SEL))
    loss_n = np.zeros(len(SEL))
    for k in range(n_folds):
        held = np.arange(n_o) % n_folds == k
        train = tri.copy()
        train[held] = np.nan
        fam = Family(raw_factors(train), spec, extra)
        if not fam.ok:
            return np.nan, np.nan
        X = fam.lin.fit(SEL)
        if fam.scale == "logf":
            X = np.exp(X)
        prev = tri[held][:, :-1][:, fam.part]
        nxt = tri[held][:, 1:][:, fam.part]
        link = np.isfinite(prev) & np.isfinite(nxt)
        p = np.where(link, prev, 0.0)
        nx = np.where(link, nxt, 0.0)
        A = np.where(link, nx**2 / np.where(link, prev, 1.0), 0.0).sum(axis=0)
        B, V = nx.sum(axis=0), p.sum(axis=0)
        per_lag = A[None, :] - 2 * X * B[None, :] + X**2 * V[None, :]
        loss += per_lag.sum(axis=1)
        if norm_sigma2 is not None:
            loss_n += (per_lag / norm_sigma2[fam.part][None, :]).sum(axis=1)
    lam = float(SEL[np.nanargmin(loss)])
    return lam, (
        float(SEL[np.nanargmin(loss_n)]) if norm_sigma2 is not None else np.nan
    )


def latest_index(tri: np.ndarray) -> np.ndarray:
    """Column index of the latest observed cell per origin (-1 if none)."""
    fin = np.isfinite(tri)
    return np.where(
        fin.any(axis=1), tri.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1), -1
    )


def cut_back(tri: np.ndarray, n_lags: int) -> np.ndarray:
    """Triangle as it was n_lags development periods ago."""
    li = latest_index(tri)
    out = tri.copy()
    cols = np.arange(tri.shape[1])
    out[cols[None, :] > (li - n_lags)[:, None]] = np.nan
    return out


def diag_cv(
    tri: np.ndarray, spec: dict, extra: dict | None, per: int, n_splits: int = 3
) -> float:
    """Hold out the latest diagonals as DiagonalSplit does, gamma deviance."""
    loss = np.zeros(len(SEL))
    n_used = 0
    J = tri.shape[1]
    for s in range(1, n_splits + 1):
        train = cut_back(tri, per * s)
        raw = raw_factors(train)
        fam = Family(raw, spec, extra)
        if not fam.ok:
            continue
        F = np.clip(fam.at(SEL), 1e-6, None)  # NaN beyond the last factor
        L = np.concatenate(
            [np.zeros((len(SEL), 1)), np.cumsum(np.log(F), axis=1)], axis=1
        )
        li = latest_index(train)
        for i in np.flatnonzero(li >= 0):
            for h in range(1, per + 1):
                c = li[i] + h
                if c >= J or not np.isfinite(tri[i, c]):
                    continue
                mu = tri[i, li[i]] * np.exp(L[:, c] - L[:, li[i]])
                if not np.isfinite(mu[0]):
                    continue
                y = tri[i, c]
                loss += 2 * ((y - mu) / mu - np.log(y / mu))
                n_used += 1
    if n_used == 0 or not np.isfinite(loss).any():
        return np.nan
    return float(SEL[np.nanargmin(loss)])


# ----------------------------------------------------------------------------
# smoothers without (continuous) tuning parameter
# ----------------------------------------------------------------------------
def _part(raw: dict, skip: int):
    f = raw["f"]
    last = int(np.flatnonzero(np.isfinite(f))[-1])
    return slice(skip, last + 1)


def smooth_isotonic(raw: dict, skip: int) -> np.ndarray:
    out = raw["f"].copy()
    part = _part(raw, skip)
    out[part] = isotonic_regression(
        raw["f"][part], weights=raw["volume"][part], increasing=False
    ).x
    return out


def unimodal(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares fit that decreases and then increases."""
    n = len(y)
    best, best_x = np.inf, None
    for m in range(n + 1):
        x = np.empty(n)
        if m > 0:
            x[:m] = isotonic_regression(y[:m], weights=w[:m], increasing=False).x
        if m < n:
            x[m:] = isotonic_regression(y[m:], weights=w[m:], increasing=True).x
        sse = (w * (y - x) ** 2).sum()
        if sse < best - 1e-15 * (abs(best) if np.isfinite(best) else 1.0):
            best, best_x = sse, x
    return best_x


def smooth_unimodal(raw: dict, skip: int) -> np.ndarray:
    out = raw["f"].copy()
    part = _part(raw, skip)
    out[part] = unimodal(raw["f"][part], raw["volume"][part].astype(float))
    return out


def convex_fit(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares fit with non-negative second differences."""
    n = len(y)
    t = np.linspace(0.0, 1.0, n)
    hinge = np.maximum(t[:, None] - t[None, 1:-1], 0.0)
    A = np.column_stack([np.ones(n), -np.ones(n), t, -t, hinge])
    sw = np.sqrt(w * n / w.sum())
    scale = np.abs(y).max()
    coef, _ = nnls(A * sw[:, None], sw * y / scale, maxiter=20 * A.shape[1])
    return scale * (A @ coef)


def smooth_convex(raw: dict, skip: int) -> np.ndarray:
    out = raw["f"].copy()
    part = _part(raw, skip)
    try:
        out[part] = convex_fit(raw["f"][part], raw["volume"][part].astype(float))
    except RuntimeError:
        out[:] = np.nan
    return out


def smooth_pool(raw: dict, skip: int, m: int, local_linear: bool = False) -> np.ndarray:
    """Pool neighbouring lags until at least m links are used.

    The window is symmetric and clipped at the ends of the smoothed range. With
    local_linear, a weighted line is fitted in the window instead of the mean
    (weights: volume), which removes the bias of a slope at the ends.
    """
    out = raw["f"].copy()
    part = _part(raw, skip)
    f, S, n = (
        raw["f"][part],
        raw["volume"][part].astype(float),
        raw["n"][part].astype(float),
    )
    k = len(f)
    idx = np.arange(k)
    t = idx - idx.mean()

    def cs(a):
        return np.concatenate([[0.0], np.cumsum(a)])

    cn = cs(n)
    lo, hi = idx.copy(), idx.copy()
    done = n >= m
    for h in range(1, k):
        if done.all():
            break
        lo_h, hi_h = np.maximum(idx - h, 0), np.minimum(idx + h, k - 1)
        lo, hi = np.where(done, lo, lo_h), np.where(done, hi, hi_h)
        done = done | ((cn[hi + 1] - cn[lo]) >= m)

    def win(a):
        c = cs(a)
        return c[hi + 1] - c[lo]

    s0, sf = win(S), win(S * f)
    x = sf / s0
    if local_linear:
        s1, s2, sft = win(S * t), win(S * t * t), win(S * f * t)
        den = s0 * s2 - s1**2
        with np.errstate(invalid="ignore", divide="ignore"):
            slope = (s0 * sft - s1 * sf) / den
            line = (sf - slope * s1) / s0 + slope * t
        use = (hi > lo) & (den > 1e-12 * s0 * s2)
        x = np.where(use, line, x)
    out[part] = x
    return out


def smooth_curve(raw: dict, skip: int, kind: str) -> np.ndarray:
    """Parametric curve for f - 1 from the first smoothed lag on (f > 1 only)."""
    out = raw["f"].copy()
    part = _part(raw, skip)
    f = raw["f"][part]
    t = np.arange(len(raw["f"]))[part] + 2.0
    z = t if kind == "exp" else np.log(t)
    ab = exp_fit(f, z)
    if ab is None:
        return out
    out[part] = 1.0 + np.exp(ab[0] + ab[1] * z)
    return out


# ----------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------
METRICS = (
    "e_tot",
    "e_real",
    "msre_origin",
    "msre_young",
    "msre_old",
    "e_cf1",
    "mse_cfq",
    "mse_logf",
    "mse_logf_tail",
    "e_logcdf_tail",
    "mse_logf_mid",
    "balance",
    "n_signerr",
    "n_turns",
    "z_real",
    "cover2",
)
MI = {m: i for i, m in enumerate(METRICS)}


def context(tri, full_last, u_true, logf_true, cf_q_true, raw, per) -> dict:
    """Everything of a replicate that the evaluation needs."""
    li = latest_index(tri)
    n_o = tri.shape[0]
    return {
        "li": li,
        "latest": tri[np.arange(n_o), li],
        "u_true": u_true,
        "u_real": full_last,
        "logf_true": logf_true,
        "cf_q_true": cf_q_true,
        "raw": raw,
        "per": per,
        "open": li < tri.shape[1] - 1,
        "tail": raw["n"] <= 3,
        "J": tri.shape[1],
    }


# Unstable variants (precision weights from raw standard errors) give factors
# whose ultimates overflow. Their losses are inf, which is the right answer.
@np.errstate(over="ignore")
def evaluate(F: np.ndarray, c: dict, with_std: bool = False) -> np.ndarray:
    F = np.atleast_2d(F)
    m, K = F.shape
    out = np.full((m, len(METRICS)), np.nan)
    bad = ~np.isfinite(F).all(axis=1)
    F = np.clip(np.where(np.isfinite(F), F, 1.0), 1e-6, None)
    logF = np.log(F)
    L = np.concatenate([np.zeros((m, 1)), np.cumsum(logF, axis=1)], axis=1)
    li, latest, J, per = c["li"], c["latest"], c["J"], c["per"]
    U = latest * np.exp(L[:, -1:] - L[:, li])
    ut = c["u_true"]
    tot = ut.sum()
    out[:, 0] = (U.sum(axis=1) - tot) / tot
    out[:, 1] = (U.sum(axis=1) - c["u_real"].sum()) / tot
    rel2 = ((U - ut) / ut) ** 2
    opn = np.flatnonzero(c["open"])  # ordered from old to young
    out[:, 2] = rel2[:, opn].mean(axis=1)
    out[:, 3] = rel2[:, opn[-3:]].mean(axis=1)
    out[:, 4] = rel2[:, opn[: max(len(opn) // 3, 1)]].mean(axis=1)
    # cash flow of the next `per` lags, in total and per lag
    prev = np.broadcast_to(latest, U.shape)
    cfq = np.zeros((m, per))
    for h in range(1, per + 1):
        ch = np.minimum(li + h, J - 1)
        cur = latest * np.exp(L[:, ch] - L[:, li])
        cfq[:, h - 1] = (cur - prev).sum(axis=1)
        prev = cur
    out[:, 5] = (cfq.sum(axis=1) - c["cf_q_true"].sum()) / tot
    out[:, 6] = (((cfq - c["cf_q_true"]) / tot) ** 2).mean(axis=1)
    d2 = (logF - c["logf_true"]) ** 2
    out[:, 7] = d2.mean(axis=1)
    tail = c["tail"]
    out[:, 8] = d2[:, tail].mean(axis=1)
    out[:, 9] = (logF - c["logf_true"])[:, tail].sum(axis=1)
    mid = ~tail
    mid[:3] = False
    out[:, 10] = d2[:, mid].mean(axis=1)
    raw = c["raw"]
    out[:, 11] = ((F - raw["f"]) * raw["volume"]).sum(axis=1) / (
        raw["f"] * raw["volume"]
    ).sum()
    out[:, 12] = ((logF[:, 3:] * c["logf_true"][3:]) < 0).sum(axis=1)
    d = np.diff(F[:, 3:], axis=1)
    out[:, 13] = ((d[:, 1:] * d[:, :-1]) < 0).sum(axis=1)
    if with_std:
        s2 = np.where(np.isfinite(raw["sigma2"]), raw["sigma2"], 0.0)
        se2 = s2 / raw["volume"]
        t = np.arange(K)
        var = np.zeros(m)
        cum_u = np.zeros((m, K))  # sum of U_i over the origins that use factor t
        for i in opn:
            use = t >= li[i]
            c_hat = latest[i] * np.exp(L[:, :K] - L[:, li[i] : li[i] + 1])
            var += U[:, i] ** 2 * (np.where(use, s2 / (F**2 * c_hat), 0.0)).sum(axis=1)
            cum_u += np.where(use, U[:, i : i + 1], 0.0)
        var += ((se2 / F**2) * cum_u**2).sum(axis=1)
        z = (c["u_real"].sum() - U.sum(axis=1)) / np.sqrt(var)
        out[:, 14] = z
        out[:, 15] = np.abs(z) < 2
    out[bad] = np.nan
    return out
