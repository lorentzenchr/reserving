"""True patterns and simulators: yearly origins, quarterly lags.

A line is described by the development of one accident quarter ("cohort"):
G(t) is the expected share of the ultimate at the end of t quarters after the
start of the cohort. An origin year is the sum of its four cohorts, so the
expected cumulative value of the year at lag q (quarters since the start of the
year) is M(q) = sum_{s=0..3} G(q - s) / 4. This gives the in-year effect for
free: the factors to lags 2, 3 and 4 are large because exposure is still
earned, and there is a kink after lag 4.
"""

from __future__ import annotations

import numpy as np

PER = 4


def weibull(t, theta, k):
    t = np.maximum(t, 0.0)
    return 1.0 - np.exp(-((t / theta) ** k))


def loglogistic(t, theta, k):
    t = np.maximum(t, 0.0)
    return t**k / (t**k + theta**k)


def cohort_curve(line: str, t: np.ndarray) -> np.ndarray:
    """Expected cumulative value of a cohort relative to its ultimate level."""
    t = np.asarray(t, dtype=float)
    if line == "short":  # done after about 5 years
        return weibull(t, 4.0, 1.3)
    if line in ("liab15", "seasonal"):  # paid liability, about 15 years
        return weibull(t, 14.0, 1.1)
    if line == "liab30":  # paid liability with a power-law tail, 30 years
        return loglogistic(t, 24.0, 2.2)
    reported = weibull(t, 3.0, 1.2)
    if line == "incdip":  # over-reserved after 2 years, released over 10+ years
        tau = 8.0
        bump = (np.maximum(t, 0) / tau) * np.exp(1.0 - np.maximum(t, 0) / tau)
        return reported * (1.0 + 0.25 * bump)
    if line == "inclate":  # 18 % late adverse development around year 9
        late = 1.0 / (1.0 + np.exp(-(t - 36.0) / 5.0))
        late0 = 1.0 / (1.0 + np.exp(36.0 / 5.0))
        return np.where(
            t > 0, 0.82 * reported + 0.18 * (late - late0) / (1 - late0), 0.0
        )
    raise ValueError(line)


def year_curve(line: str, n_lags: int) -> np.ndarray:
    """M(q) for q = 1..n_lags."""
    q = np.arange(1, n_lags + 1)
    return sum(cohort_curve(line, q - s) for s in range(PER)) / PER


def true_factors(line: str, n_years: int) -> np.ndarray:
    M = year_curve(line, PER * n_years)
    f = M[1:] / M[:-1]
    if line == "seasonal":
        # year-end effect: the factor to every fourth lag develops much more
        t = np.arange(len(f))  # factor t develops to lag t + 2
        lag = t + 2
        g = f - 1.0
        g = np.where(lag >= 5, np.where(lag % 4 == 0, 1.9 * g, 0.7 * g), g)
        f = 1.0 + g
    return f


def link_sd(line: str, f: np.ndarray, kappa: float) -> np.ndarray:
    """Standard deviation of a link ratio at the expected level of the lag."""
    floor = 0.004 if line.startswith("inc") else 0.001
    return kappa * np.minimum(np.abs(f - 1.0) + floor, 1.0) ** 0.75


def mack_params(line: str, n_years: int, kappa: float) -> dict:
    f = true_factors(line, n_years)
    level = 1000.0 * np.concatenate([[1.0], np.cumprod(f)])
    level = level * (4000.0 / level[-1])  # ultimate level of about 4000 per year
    sigma2 = link_sd(line, f, kappa) ** 2 * level[:-1]
    return {"f": f, "sigma2": sigma2, "level": level}


def simulate_mack(rng, par: dict, n_years: int) -> np.ndarray:
    """Full rectangle (n_years, 4 n_years) from Mack's model with gamma noise."""
    f, sigma2, level = par["f"], par["sigma2"], par["level"]
    growth = 1.03 ** np.arange(n_years)
    for _ in range(200):
        C = np.empty((n_years, len(f) + 1))
        C[:, 0] = rng.gamma(shape=1 / 0.2**2, scale=level[0] * growth * 0.2**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in range(len(f)):
                mean = f[k] * C[:, k]
                var = sigma2[k] * C[:, k]
                C[:, k + 1] = rng.gamma(shape=mean**2 / var, scale=var / mean)
        if np.all(np.isfinite(C)) and np.all(C > 1e-3 * level):
            return C
    raise RuntimeError("no valid rectangle")


def observed(full: np.ndarray, per: int = PER) -> np.ndarray:
    """Triangle at the end of the last origin year."""
    n_o, n_l = full.shape
    lag = np.arange(1, n_l + 1)
    seen = lag[None, :] <= per * (n_o - np.arange(n_o))[:, None]
    return np.where(seen, full, np.nan)


# ----------------------------------------------------------------------------
# a data-generating process that is not Mack's model
# ----------------------------------------------------------------------------
def xc_params(kind: str, n_years: int, noise: float) -> dict:
    """Cross-classified increments of accident quarters, see simulate_xc."""
    n_q = PER * n_years
    d = np.arange(0, n_q + 1)
    line = "liab15"
    G = cohort_curve(line, d.astype(float))  # paid share at the end of d quarters
    R = weibull(d.astype(float), 3.0, 1.2)  # reported share
    return {
        "kind": kind,
        "G": G,
        "R": np.maximum(R, G),
        "noise": noise,
        "n_years": n_years,
    }


def simulate_xc(rng, par: dict) -> dict:
    """Paid: independent gamma increments per accident quarter and development
    quarter with variance proportional to the mean, times a calendar-quarter
    effect shared by the whole diagonal. Incurred: paid plus case reserves
    = expected outstanding of the reported claims times an adequacy factor
    with a systematic over-reserving phase and an AR(1) error per origin year.

    Returns the full rectangle per origin year, the true conditional mean of the
    value at the last lag given the triangle, and the expected cash flow of the
    next four quarters.
    """
    n_years, G, R, noise = par["n_years"], par["G"], par["R"], par["noise"]
    n_q = PER * n_years
    n_c = n_q  # cohorts
    base = 1000.0 * 1.0075 ** np.arange(n_c)
    Ua = base * rng.gamma(shape=1 / 0.1**2, scale=0.1**2, size=n_c)
    g = np.diff(G)  # increment share of development quarter d = 0..n_q-1
    mean = Ua[:, None] * g[None, :]  # (cohort, dev quarter)
    phi = noise**2 * 1000.0  # variance = phi * mean
    cal = rng.lognormal(mean=-0.5 * 0.03**2, sigma=0.03, size=2 * n_q + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = rng.gamma(shape=mean / phi, scale=phi)
    a_idx = np.arange(n_c)[:, None]
    d_idx = np.arange(n_q)[None, :]
    X = X * cal[a_idx + d_idx]
    paid_c = np.cumsum(X, axis=1)  # cohort a, at the end of d + 1 quarters
    exp_paid_c = Ua[:, None] * G[None, 1:]
    full = np.zeros((n_years, n_q))
    exp_full = np.zeros((n_years, n_q))  # expected paid, for the truth
    case = np.zeros((n_years, n_q))
    for i in range(n_years):
        for s in range(PER):
            a = PER * i + s
            # lag q (1-based) of the year = age q - s of the cohort
            ages = np.arange(1, n_q + 1) - s  # quarters developed
            ok = ages >= 1
            full[i, ok] += paid_c[a, ages[ok] - 1]
            exp_full[i, ok] += exp_paid_c[a, ages[ok] - 1]
            case[i, ok] += Ua[a] * (R[ages[ok]] - G[ages[ok]])
    out = {}
    if par["kind"] == "inc":
        q = np.arange(1, n_q + 1)
        system = (
            0.30 * (q / 10.0) * np.exp(1.0 - q / 10.0)
        )  # over-reserving, peak at 2.5 years
        eps = np.empty((n_years, n_q))
        e = rng.normal(0, 0.05, size=n_years)
        for k in range(n_q):
            e = 0.8 * e + rng.normal(0, 0.05 * np.sqrt(1 - 0.8**2), size=n_years)
            eps[:, k] = e
        adequacy = np.exp(system[None, :] + eps)
        full_inc = full + case * adequacy
        tri = observed(full_inc)
        tri_paid = observed(full)
        end_case = case[:, -1] * np.exp(system[-1] + 0.5 * 0.05**2)
        future_paid = exp_full[:, -1] - _latest(
            np.where(np.isfinite(tri), exp_full, np.nan)
        )
        u_true = _latest(tri_paid) + future_paid + end_case
        out["full_last"] = full_inc[:, -1]
        out["tri"] = tri
        out["cf_q_true"] = None
        out["full_exp"] = exp_full + case * np.exp(system[None, :] + 0.5 * 0.05**2)
    else:
        tri = observed(full)
        latest_exp = _latest(np.where(np.isfinite(tri), exp_full, np.nan))
        u_true = _latest(tri) + exp_full[:, -1] - latest_exp
        out["full_last"] = full[:, -1]
        out["tri"] = tri
        # expected increments of the next four quarters, summed over origins
        cf = np.zeros(PER)
        for i in range(n_years):
            l = PER * (n_years - i) - 1
            for h in range(1, PER + 1):
                c = min(l + h, n_q - 1)
                cf[h - 1] += exp_full[i, c] - exp_full[i, min(l + h - 1, n_q - 1)]
        out["cf_q_true"] = cf
        out["full_exp"] = exp_full
    out["u_true"] = u_true
    out["full"] = full if par["kind"] != "inc" else full_inc
    return out


def _latest(tri: np.ndarray) -> np.ndarray:
    fin = np.isfinite(tri)
    idx = tri.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1)
    return tri[np.arange(tri.shape[0]), idx]
