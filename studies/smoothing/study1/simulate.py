"""Simulation of study 1: yearly lags, triangles from Mack's model.

Triangles are simulated from Mack's model (alpha = 1) with known factors:
C[i, j] | C[i, j-1] ~ Gamma with mean f_j C[i, j-1] and variance sigma_j^2 C[i, j-1].
29 scenarios: 4 true patterns (exp, power, bump, below1) x sizes J = 10, 20, 40
(J origins and J lags) x noise kappa = 0.1, 0.3, 0.6 (J = 40: 5 scenarios). For
every replicate and every variant of ``engine.variants()`` the script stores
error measures of the predicted ultimates and of the factors.

Input: none. The seed of scenario number i is SeedSequence([20261228, i]).
Output: output/sim_<scenario>.npz, to be summarised by analyse_sim.py.
Runtime: about 20 minutes with 7 processes (1000 replicates, 300 for J = 40);
--smoke: 20 replicates (8 for J = 40), about half a minute.
"""

from __future__ import annotations

import time
from multiprocessing import Pool

import engine
import numpy as np
import paths

METRICS = (
    "e_tot_true",
    "e_tot_real",
    "msre_origin",
    "e_young",
    "mse_logf",
    "e_logcdf",
    "balance",
    "lamb",
    "done",
    "n_below",
    "res_change",
    "e_res_true",
    "first_move",
)


def true_factors(pattern: str, J: int) -> np.ndarray:
    """True factors f_2..f_J. The parameters keep the total development realistic."""
    j = np.arange(2, J + 1)  # lag the factor develops to
    a, b = {10: (2.0, 0.75), 20: (1.5, 0.4), 40: (2.0, 0.3)}[J]
    base = a * np.exp(-b * (j - 2))
    if pattern == "exp":
        m = base
    elif pattern == "power":
        a2, c = {10: (2.0, 2.5), 20: (2.0, 2.0), 40: (3.0, 1.6)}[J]
        m = a2 * (j - 1.0) ** (-c)
    elif pattern == "bump":
        m = base.copy()
        # one lag develops three times as much as the curve says
        m[{10: 4, 20: 9, 40: 12}[J]] *= 3.0
    elif pattern == "below1":
        b1, d = {10: (1.2, 0.35), 20: (0.6, 0.18), 40: (0.3, 0.09)}[J]
        m = 0.6 * np.exp(-b1 * (j - 2)) - 0.05 * np.exp(-d * (j - 2))
    else:
        raise ValueError(pattern)
    return 1.0 + m


def scenarios() -> list[dict]:
    out = []
    for J in (10, 20):
        for pattern in ("exp", "power", "bump", "below1"):
            for kappa in (0.1, 0.3, 0.6):
                out.append({"pattern": pattern, "J": J, "kappa": kappa, "reps": 1000})
    for pattern, kappa in (
        ("exp", 0.1),
        ("exp", 0.3),
        ("power", 0.3),
        ("bump", 0.3),
        ("below1", 0.3),
    ):
        out.append({"pattern": pattern, "J": 40, "kappa": kappa, "reps": 300})
    for s in out:
        s["name"] = f"{s['pattern']}_J{s['J']}_k{s['kappa']}"
    return out


def simulate(rng, f: np.ndarray, kappa: float, J: int) -> np.ndarray:
    """Full rectangle of J origins and J lags."""
    mu = 1000.0 * 1.03 ** np.arange(J)
    level = 1000.0 * np.concatenate([[1.0], np.cumprod(f)])  # expected level per lag
    # sd of a link ratio at the expected level: kappa * |f - 1|^0.75
    sigma2 = (kappa * np.maximum(np.abs(f - 1.0), 0.003) ** 0.75) ** 2 * level[:-1]
    C = np.empty((J, J))
    C[:, 0] = rng.gamma(shape=1 / 0.15**2, scale=mu * 0.15**2)
    for k in range(J - 1):
        mean = f[k] * C[:, k]
        var = sigma2[k] * C[:, k]
        C[:, k + 1] = rng.gamma(shape=mean**2 / var, scale=var / mean)
    return C


def simulate_valid(rng, f, kappa, J) -> tuple[np.ndarray, int]:
    """Redraw the rare rectangles that collapse to (almost) zero."""
    level = 1000.0 * np.concatenate([[1.0], np.cumprod(f)])
    for n_redraw in range(100):
        with np.errstate(invalid="ignore", divide="ignore"):
            C = simulate(rng, f, kappa, J)
        if np.all(np.isfinite(C)) and np.all(C > 1e-3 * level):
            return C, n_redraw
    raise RuntimeError("no valid rectangle")


def run(args, variants=engine.variants, apply_variant=engine.apply_variant) -> str:
    """One scenario: args = (number of the scenario, scenario, output folder).

    extension.py passes its own list of variants.
    """
    idx, sc, out = args
    J, f_true = sc["J"], true_factors(sc["pattern"], sc["J"])
    vs = variants()
    rng = np.random.default_rng(np.random.SeedSequence([20261228, idx]))
    res = np.full((sc["reps"], len(vs), len(METRICS)), np.nan)
    mask = np.add.outer(np.arange(J), np.arange(J)) <= J - 1
    latest_idx = J - 1 - np.arange(J)
    cdf_true = np.concatenate(
        [np.cumprod(f_true[::-1])[::-1], [1.0]]
    )  # from lag index k to ultimate
    ratio = np.empty(sc["reps"])
    redraws = 0
    for r in range(sc["reps"]):
        full, n_redraw = simulate_valid(rng, f_true, sc["kappa"], J)
        redraws += n_redraw
        tri = np.where(mask, full, np.nan)
        latest = full[np.arange(J), latest_idx]
        u_true = latest * cdf_true[latest_idx]
        u_real = full[:, -1]
        raw = engine.raw_factors(tri)
        S = raw["volume"]
        insample = np.sum(S * raw["f"])
        r_raw = None
        ratio[r] = (u_true.sum() - latest.sum()) / u_true.sum()
        for v_i, v in enumerate(vs):
            fh, lamb, done = apply_variant(v, raw)
            cdf = np.concatenate([np.cumprod(fh[::-1])[::-1], [1.0]])
            u_hat = latest * cdf[latest_idx]
            if v_i == 0:
                r_raw = u_hat.sum() - latest.sum()
            m = res[r, v_i]
            m[0] = (u_hat.sum() - u_true.sum()) / u_true.sum()
            m[1] = (u_hat.sum() - u_real.sum()) / u_true.sum()
            m[2] = np.mean(((u_hat - u_true) / u_true) ** 2)
            m[3] = (u_hat[-1] - u_true[-1]) / u_true[-1]
            m[4] = np.mean((np.log(fh) - np.log(f_true)) ** 2)
            m[5] = np.log(cdf[0]) - np.log(cdf_true[0])
            m[6] = np.sum(S * (fh - raw["f"])) / insample
            m[7] = lamb
            m[8] = float(done)
            m[9] = np.sum((fh < 1) & (raw["f"] > 1))
            m[10] = (u_hat.sum() - latest.sum() - r_raw) / r_raw
            m[11] = (u_hat.sum() - u_true.sum()) / (u_true.sum() - latest.sum())
            m[12] = (fh[0] - 1) / (raw["f"][0] - 1) - 1
    np.savez_compressed(
        out / f"sim_{sc['name']}.npz",
        res=res,
        names=np.array([v["name"] for v in vs]),
        metrics=np.array(METRICS),
        f_true=f_true,
        reserve_share=ratio,
        redraws=redraws,
    )
    return f"{sc['name']} redraws={redraws}"


def jobs(scs: list[dict], out) -> list[tuple]:
    """Scenarios with their number, the largest triangles first (balanced pool)."""
    order = sorted(enumerate(scs), key=lambda a: -(a[1]["J"] ** 1.5) * a[1]["reps"])
    return [(i, sc, out) for i, sc in order]


def main() -> None:
    args = paths.parser(__doc__, jobs=True).parse_args()
    scs = scenarios()
    if args.smoke:
        for s in scs:
            s["reps"] = 8 if s["J"] == 40 else 20
    t = time.perf_counter()
    with Pool(args.jobs) as pool:
        work = jobs(scs, paths.output_dir(args.smoke))
        for name in pool.imap_unordered(run, work):
            print(f"{time.perf_counter() - t:7.1f}s {name}", flush=True)


if __name__ == "__main__":
    main()
