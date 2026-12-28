"""Extensions of the simulation of study 2, on the same triangles.

Same seeds and draws as simulate2.py, so replicate r here is replicate r
there, and digest_ext.py pairs the two runs.

Part 1 (``ext_<scenario>.npz``): other axes of the penalty (square root of the
lag, log(lag + 8)), precision weights with the log-lag penalty, and other
designs of the cross-validation (6 splits on diagonals; 3 folds and
leave-one-out over origins).

Part 2 (``ext2_<scenario>.npz``): a later start of the smoothing, after two
(s7) and three (s11) origin years, with fixed values of lamb and with the
selection rules.

Input: none (same seeds as simulate2.py).
Output: output/ext_<scenario>.npz and output/ext2_<scenario>.npz.
Runtime: about 5 minutes per part with 7 processes (400 replicates, 200 for
30 origin years); --smoke: 20 replicates, well under a minute per part.
"""

from __future__ import annotations

import paths2

paths2.single_thread()

import time
from functools import partial

import engine2 as E
import numpy as np
from simulate2 import PER, SMOKE_REPS, draws, jobs, run_pool, scenarios

# Part 1: (family, with selection rules)
AXIS_FAMS = [
    ({"skip": 3, "pen": "sqrtlag"}, True),
    ({"skip": 3, "pen": "loglag8"}, True),
    ({"skip": 3, "pen": "loglag", "w": "se_stab"}, False),
    ({"skip": 3, "pen": "loglag", "w": "se_true"}, False),
]
CV_FAMS = [{"skip": 3}, {"skip": 3, "pen": "loglag"}]
# Part 2
START_GRID_FAMS = [
    {"skip": 11},
    {"skip": 7, "pen": "loglag"},
    {"skip": 11, "pen": "loglag"},
]
START_RULE_FAMS = [{"skip": 7}, {"skip": 11}, {"skip": 7, "pen": "loglag"}]


class Collector:
    """Names, factors and penalties of the variants of one triangle."""

    def __init__(self, raw: dict):
        self.names, self.Fs, self.lambs = ["raw"], [raw["f"]], [np.nan]
        self.nan = np.full_like(raw["f"], np.nan)

    def add(self, name: str, fam: E.Family, lam: float) -> None:
        ok = fam.ok and np.isfinite(lam)
        self.names.append(name)
        self.Fs.append(fam.at([lam])[0] if ok else self.nan)
        self.lambs.append(lam)

    def add_grid(self, name: str, fam: E.Family) -> None:
        G = fam.at(E.GRID) if fam.ok else None
        for g, lamb in enumerate(E.GRID):
            self.names.append(f"{name}|{lamb:.3g}")
            self.Fs.append(G[g] if fam.ok else self.nan)
            self.lambs.append(lamb)

    def result(self, c: dict) -> tuple:
        return self.names, E.evaluate(np.array(self.Fs), c), np.array(self.lambs)


def link_cv(tri, spec, extra, fam, **kwargs) -> tuple[float, float]:
    return E.link_cv(tri, spec, extra, **kwargs) if fam.ok else (np.nan, np.nan)


def replicate_part1(tri, c, extra):
    raw = c["raw"]
    out = Collector(raw)
    stab = E.stabilised_sigma2(raw, 3)
    for spec, rules in AXIS_FAMS:
        nm = E.name_of(spec)
        fam = E.Family(raw, spec, extra)
        out.add_grid(nm, fam)
        out.add(f"{nm}|reml", fam, fam.lin.reml() if fam.ok else np.nan)
        if rules:
            lk, lkn = link_cv(tri, spec, extra, fam, norm_sigma2=stab)
            out.add(f"{nm}|linkcv", fam, lk)
            out.add(f"{nm}|linkcv_n", fam, lkn)
            cp = fam.lin.cp((stab / raw["volume"])[fam.part]) if fam.ok else np.nan
            out.add(f"{nm}|cp_stab", fam, cp)
    for spec in CV_FAMS:
        nm = E.name_of(spec)
        fam = E.Family(raw, spec, extra)
        dcv = E.diag_cv(tri, spec, extra, PER, n_splits=6) if fam.ok else np.nan
        out.add(f"{nm}|diagcv6", fam, dcv)
        lk, lkn = link_cv(tri, spec, extra, fam, n_folds=tri.shape[0], norm_sigma2=stab)
        out.add(f"{nm}|linkcv_loo", fam, lk)
        out.add(f"{nm}|linkcv_n_loo", fam, lkn)
        out.add(f"{nm}|linkcv_3", fam, link_cv(tri, spec, extra, fam, n_folds=3)[0])
    return out.result(c)


def replicate_part2(tri, c, extra):
    raw = c["raw"]
    out = Collector(raw)
    stab = E.stabilised_sigma2(raw, 3)
    for spec in START_GRID_FAMS:
        out.add_grid(E.name_of(spec), E.Family(raw, spec, extra))
    for spec in START_RULE_FAMS:
        nm = E.name_of(spec)
        fam = E.Family(raw, spec, extra)
        ok = fam.ok
        out.add(f"{nm}|reml", fam, fam.lin.reml() if ok else np.nan)
        out.add(f"{nm}|gcv", fam, fam.lin.gcv() if ok else np.nan)
        out.add(f"{nm}|loo", fam, fam.lin.loo() if ok else np.nan)
        cp = fam.lin.cp((stab / raw["volume"])[fam.part]) if ok else np.nan
        out.add(f"{nm}|cp_stab", fam, cp)
        lk, lkn = link_cv(tri, spec, extra, fam, norm_sigma2=stab)
        out.add(f"{nm}|linkcv", fam, lk)
        out.add(f"{nm}|linkcv_n", fam, lkn)
        lk, _ = link_cv(tri, spec, extra, fam, n_folds=tri.shape[0])
        out.add(f"{nm}|linkcv_loo", fam, lk)
    return out.result(c)


PARTS = {"1": ("ext", replicate_part1), "2": ("ext2", replicate_part2)}


def run(args, part: str) -> str:
    """One scenario: args = (number of the scenario, scenario, output folder)."""
    idx, sc, out = args
    prefix, replicate = PARTS[part]
    t0 = time.perf_counter()
    names = res = lam_all = None
    for r, (tri, c, ex, _) in enumerate(draws(idx, sc)):
        nm, met, lambs = replicate(tri, c, ex)
        if names is None:
            names = nm
            res = np.full((sc["reps"], len(nm), len(E.METRICS)), np.nan)
            lam_all = np.full((sc["reps"], len(nm)), np.nan)
        res[r], lam_all[r] = met, lambs
    np.savez_compressed(
        out / f"{prefix}_{sc['name']}.npz", res=res, lamb=lam_all, names=np.array(names)
    )
    return f"{prefix} {sc['name']} {time.perf_counter() - t0:.0f}s"


def main() -> None:
    p = paths2.parser(__doc__, jobs=True)
    p.add_argument("--part", choices=("1", "2", "both"), default="both")
    args = p.parse_args()
    scs = [
        dict(s, reps=SMOKE_REPS if args.smoke else (200 if s["I"] == 30 else 400))
        for s in scenarios()
    ]
    work = jobs(scs, paths2.output_dir(args.smoke))
    for part in ("1", "2") if args.part == "both" else (args.part,):
        run_pool(partial(run, part=part), work, args.jobs)


if __name__ == "__main__":
    main()
