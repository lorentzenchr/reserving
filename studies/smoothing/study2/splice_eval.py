"""Evaluate all variants of the simulation on the SPLICE portfolios.

15 origin years x 60 quarterly lags per portfolio; the target is the realised
value at lag 60 (99.99 % of the ultimate). "True" factors for the losses of
the factors: pooled over the full rectangles of all portfolios of the same
kind. For paid, the first two lags are dropped, because they contain cells of
zero; the rows with yearly lags are then left out.

Input: data/splice/*.csv of splice_gen.R (--smoke: data/splice_smoke).
Output: output/sim_splice<kind>_n<claims>.npz in the format of simulate2.py,
read by digest_splice.py.
Runtime: about 2 minutes with 7 processes; --smoke: seconds.
"""

from __future__ import annotations

import paths2

paths2.single_thread()

import re
from multiprocessing import Pool

import engine2 as E
import numpy as np
import patterns as Pt
from simulate2 import replicate


def one(args):
    full, logf, drop = args
    # paid: the first lags contain zeros, development starts at lag drop + 1
    tri = Pt.observed(full)[:, drop:]
    full = full[:, drop:]
    if not np.all(tri[np.isfinite(tri)] > 0):
        return None
    raw = E.raw_factors(tri)
    li = E.latest_index(tri)
    n = full.shape[0]
    cf = np.zeros(4)
    for h in range(1, 5):
        a, b = (
            np.minimum(li + h - 1, full.shape[1] - 1),
            np.minimum(li + h, full.shape[1] - 1),
        )
        cf[h - 1] = (full[np.arange(n), b] - full[np.arange(n), a]).sum()
    c = E.context(tri, full[:, -1], full[:, -1], logf, cf, raw, 4)
    names, met, lambs, edf = replicate(
        tri, c, {"sigma2_true": E.stabilised_sigma2(raw, 3)}, yearly=drop == 0
    )
    latest = tri[np.arange(n), li]
    return (
        names,
        met,
        lambs,
        edf,
        (full[:, -1].sum() - latest.sum()) / full[:, -1].sum(),
    )


def main() -> None:
    args = paths2.parser(__doc__, jobs=True).parse_args()
    data = paths2.DATA / ("splice_smoke" if args.smoke else "splice")
    out = paths2.output_dir(args.smoke)
    groups = {}
    for p in sorted(data.glob("splice_*.csv")):
        m = re.match(r"splice_(paid|inc)_c(\d)_n(\d+)_s(\d+)\.csv", p.name)
        groups.setdefault((m[1], int(m[3])), []).append(np.loadtxt(p, delimiter=","))
    if not groups:
        raise FileNotFoundError(f"No portfolios in {data}: run splice_gen.R first.")
    for (kind, n_claims), fulls in groups.items():
        drop = 2 if kind == "paid" else 0
        tot = np.sum(fulls, axis=0).sum(axis=0)[drop:]
        logf = np.log(tot[1:] / tot[:-1])
        with Pool(args.jobs) as pool:
            res = pool.map(one, [(f, logf, drop) for f in fulls])
        res = [r for r in res if r is not None]
        names = res[0][0]
        edfs = {k: np.mean([r[3][k] for r in res], axis=0) for k in res[0][3]}
        np.savez_compressed(
            out / f"sim_splice{kind}_n{n_claims}.npz",
            res=np.array([r[1] for r in res]),
            lamb=np.array([r[2] for r in res]),
            names=np.array(names),
            metrics=np.array(E.METRICS),
            reserve_share=np.array([r[4] for r in res]),
            edf_names=np.array(list(edfs)),
            edf=np.array([edfs[k] for k in edfs]),
            n_factors=fulls[0].shape[1] - 1 - drop,
        )
        f = np.exp(logf)
        print(
            f"{kind} {n_claims}: {len(fulls)} portfolios, {len(res)} used;"
            f" pooled factors < 1: {int((f < 1).sum())}, min f {f.min():.5f};"
            f" f to lags {drop + 2}-{drop + 8}: {f[:7].round(3)}"
        )


if __name__ == "__main__":
    main()
