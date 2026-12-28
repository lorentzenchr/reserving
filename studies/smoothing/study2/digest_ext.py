"""Summaries of the extensions of study 2 (parts G and H of the report).

Part 1: other axes of the penalty, precision weights with the log-lag penalty,
other designs of the cross-validation. Part 2: later start of the smoothing
(s7 = after two origin years, s11 = after three) with fixed lamb and with the
selection rules. The variants of the main run are shown next to them on the
same replicates; "family|oracle" is the best fixed lamb per scenario (here not
split-half).

Columns: ratio against raw for total, origins, young, old, cf_qtr, factors,
tail_f; "+a/-b": scenarios in which the total is significantly better / worse;
the worst scenario for the total and per origin; the median of the chosen lamb.

Input: output/ext_<scenario>.npz and output/ext2_<scenario>.npz of ext.py,
output/sim_<scenario>.npz of simulate2.py. Output: stdout. Runtime: seconds.
"""

import warnings
from pathlib import Path

import engine2 as E
import numpy as np
import paths2
from report2 import LOSS, SIGNED, gmean, group_of
from simulate2 import scenarios

LABS = ("total", "origins", "young", "old", "cf_qtr", "factors", "tail_f")
RULES = ("reml", "gcv", "loo", "cp_stab", "linkcv", "linkcv_n", "linkcv_loo")


class Ext:
    """An extension run of a scenario, with the main run on the same replicates."""

    def __init__(self, sc: dict, folder: Path, prefix: str):
        z = np.load(folder / f"{prefix}_{sc['name']}.npz")
        m = np.load(folder / f"sim_{sc['name']}.npz")
        self.sc, self.name = sc, sc["name"]
        n = z["res"].shape[0]
        # Same seeds, so raw chain ladder must agree replicate by replicate.
        assert np.allclose(z["res"][:, 0, :12], m["res"][:n, 0, :12], equal_nan=True)
        self.names = list(z["names"]) + [x for x in m["names"] if x != "raw"]
        self.res = np.concatenate([z["res"], m["res"][:n, 1:]], axis=1)
        self.lamb = np.concatenate([z["lamb"], m["lamb"][:n, 1:]], axis=1)
        self.idx = {k: i for i, k in enumerate(self.names)}

    def loss(self, lab, name):
        x = self.res[:, self.idx[name], E.MI[LOSS[lab]]]
        return x**2 if LOSS[lab] in SIGNED else x

    def ratio(self, lab, name):
        a, b = self.loss(lab, name), self.loss(lab, "raw")
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        r = a.mean() / b.mean()
        return r, np.std(a - r * b, ddof=1) / np.sqrt(len(a)) / b.mean()

    def oracle(self, lab, fam):
        return min(self.ratio(lab, f"{fam}|{g:.3g}")[0] for g in E.GRID)


def show(names, gs, title):
    print(f"\n{title} ({len(gs)} scenarios)")
    print(
        " " * 30
        + " ".join(f"{l[:7]:>7s}" for l in LABS)
        + "  sig b/w   worst total / origins   median lamb"
    )
    for n in names:
        if n.endswith("|oracle"):
            fam = n[:-7]
            print(
                f"{n:30s}"
                + " ".join(
                    f"{gmean([s.oracle(l, fam) for s in gs]):7.3f}" for l in LABS
                )
            )
            continue
        r = [s.ratio("total", n) for s in gs]
        b, w = sum(a < 1 - 2 * se for a, se in r), sum(a > 1 + 2 * se for a, se in r)
        lam = np.concatenate([s.lamb[:, s.idx[n]] for s in gs])
        print(
            f"{n:30s}"
            + " ".join(f"{gmean([s.ratio(l, n)[0] for s in gs]):7.3f}" for l in LABS)
            + f"  +{b:2d}/-{w:2d}  {max(a for a, _ in r):8.3f} {max(s.ratio('origins', n)[0] for s in gs):8.3f}   {np.nanmedian(lam):9.3g}"
        )


def variants(prefix: str) -> list[str]:
    """Names of the rows of a part, extension and main run."""
    names = []
    if prefix == "ext":
        for fam in (
            "f|vol|o2|s3",
            "f|vol|loglag|s3",
            "f|vol|sqrtlag|s3",
            "f|vol|loglag8|s3",
            "f|se_stab|loglag|s3",
            "f|se_true|loglag|s3",
        ):
            names += [f"{fam}|oracle", f"{fam}|reml"]
            if "se_" not in fam:
                names += [f"{fam}|cp_stab", f"{fam}|linkcv", f"{fam}|linkcv_n"]
            if fam in ("f|vol|o2|s3", "f|vol|loglag|s3"):
                names += [
                    f"{fam}|linkcv_3",
                    f"{fam}|linkcv_loo",
                    f"{fam}|linkcv_n_loo",
                    f"{fam}|diagcv",
                    f"{fam}|diagcv6",
                ]
    else:
        for fam in (
            "f|vol|o2|s3",
            "f|vol|o2|s7",
            "f|vol|o2|s11",
            "f|vol|loglag|s3",
            "f|vol|loglag|s7",
            "f|vol|loglag|s11",
        ):
            names += [f"{fam}|oracle"] + [
                f"{fam}|{t}" for t in ("0.1", "1", "10", "100")
            ]
            if fam in (
                "f|vol|o2|s3",
                "f|vol|o2|s7",
                "f|vol|o2|s11",
                "f|vol|loglag|s7",
                "f|vol|loglag|s3",
            ):
                names += [f"{fam}|{r}" for r in RULES]
    return names


def main() -> None:
    p = paths2.parser(__doc__)
    p.add_argument("--part", choices=("1", "2", "both"), default="both")
    args = p.parse_args()
    warnings.simplefilter("ignore")
    folder = paths2.output_dir(args.smoke)
    for part in ("1", "2") if args.part == "both" else (args.part,):
        prefix = "ext" if part == "1" else "ext2"
        S = [Ext(sc, folder, prefix) for sc in scenarios()]
        G = {}
        for s in S:
            G.setdefault(group_of(s.sc), []).append(s)
        G["Mack w/o seasonal"] = G["paid"] + G["incurred"]
        names = variants(prefix)
        names = [n for n in names if n.endswith("|oracle") or n in S[0].idx]
        title = "EXTENSION" if part == "1" else "EXTENSION 2 (start of the smoothing)"
        groups = ("Mack w/o seasonal", "paid", "incurred", "seasonal", "xcpaid")
        for g in (*groups, "xcinc"):
            show(names, G[g], f"{title}, {g}")


if __name__ == "__main__":
    main()
