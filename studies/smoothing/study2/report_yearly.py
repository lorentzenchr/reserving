"""Yearly lags and one default for both units of the lag (part L of the report).

L1-L5: the 29 yearly scenarios of study 1 with the variants of
yearly_study1.py: all scenarios, the scenarios that are significantly worse
than raw chain ladder, the scenarios with a bump, by pattern and size, and
what the selection rules choose. L6-L7: fixed values of lamb and capped REML
with the start after two origin years on the quarterly scenarios of study 2,
and on the yearly lags of the same triangles.

sK = K leading factors left as estimated: s0 = all lags, s1 = start after two
origin periods with yearly lags, s7 = the same with quarterly lags.
Ratios of mean losses against raw (< 1 is better); "+a/-b" = scenarios that
are significantly better / worse (2 standard errors).

Input: output/yr1_<scenario>.npz of yearly_study1.py, output/sim_<scenario>.npz
of simulate2.py and, for a check, ../study1/output/sim_<scenario>.npz.
Output: stdout. Runtime: about a minute.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import paths2
from report2 import Sc, group_of, load

CANDIDATES = (
    "o2|s0|reml",
    "o2|s1|reml",
    "o2|s2|reml",
    "o2|s1|0.03",
    "o2|s1|0.1",
    "o2|s1|0.3",
    "o2|s1|1",
    "o2|s1|linkcv",
    "o2|s1|linkcv_loo",
    "o2|s0|linkcv",
    "o2|s1|loo",
    "o2|s1|cp_stab",
    "o2|s1|reml<=0.1",
    "o2|s1|reml<=0.3",
    "loglag|s1|reml",
    "pool8|s1",
)
RULES = ("reml", "linkcv", "loo", "gcv", "cp_")


def ratio(a, b):
    r = a.mean() / b.mean()
    return r, np.std(a - r * b, ddof=1) / np.sqrt(len(a)) / b.mean()


def gmean(x):
    return float(np.exp(np.mean(np.log(x))))


def sig(r) -> str:
    """Number of scenarios significantly better / worse."""
    better = sum(a < 1 - 2 * s for a, s in r)
    worse = sum(a > 1 + 2 * s for a, s in r)
    return f"+{better:2d}/-{worse:2d}"


def worst(r) -> int:
    return int(np.argmax([a for a, _ in r]))


class Y:
    """Results of yearly_study1.py for one scenario."""

    def __init__(self, sc: dict, folder: Path):
        z = np.load(folder / f"yr1_{sc['name']}.npz")
        self.name, self.names = sc["name"], list(z["names"])
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.tot, self.org, self.lamb = (
            z["res"][:, :, 0] ** 2,
            z["res"][:, :, 1],
            z["lamb"],
        )

    def r(self, n, what="tot"):
        x = getattr(self, what)
        return ratio(x[:, self.idx[n]], x[:, 0])


def check_study1(Ys: list[Y], folder: Path) -> None:
    """Same replicates as study 1: compare with its results where they exist."""
    pairs = (
        ("raw", "raw"),
        ("o2|s1|reml", "wh|f|volume|skip1|reml"),
        ("o2|s1|0.1", "wh|f|volume|skip1|0.1"),
        ("o2|s1|1", "wh|f|volume|skip1|1.0"),
    )
    d = []
    for y in Ys:
        path = folder / f"sim_{y.name}.npz"
        if not path.exists():
            continue
        s = np.load(path)
        n1 = list(s["names"])
        k = min(len(y.tot), s["res"].shape[0])
        for a, b in pairs:
            mine = np.sqrt(y.tot[:k, y.idx[a]])
            d.append(np.abs(mine - np.abs(s["res"][:k, n1.index(b), 0])).max())
    if not d:
        print(f"\nCheck against study 1: no results in {folder}, skipped.")
        return
    print(
        "\nCheck: largest difference of the relative error of the total against"
        " the results of study 1\n  (raw, skip1 reml, skip1 0.1, skip1 1; same"
        f" replicates, {len(d) // len(pairs)} scenarios): {max(d):.1e}"
    )


def yearly_tables(Ys: list[Y]) -> None:
    names = Ys[0].names[1:]
    reps = sorted({len(y.tot) for y in Ys}, reverse=True)
    print(
        f"Study 1's {len(Ys)} yearly Mack scenarios (exp, power, bump, below1;"
        " J = 10, 20, 40 origins = lags;\nkappa 0.1/0.3/0.6), same generator and"
        f" seeds, replicates per scenario: {reps}; engine of study 2.\nAll"
        " variants: WH on f, volume weights. sK = K leading factors left as"
        " estimated: s0 = all lags,\ns1 = start after two origin periods"
        " (start_dev=3), s2 = start_dev=4. reml = REML of scipy;\nreml<=c = REML"
        " but never more than c; linkcv = 5 folds over origins; linkcv_loo ="
        " leave one\norigin out; loo/gcv = at factor level; cp_stab = Cp with"
        " stabilised se; pool = pooling by number\nof links. Ratios of mean"
        " losses against raw (< 1 better); +a/-b = scenarios significantly\n"
        "better/worse (2 se)."
    )
    print(f"\n[L1] All {len(Ys)} scenarios")
    print(
        f"{'variant':20s} {'total':>6s} {'origin':>6s}  {'tot +/-':>7s}"
        f" {'org +/-':>7s}  {'worst total (scenario)':>30s}"
        f" {'worst origin (scenario)':>30s}"
    )
    for n in names:
        rt = [y.r(n) for y in Ys]
        ro = [y.r(n, "org") for y in Ys]
        kt, ko = worst(rt), worst(ro)
        print(
            f"{n:20s} {gmean([a for a, _ in rt]):6.3f}"
            f" {gmean([a for a, _ in ro]):6.3f}  {sig(rt)} {sig(ro)}  "
            f"{rt[kt][0]:9.3f} ({Ys[kt].name:>18s})"
            f" {ro[ko][0]:9.3f} ({Ys[ko].name:>18s})"
        )

    print(
        "\n[L2] Scenarios with a significantly worse total or per-origin loss"
        " (ratio, se), main candidates"
    )
    for n in CANDIDATES:
        bad = []
        for y in Ys:
            (a, s), (b, t) = y.r(n), y.r(n, "org")
            if a > 1 + 2 * s or b > 1 + 2 * t:
                bad.append(f"{y.name} tot {a:.3f} ({s:.3f}) org {b:.3f} ({t:.3f})")
        print(f"  {n:18s} {len(bad):2d}: " + "; ".join(bad))

    for J in (10, 20, 40):
        ys = [y for y in Ys if y.name.startswith(f"bump_J{J}_")]
        print(
            f"\n[L3] bump_J{J}: total (se) / per origin (se) for "
            + ", ".join(y.name for y in ys)
            + "; median lamb"
        )
        for n in names:
            cells = []
            for y in ys:
                (a, s), (b, t) = y.r(n), y.r(n, "org")
                lam = np.nanmedian(y.lamb[:, y.idx[n]])
                cells.append(f"{a:6.3f} ({s:.3f}) /{b:6.3f} ({t:.3f}) {lam:8.3g}")
            print(f"{n:20s} " + " | ".join(cells))

    print("\n[L4] By pattern and size: total / per origin (geometric mean over kappa)")
    groups = sorted(
        {y.name.rsplit("_", 1)[0] for y in Ys}, key=lambda g: (int(g.split("J")[1]), g)
    )
    print(" " * 20 + " ".join(f"{g:>13s}" for g in groups))
    for n in names:
        cells = []
        for g in groups:
            ys = [y for y in Ys if y.name.rsplit("_", 1)[0] == g]
            tot = gmean([y.r(n)[0] for y in ys])
            org = gmean([y.r(n, "org")[0] for y in ys])
            cells.append(f"{tot:6.3f}/{org:6.3f}")
        print(f"{n:20s} " + " ".join(cells))

    print(
        "\n[L5] Share of replicates in % with lamb <= 1e-4 (no smoothing) / median"
        " lamb, by rule (all scenarios)"
    )
    for n in names:
        if any(k in n for k in RULES) and "<=" not in n:
            lam = np.concatenate([y.lamb[:, y.idx[n]] for y in Ys])
            share = 100 * np.mean(lam <= 1.01e-4)
            print(f"{n:20s} {share:5.1f}  {np.nanmedian(lam):8.3g}")


def capped_reml(s: Sc, lab: str, cap: float, skip: int = 7):
    """REML but never more than cap, from the stored replicate results."""
    lam = s.lamb[:, s.idx[f"scipy_reml|s{skip}"]]
    a = np.where(
        lam <= cap,
        s.l(lab, f"scipy_reml|s{skip}"),
        s.l(lab, f"f|vol|o2|s{skip}|{cap:.3g}"),
    )
    return ratio(a, s.l(lab, "raw"))


def quarterly_tables(S: list[Sc]) -> None:
    G = {}
    for s in S:
        G.setdefault(group_of(s.sc), []).append(s)
    G["Mack30"] = G["paid"] + G["incurred"]
    print(
        "\n[L6] Quarterly lags, start after two origin years (s7), fixed lamb,"
        f" study 2 ({S[0].reps} replicates; grid\n     values 0.0316 and 0.316"
        " stand for 0.03 and 0.3). total / per origin; +/- on the total; worst\n"
        "     total / per origin"
    )
    rows = [
        (f"o2|s7|{g:.3g}", (lambda s, lab, g=g: s.ratio(lab, f"f|vol|o2|s7|{g:.3g}")))
        for g in (0.01, 10**-1.5, 0.1, 10**-0.5, 1, 10**0.5, 10, 10**1.5, 100)
    ]
    rows += [("o2|s7|reml", lambda s, lab: s.ratio(lab, "scipy_reml|s7"))]
    rows += [
        (f"o2|s7|reml<={c:.3g}", (lambda s, lab, c=c: capped_reml(s, lab, c)))
        for c in (0.1, 10**-0.5, 1, 10**0.5, 10)
    ]
    for gname in ("Mack30", "seasonal", "xcpaid", "xcinc"):
        gs = G[gname]
        print(f"  {gname} ({len(gs)} scenarios)")
        for n, f in rows:
            rt, ro = [f(s, "total") for s in gs], [f(s, "origins") for s in gs]
            kt, ko = worst(rt), worst(ro)
            print(
                f"    {n:18s} {gmean([a for a, _ in rt]):6.3f}"
                f" /{gmean([a for a, _ in ro]):6.3f}  {sig(rt)}  org {sig(ro)}"
                f"  worst {rt[kt][0]:6.3f} ({gs[kt].name})"
                f" / {ro[ko][0]:6.3f} ({gs[ko].name})"
            )

    print(
        "\n[L7] Small fixed lamb with the start after two origin periods, further"
        " losses (study 2, Mack30):\n     quarterly s7: quarterly cash flow /"
        " factors / tail factors; yearly lags of the same triangles\n     (yr|s1):"
        " total / per origin"
    )
    gs = G["Mack30"]

    def yearly(name: str) -> str:
        rt = [s.ratio("total", name) for s in gs]
        ro = [s.ratio("origins", name) for s in gs]
        ko = worst(ro)
        return (
            f"yr|s1 {gmean([a for a, _ in rt]):.3f} / {gmean([a for a, _ in ro]):.3f}"
            f"  tot {sig(rt)} org {sig(ro)}"
            f"  worst origin {ro[ko][0]:.3f} ({ro[ko][1]:.3f}, {gs[ko].name})"
        )

    for g in (0.01, 10**-1.5, 0.1, 10**-0.5, 1):
        q = [
            gmean([s.ratio(lab, f"f|vol|o2|s7|{g:.3g}")[0] for s in gs])
            for lab in ("cf_qtr", "factors", "tail_f")
        ]
        print(
            f"    lamb {g:6.3g}: s7 {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f};"
            f"  {yearly(f'yr|s1|{g:.3g}')}"
        )
    print(f"    REML        : {'':27s}  {yearly('yr|s1|scipy_reml')}")


def main() -> None:
    args = paths2.parser(__doc__).parse_args()
    warnings.simplefilter("ignore")
    folder = paths2.output_dir(args.smoke)
    study1_paths = paths2.study1("paths")
    scs = paths2.study1("simulate").scenarios()
    Ys = [Y(sc, folder) for sc in scs]
    yearly_tables(Ys)
    check_study1(Ys, study1_paths.output_dir(args.smoke))
    quarterly_tables(load(folder))


if __name__ == "__main__":
    main()
