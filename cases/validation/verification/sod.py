"""Sod shock tube against the exact Riemann solution: 1st order, 1st vs 2nd order, limiters.

    python cases/validation/verification/sod.py            # results/validation/sod/
    python cases/validation/verification/sod.py --docs     # also docs/img/sod_*.png

Runs the "Sod Shock Tube" case (200 x 20 cells, t = 0.2) with 1st-order Godunov, with MUSCL
+ SSP-RK2 for each limiter, and compares the profiles on the centre row with the exact
solution (Toro 2009). Prints the L1 density error of every run.
Figures: sod_exact.png, sod_orders.png, sod_limiters.png.
"""
import numpy as np

import fenice
from fenice import study
from fenice.exact import riemann

STUDY, CASE = "sod", "Sod Shock Tube"
LIMITERS = ["Minmod", "Van Leer", "MC", "Koren"]
MUSCL = ("reconstruction=muscl", "time_scheme=SSP Runge-Kutta 2")


def profile(run_dir, nx=200, ny=20):
    d = fenice.read_dump(run_dir / "final.npz")
    rho, u, _, p = fenice.primitive(d["U"])
    row = lambda a: a.reshape(ny, nx)[ny // 2]
    return (np.arange(nx) + 0.5) / nx, row(rho), row(u), row(p), float(d["t"])


def four_panels(plt, runs, t):
    """rho, u, p, T = p / rho against the exact solution; runs: [(label, style, (x, rho, u, p))]."""
    xe = np.linspace(0, 1, 2000)
    re, ue, pe = riemann(xe, t)
    fig, axs = plt.subplots(2, 2, figsize=(study.FULL, 4.3), sharex=True)
    for ax, name, ex, k in ((axs[0, 0], rf"(a) density $\rho$, $t = {t:g}$", re, 1), (axs[0, 1], "(b) velocity $u$", ue, 2),
                            (axs[1, 0], "(c) pressure $p$", pe, 3), (axs[1, 1], r"(d) temperature $T = p/\rho$", pe / re, 4)):
        ax.plot(xe, ex, color="#191919", lw=1.0, label="exact", zorder=5)
        for label, style, prof in runs:
            y = prof[3] / prof[1] if k == 4 else prof[k]
            ax.plot(prof[0], y, label=label, **style)
        ax.set_title(name, loc="left")
        ax.set_xlim(0, 1)
    for ax in axs[1]:
        ax.set_xlabel("$x$")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(runs) + 1 if len(runs) < 3 else 3, frameon=False,
               columnspacing=1.2)
    return fig


def l1(prof, t):
    re, _, _ = riemann(prof[0], t)
    return np.mean(np.abs(prof[1] - re))


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    run = lambda tag, *sets: profile(study.run_cached(STUDY, tag, CASE, "save_interval=1000000000", *sets,
                                                      mpi=args.mpi, force=args.force))
    first = run("godunov")
    second = run("muscl_vanleer", *MUSCL, "muscl_limiter=Van Leer")
    lims = {lim: run("muscl_" + lim.lower().replace(" ", ""), *MUSCL, f"muscl_limiter={lim}") for lim in LIMITERS}
    t = first[4]
    print(f"L1 density error at t = {t:g}: Godunov {l1(first, t):.2e}; " +
          ", ".join(f"MUSCL {k} {l1(v, t):.2e}" for k, v in lims.items()))

    dots = lambda c, m="o": dict(ls="none", marker=m, ms=2.8, mfc="none", mec=c, mew=0.6)
    fig = four_panels(plt, [("first order (Godunov), 200 cells", dots("#257de0"), first[:4])], t)
    study.save(fig, STUDY, "sod_exact.png", args.docs)
    fig = four_panels(plt, [("first order (Godunov)", dots("#f47230"), first[:4]),
                            ("MUSCL, Van Leer, SSP-RK2", dots("#257de0", "^"), second[:4])], t)
    study.save(fig, STUDY, "sod_orders.png", args.docs)
    colors = {"Minmod": "#257de0", "Van Leer": "#f47230", "MC": "#2a9d55", "Koren": "#8e44ad"}
    markers = {"Minmod": "o", "Van Leer": "s", "MC": "^", "Koren": "D"}
    fig = four_panels(plt, [(f"{k} ($L_1$ {l1(v, t):.1e})", dots(colors[k], markers[k]), v[:4]) for k, v in lims.items()], t)
    study.save(fig, STUDY, "sod_limiters.png", args.docs)


if __name__ == "__main__":
    main()
