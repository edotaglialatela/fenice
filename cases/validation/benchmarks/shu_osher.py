"""Shu-Osher shock / entropy-wave interaction: limiters and grid convergence against a fine reference.

The figure shows the density of the 400- and 800-cell runs; the grid-convergence errors are printed.

    python cases/validation/benchmarks/shu_osher.py            # results/validation/shu_osher/
    python cases/validation/benchmarks/shu_osher.py --docs     # also docs/img/shu_osher.png

Runs the "Shu-Osher Test" case (MUSCL + SSP-RK2, t = 1.8) with the MC and Minmod limiters on
200, 400, 800 and 1600 cells, plus a 6400-cell MC reference (there is no closed-form
solution). The L1 density error is measured against the reference averaged onto each grid.
Figure: shu_osher.png.
"""
import numpy as np
from matplotlib.patches import Rectangle

import fenice
from fenice import study

STUDY, CASE = "shu_osher", "Shu-Osher Test"
GRIDS, N_REF, L = [200, 400, 800, 1600], 6400, 10.0
LIMITERS = {"MC": ("#c0392b", "o"), "Minmod": ("#2980b9", "s")}


def density(run_dir, n):
    d = fenice.read_dump(run_dir / "final.npz")
    return d["U"][:, 0].reshape(2, n).mean(axis=0), float(d["t"])


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    run = lambda tag, n, lim: density(study.run_cached(STUDY, tag, CASE, f"nx={n}", f"muscl_limiter={lim}",
                                                       "save_interval=1000000000", mpi=args.mpi, force=args.force), n)
    ref, t = run(f"reference_n{N_REF}", N_REF, "MC")
    xr = (np.arange(N_REF) + 0.5) * L / N_REF
    rho, err = {}, {}
    for lim in LIMITERS:
        for n in GRIDS:
            rho[lim, n] = run(f"{lim.lower()}_n{n}", n, lim)[0]
            err[lim, n] = np.mean(np.abs(rho[lim, n] - ref.reshape(n, -1).mean(axis=1))) * L
        e = np.array([err[lim, n] for n in GRIDS])
        print(f"{lim:7s} L1 error " + ", ".join(f"{n}: {v:.3e}" for n, v in zip(GRIDS, e)) +
              "; orders " + " ".join(f"{o:.2f}" for o in np.log2(e[:-1] / e[1:])))

    shown = (400, 800)   # grids drawn on the profile; the errors of all grids are printed above
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(study.FULL, 2.7), width_ratios=[1.25, 1])
    for ax, ms0, (x0, x1) in ((a1, (2.6, 1.6), (0, L)), (a2, (3.4, 2.2), (4.6, 7.4))):
        ax.plot(xr, ref, "k-", lw=0.9, label=f"reference (MC, {N_REF} cells)", zorder=5)
        for lim, (c, m) in LIMITERS.items():
            for n, ms in zip(shown, ms0):
                xc = (np.arange(n) + 0.5) * L / n
                ax.plot(xc, rho[lim, n], ls="none", marker=m, ms=ms, mfc="none" if n == shown[0] else c, mec=c,
                        mew=0.6, label=f"{lim}, {n} cells")
        ax.set_xlim(x0, x1)
        ax.set_xlabel("$x$")
    a2.set_ylim(2.9, 4.8)
    a1.add_patch(Rectangle((4.6, 2.9), 2.8, 1.9, fill=False, ec="#7f8c8d", lw=0.7, zorder=6))   # the region of (b)
    a1.set_title(f"(a) density at $t = {t:g}$", loc="left")
    a2.set_title("(b) entropy waves behind the shock", loc="left")
    fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, columnspacing=0.9, handlelength=1.4,
               handletextpad=0.3)
    study.save(fig, STUDY, "shu_osher.png", args.docs)


if __name__ == "__main__":
    main()
