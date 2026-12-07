"""Sod shock tube with AMR against uniform meshes at the two finest AMR levels.

    python cases/validation/amr/sod_amr.py            # results/validation/sod_amr/
    python cases/validation/amr/sod_amr.py --docs     # also docs/img/sod_amr.png

Runs the "Sod Shock Tube" case (1st-order Godunov, t = 0.2) with AMR (base mesh 10 x 2, 4
levels, pre-refined at t = 0, remeshed every 2 steps) and on uniform meshes at the two finest AMR
levels (80 x 16 and 160 x 32). Compares the density on the tube axis with the exact solution and prints the L1
error and the cell count of each run. AMR runs are serial (threads only).
Figure: sod_amr.png.
"""
import numpy as np

import fenice
from fenice import study
from fenice.exact import riemann

STUDY, CASE = "sod_amr", "Sod Shock Tube"
PX, PY, LEVELS = 10, 2, 4   # base mesh and levels
COMMON = ("save_interval=1000000000",)


def uniform(run_dir, nx, ny):
    d = fenice.read_dump(run_dir / "final.npz")
    rho = d["U"][:, 0].reshape(ny, nx).mean(axis=0)
    return (np.arange(nx) + 0.5) / nx, rho, np.full(nx, 1.0 / nx), nx * ny, float(d["t"])


def amr(run_dir):
    """Leaf columns sorted by x: centre, density averaged over y, width, plus the leaf levels."""
    d = fenice.read_dump(run_dir / "final.npz")
    U, meta = d["U"], d["leaf_meta"]
    x0, x1, y0, y1, level = meta.T
    xs, w, hgt = 0.5 * (x0 + x1), x1 - x0, y1 - y0
    # several leaves share an x column (stacked in y): average them, weighted by their height
    key = np.round(np.stack([xs, w]), 12)
    cols, inv = np.unique(key, axis=1, return_inverse=True)
    inv = inv.ravel()
    avg = lambda a: np.bincount(inv, a * hgt) / np.bincount(inv, hgt)
    return cols[0], avg(U[:, 0]), cols[1], len(U), float(d["t"]), avg(level), meta


def l1(x, rho, w, t):
    return np.sum(np.abs(rho - riemann(x, t)[0]) * w)


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    level = lambda lv, tag: uniform(study.run_cached(STUDY, tag, CASE, f"nx={PX * 2 ** lv}", f"ny={PY * 2 ** lv}",
                                                     *COMMON, mpi=args.mpi, force=args.force),
                                    PX * 2 ** lv, PY * 2 ** lv)
    coarse, fine = level(LEVELS - 1, "uniform_coarse"), level(LEVELS, "uniform_fine")
    a = amr(study.run_cached(STUDY, "amr", CASE, "use_amr=true", f"nx={PX}", f"ny={PY}",
                             f"amr_max_level={LEVELS}", f"amr_init_levels={LEVELS}", "amr_refine_every=2", *COMMON, force=args.force))
    t = fine[4]
    size = lambda lv: f"{PX * 2 ** lv}$\\times${PY * 2 ** lv}"
    runs = [(f"uniform {size(LEVELS - 1)}", coarse, "#8a8a8a", "s"),
            (f"uniform {size(LEVELS)}", fine, "#257de0", "o"),
            (f"AMR, {LEVELS} levels", a, "#f47230", "^")]
    errs = [l1(r[0], r[1], r[2], t) for _, r, _, _ in runs]
    for (label, r, _, _), e in zip(runs, errs):
        name = label.replace("$\\times$", "x")
        print(f"{name:24s} {r[3]:6d} cells, L1 density error {e:.3e}")

    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(study.FULL, 3.7))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.75, 1), height_ratios=(3.2, 1))
    ax, axl, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    xe = np.linspace(0, 1, 2000)
    ax.plot(xe, riemann(xe, t)[0], color="#191919", lw=1.1, zorder=5)
    for label, r, c, m in runs:
        ax.plot(r[0], r[1], ls="none", marker=m, ms=2.6, mfc="none", mec=c, mew=0.6)
    ax.set_xlim(0, 1)
    ax.tick_params(labelbottom=False)
    ax.set_title(rf"(a) density $\rho$ at $t = {t:g}$", loc="left")
    axl.step(a[0], a[5], where="mid", color=runs[2][2], lw=1.2)
    axl.set_yticks(range(LEVELS + 1))
    axl.set_ylim(-0.4, LEVELS + 0.4)
    axl.set_xlim(0, 1)
    axl.set_xlabel("$x$")
    axl.set_title("(b) refinement level of the AMR run", loc="left")

    # error against cost: the two uniform meshes define the line a uniform refinement follows
    cells = [r[3] for _, r, _, _ in runs]
    axb.loglog(cells[:2], errs[:2], "--", color="0.45", lw=0.9, zorder=1)
    short = [label.split(",")[0].replace("uniform ", "") for label, _, _, _ in runs[:2]] + ["AMR"]
    for (label, r, c, m), n, e, sh in zip(runs, cells, errs, short):
        axb.plot(n, e, marker=m, ms=6, mfc=c, mec="white", mew=0.6, ls="none", zorder=3)
        axb.annotate(sh, (n, e), textcoords="offset points", xytext=(6, 5), fontsize=8.5)
    axb.text(0.04, 0.05, f"AMR: {cells[2] / cells[1]:.0%} of the cells of\n{short[1]}, {errs[2] / errs[1]:.2f} times its error",
             transform=axb.transAxes, fontsize=8.5, color="#191919", va="bottom")
    axb.set_xlim(min(cells) / 1.6, max(cells) * 2.2)
    axb.set_ylim(min(errs) / 1.6, max(errs) * 1.4)
    axb.minorticks_off()
    axb.set_xticks([1000, 2000, 5000], ["1000", "2000", "5000"])
    axb.set_yticks([0.01, 0.015, 0.02], ["0.010", "0.015", "0.020"])
    axb.set_xlabel("cells")
    axb.set_title(r"(c) $L_1$ density error", loc="left")
    hs = [Line2D([], [], color="#191919", lw=1.1, label="exact")]
    hs += [Line2D([], [], ls="none", marker=m, ms=4, mfc="none", mec=c, mew=0.8, label=label) for label, _, c, m in runs]
    fig.legend(handles=hs, loc="outside lower center", ncol=4, frameon=False, columnspacing=1.2)
    study.save(fig, STUDY, "sod_amr.png", args.docs)


if __name__ == "__main__":
    main()
