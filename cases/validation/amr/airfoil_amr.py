"""AMR with an immersed body: the airfoil on 192 x 96 + two levels against uniform meshes.

    python cases/validation/amr/airfoil_amr.py             # results/validation/airfoil_amr/
    python cases/validation/amr/airfoil_amr.py --docs      # also docs/img/airfoil_amr.png
    python cases/validation/amr/airfoil_amr.py --table     # also the accuracy-per-cost table (design doc, section 20)

Runs "IBM Airfoil" on the 192 x 96 base mesh and on 768 x 384 (the resolution AMR keeps at
the body), and "IBM Airfoil AMR" (192 x 96, two levels, body at the finest level), all on
OpenMP threads to t = 6. Prints the cells, the wall time and the rms difference of Cd(t) and
Cl(t) from the 768 x 384 run (the loads the solver writes to the monitor), also for a uniform
384 x 192 run. Figure: airfoil_amr.png (vorticity with the refinement levels, load histories, and
the work-precision plot: wall time against load error, since runs are compared at equal accuracy,
not at equal mesh).
"""
import time

import numpy as np

import fenice
from fenice import study

STUDY, CASE, CASE_AMR = "airfoil_amr", "IBM Airfoil", "IBM Airfoil AMR"
T_END, BASE, LEVELS = 6.0, (192, 96), 2
COMMON = (f"t_end={T_END}", "monitor_interval=10", "save_interval=1000000000", "use_mpi=false")


def timed(args, tag, case, *sets):
    """Run (or reuse) a cached run; the wall time of the solver is stored next to it."""
    d = study.study_dir(STUDY) / tag
    wall = d / "wall.txt"
    if args.force or not (d / "final.npz").exists() or not wall.exists():
        t0 = time.perf_counter()
        study.run_cached(STUDY, tag, case, *sets, *COMMON, force=True)
        wall.write_text(f"{time.perf_counter() - t0:.2f}")
    return d, float(wall.read_text())


def loads(run):
    d = fenice.read_monitor(study.case_output(run))
    return d["t"], d["Cd"], d["Cl"]


def fine_velocity(run):
    """Velocity on the finest grid (each leaf cell repeated to the finest cells) and the leaves."""
    d = fenice.read_dump(run / "final.npz")
    U, meta = d["U"], d["leaf_meta"]
    nxf, nyf = BASE[0] * 2 ** LEVELS, BASE[1] * 2 ** LEVELS
    u = np.zeros((nyf, nxf))
    v = np.zeros((nyf, nxf))
    h = 12.0 / nxf
    for k, (x0, x1, y0, y1, lv) in enumerate(meta):
        f = 2 ** (LEVELS - int(lv))
        i0, j0 = int(round(x0 / h)), int(round(y0 / h))
        u[j0:j0 + f, i0:i0 + f] = U[k, 1] / U[k, 0]
        v[j0:j0 + f, i0:i0 + f] = U[k, 2] / U[k, 0]
    return u, v, h, meta


# Accuracy per cost: uniform 384 x 192 and the cell engine at stricter indicator settings
TABLE = [("uniform 384x192", CASE, ("nx=384", "ny=192")),
         ("cell engine, default (criterion 0.1)", CASE_AMR, ()),
         ("cell engine, criterion 0.01, diffusion 2", CASE_AMR, ("amr_criterion=0.01", "amr_diffusion=2")),
         ("cell engine, criterion 0.01, diffusion 4", CASE_AMR, ("amr_criterion=0.01", "amr_diffusion=4")),
         ("cell engine, criterion 0.005, diffusion 4", CASE_AMR, ("amr_criterion=0.005", "amr_diffusion=4")),
         ("cell engine, criterion 0.002, diffusion 4", CASE_AMR, ("amr_criterion=0.002", "amr_diffusion=4"))]


def load_errors(run, fine):
    """rms difference of Cd(t), Cl(t) from the fine uniform run, for t >= 1."""
    tf, cdf, clf = loads(fine)
    t, cd, cl = loads(run)
    m = tf >= 1.0
    return (np.sqrt(np.mean((np.interp(tf[m], t, cd) - cdf[m]) ** 2)),
            np.sqrt(np.mean((np.interp(tf[m], t, cl) - clf[m]) ** 2)))


def table(args, fine, w_f):
    """Cells at the end, wall time and load errors of the TABLE runs (and the two uniform references)."""
    print(f"\n{'run':44s} {'cells':>8s} {'wall [s]':>9s} {'Cd':>8s} {'Cl':>8s}")
    print(f"{'uniform 768x384 (reference)':44s} {BASE[0] * BASE[1] * 4 ** LEVELS:8d} {w_f:9.1f}")
    for k, (label, case, sets) in enumerate(TABLE):
        tag = "uniform_mid" if case == CASE else ("amr" if not sets else f"table{k}")
        run, wall = timed(args, tag, case, *sets)
        cells = 384 * 192 if case == CASE else len(fenice.read_dump(run / "final.npz")["U"])
        e_d, e_l = load_errors(run, fine)
        print(f"{label:44s} {cells:8d} {wall:9.1f} {e_d:8.4f} {e_l:8.4f}")


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--table", action="store_true", help="also the accuracy-per-cost table (section 20 of the design doc)")
    args = ap.parse_args()
    plt = study.use_style()
    coarse, w_c = timed(args, "uniform_coarse", CASE, f"nx={BASE[0]}", f"ny={BASE[1]}")
    fine, w_f = timed(args, "uniform_fine", CASE, f"nx={BASE[0] * 2 ** LEVELS}", f"ny={BASE[1] * 2 ** LEVELS}")
    mid, w_m = timed(args, "uniform_mid", CASE, "nx=384", "ny=192")
    amr, w_a = timed(args, "amr", CASE_AMR)
    cells_c, cells_f = BASE[0] * BASE[1], BASE[0] * BASE[1] * 4 ** LEVELS
    u, v, h, meta = fine_velocity(amr)
    cells_a = len(meta)
    runs = [(r"uniform 192$\times$96", coarse, ("#9a9a9a", (0, (4, 1.5))), cells_c, w_c),
            (r"uniform 768$\times$384 (reference)", fine, ("#191919", "-"), cells_f, w_f),
            (r"AMR, 192$\times$96 + 2 levels", amr, ("#257de0", "-"), cells_a, w_a)]
    mid_run = (r"uniform 384$\times$192", mid, ("#f47230", "-"), 384 * 192, w_m)

    for label, run, _, cells, wall in runs + [mid_run]:
        e_d, e_l = load_errors(run, fine)
        print(f"{label.replace('$', '').replace(chr(92) + 'times', 'x'):36s} {cells:7d} cells {wall:7.1f} s   "
              f"rms vs 768x384, t >= 1: Cd {e_d:.4f}  Cl {e_l:.4f}")

    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(study.FULL, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.25, 1))
    a0 = fig.add_subplot(gs[0, :])
    w = np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0)
    a0.imshow(w, origin="lower", extent=(0, 12, 0, 6), cmap="RdBu_r", vmin=-8, vmax=8, interpolation="bilinear")
    import tomllib
    from fenice import geometry
    ibm = tomllib.loads((study.ROOT / "cases" / "ibm_airfoil_amr" / "case.toml").read_text(encoding="utf-8"))["ibm"]
    foil = geometry.place_airfoil(geometry.naca4(geometry.naca_digits(ibm["ibm_shape"])), ibm["ibm_chord"], ibm["ibm_aoa"],
                                  ibm["ibm_cx"], ibm["ibm_cy"])
    a0.fill(foil[:, 0], foil[:, 1], facecolor="0.6", edgecolor="#191919", lw=0.5, zorder=4)
    lev = np.zeros_like(u)   # the level of each finest cell, from the leaf list
    for x0, x1, y0, y1, lv in meta:
        if lv > 0:
            lev[int(round(y0 / h)):int(round(y1 / h)), int(round(x0 / h)):int(round(x1 / h))] = lv
    xc = (np.arange(lev.shape[1]) + 0.5) * h
    yc = (np.arange(lev.shape[0]) + 0.5) * h
    a0.contour(xc, yc, lev, levels=[0.5], colors="#555555", linewidths=0.8, linestyles=[(0, (3, 1.5))])
    a0.contour(xc, yc, lev, levels=[1.5], colors="#191919", linewidths=0.9)
    a0.set_xlim(1.0, 9.0)
    a0.set_ylim(1.5, 4.5)
    a0.set_xlabel("$x$")
    a0.set_ylabel("$y$")
    a0.grid(False)
    a0.set_title(rf"(a) vorticity at $t = {T_END:g}$ and the refined regions ({cells_a} leaves)", loc="left")
    a1, a2, a3 = (fig.add_subplot(gs[1, k]) for k in range(3))
    for label, run, (c, ls), _, _ in runs:
        t, cd, cl = loads(run)
        a1.plot(t, cd, color=c, ls=ls, lw=1.1)
        a2.plot(t, cl, color=c, ls=ls, lw=1.1)
    for a, title in ((a1, "(b) drag $C_d$"), (a2, "(c) lift $C_l$")):
        a.set_xlabel("$t$")
        a.set_title(title, loc="left")
    a1.set_ylim(0, 0.6)   # the start-up peak (about 1.2) is cut: the comparison is the shedding after it
    # work-precision: wall time against the load error (the right comparison is at equal accuracy)
    for label, run, (c, ls), cells, wall in runs + [mid_run]:
        if run is fine:
            continue
        e_d, e_l = load_errors(run, fine)
        a3.plot(wall, e_l, "o", color=c, ms=5, mec="white", mew=0.6)
        a3.plot(wall, e_d, "s", color=c, ms=4.5, mec="white", mew=0.6)
    a3.axvline(w_f, color="#191919", ls=":", lw=0.9)
    a3.text(w_f, 0.97, "reference ", fontsize=7.5, va="top", ha="right", transform=a3.get_xaxis_transform())
    a3.set_xscale("log")
    a3.set_yscale("log")
    a3.set_xlabel("wall time [s]")
    a3.set_title("(d) rms error to the reference", loc="left")
    hs = [Line2D([], [], color=c, ls=ls, lw=1.3, label=label) for label, _, (c, ls), _, _ in runs + [mid_run]]
    hs += [Line2D([], [], color="0.3", ls="none", marker="o", ms=5, label="error of $C_l$"),
           Line2D([], [], color="0.3", ls="none", marker="s", ms=4.5, label="error of $C_d$")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False, columnspacing=1.2)
    study.save(fig, STUDY, "airfoil_amr.png", args.docs)
    if args.table:
        table(args, fine, w_f)


if __name__ == "__main__":
    main()
