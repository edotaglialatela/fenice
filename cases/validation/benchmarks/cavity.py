"""Lid-driven cavity at Re = 400 against Ghia, Ghia & Shin (1982), with grid convergence.

    python cases/validation/benchmarks/cavity.py                 # 32^2, 64^2, 128^2; 1st and 2nd order
    python cases/validation/benchmarks/cavity.py --grids 32 64 128 256 --orders 2 --mpi 16 --docs

Runs the "Lid Driven Cavity" case into results/validation/cavity/n<N>_o<order>/ (existing
runs are reused; --force re-runs them) to a steady state
(t_end = 40, checked from the kinetic energy of the monitor) for each grid and spatial order
(1: Godunov, 2: MUSCL), then compares

* u on the vertical centreline and v on the horizontal centreline with Ghia's 17-point
  tables (Re = 400), as the RMS error over the interior points;
* the primary vortex: minimum of the stream function and its position.

Figures: cavity_validation.png (profiles, error vs grid), cavity_streamlines.png.
"""
import numpy as np

import fenice
from fenice import study

STUDY, CASE = "cavity", "Lid Driven Cavity"

# Ghia, Ghia & Shin (1982), Re = 400: Table I (u on x = 0.5) and Table II (v on y = 0.5)
GHIA_Y = np.array([1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                   0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000])
GHIA_U = np.array([1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
                   -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.00000])
GHIA_X = np.array([1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                   0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000])
GHIA_V = np.array([0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598, 0.05186,
                   0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.00000])
GHIA_VORTEX = (0.5547, 0.6055, -0.113909)   # primary vortex centre and stream function there
# Table II's v = -0.23827 at x = 0.9063 cannot lie on a smooth profile between its neighbours
# (-0.44993 at 0.8594, -0.22847 at 0.9453); every grid converges to about -0.39 there. It looks
# like a misprint: it is plotted but left out of the error norm.
V_SUSPECT = np.isclose(GHIA_X, 0.9063)


def run(n, order, args):
    d = study.run_cached(STUDY, f"n{n}_o{order}", CASE, f"nx={n}", f"ny={n}", "t_end=40",
                         "save_interval=1000000000", "monitor_interval=50",
                         f"reconstruction={'muscl' if order == 2 else 'none'}", mpi=args.mpi, force=args.force)
    return d / "final.npz"


def fields(dump, n):
    U = fenice.read_dump(dump)["U"]
    rho = U[:, 0].reshape(n, n)
    return U[:, 1].reshape(n, n) / rho, U[:, 2].reshape(n, n) / rho   # [j, i], row 0 at y = 0


def centrelines(u, v, n):
    """u(y) on x = 0.5 and v(x) on y = 0.5 at the cell centres, plus the wall values."""
    c = (np.arange(n) + 0.5) / n
    mid = lambda a, axis: a.take(n // 2, axis) if n % 2 else 0.5 * (a.take(n // 2 - 1, axis) + a.take(n // 2, axis))
    y = np.concatenate([[0.0], c, [1.0]])
    uc = np.concatenate([[0.0], mid(u, 1), [1.0]])     # lid: u = 1
    vc = np.concatenate([[0.0], mid(v, 0), [0.0]])
    return y, uc, vc


def stream_function(u, n):
    """psi(x, y) = integral of u dy from the bottom wall (cell-centre values, psi = 0 on the walls)."""
    h = 1.0 / n
    psi = np.cumsum(u, axis=0) * h - 0.5 * u * h
    return psi


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--grids", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    args = ap.parse_args()
    plt = study.use_style()

    inner = slice(1, -1)   # Ghia points without the wall values
    res = {}
    for order in args.orders:
        for n in args.grids:
            u, v = fields(run(n, order, args), n)
            y, uc, vc = centrelines(u, v, n)
            eu = np.sqrt(np.mean((np.interp(GHIA_Y[inner], y, uc) - GHIA_U[inner]) ** 2))
            vk = ~V_SUSPECT
            vk[0] = vk[-1] = False   # walls
            ev = np.sqrt(np.mean((np.interp(GHIA_X[vk], y, vc) - GHIA_V[vk]) ** 2))
            psi = stream_function(u, n)
            j, i = np.unravel_index(np.argmin(psi), psi.shape)
            vortex = ((i + 0.5) / n, (j + 0.5) / n, psi[j, i])
            res[(order, n)] = dict(y=y, uc=uc, vc=vc, eu=eu, ev=ev, vortex=vortex, u=u, v=v)
            print(f"      order {order}, {n:4d}^2: RMS error u {eu:.4f}, v {ev:.4f}; vortex at "
                  f"({vortex[0]:.4f}, {vortex[1]:.4f}), psi_min {vortex[2]:.5f}")
    print(f"      Ghia: vortex at ({GHIA_VORTEX[0]}, {GHIA_VORTEX[1]}), psi_min {GHIA_VORTEX[2]}")

    shades = {1: plt.cm.Oranges(np.linspace(0.45, 0.95, len(args.grids))),
              2: plt.cm.Blues(np.linspace(0.45, 0.95, len(args.grids)))}
    name = lambda order: "MUSCL" if order == 2 else "first order"

    def draw_centrelines(a1, a2, grids):
        for order in args.orders:
            for k, n in enumerate(args.grids):
                if n not in grids:
                    continue
                r = res[(order, n)]
                ls = "-" if order == 2 else (0, (4, 1.5))
                a1.plot(r["uc"], r["y"], color=shades[order][k], ls=ls, lw=1.1, label=f"{n}$^2$, {name(order)}")
                a2.plot(r["y"], r["vc"], color=shades[order][k], ls=ls, lw=1.1)
        a1.plot(GHIA_U, GHIA_Y, "o", ms=3.4, mfc="white", mec="#191919", mew=0.8, label="Ghia et al. (1982)", zorder=5)
        a2.plot(GHIA_X[~V_SUSPECT], GHIA_V[~V_SUSPECT], "o", ms=3.4, mfc="white", mec="#191919", mew=0.8, zorder=5)
        a2.plot(GHIA_X[V_SUSPECT], GHIA_V[V_SUSPECT], "x", ms=5, mew=1.2, color="#c0392b", zorder=5,
                label="Ghia, $x = 0.9063$ (likely misprint, not in the error)")
        a1.set_xlabel("$u$")
        a1.set_ylabel("$y$")
        a1.set_title("(a) $u$ on $x = 0.5$", loc="left")
        a2.set_xlabel("$x$")
        a2.set_title("(b) $v$ on $y = 0.5$", loc="left")

    def draw_streamlines(ax, letter):
        order, n = max(args.orders), max(args.grids)
        r = res[(order, n)]
        c = (np.arange(n) + 0.5) / n
        ax.imshow(np.hypot(r["u"], r["v"]), origin="lower", extent=(0, 1, 0, 1), cmap="magma", alpha=0.85)
        ax.streamplot(c, c, r["u"], r["v"], color="white", density=1.6, linewidth=0.5, arrowsize=0.5)
        ax.plot(*r["vortex"][:2], "o", ms=4.5, mfc="#2ecc71", mec="white", mew=0.6, label="vortex centre")
        ax.plot(*GHIA_VORTEX[:2], "+", ms=8, mew=1.4, color="#3498db", label="Ghia et al. (1982)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.set_xlabel("$x$")
        ax.grid(False)
        ax.set_title(rf"{letter} streamlines and $|\mathbf{{u}}|$, {n}$^2$", loc="left")

    # documentation: both centrelines and the convergence of the error
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(study.FULL, 2.6))
    draw_centrelines(a1, a2, args.grids)
    grids = np.array(args.grids, dtype=float)
    slopes = {}
    for order in args.orders:
        e = np.array([0.5 * (res[(order, n)]["eu"] + res[(order, n)]["ev"]) for n in args.grids])
        slopes[order] = np.polyfit(np.log(grids), np.log(e), 1)[0]
        a3.loglog(grids, e, "o-" if order == 2 else "s--", color=shades[order][-1], lw=1.1, ms=3.5)
    a3.loglog(grids, (grids / grids[0]) ** -1.0 * e[0], color="0.45", ls=":", lw=0.8, label="slope $-1$")
    a3.loglog(grids, (grids / grids[0]) ** -2.0 * e[0], color="0.45", ls="-.", lw=0.8, label="slope $-2$")
    a3.set_xticks(grids, [str(int(g)) for g in grids])
    a3.minorticks_off()
    a3.set_xlabel("cells per side")
    a3.set_title("(c) rms error against Ghia", loc="left")
    a3.text(0.04, 0.04, "fitted slopes:\n" + "\n".join(f"{name(o)} {-slopes[o]:.2f}" for o in args.orders),
            transform=a3.transAxes, fontsize=8, va="bottom")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    h3, l3 = a3.get_legend_handles_labels()
    fig.legend(h1 + h2 + h3, l1 + l2 + l3, loc="outside lower center", ncol=3, frameon=False, columnspacing=1.0)
    study.save(fig, STUDY, "cavity_validation.png", args.docs)

    # the paper: the two centrelines on the finest grids and the streamlines
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(study.FULL, 2.55), width_ratios=[1, 1.15, 1])
    draw_centrelines(a1, a2, args.grids[-1:])
    draw_streamlines(a3, "(c)")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncol=2, frameon=False, columnspacing=1.0)
    study.save(fig, STUDY, "cavity_panels.png")

    # documentation: the streamlines alone
    fig, ax = plt.subplots(figsize=(study.HALF + 0.4, study.HALF + 0.75))
    draw_streamlines(ax, "")
    ax.set_ylabel("$y$")
    ax.legend(loc="lower left", fontsize=8)
    study.save(fig, STUDY, "cavity_streamlines.png", args.docs)


if __name__ == "__main__":
    main()
