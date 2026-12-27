"""3-D Taylor-Green vortex (Re = 1600, Ma = 0.1): transition to turbulence on a coarse grid.

    python cases/validation/benchmarks/taylor_green_3d.py            # 32^3 and 64^3 (the 64^3 run takes minutes)
    python cases/validation/benchmarks/taylor_green_3d.py --skip-64  # 32^3 only
    python cases/validation/benchmarks/taylor_green_3d.py --grids 32 64 96 128 192 --vorticity-n 192 --card --fine --docs

Runs the "Taylor-Green Vortex 3D" case to t = 20 into results/validation/taylor_green_3d/n<N>/
(existing runs are reused; --force re-runs them):

1. every grid of --grids (default 32^3, the case default, and 64^3) with the volume-average
   monitor (``monitor_interval``); 32^3, 96^3 and the --vorticity-n grid also write snapshots;
2. kinetic energy E_k(t) and its dissipation rate eps = -dE_k/dt (from the monitor), plus the
   resolved physical dissipation 2 nu zeta (enstrophy, from the snapshots), against the
   DNS peak eps ~ 0.0127 at t ~ 9 (van Rees et al. 2011; Wang et al. 2013);
3. vorticity magnitude |omega| on the box faces and on the periodic plane x = 0 at four times
   (from the --vorticity-n grid).

The grids are deliberately coarse: the case is a 3-D bug check (vortex stretching, the
dissipation peak, the energy cascade), not a converged DNS.

Figures: taylor_green_3d_validation.png and taylor_green_3d_vorticity.png. The pictures of the fields on a finer grid, and the
animation of the vortices: taylor_green_3d_fields.py.
"""

import numpy as np

import fenice
from fenice import study

STUDY, CASE = "taylor_green_3d", "Taylor-Green Vortex 3D"
NU = 1.0 / 1600.0
L = 2.0 * np.pi
DNS_PEAK = (9.0, 0.0127)      # (t, eps_max), spectral DNS 512^3 at Re = 1600
SNAP_TIMES = (0.0, 4.0, 8.0, 12.0)


def read_monitor(case_dir):
    d = fenice.read_monitor(case_dir)
    t, ke = d["t"], d["kinetic_energy"]
    return t, ke, -np.gradient(ke, t)


def read_vtr(path):
    f = fenice.read_vtr(path)   # fields indexed [k, j, i] = [z, y, x]
    return f["Density"], f["Velocity"]


def vorticity(vel):
    """Periodic 2nd-order central differences; arrays are indexed [k, j, i] = [z, y, x]."""
    n = vel.shape[0]
    h = L / n
    d = lambda f, ax: (np.roll(f, -1, ax) - np.roll(f, 1, ax)) / (2 * h)
    u, v, w = vel[..., 0], vel[..., 1], vel[..., 2]
    return np.stack([d(w, 1) - d(v, 0), d(u, 0) - d(w, 2), d(v, 2) - d(u, 1)], axis=-1)


def snapshots(case_dir):
    return fenice.read_pvd(case_dir)


def velocity_gradient(vel):
    """g[i][j] = du_i/dx_j by periodic central differences; arrays are indexed [k, j, i] = [z, y, x]."""
    h = L / vel.shape[0]
    d = lambda f, ax: (np.roll(f, -1, ax) - np.roll(f, 1, ax)) / (2 * h)
    return [[d(vel[..., i], 2 - j) for j in range(3)] for i in range(3)]


# one blue per resolution, light to dark (the resolution is ordered), with a line style each as a second cue
SHADES = {32: ("#93c1f2", (0, (1.2, 1.2))), 64: ("#4f97e4", (0, (4, 1.5))), 96: ("#1f66c2", (0, (6, 1.5, 1, 1.5))),
          128: ("#0b3a75", (0, (9, 1.5))), 192: ("#04142b", "-"), "fine": ("#b34919", "-")}
FINE_N = 192            # the run of taylor_green_3d_fields.py, key "fine": WENO5-Z, the other runs MUSCL
FINE_RUN = f"q{FINE_N}"   # its folder


def validation_figure(plt, energy, dissipation, resolved):
    """Energy decay and dissipation rate against time. energy, dissipation: {n: (t, E_k/E_k(0))}, {n: (t, -dE_k/dt)};
    resolved: {n: (t, 2 nu zeta)}. Also used to redraw the figure from data read off an older image."""
    from matplotlib.lines import Line2D
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(study.FULL, 2.75))
    for n, (t, y) in energy.items():
        c, ls = SHADES.get(n, ("#7f8c8d", "-"))
        a1.plot(t, y, color=c, ls=ls, lw=1.4)
    for n, (t, y) in dissipation.items():
        c, ls = SHADES.get(n, ("#7f8c8d", "-"))
        a2.plot(t, y, color=c, ls=ls, lw=1.4)
    for n, (t, y) in resolved.items():
        step = max(1, len(t) // 40)   # about 40 markers per curve
        c = SHADES.get(n, ("#7f8c8d", "-"))[0]
        a2.plot(t[::step], y[::step], "o", ms=3.2, mfc="white", mec=c, mew=1.0)
    a2.plot(*DNS_PEAK, "*", color="#191919", ms=9, mec="white", mew=0.6, zorder=6)
    a1.set_title(r"(a) kinetic energy $E_k(t)/E_k(0)$", loc="left")
    a2.set_title(r"(b) dissipation rate $\varepsilon$", loc="left")
    for a in (a1, a2):
        a.set_xlim(0, 20)
        a.set_xlabel("$t$")
    a2.set_ylim(0, None)
    hs = [Line2D([], [], color=SHADES[n][0], ls=SHADES[n][1], lw=1.4, 
                 label=f"${FINE_N}^3$, WENO5-Z" if n == "fine" else f"${n}^3$") for n in SHADES if n in energy]
    hs += [Line2D([], [], color="0.3", lw=1.4, label=r"total, $-\mathrm{d}E_k/\mathrm{d}t$"),
           Line2D([], [], color="0.3", ls="none", marker="o", ms=3.2, mfc="white", mew=1.0, label=r"resolved, $2\nu\zeta$"),
           Line2D([], [], color="#191919", ls="none", marker="*", ms=9, mec="white", mew=0.6, label="DNS peak")]
    fig.legend(handles=hs, loc="outside lower center", ncol=5 if len(hs) > 7 else len(hs), frameon=False, columnspacing=1.1, handlelength=2.2)
    return fig


def pick_snapshot(shots, ts, om):
    """Keep |omega| of the snapshot closest to each of SNAP_TIMES."""
    for target in SNAP_TIMES:
        if target not in shots or abs(ts - target) < abs(shots[target][0] - target):
            shots[target] = (ts, np.linalg.norm(om, axis=-1))


def cube_faces(ax, field, vmax):
    """Paint the three visible faces of the periodic box (x = 2pi, y = 0, z = 2pi) with |omega|."""
    n = field.shape[0]
    g = np.linspace(0, L, n)
    A, B = np.meshgrid(g, g, indexing="ij")
    import matplotlib.pyplot as plt
    cmap, norm = plt.cm.magma, plt.Normalize(0, vmax)
    face = lambda f: cmap(norm(f))
    # field[k, j, i]; rasterized: thousands of small tiles, with hairlines between them and megabytes of paths as vectors
    flat = dict(shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False, rasterized=True)
    ax.plot_surface(np.full_like(A, L), A, B, facecolors=face(field[:, :, -1].T), **flat)
    ax.plot_surface(A, np.zeros_like(A), B, facecolors=face(field[:, 0, :].T), **flat)
    ax.plot_surface(A, B, np.full_like(A, L), facecolors=face(field[-1, :, :].T), **flat)
    ax.set_box_aspect((1, 1, 1), zoom=1.17)
    ax.view_init(elev=24, azim=-58)
    ax.set_axis_off()


def vorticity_figure(plt, shots, vmax=None):
    """|omega| at the four times of SNAP_TIMES: the box above, the plane x = 0 below, one colour bar beside them (its end: vmax)."""
    extend = "max" if vmax else "neither"
    vmax = vmax or max(np.percentile(f, 99.5) for _, f in shots.values())
    fig = plt.figure(figsize=(study.FULL, 3.25), layout="none")
    left, width, gap = 0.065, 0.193, 0.018
    for c, target in enumerate(SNAP_TIMES):
        ts, f = shots[target]
        x = left + c * (width + gap)
        cube_faces(fig.add_axes([x, 0.52, width, 0.40], projection="3d"), f, vmax)
        fig.text(x + width / 2, 0.945, f"$t = {ts:.1f}$", ha="center")
        ax = fig.add_axes([x, 0.125, width, width * study.FULL / 3.25])
        im = ax.imshow(f[:, :, 0], origin="lower", extent=(0, L, 0, L), cmap="magma", vmin=0, vmax=vmax, interpolation="bilinear")
        ax.grid(False)
        ax.set_xticks([0, L / 2, L], ["0", r"$\pi$", r"$2\pi$" if c == 3 else ""])
        ax.set_yticks([0, L / 2, L], ["0", r"$\pi$", r"$2\pi$"] if c == 0 else [])
        ax.set_xlabel("$y$", labelpad=1)
        if c == 0:
            ax.set_ylabel("$z$", labelpad=0)
    fig.colorbar(im, cax=fig.add_axes([left + 4 * width + 3 * gap + 0.02, 0.125, 0.014, 0.76]), label=r"$|\omega|$", extend=extend)
    return fig


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--grids", type=int, nargs="+", default=[32, 64], metavar="N",
                    help="grids of the energy / dissipation curves (default: 32 64)")
    ap.add_argument("--skip-64", action="store_true", help="same as --grids 32")
    ap.add_argument("--vorticity-n", type=int, default=32, metavar="N",
                    help="grid of the vorticity figure (default 32); its run keeps snapshots and joins the curves")
    ap.add_argument("--card", action="store_true", help="run the grids from 96^3 on on the graphics card")
    ap.add_argument("--fine", action="store_true", help="add the 192^3 WENO5-Z run of taylor_green_3d_fields.py (run that first)")
    args = ap.parse_args()
    plt = study.use_style()
    nv = args.vorticity_n
    grids = sorted(set([32] if args.skip_64 else args.grids) | {32, nv})

    # Every grid to t = 20 with the monitor; 32^3, 96^3 and the vorticity grid also keep snapshots
    runs, case_dirs = {}, {}
    for n in grids:
        save = 100 if n == 32 else 1000000000
        more = (["write_interval_time=0.4"] if n in (nv, 96) and n != 32 else [])   # 96^3: read by spectra_application.py + (["device=gpu"] if args.card and n >= 96 else [])
        d = study.run_cached(STUDY, f"n{n}", CASE, f"nx={n}", f"ny={n}", f"nz={n}",
                             f"monitor_interval={5 if n == 32 else 10}", f"save_interval={save}", *more,
                             mpi=args.mpi, force=args.force, done="*/*_monitor.csv")
        case_dirs[n] = study.case_output(d)
        runs[n] = read_monitor(case_dirs[n])
        t, ke, eps = runs[n]
        k = int(np.argmax(eps))
        print(f"      {n}^3: E_k(20)/E_k(0) = {ke[-1] / ke[0]:.3f}, peak eps = {eps[k]:.4f} at t = {t[k]:.2f}")

    if args.fine:
        case_dirs["fine"] = study.case_output(study.study_dir(STUDY) / FINE_RUN)
        runs["fine"] = read_monitor(case_dirs["fine"])

    # Resolved (physical) dissipation 2 nu zeta from the snapshots (32^3, the vorticity grid and the fine run)
    resolved, shots = {}, {}
    for n in sorted({32, nv}) + (["fine"] if args.fine else []):
        t_s, eps_phys = [], []
        for ts, path in snapshots(case_dirs[n]):
            rho, vel = read_vtr(path)
            om = vorticity(vel)
            t_s.append(ts)
            eps_phys.append(NU * np.mean(rho * np.sum(om ** 2, axis=-1)))
            if n == nv:
                pick_snapshot(shots, ts, om)
        resolved[n] = (np.array(t_s), np.array(eps_phys))

    energy = {n: (t, ke / ke[0]) for n, (t, ke, eps) in runs.items()}
    dissipation = {n: (t, eps) for n, (t, ke, eps) in runs.items()}
    fig = validation_figure(plt, energy, dissipation, resolved)
    study.save(fig, STUDY, "taylor_green_3d_validation.png", args.docs)

    fig = vorticity_figure(plt, shots)
    study.save(fig, STUDY, "taylor_green_3d_vorticity.png")


if __name__ == "__main__":
    main()
