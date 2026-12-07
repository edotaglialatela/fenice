"""Cylinder at Re = 100 in a box with 1.7 % blockage, on an AMR mesh: loads, Strouhal number, vorticity and mesh.

    python cases/validation/benchmarks/cylinder_low_blockage.py          # results/validation/cylinder_low_blockage/
    python cases/validation/benchmarks/cylinder_low_blockage.py --docs   # also docs/img/cylinder_low_blockage.png

Runs the "IBM Cylinder Low Blockage AMR" case (16 x 12 box, 200 x 150 base mesh; speed indicator) twice to t = 60, unless
the runs exist: "l3" with three levels (20 cells per diameter at the body, OpenMP threads) and "l4" with four levels
(40 cells per diameter, MPI on 8 ranks by default).
Prints, for both, the mean drag, the lift amplitude and the Strouhal number over t >= 25: the dominant frequency of the
Hann-windowed lift spectrum, and the mean period between upward zero crossings of the lift.
Figure: cylinder_low_blockage.png (vorticity and AMR level of the l4 final state, lift histories, lift spectrum).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

import fenice
from fenice import study

CASE = "IBM Cylinder Low Blockage AMR"
D, T_ST = 0.2, 25.0
REF = (0.164, 0.166)   # Re = 100 (Williamson 1996; Park et al. 1998); Cd = 1.33-1.35 there
WINDOW = (2.4, 11.0, 4.6, 7.4)   # x0, x1, y0, y1 of the pictures
ZOOM = (2.6, 4.6, 5.4, 6.6)      # the body and the first part of the wake, at the finest cell size
BODY = (3.0, 6.0, 0.1)           # cylinder centre and radius (case.toml)


def spectrum(t, y, pad=32):
    tu = np.linspace(t[0], t[-1], 4 * len(t))
    c = np.interp(tu, t, y)
    c = c - c.mean()
    w = np.hanning(len(c))
    amp = 2.0 * np.abs(np.fft.rfft(c * w, pad * len(c))) / w.sum()
    return np.fft.rfftfreq(pad * len(c), tu[1] - tu[0]) * D, amp


def st_crossings(t, y):
    """St from the mean period between upward zero crossings of the (mean-free) signal."""
    y = y - 0.5 * (y.max() + y.min())
    i = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[i] - y[i] * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    return D / np.mean(np.diff(tc)), len(tc) - 1


def raster(snap, window, h):
    """Leaf values of a .vtu snapshot on a uniform grid of cell size h over the window: level, u, v."""
    x0, x1, y0, y1 = window
    nx, ny = int(round((x1 - x0) / h)), int(round((y1 - y0) / h))
    lev, u, v = (np.zeros((ny, nx)) for _ in range(3))
    vel = snap["Velocity"]
    keep = np.where((snap["x1"] > x0) & (snap["x0"] < x1) & (snap["y1"] > y0) & (snap["y0"] < y1))[0]
    for k in keep:
        i0, i1 = max(int(round((snap["x0"][k] - x0) / h)), 0), min(int(round((snap["x1"][k] - x0) / h)), nx)
        j0, j1 = max(int(round((snap["y0"][k] - y0) / h)), 0), min(int(round((snap["y1"][k] - y0) / h)), ny)
        lev[j0:j1, i0:i1], u[j0:j1, i0:i1], v[j0:j1, i0:i1] = snap["level"][k], vel[k, 0], vel[k, 1]
    return lev, u, v



RES = {"l3": ("#6aa8ee", (0, (4, 1.5)), "20 cells/D"), "l4": ("#0b3a75", "-", "40 cells/D")}


def overview_figure(plt, big, zoom, levels, t_end, lift, spectra):
    """Wake, near-body vorticity and refinement level of the 40 cells/D run, lift of both runs and their spectra.
    big, zoom: (field, extent) with field a vorticity array (first row at the bottom) or an RGB picture already coloured (first row at the top: the
    figure redrawn from an older image); levels: (integer array, extent); lift: {"l3"|"l4": (t, Cl)}; spectra: {"l3"|"l4": (St, amplitude, St of the peak)}."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def image(ax, field, ext, cmap, lim):
        if field.ndim == 3:   # already coloured
            ax.imshow(field, extent=ext, aspect="equal", interpolation="bilinear")
            return ScalarMappable(Normalize(-lim, lim), cmap)
        return ax.imshow(field, origin="lower", extent=ext, cmap=cmap, vmin=-lim, vmax=lim, aspect="equal")

    def body(ax):
        ax.add_patch(plt.Circle(BODY[:2], BODY[2], facecolor="0.55", edgecolor="k", lw=0.6, zorder=5))
        ax.grid(False)

    fig = plt.figure(figsize=(study.FULL, 5.9))
    gs = fig.add_gridspec(3, 2, height_ratios=(1.05, 1.0, 1.0), wspace=0.12)
    a0 = fig.add_subplot(gs[0, :])
    sm = image(a0, *big, "RdBu_r", 4)
    body(a0)
    a0.set_xlim(big[1][0], big[1][1])
    a0.set_ylim(big[1][2], big[1][3])
    a0.set_title(f"(a) vorticity $\\omega$ at $t = {t_end:.0f}$, 40 cells per diameter at the body", loc="left")
    fig.colorbar(sm, cax=a0.inset_axes([1.015, 0, 0.018, 1]), ticks=[-4, -2, 0, 2, 4])
    az = fig.add_subplot(gs[1, 0])
    sm = image(az, *zoom, "RdBu_r", 20)
    body(az)
    az.set_title("(b) $\\omega$ near the body", loc="left")
    fig.colorbar(sm, cax=az.inset_axes([1.03, 0, 0.04, 1]), ticks=[-20, -10, 0, 10, 20])
    al = fig.add_subplot(gs[1, 1])
    lev, ext = levels
    top = int(lev.max())
    cmap = ListedColormap(plt.get_cmap("viridis")(np.linspace(0, 1, top + 1)))
    norm = BoundaryNorm(np.arange(-0.5, top + 1), top + 1)
    al.imshow(lev, origin="lower", extent=ext, cmap=cmap, norm=norm, aspect="equal", interpolation="nearest")
    body(al)
    al.set_title("(c) refinement level", loc="left")
    fig.colorbar(ScalarMappable(norm, cmap), cax=al.inset_axes([1.03, 0, 0.04, 1]), ticks=range(top + 1))
    for a in (a0, az, al):
        a.set_xlabel("$x$")
    a0.set_ylabel("$y$")
    az.set_ylabel("$y$")
    al.set_ylabel("$y$")
    a2 = fig.add_subplot(gs[2, 0])
    for k, (t, cl) in lift.items():
        c, ls, lab = RES[k]
        late = t >= 40
        a2.plot(t[late], cl[late], color=c, ls=ls, lw=1.0)
    a2.set_xlim(40, 60)
    a2.set_xlabel("$t$")
    a2.set_title("(d) lift coefficient $C_l$", loc="left")
    a3 = fig.add_subplot(gs[2, 1])
    a3.axvspan(*REF, color="0.85", lw=0)
    for k, (st, amp, peak) in spectra.items():
        c, ls, lab = RES[k]
        a3.plot(st, amp, color=c, ls=ls, lw=1.3)
        a3.plot(peak, np.interp(peak, st, amp), "o", color=c, ms=3.5)
    a3.set_xlim(0.150, 0.182)
    a3.set_ylim(0, None)
    a3.set_xlabel(r"$\mathrm{St} = fD/u_\infty$")
    a3.set_title(r"(e) amplitude spectrum of $C_l$, $t \geq 25$", loc="left")
    hs = [Line2D([], [], color=RES[k][0], ls=RES[k][1], lw=1.3, label=f"{RES[k][2]}, St $= {spectra[k][2]:.4f}$")
          for k in ("l3", "l4")]
    hs.append(Patch(color="0.85", label=f"literature, {REF[0]}--{REF[1]}"))
    fig.legend(handles=hs, loc="outside lower center", ncol=3, frameon=False, columnspacing=1.2)
    return fig


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    r3 = study.run_cached("cylinder_low_blockage", "l3", CASE, mpi=0, threads=16, force=args.force,
                          done="*/*_monitor.csv")
    out3 = study.case_output(r3)
    ck = next(out3.glob("*_restart.npz"))
    r4 = study.run_cached("cylinder_low_blockage", "l4", CASE, "amr_max_level=4", mpi=args.mpi or 8, force=args.force,
                          done="*/*_monitor.csv")
    out4 = study.case_output(r4)
    d3, d4 = fenice.read_monitor(out3), fenice.read_monitor(out4)
    res = {}
    for name, d, cells in (("l3", d3, 20), ("l4", d4, 40)):
        t, cl, cd = d["t"], d["Cl"], d["Cd"]
        late = t >= T_ST
        st_f, a_f = spectrum(t[late], cl[late])
        m = (st_f > 0.05) & (st_f < 0.4)
        st_spec = st_f[m][np.argmax(a_f[m])]
        st_zc, n = st_crossings(t[late], cl[late])
        res[name] = (st_f, a_f, st_spec)
        print(f"{name} ({cells} cells/D), t >= {T_ST:g}: Cd = {cd[late].mean():.4f}, lift amplitude = "
              f"{0.5 * (cl[late].max() - cl[late].min()):.4f}, St = {st_spec:.4f} (spectrum), {st_zc:.4f} "
              f"(zero crossings, {n} periods)")
    print(f"literature, Re = 100: St = {REF[0]}-{REF[1]}, Cd = 1.33-1.35")
    t3, t4 = d3["t"], d4["t"]
    st_f, a_f, st_spec = res["l4"]

    snap = fenice.read_vtu(fenice.read_pvd(out4)[-1][1])
    n_leaf, levels = len(snap["level"]), np.bincount(snap["level"])
    print(f"l4 final mesh: {n_leaf} leaves, per level {levels.tolist()}; uniform 40 cells/D equivalent "
          f"{int(16 / 0.005) * int(12 / 0.005)} cells")
    h = 0.01
    lev, u, v = raster(snap, WINDOW, h)
    # the leaves are piecewise constant: smooth the velocity over about one coarse-wake cell before differentiating
    u, v = gaussian_filter(u, 4.0), gaussian_filter(v, 4.0)
    w_z = np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0)
    # near the body: finest cell size, 2.5 cells of smoothing, so the boundary layer is not widened
    hz = 0.005
    levz, uz, vz = raster(snap, ZOOM, hz)
    uz, vz = gaussian_filter(uz, 2.5), gaussian_filter(vz, 2.5)
    wz = np.gradient(vz, hz, axis=1) - np.gradient(uz, hz, axis=0)

    fig = overview_figure(plt, (w_z, WINDOW), (wz, ZOOM), (levz, ZOOM), t4[-1],
                          {"l3": (t3, d3["Cl"]), "l4": (t4, d4["Cl"])}, {k: res[k] for k in ("l3", "l4")})
    study.save(fig, "cylinder_low_blockage", "cylinder_low_blockage.png", args.docs)

    # spectral analysis of the shedding from the two runs: lift, drag (at 2 f) and St from a sliding window
    WIN = 12.0
    fig2, grid = plt.subplots(2, 2, figsize=(study.FULL, 4.16))
    axs, zoom = [grid[0, 0], grid[1, 0], grid[1, 1]], grid[0, 1]
    for (name, d, color, lab) in (("l3", d3, "#2980b9", "20 cells/D"), ("l4", d4, "#c0392b", "40 cells/D")):
        t, cl, cd = d["t"], d["Cl"], d["Cd"]
        late = t >= T_ST
        sl, al_ = spectrum(t[late], cl[late])
        span = t[late][-1] - t[late][0]
        sd, ad = spectrum(t[late], cd[late])
        m = (sl > 0.05) & (sl < 0.4)
        f1, a1_ = sl[m][np.argmax(al_[m])], al_[m].max()
        md = (sd > 0.2) & (sd < 0.7)
        f2, a2_ = sd[md][np.argmax(ad[md])], ad[md].max()
        m3 = (sl > 0.4) & (sl < 0.7)
        f3 = sl[m3][np.argmax(al_[m3])]
        cs, ss = [], []
        for t0 in np.arange(T_ST, t[-1] - WIN + 1e-9, 1.0):
            w = (t >= t0) & (t <= t0 + WIN)
            s, a = spectrum(t[w], cl[w])
            mm = (s > 0.05) & (s < 0.4)
            cs.append(t0 + WIN / 2)
            ss.append(s[mm][np.argmax(a[mm])])
        print(f"{name}: record {span:.1f} time units, {span * f1 / D:.1f} periods, dSt = {D / span:.4f}; lift St = {f1:.4f} "
              f"(amp {a1_:.3f}), third harmonic at {f3:.3f}; drag peak {f2:.4f} = {f2 / f1:.3f} f, amp {a2_:.4f}; "
              f"sliding {WIN:g}: St {min(ss):.4f}-{max(ss):.4f}")
        axs[0].semilogy(sl, al_, color=color, lw=1.3, label=lab)
        axs[1].semilogy(sd, ad, color=color, lw=1.3, label=lab)
        axs[2].plot(cs, ss, color=color, lw=1.3, label=lab)
    axs[0].axvspan(*REF, color="#27ae60", alpha=0.5, lw=0, label="literature St")
    axs[2].axhspan(*REF, color="#27ae60", alpha=0.5, lw=0, label="literature St")
    # the detail: the lift peak on a linear scale, with the literature band at its true width
    zoom.axvspan(*REF, color="#27ae60", alpha=0.35, lw=0)
    zoom.axvline(REF[0], color="#1e8449", lw=1.0)
    zoom.axvline(REF[1], color="#1e8449", lw=1.0)
    ymax = 0
    for name, d, color, lab in (("l3", d3, "#2980b9", "20 cells/D"), ("l4", d4, "#c0392b", "40 cells/D")):
        s_, a_ = spectrum(d["t"][d["t"] >= T_ST], d["Cl"][d["t"] >= T_ST])
        i_ = np.argmax(np.where((s_ > 0.05) & (s_ < 0.4), a_, 0))
        zoom.plot(s_, a_, color=color, lw=1.6, label=f"{lab}: peak {s_[i_]:.4f}")
        zoom.plot(s_[i_], a_[i_], "o", color=color, ms=4)
        ymax = max(ymax, a_[i_])
    ymax *= 1.18
    zoom.annotate(f"literature\n{REF[0]}-{REF[1]}", xy=(sum(REF) / 2, ymax * 0.55), xytext=(0.1515, ymax * 0.82),
                  fontsize=8, color="#1e8449", arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.9))
    zoom.set_xlim(0.150, 0.182)
    zoom.set_ylim(0, ymax)
    zoom.set_xlabel(r"$\mathrm{St}=fD/u_\infty$")
    zoom.set_ylabel("amplitude of $C_l$")
    zoom.set_title("lift, detail of the peak")
    zoom.grid(True, ls="--", alpha=0.5)
    zoom.legend(loc="upper right")
    axs[0].set_xlim(0, 0.7)
    axs[1].set_xlim(0, 0.7)
    for a in axs[:2]:
        a.set_ylim(1e-6, 1)
        a.set_xlabel(r"$\mathrm{St}=fD/u_\infty$")
    axs[0].set_ylabel("amplitude of $C_l$")
    axs[1].set_ylabel("amplitude of $C_d$")
    axs[2].set_xlabel("centre of the window")
    axs[2].set_ylabel(r"St (window of 12 time units)")
    axs[2].set_ylim(0.15, 0.19)
    axs[0].set_title("lift")
    axs[1].set_title("drag")
    axs[2].set_title("sliding window")
    for a in axs:
        a.grid(True, ls="--", alpha=0.5)
        a.legend(loc="upper right")
    study.save(fig2, "cylinder_low_blockage", "cylinder_low_blockage_spectra.png", args.docs)


if __name__ == "__main__":
    main()
