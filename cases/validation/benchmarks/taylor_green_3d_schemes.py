"""3-D Taylor-Green vortex (Re = 1600): MUSCL against WENO5-Z, spectra to the Nyquist wavenumber.

    python cases/validation/benchmarks/taylor_green_3d_schemes.py            # 32^3 and 64^3, two schemes
    python cases/validation/benchmarks/taylor_green_3d_schemes.py --fine     # and 192^3 (the runs of the two scripts below)
    python cases/validation/benchmarks/taylor_green_3d_schemes.py --docs     # also docs/img/

Runs the "Taylor-Green Vortex 3D" case to t = 20 into results/validation/taylor_green_3d/<scheme>_n<N>/ (cached):
with --fine also the 192^3 runs of taylor_green_3d.py (MUSCL) and taylor_green_3d_fields.py (WENO5-Z);
`muscl` (the case default: Van Leer, SSP-RK2) and `weno5` (SSP-RK3, which the WENO schemes need), with the monitor and
snapshots. Figure:

* taylor_green_3d_schemes.png: dissipation rate -dE_k/dt of the two schemes on every grid against the DNS peak
  (van Rees et al. 2011), the shell spectrum E(k) of the velocity at the peak of the dissipation (finest grid, log-log, up to
  the Nyquist shell n/2), and the decay of E(k) of the WENO5-Z run at five times.

The peak values, the time of the peak and the share of the dissipation added by the scheme go to the output
(share = (-dK/dt - 2 nu Z)/(-dK/dt) with the spectral enstrophy Z of the snapshot nearest to the peak).
"""
import sys
from pathlib import Path

import numpy as np

import fenice
from fenice import spectra, study

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taylor_green_3d import CASE, DNS_PEAK, FINE_N, FINE_RUN, L, NU, read_vtr  # noqa: E402

STUDY = "taylor_green_3d"
SCHEMES = {   # label: (sets, colour)
    "muscl": ("MUSCL (Van Leer, RK2)", (), "#2980b9"),
    "weno5": ("WENO5-Z (RK3)", ("reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3"), "#8e44ad"),
}
DECAY_TIMES = (4.0, 8.0, 12.0, 16.0, 20.0)


def run(scheme, n):
    if n == FINE_N:
        return study.case_output(study.study_dir(STUDY) / {"muscl": f"n{n}", "weno5": FINE_RUN}[scheme])
    sets = SCHEMES[scheme][1]
    # a snapshot about every 0.4 time units: 32^3 about 100 steps, 64^3 about 200 (RK2) / 150 (RK3)
    save = 100 if n == 32 else 200
    d = study.run_cached(STUDY, f"{scheme}_n{n}", CASE, f"nx={n}", f"ny={n}", f"nz={n}", *sets,
                         f"monitor_interval={5 if n == 32 else 10}", f"save_interval={save}", done="*/*_monitor.csv")
    return study.case_output(d)


def spectrum_at(series, t):
    ts = np.array([s[0] for s in series])
    i = int(np.argmin(np.abs(ts - t)))
    rho, vel = read_vtr(series[i][1])
    u, v, w = (vel[..., c] for c in range(3))
    return float(ts[i]), spectra.energy_spectrum(u, v, w, lengths=(L, L, L))


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--grids", type=int, nargs="+", default=[32, 64], metavar="N")
    ap.add_argument("--fine", action="store_true", help=f"add {FINE_N}^3, from the runs of taylor_green_3d.py and taylor_green_3d_fields.py")
    args = ap.parse_args()
    plt = study.use_style()
    grids = sorted(set(args.grids) | ({FINE_N} if args.fine else set()))
    nbig = grids[-1]

    runs = {}
    for sc in SCHEMES:
        for n in grids:
            case = run(sc, n)
            mon = fenice.read_monitor(case)
            t, ke = mon["t"], mon["kinetic_energy"]
            eps = -np.gradient(ke, t)
            runs[sc, n] = dict(case=case, t=t, ke=ke, eps=eps)

    rows = []
    peak = {}
    for (sc, n), r in runs.items():
        k = int(np.argmax(r["eps"]))
        series = fenice.read_pvd(r["case"])
        ts, s = spectrum_at(series, float(r["t"][k]))
        Z = s["enstrophy"]
        share = float((np.interp(ts, r["t"], r["eps"]) - 2 * NU * Z) / np.interp(ts, r["t"], r["eps"]))
        peak[sc, n] = dict(t_snap=ts, spec=(s["k"], s["E"]))
        rows.append(dict(scheme=sc, n=n, eps_peak=float(r["eps"][k]), t_peak=float(r["t"][k]),
                         ke_end=float(r["ke"][-1] / r["ke"][0]), numerical_share=share))
        print(f"{sc:6s} {n}^3: peak eps {r['eps'][k]:.4f} at t = {r['t'][k]:.2f}, E_k(20)/E_k(0) = {r['ke'][-1] / r['ke'][0]:.3f}, "
              f"numerical share {100 * share:.0f} %")
    fenice.write_summary("taylor_green_3d_schemes", {"rows": rows, "dns_peak": list(DNS_PEAK)})

    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(study.FULL, 2.75))
    ls = dict(zip(reversed(grids), ("-", "--", ":")))   # the finest grid solid
    for sc, (label, _, c) in SCHEMES.items():
        for n in grids:
            r = runs[sc, n]
            axs[0].plot(r["t"], r["eps"], ls[n], color=c, lw=1.4 if n == nbig else 1.0)
    axs[0].plot(*DNS_PEAK, "*", color="#2c3e50", ms=10, mec="white", zorder=5)
    axs[0].set_xlim(0, 20)
    axs[0].set_ylim(0, 0.0145)
    axs[0].set_xlabel("$t$")
    axs[0].set_title(r"(a) dissipation rate $-dE_k/dt$")

    def spectra_axes(ax, ymin, title):
        ax.loglog([3.0, 20.0], [0.35 * k ** (-5 / 3) for k in (3.0, 20.0)], "k--", lw=1)
        ax.axvline(nbig // 2, color="0.4", ls=":", lw=1)
        ax.set_ylim(ymin / 3, 0.5)
        ax.set_xlim(1.7, 1.15 * nbig // 2)
        ticks = [k for k in (2, 5, 10, 20, 50) if k <= nbig // 2]
        ax.set_xticks(ticks, [str(k) for k in ticks])
        ax.minorticks_off()
        ax.set_xlabel("shell $k$")
        ax.set_title(title)

    mark = "o-" if nbig <= 64 else "-"
    ymin = np.inf
    for sc, (label, _, c) in SCHEMES.items():
        k, E = peak[sc, nbig]["spec"]
        m = (k >= 2) & (k <= nbig // 2) & (E > 0)
        axs[1].loglog(k[m], E[m], mark, ms=2.5, color=c)
        ymin = min(ymin, E[m & (k >= 2)].min())
    spectra_axes(axs[1], ymin, "(b) $E(k)$ at the peak")

    series = fenice.read_pvd(runs["weno5", nbig]["case"])
    times = []
    ymin = np.inf
    for i, td in enumerate(DECAY_TIMES):
        ts, s = spectrum_at(series, td)
        k, E = s["k"], s["E"]
        m = (k >= 2) & (k <= nbig // 2) & (E > 0)
        times += axs[2].loglog(k[m], E[m], mark, ms=2.5, color=plt.cm.viridis(i / (len(DECAY_TIMES) - 1) * 0.9), label=f"{ts:.0f}")
        ymin = min(ymin, E[m & (k >= 2)].min())
    spectra_axes(axs[2], ymin, "(c) $E(k)$ in time, WENO5-Z")
    axs[2].legend(handles=times, title="$t$", loc="lower left", fontsize=7.5, title_fontsize=7.5, handlelength=1.4, labelspacing=0.2, borderpad=0.3)

    keys = [Line2D([], [], color=c, lw=2, label=label) for label, _, c in SCHEMES.values()]
    keys += [Line2D([], [], color="0.25", ls=ls[n], label=f"{n}$^3$") for n in grids]
    keys += [Line2D([], [], color="#2c3e50", marker="*", ms=9, mec="white", ls="", label="DNS peak"),
             Line2D([], [], color="k", ls="--", lw=1, label="slope $-5/3$"), Line2D([], [], color="0.4", ls=":", lw=1, label="Nyquist shell")]
    fig.legend(handles=keys, loc="outside lower center", ncol=4, frameon=False)
    study.save(fig, STUDY, "taylor_green_3d_schemes.png", args.docs, dpi=200)


if __name__ == "__main__":
    main()
