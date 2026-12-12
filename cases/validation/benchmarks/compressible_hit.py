"""Decaying compressible HIT at Mt = 0.6 and Re_lambda = 100.

    python cases/validation/benchmarks/compressible_hit.py --threads 8

All runs use MUSCL with Superbee and SSP-RK2 from the same initial field.
The CSV contains only the filtered 512^3 DNS digitized from the vector paths in
Fig. 3 of Taglialatela, De Stefano and Schmidmayer, "Towards Large Eddy Simulations
of Multiphase Compressible Flows". Its initial realization differs from ours.
"""
from pathlib import Path

import numpy as np

import fenice
from fenice import study

STUDY = "compressible_hit/ssp_rk2"
GAMMA, MT, LAMBDA = 1.4, 0.6, 0.5
RT0 = 1173.0 * 1200.0 * (GAMMA - 1) / GAMMA
URMS = MT * np.sqrt(GAMMA * RT0 / 3)
TAU = LAMBDA / URMS
COLUMNS = ("energy", "enstrophy", "temperature_variance", "dilatation")


def statistics(field):
    """Normalized volume means using periodic central differences on the snapshot grid."""
    u, v, w = np.moveaxis(field["Velocity"], -1, 0)
    h = 2 * np.pi / field["nx"]

    def d(a, axis):
        return (np.roll(a, -1, axis) - np.roll(a, 1, axis)) / (2 * h)

    # Arrays are ordered z, y, x. Use mean square velocity without density weighting.
    omega2 = (d(w, 1) - d(v, 0))**2 + (d(u, 0) - d(w, 2))**2 + (d(v, 2) - d(u, 1))**2
    div = d(u, 2) + d(v, 1) + d(w, 0)
    rt = field["Pressure"] / field["Density"]
    return (np.mean(u * u + v * v + w * w),
            np.mean(omega2) * TAU**2,
            np.var(rt) / ((GAMMA - 1) * RT0 * MT**2)**2,
            np.mean(div**2) * TAU**2)


def history(folder, n):
    samples = []
    for t, path in fenice.read_pvd(folder):
        field = fenice.read_vtr(path)
        if (field["nx"], field["ny"], field["nz"]) != (n, n, n):
            raise ValueError(f"Unexpected grid in {path}")
        if not (field["Density"].min() > 0 and field["Pressure"].min() > 0):
            raise ValueError(f"Nonphysical state in {path}")
        samples.append((t / TAU, *statistics(field)))
    data = np.array(samples)
    data[:, 1] /= data[0, 1]   # kinetic energy over its initial value
    if len(samples) < 2 or not np.isfinite(data).all() or not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f"Invalid time series in {folder}")
    if not np.allclose(data[[0, -1], 0], [0, 4], atol=1e-6):
        raise ValueError(f"Expected four turnover times in {folder}")
    return data


def compare(runs, dns, out):
    """RMS difference at equal turnover times, interpolating the filtered DNS."""
    rows = ["run," + ",".join(COLUMNS)]
    for name, run in runs.items():
        target = np.column_stack([np.interp(run[:, 0], dns[:, 0], y) for y in dns[:, 1:].T])
        rms = np.sqrt(np.mean((run[:, 1:] - target)**2, axis=0))
        rows.append(name + "," + ",".join(f"{r:.8g}" for r in rms))
    print("\n".join(rows))
    (out / ("rmse_dynamic.csv" if "dmm1" in runs else "rmse.csv")).write_bytes(("\n".join(rows) + "\n").encode())


def plot(runs, dns, n, docs):
    plt = study.use_style()
    fig, axes = plt.subplots(2, 2, figsize=(study.FULL, 4.8))
    fig.suptitle(r"Compressible HIT  $\cdot$  MUSCL with Superbee  $\cdot$  SSP-RK2  $\cdot$  CFL 0.35")
    titles = (r"Kinetic energy  $\langle u_i u_i\rangle/\langle u_i u_i\rangle_0$",
              r"Enstrophy  $\tau^2\langle\omega_i\omega_i\rangle$",
              r"Temperature variance  $\sigma_T^2/[(\gamma-1)T_0 M_{t0}^2]^2$",
              r"Dilatation  $\tau^2\langle(\nabla\cdot u)^2\rangle$")
    for q, (ax, title) in enumerate(zip(axes.flat, titles), 1):
        ax.plot(dns[:, 0], dns[:, q], color="#222831", lw=1.1, marker=".", ms=3, label=r"Filtered DNS $512^3$")
        for name, label, color, style in (("les", "Smagorinsky" if "dmm1" in runs else "LES", "#006da8", "-"),
                                          ("dmm1", "DMM-1", "#21834f", "-."),
                                          ("no_model", "No model", "#bf511b", "--")):
            if name not in runs:
                continue
            run = runs[name]
            ax.plot(run[:, 0], run[:, q], color=color, ls=style, label=label + " $" + str(n) + "^3$")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(-0.04, 4.04)
        ax.set_xlabel(r"$t/\tau$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2 if "dmm1" in runs else 3, frameon=False)
    suffix = "_dynamic" if "dmm1" in runs else ""
    study.save(fig, STUDY, f"compressible_hit_{n}{suffix}.png", docs)
    plt.close(fig)


def main():
    parser = study.parser(__doc__)
    parser.add_argument("--grid", type=int, default=128, help="cells per side")
    parser.add_argument("--dynamic", action="store_true", help="include the DMM-1 mixed model")
    args = parser.parse_args()
    n = args.grid
    out = study.study_dir(STUDY) / f"n{n}"
    out.mkdir(exist_ok=True)
    runs = {}
    modes = ["les", "no_model"]
    if args.dynamic:
        modes.append("dmm1")
    for mode in modes:
        model = ["les_model=dmm1"] if mode == "dmm1" else []
        run = study.run_cached(STUDY, f"n{n}/{mode}", "LES Compressible HIT", f"nx={n}", f"ny={n}", f"nz={n}",
                               "reconstruction=muscl", "muscl_limiter=Superbee", "time_scheme=SSP Runge-Kutta 2",
                               "cfl=0.35", f"use_les={mode != 'no_model'}", *model, "save_interval=1000000", "monitor_interval=10",
                               f"write_interval_time={TAU/10:.16g}", force=args.force, mpi=args.mpi)
        folder = study.case_output(run)
        monitor = fenice.read_monitor(folder)
        for key in ("mass", "total_energy"):
            values = monitor[key]
            drift = np.max(np.abs(values / values[0] - 1))
            print(f"{mode} maximum relative {key} drift = {drift:.3e}")
        runs[mode] = history(folder, n)
        np.savetxt(out / f"{mode}.csv", runs[mode], delimiter=",", comments="",
                   header="t_tau," + ",".join(COLUMNS))
    dns = np.loadtxt(Path(__file__).with_name("compressible_hit_fig3.csv"), delimiter=",", skiprows=1)
    compare(runs, dns, out)
    plot(runs, dns, n, args.docs)


if __name__ == "__main__":
    main()
