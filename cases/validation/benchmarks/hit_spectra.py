"""Shell histories for periodic HIT. Pass the compressible_hit results root."""
import argparse
from pathlib import Path

from fenice import study
import numpy as np

import fenice
from compressible_hit import GAMMA, MT, RT0, TAU, statistics


def spectra(field):
    """Project in Fourier space before shell sums to retain mixed Nyquist modes."""
    velocity = np.moveaxis(field["Velocity"].astype(float), -1, 0)
    n = field["nx"]
    if velocity.shape != (3, n, n, n):
        raise ValueError("Expected a cubic grid")
    k = np.fft.fftfreq(n, 1 / n)
    axes = np.ix_(k, k, k)[::-1]
    radius2 = sum(a*a for a in axes)
    shells = np.rint(np.sqrt(radius2)).astype(int).ravel()

    def power(x):
        return np.abs(x)**2

    def bins(x):
        return np.bincount(shells, weights=x.ravel())

    def transform(x):
        return np.fft.fftn(x, norm="forward")

    hats = [transform(v) for v in velocity]
    total = sum(power(v) for v in hats)
    longitudinal = power(sum(a*v for a, v in zip(axes, hats))) / np.maximum(radius2, 1)
    # Match the benchmark's central difference, including its zero at Nyquist.
    h = 2*np.pi/n
    div = sum(np.sin(a*h)/h*v for a, v in zip(axes, hats))
    temp = field["Pressure"].astype(float) / field["Density"]
    fluct = (temp-temp.mean()) / ((GAMMA-1)*RT0*MT**2)
    result = np.array([bins(np.maximum(total-longitudinal, 0)/2), bins(longitudinal/2),
                       bins(power(transform(fluct))), bins(power(TAU*div))])
    return result


def history(folder):
    times, rows = [], []
    for t, path in fenice.read_pvd(folder):
        field = fenice.read_vtr(path)
        if min(field["Density"].min(), field["Pressure"].min()) <= 0:
            raise ValueError(path)
        row = spectra(field)
        es, ed, var, div = row.sum(axis=1)
        np.testing.assert_allclose([2*(es+ed), var, div], np.array(statistics(field))[[0, 2, 3]],
                                   rtol=2e-5, atol=1e-12)
        times.append(t/TAU)
        rows.append(row)
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError(folder)
    return np.array(times), np.array(rows), field["nx"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/hit_spectra"))
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--replot", action="store_true", help="read saved shell histories only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {}
    for pvd in sorted(args.root.glob("*/n*/*/*/*.pvd")):
        scheme, grid, model = pvd.relative_to(args.root).parts[:3]
        name = f"{scheme}_{grid}_{model}"
        print(name, flush=True)
        if args.replot:
            n = int(grid[1:])
            table = np.loadtxt(args.out / f"{name}.csv", delimiter=",", skiprows=1)
            rows = table.reshape(-1, int(table[:, 1].max())+1, 6)
            groups.setdefault(n, {})[scheme, model] = rows[:, 0, 0], rows[:, :, 2:].transpose(0, 2, 1)
            continue
        t, data, n = history(pvd.parent)
        if grid != f"n{n}":
            raise ValueError(pvd)
        k = np.arange(data.shape[-1])
        table = np.column_stack([np.repeat(t, len(k)), np.tile(k, len(t)),
                                 data.transpose(0, 2, 1).reshape(-1, 4)])
        np.savetxt(args.out / f"{name}.csv", table, delimiter=",", comments="",
                   header="t_tau,k,E_sol,E_dil,T_variance,div_variance")
        groups.setdefault(n, {})[scheme, model] = t, data
    if not groups:
        parser.error("No snapshot collections found")
    plt = study.use_style()
    models = {"les": ("Smagorinsky", "#006da8", "-"), "dmm1": ("DMM-1", "#21834f", "-."),
              "no_model": ("No model", "#bf511b", "--")}
    schemes = {"ssp_rk2": "MUSCL / SSP-RK2", "weno5_rk3": "WENO5-Z / SSP-RK3"}
    for n, runs in groups.items():
        fig, axes = plt.subplots(4, 3, figsize=(study.FULL, 7.6), sharex=True, sharey="row")
        multiple = len({scheme for scheme, model in runs}) > 1
        for (scheme, model), (t, data) in runs.items():
            label, color, line = models[model]
            if multiple:
                label = schemes.get(scheme, scheme) + r" $\cdot$ " + label
                line = "--" if scheme.startswith("weno") else "-"
            for column, time in enumerate((1, 2, 4)):
                i = np.argmin(abs(t-time))
                if abs(t[i]-time) > 1e-5:
                    raise ValueError(f"Missing t/tau = {time} for {scheme}, {model}")
                for ax, y in zip(axes[:, column], data[i]):
                    ax.loglog(np.arange(1, n//2+1), y[1:n//2+1], label=label,
                              color=color, ls=line, lw=1.1)
        for ax, time in zip(axes[0], (1, 2, 4)):
            ax.set_title(rf"$t/\tau={time}$", loc="left")
        for ax, label in zip(axes[:, 0], (r"$E_{\mathrm{sol}}(k)$", r"$E_{\mathrm{dil}}(k)$",
                                          r"$E_{T'/T_{\mathrm{ref}}}(k)$",
                                          r"$\tau^2 E_{\nabla\cdot u}(k)$")):
            ax.set_ylabel(label)
        for ax in axes[-1]:
            ax.set_xlabel(r"Shell $k$")
            ax.set_xlim(1, n//2)
            ax.set_xticks(2**np.arange(0, int(np.log2(n)), 2 if n > 32 else 1))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
        title = r"Compressible HIT  $\cdot$  $" + str(n) + "^3$"
        if not multiple:
            scheme = next(iter(runs))[0]
            title += r"  $\cdot$  " + schemes.get(scheme, scheme)
        fig.suptitle(title)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
                   ncol=2 if multiple else 3, frameon=False)
        path = study.save(fig, "hit_spectra", f"compressible_hit_spectra_{n}.png", args.docs)
        (args.out / f"n{n}.png").write_bytes(path.read_bytes())
        plt.close(fig)


if __name__ == "__main__":
    main()
