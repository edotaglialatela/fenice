"""NACA 0012, Re_c=100000 and 5 degrees. Two wall treatments on the same grid."""
import json
import xml.etree.ElementTree as ET

import numpy as np

import fenice
from fenice import study

STUDY, CASE = "les_naca0012", "LES NACA 0012"
DOI = "https://doi.org/10.1007/978-3-030-39647-3_38"
# Ferrer et al. (2020), Table 1, compressible P=4. Section 3 specifies the periodic span.
REFERENCE = {"Cl": 0.575, "Cd": 0.025}
PILOT = ("nx=120", "ny=72", "nz=3", "Lx=5", "Ly=3", "ibm_cx=1.5", "ibm_cy=1.5",
         "monitor_interval=10", "save_interval=500", "t_end=6")


def average(t, values, start, end):
    """Trapezoid rule with interpolated ends for unequal time steps."""
    if not t[0] <= start < end <= t[-1]:
        raise ValueError("Monitor does not cover the averaging window")
    times = np.r_[start, t[(t > start) & (t < end)], end]
    v = np.interp(times, t, values)
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(times)) / (end - start))


def loads(d, start, end):
    t = d["t"]
    mid = 0.5 * (start + end)
    if not np.all(np.diff(t) > 0) or not np.isfinite([d["Cl"], d["Cd"]]).all():
        raise ValueError("Invalid load history")
    result = {}
    for key, target in REFERENCE.items():
        values = d[key]
        mean = average(t, values, start, end)
        variance = average(t, (values - mean)**2, start, end)
        result[key] = dict(mean=mean, rms_fluctuation=variance**0.5,
                           reference=target, error_percent=100 * (mean / target - 1),
                           first_half=average(t, values, start, mid), second_half=average(t, values, mid, end))
    return result


def diagnostics(case_dir, xq, yq):
    """Cross-span variation of velocity in a fixed near-wake box and cut-cell diagnostics."""
    pvd = next(case_dir.glob("*.pvd"))
    rows = []
    for frame in ET.parse(pvd).iter("DataSet"):
        a = fenice.read_vtr(case_dir / frame.get("file"))
        x = 0.5 * (a["x"][1:] + a["x"][:-1]) - xq
        y = 0.5 * (a["y"][1:] + a["y"][:-1]) - yq
        wake = (x[None, :] > 0.8) & (x[None, :] < 1.8) & (abs(y[:, None]) < 0.35)
        wall = a["WallMask"] > 0
        if not wall.any() or not wake.any():
            raise ValueError("Missing wall or wake")
        # Flag contamination at the outer boundaries before comparing forces.
        rho = a["Density"]
        outer = max(np.max(abs(rho[:, (0, -1), :] - 1)), np.max(abs(rho[:, :, (0, -1)] - 1)))
        velocity = a["Velocity"][:, wake, :]
        z_rms = np.sqrt(np.mean(np.sum(np.var(velocity, axis=0), axis=-1)))
        fallback = a["WallModelFallback"] > 0
        yp = a["MatchingYPlus"][wall & ~fallback]
        rows.append([float(frame.get("timestep")), z_rms, wall.sum(), fallback.sum(),
                     np.median(yp) if yp.size else 0, np.mean(a["SGSViscosityRatio"][:, wake]), outer])
    data = np.asarray(rows)
    if not np.isfinite(data).all() or len(data) < 2:
        raise ValueError("Invalid diagnostic history")
    np.savetxt(case_dir.parent / "diagnostics.csv", data, delimiter=",", comments="",
               header="t,wake_span_rms,wall_cells,fallback_cells,median_matching_y_plus,wake_mean_sgs_ratio,max_outer_density_change")
    if data[:, 6].max() > 0.08:
        raise ValueError(f"Outer density differs by more than 8% from freestream in {case_dir}")
    return data


def plot(histories, start, end, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    colors = {"equilibrium": "#006d77", "resolved": "#b45309"}
    names = {"equilibrium": "Equilibrium wall", "resolved": "Molecular shear"}
    styles = {"equilibrium": "-", "resolved": (0, (4, 3))}
    for ax, key in zip(axes, REFERENCE):
        for label, (d, _) in histories.items():
            keep = d["t"] >= 0.25
            ax.plot(d["t"][keep], d[key][keep], color=colors[label], label=names[label],
                    linestyle=styles[label], lw=1.5)
        ax.axhline(REFERENCE[key], color="#343a40", ls="--", label="Ferrer et al. mean")
        ax.set_ylabel("Lift coefficient" if key == "Cl" else "Drag coefficient")
    for label, (_, data) in histories.items():
        axes[2].plot(data[:, 0], data[:, 1], marker="o", linestyle=styles[label], color=colors[label], ms=3)
    axes[2].set(ylabel="Wake variation across z\n(velocity RMS / U∞)", xlabel="Convective time   t U∞ / c")
    axes[2].set_yscale("symlog", linthresh=1e-8)
    for ax in axes:
        ax.axvspan(start, end, color="#e2e8f0", alpha=0.55, zorder=-1)
        ax.grid(alpha=0.2)
        ax.set_xlim(0, end)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(ncol=3, fontsize=9, loc="best")
    fig.suptitle("NACA 0012   •   Re = 100,000   •   5°   •   Mean loads over shaded interval")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = study.parser(__doc__)
    ap.add_argument("--full", action="store_true", help="run the case mesh through t=30")
    args = ap.parse_args()
    start, end = (15., 30.) if args.full else (3., 6.)
    xq, yq = (2.5, 3.) if args.full else (1.5, 1.5)
    prefix = "full_" if args.full else ""
    report = dict(source=DOI, table="1, compressible P=4", interval=[start, end],
                  grid=[640, 480, 8] if args.full else [120, 72, 3], results={})
    histories = {}
    # End each budget chunk on a scheduled snapshot. A full-size VTR is about 197 MB.
    settings = ("save_interval=2000",) if args.full else PILOT
    for model in ("equilibrium", "resolved"):
        tag = prefix + model if args.full else ("slip_equilibrium" if model == "equilibrium" else "slip_molecular")
        directory = study.run_cached(STUDY, tag, CASE, *settings,
                                     f"ibm_wall_model={model}", mpi=args.mpi, force=args.force)
        folder = study.case_output(directory)
        d = fenice.read_monitor(folder)
        # Unit density, chord and speed give q_infinity times planform area = 0.05.
        if not (np.allclose(d["Cd"], d["Fx"] / 0.05) and np.allclose(d["Cl"], d["Fy"] / 0.05)):
            raise ValueError("Check airfoil force normalization")
        stats = loads(d, start, end)
        data = diagnostics(folder, xq, yq)
        stats.update(max_outer_density_change=float(data[:, 6].max()),
                     max_fallback_cells=int(data[:, 3].max()),
                     peak_wake_span_rms=float(data[:, 1].max()),
                     final_wake_span_rms=float(data[-1, 1]),
                     final_median_matching_y_plus=float(data[-1, 4]) if model == "equilibrium" else None)
        histories[model] = d, data
        report["results"][model] = stats
    root = study.study_dir(STUDY)
    text = json.dumps(report, indent=2, allow_nan=False)
    (root / (prefix + "comparison.json")).write_text(text + "\n", encoding="utf-8")
    print(text)
    plot(histories, start, end, root / (prefix + "comparison.png"))


if __name__ == "__main__":
    main()
