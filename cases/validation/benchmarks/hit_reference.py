"""Same-realization reference for the compressible HIT study: a fine run from the same initial field, box-filtered to the coarse grid.

    python cases/validation/benchmarks/compressible_hit.py --grid 512 --models no_model --per-turnover 2 --mpi 16
    python cases/validation/benchmarks/hit_reference.py results/validation/compressible_hit/ssp_rk2/n512/no_model/les_compressible_hit 128

Every grid starts from the cell average of one analytic field, so a fine run averaged over blocks of cells is the coarse run's own field with the
unresolved scales still in it. The statistics of that filtered field are the reference of the coarse runs of compressible_hit.py (--grid N): the
realization is the same and no curve is digitized. The filter is the block average of the density-weighted velocity over the coarse cells. The
fine run's own scheme error stays in the reference, so it is only as good as the fine grid is resolved.
"""
import csv
from pathlib import Path

import numpy as np

import fenice
from fenice import study
from compressible_hit import COLUMNS, TAU, statistics
from hit_filters import restrict

MODELS = (("les", "Smagorinsky", "#006da8", "-"), ("dmm1", "DMM-1", "#21834f", "-."), ("no_model", "No model", "#bf511b", "--"))


def filtered_statistics(field, n):
    """The statistics of compressible_hit.py on the fine field averaged over blocks of cells down to n^3, density-weighted for the velocity."""
    rho = field["Density"].astype(float)
    u = np.moveaxis(field["Velocity"].astype(float), -1, 0)
    if rho.shape != (len(rho),) * 3 or not np.all(rho > 0):
        raise ValueError("Expected a physical cubic field")
    average = restrict(len(rho), n)["box"]
    d = average(rho)
    v = np.stack([average(rho * q) for q in u]) / d
    return statistics({"Density": d, "Velocity": np.moveaxis(v, 0, -1), "Pressure": average(field["Pressure"].astype(float)), "nx": n})


def reference(folder, n):
    """Rows (t / tau, kinetic energy over its initial value, enstrophy, temperature variance, dilatation) of the filtered fine run, and its grid size."""
    rows = []
    for t, path in fenice.read_pvd(folder):
        print(Path(path).name, flush=True)
        field = fenice.read_vtr(path)
        nf = int(field["nx"])
        rows.append((t / TAU, *filtered_statistics(field, n)))
    data = np.array(rows)
    if len(data) < 2 or not np.isfinite(data).all() or not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f"Invalid time series in {folder}")
    data[:, 1] /= data[0, 1]
    return data, nf


def compare(ref, runs, out):
    """RMS difference of each coarse run from the reference at the reference times, and the difference at the last time."""
    header = ["run"] + [f"{c}_rms" for c in COLUMNS] + [f"{c}_end" for c in COLUMNS]
    rows = [header]
    for name, run in runs.items():
        target = np.column_stack([np.interp(ref[:, 0], run[:, 0], y) for y in run[:, 1:].T])
        diff = target - ref[:, 1:]
        rows.append([name, *(f"{x:.6g}" for x in np.sqrt(np.mean(diff**2, axis=0))), *(f"{x:.6g}" for x in diff[-1])])
    out.write_bytes(("\n".join(",".join(r) for r in rows) + "\n").encode())
    print("\n".join(",".join(r) for r in rows))


def plot(ref, runs, nf, n, scheme, docs):
    plt = study.use_style()
    fig, axes = plt.subplots(2, 2, figsize=(study.FULL, 4.8))
    fig.suptitle(rf"Compressible HIT  $\cdot$  ${n}^3$ against the ${nf}^3$ run filtered to ${n}^3$")
    titles = (r"Kinetic energy  $\langle u_i u_i\rangle/\langle u_i u_i\rangle_0$", r"Enstrophy  $\tau^2\langle\omega_i\omega_i\rangle$",
              r"Temperature variance  $\sigma_T^2/[(\gamma-1)T_0 M_{t0}^2]^2$", r"Dilatation  $\tau^2\langle(\nabla\cdot u)^2\rangle$")
    for q, (ax, title) in enumerate(zip(axes.flat, titles), 1):
        ax.plot(ref[:, 0], ref[:, q], color="#222831", lw=1.1, marker=".", ms=3, label=rf"${nf}^3$ filtered to ${n}^3$")
        for name, label, color, style in MODELS:
            if name in runs:
                ax.plot(runs[name][:, 0], runs[name][:, q], color=color, ls=style, label=f"{label} ${n}^3$")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlim(-0.04, 4.04)
        ax.set_xlabel(r"$t/\tau$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    study.save(fig, f"compressible_hit/{scheme}", f"compressible_hit_reference_{nf}_{n}.png", docs)
    plt.close(fig)


def check():
    """Block averaging of a field that is constant on blocks leaves it unchanged; a density-weighted mean is not the plain mean."""
    close = np.testing.assert_allclose
    rng = np.random.default_rng(3)
    n, r = 8, 4
    shape = (n,) * 3
    rho = 1 + 0.2 * rng.random(shape)
    u = rng.standard_normal((*shape, 3))
    p = 1 + 0.1 * rng.random(shape)
    coarse = {"Density": rho, "Velocity": u, "Pressure": p, "nx": n}
    up = lambda a: np.kron(a, np.ones((r, r, r)))
    fine = {"Density": up(rho), "Velocity": np.stack([up(u[..., i]) for i in range(3)], -1), "Pressure": up(p), "nx": n * r}
    close(filtered_statistics(fine, n), statistics(coarse), rtol=1e-12)
    # two blocks of density 1 and 3 with opposite velocity: the filtered velocity is the mass-weighted mean, 1/2
    f = {"Density": np.ones((16,) * 3), "Velocity": np.zeros((16, 16, 16, 3)), "Pressure": np.ones((16,) * 3), "nx": 16}
    f["Density"][..., ::2] = 3
    f["Velocity"][..., 0] = np.where(np.arange(16) % 2 == 0, -1.0, 1.0)
    d = restrict(16, 8)["box"](f["Density"])
    v = restrict(16, 8)["box"](f["Density"] * f["Velocity"][..., 0]) / d
    close(d, 2)
    close(v, -0.5)
    print("Block-average statistics checks passed")


def main():
    ap = study.parser(__doc__)
    ap.add_argument("fine", type=Path, nargs="?", help="folder of the fine no-model run (its .pvd)")
    ap.add_argument("coarse", type=int, nargs="?", help="cells per side of the coarse runs")
    ap.add_argument("--scheme", default="ssp_rk2", help="results folder of the coarse runs (compressible_hit.py --scheme)")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
        if not args.fine:
            return
    if not args.fine or not args.coarse:
        ap.error("Pass the fine run folder and the coarse grid size")
    study_name = f"compressible_hit/{args.scheme}"
    out = study.study_dir(study_name) / f"n{args.coarse}"
    runs = {m[0]: np.loadtxt(out / f"{m[0]}.csv", delimiter=",", skiprows=1) for m in MODELS if (out / f"{m[0]}.csv").exists()}
    if not runs:
        ap.error(f"No coarse history in {out}: run compressible_hit.py --grid {args.coarse} first")
    ref, nf = reference(args.fine, args.coarse)
    with (out / f"reference_{nf}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t_tau", *COLUMNS])
        writer.writerows(ref)
    compare(ref, runs, out / f"reference_{nf}_rmse.csv")
    plot(ref, runs, nf, args.coarse, args.scheme, args.docs)


if __name__ == "__main__":
    main()
