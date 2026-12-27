"""Planar nozzle mesh study. Use the same reservoir and outlet on every grid.

Mesh scales multiply the size field of cases/cd_nozzle/cd_nozzle.geo.
Report section statistics over t = 40 to 60, sampled every 0.2.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from importlib import metadata
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from cd_nozzle import BACK, P0, T0, against_theory, cut, height, invert, shock_location, shock_state, static
from fenice import read_vtu, study

STUDY = "unstructured/cd_nozzle_convergence"
SCALES = ("0.25", "0.375", "0.5625", "0.75", "1.0", "1.333333")
ORDERS = ("MUSCL", "First")


def simulate(pair):
    scale, order = pair
    mesh = study.study_dir(STUDY) / f"mesh_{scale}.msh"
    settings = ("reconstruction=muscl", "time_scheme=ssprk2") if order == "MUSCL" else ()
    return study.run_cached(STUDY, f"{order}_{scale}", "cd_nozzle",
                            f"mesh_file={mesh.resolve().as_posix()}", "t_end=60",
                            "write_interval_time=0.2", *settings, threads=3 if float(scale) < .5 else 1)


def generate(geo, mesh, scale):
    cmd = ["gmsh"]
    env = os.environ.copy()
    if os.name == "nt":
        try:
            files = metadata.files("gmsh") or []
        except metadata.PackageNotFoundError:
            files = []
        script = next((f for f in files if f.name == "gmsh"), None)
        if script is not None:
            cmd = [sys.executable, str(Path(script.locate()).resolve())]
        for f in files:
            if f.suffix == ".dll" and f.name.lower().startswith("gmsh"):
                env["PATH"] = str(Path(f.locate()).resolve().parent) + os.pathsep + env["PATH"]
                break
    subprocess.run([*cmd, str(geo), "-2", "-clscale", scale, "-o", str(mesh)], env=env, check=True)


def runs():
    geo = Path(__file__).resolve().parents[2] / "cd_nozzle" / "cd_nozzle.geo"
    for scale in SCALES:
        mesh = study.study_dir(STUDY) / f"mesh_{scale}.msh"
        if not mesh.exists():
            generate(geo, mesh, scale)
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(simulate, product(SCALES, ORDERS)))


def sample(folder):
    files = sorted(folder.glob("*/*.vtu"), key=lambda f: int(f.stem.split("_")[-1]))
    if len(files) != 301:
        raise ValueError(f"{folder}: expected 301 snapshots, found {len(files)}")
    mesh = read_vtu(files[-1])
    # Resolve the shock with dense cuts, and the smooth regions with uniform cuts.
    x = np.unique(np.round(np.r_[np.arange(-1.99, 4., .02), np.linspace(2.1, 2.9, 401),
                                  -1.999, 0., 3.999], 6))
    cuts = [cut(mesh, xi) for xi in x]
    ids = np.concatenate([i for i, _ in cuts])
    dy = np.concatenate([w for _, w in cuts])
    offsets = np.cumsum([0] + [len(i) for i, _ in cuts[:-1]])

    def integral(field):
        return np.add.reduceat(dy*field[ids], offsets)

    widths = np.add.reduceat(dy, offsets)
    samples, inventory, spread = [], [], []
    for path in files[-101:]:
        data = read_vtu(path)
        m, p = data["Mach"], data["Pressure"]
        if not (np.isfinite(m).all() and (p > 0).all() and (data["Density"] > 0).all()):
            raise ValueError(path)
        flux = data["Density"]*data["Velocity"][:, 0]
        if not samples:
            tri = data["points"][data["connectivity"].reshape(-1, 3), :2]
            u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            areas = .5*np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0])
        inventory.append(np.sum(areas*data["Density"]))
        spread.append(np.maximum(0., integral(p*p)/widths - (integral(p)/widths)**2))
        samples.append((integral(m)/widths, integral(p)/widths, integral(flux),
                        integral(flux*p/static(m))/integral(flux)))
    values = np.asarray(samples)
    return len(mesh["Mach"]), x, values, np.asarray(inventory), np.asarray(spread)


def crossing(x, mach, target):
    hits = np.flatnonzero((mach[:-1] >= target) & (mach[1:] < target))
    if not hits.size:
        raise ValueError(f"Shock does not cross Mach {target}")
    i = hits[-1]
    return x[i] + (x[i+1]-x[i])*(mach[i]-target)/(mach[i]-mach[i+1])


XS = shock_location()
CRITICAL, RECOVERY, _ = shock_state(XS)
M1 = invert(height(XS)/.5, True)
M2 = invert(height(XS)/CRITICAL, False)
CHOKED = .5*P0*np.sqrt(1.4/T0)*(5/6)**3


def analyze(folder, scale, order):
    n, x, values, inventory, spread = sample(folder)
    m, p, q, pt = values.mean(axis=0)
    xs = (x >= 2.1) & (x <= 2.9)
    downstream = (x >= 3.) & (x < 3.99)
    mx = values[:, 0, :][:, xs]
    limits = M2 + np.array([.9, .5, .1])*(M1-M2)
    positions = np.array([[crossing(x[xs], row, y) for y in limits] for row in mx])
    front, middle, back = positions.T
    t = np.arange(200, 301)*.2
    np.savetxt(folder / "history.csv", np.c_[t, middle, back-front, values[:, 2, 0], values[:, 2, -1], inventory],
               delimiter=",", header="t,shock,width,mdot_in,mdot_out,inventory", comments="")
    # Section-mean pressure fluctuation in time distinguishes unsteadiness
    # from persistent variation across the channel.
    pressure = values[:, 1, :][:, downstream]
    def rms(window):
        return 100*np.sqrt(np.mean(window.var(axis=0)))/BACK
    np.savetxt(folder / "profile.csv", np.c_[x, m, p, q, pt, values[:, 1].std(axis=0)],
               delimiter=",", header="x,M,p,mdot,p0_mass_weighted,p_std", comments="")
    row = dict(order=order, scale=scale, cells=n, throat_mach=m[x == 0][0],
               shock=middle.mean(), shock_std=middle.std(), width=(back-front).mean(),
               mass_throat=q[x == 0][0], end_gap_pct=100*abs(q[-1]/q[0]-1),
               loss_pct=100*(1-pt[-1]/pt[0]), p_rms_pct=rms(pressure),
               p_rms_40_50_pct=rms(pressure[:50]), p_rms_50_60_pct=rms(pressure[50:]),
               cross_p_rms_pct=100*np.sqrt(spread[:, downstream].mean())/BACK,
               net_storage_pct=100*(inventory[-1]-inventory[0])/(20*CHOKED),
               shock_drift=middle[-25:].mean()-middle[:25].mean())
    print(order, n, *(f"{key}={value:.6g}" for key, value in list(row.items())[3:]), flush=True)
    return row, x, m, p


def plot(results, docs=False):
    plt = study.use_style()
    fig, axes = plt.subplots(3, 2, figsize=(study.FULL, 6.7), sharex=True)
    metrics = [("shock", r"Shock midpoint $x_s$", XS),
               ("width", r"Shock width $\Delta x_{10-90}$", None),
               ("mass_throat", r"Throat mass flow $\dot m$", CHOKED),
               ("loss_pct", r"Total pressure loss (\%)", 100*(1-RECOVERY)),
               ("end_gap_pct", r"End flow mismatch (\%)", None),
               ("p_rms_pct", r"Downstream pressure RMS (\%)", None)]
    for ax, (key, title, target) in zip(axes.flat, metrics):
        for order, label, colour, marker in (("First", "First order", "#166998", "o"),
                                             ("MUSCL", "MUSCL + SSP-RK2", "#b34919", "s")):
            rows = [r for r, *_ in reversed(results) if r["order"] == order]
            cells = [r["cells"] for r in rows]
            ax.plot(cells, [r[key] for r in rows], color=colour, marker=marker, ms=4,
                    mfc="white", label=label)
        if target is not None:
            ax.axhline(target, color=".2", ls="--", label="Quasi-1D theory")
        ax.set_title(title)
        ax.set_xscale("log")
        ax.set_xticks(cells, [f"{n/1000:.{int(n < 1e4)}f}" for n in cells])
        ax.minorticks_off()
        if key in ("end_gap_pct", "p_rms_pct"):
            ax.set_ylim(bottom=-.005)
    for ax in axes[-1]:
        ax.set_xlabel("Half-domain cells (thousands)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    study.save(fig, STUDY, "cd_nozzle_convergence.png" if docs else "convergence.png", docs=docs)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", action="store_true", help="also copy the figures into docs/img/")
    docs = parser.parse_args().docs
    results = [analyze(folder, *pair) for folder, pair in zip(runs(), product(SCALES, ORDERS))]
    with (study.study_dir(STUDY) / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0][0].keys())
        writer.writeheader()
        writer.writerows(r[0] for r in results)
    plot(results, docs)
    finest = study.study_dir(STUDY)
    against_theory([(finest / f"{order}_{SCALES[0]}", label, color) for order, label, color in
                    (("First", "First order", "#166998"), ("MUSCL", "MUSCL + SSP-RK2", "#b34919"))], STUDY, "cd_nozzle_quasi1d.png", docs)
    print("Reference", XS, CHOKED, 100*(1-RECOVERY))


if __name__ == "__main__":
    main()

