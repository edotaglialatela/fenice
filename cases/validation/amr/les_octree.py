"""LES through level jumps: decaying compressible turbulence with a fixed refined box in the middle of a periodic cube.

    python cases/validation/amr/les_octree.py             # results/validation/les_octree/  (about two minutes)

The case "LES Compressible HIT" (Smagorinsky) on 32^3 and 64^3 cells, and on 32^3 with the middle half of each side one level finer (its
cells are those of 64^3). Every leaf has the filter width of its own size.

Bands, set before the first run:
* the kinetic energy of the adaptive run lies between those of the two uniform runs at every monitored time after the first tenth of the run;
* its mass and its total energy change by less than 1e-12 of their value: the closure's flux is conservative across the jumps.
Reported: the kinetic energy inside the box against the uniform runs' in the same box, and in a shell of one coarse cell inside the box's
faces against the box's core, relative to the 64^3 run (how far from the jump the finer scales are still missing).
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fenice
from fenice import study

STUDY, CASE = "les_octree", "LES Compressible HIT"
A, B = np.pi / 2, 3 * np.pi / 2
BOX = " ".join([f"{A + 1e-6!r} {B - 1e-6!r}"] * 3)
RUNS = {"uniform32": ["nx=32", "ny=32", "nz=32"], "uniform64": ["nx=64", "ny=64", "nz=64"],
        "octree": ["nx=32", "ny=32", "nz=32", "use_amr=true", "amr_max_level=1", "amr_criterion=1e6", f"amr_force_box={BOX}"]}


def cells(folder):
    """Kinetic energy per volume, volume and centre of every cell of the final state."""
    z = np.load(folder / "final.npz")
    U = z["U"]
    if "leaf_meta" in z.files:
        m = z["leaf_meta"]
        x = 0.5 * (m[:, [0, 2, 4]] + m[:, [1, 3, 5]])
        v = np.prod(m[:, [1, 3, 5]] - m[:, [0, 2, 4]], axis=1)
    else:
        n = round(len(U) ** (1 / 3))
        c = (np.arange(n) + 0.5) * 2 * np.pi / n
        x = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)[:, ::-1]
        v = np.full(len(U), (2 * np.pi / n) ** 3)
    return 0.5 * (U[:, 1] ** 2 + U[:, 2] ** 2 + U[:, 4] ** 2) / U[:, 0], v, x


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    os.environ.setdefault("FENICE_NO_PIN", "1")   # the runs go side by side: pinned, all of them would sit on the first cores
    with ThreadPoolExecutor(3) as pool:
        runs = dict(zip(RUNS, pool.map(lambda k: study.run_cached(STUDY, k, CASE, *RUNS[k], "save_interval=1000000000", "monitor_interval=2",
                                                                  threads=args.threads or 4, force=args.force), RUNS)))
    mon = {k: fenice.read_monitor(study.case_output(d)) for k, d in runs.items()}
    t = mon["octree"]["t"]
    v0 = {"octree": (2 * np.pi / 32) ** 3}   # the adaptive monitor's columns are cell means times the volume of a base cell
    e = {k: np.interp(t, m["t"], m["kinetic_energy"] / v0.get(k, 1.0)) for k, m in mon.items()}
    late = t > 0.1 * t[-1]
    lo, hi = np.minimum(e["uniform32"], e["uniform64"]), np.maximum(e["uniform32"], e["uniform64"])
    inside = (e["octree"] >= lo) & (e["octree"] <= hi)
    at = [np.searchsorted(t, f * t[-1]) for f in (0.0, 0.25, 0.5, 0.75)] + [len(t) - 1]
    for k in RUNS:
        print(f"  {k:10s} kinetic energy at 0, 1, 2, 3, 4 turnover times: " + "  ".join(f"{e[k][i]:.5g}" for i in at))
    fine = cells(runs["uniform64"])
    for name, lo_d in (("box", 0.0), ("shell", None), ("core", 2 * np.pi / 32)):
        row = []
        for k in RUNS:
            q, v, x = cells(runs[k])
            depth = np.minimum(x - A, B - x).min(1)
            pick = depth > lo_d if lo_d is not None else (depth > 0) & (depth < 2 * np.pi / 32)
            row.append((q[pick] * v[pick]).sum() / v[pick].sum())
        print(f"  {name:6s} mean kinetic energy at the end over the 64^3 run's: 32^3 {row[0] / row[1]:.4f}, octree {row[2] / row[1]:.4f}")
    drift = {q: abs(mon["octree"][q][-1] / mon["octree"][q][0] - 1) for q in ("mass", "total_energy")}
    ok = [bool(inside[late].all()), max(drift.values()) < 1e-12]
    print(f"[{'PASS' if ok[0] else 'FAIL'}] kinetic energy between the uniform runs' at {int(inside[late].sum())} of {int(late.sum())} times")
    print(f"[{'PASS' if ok[1] else 'FAIL'}] drift of mass {drift['mass']:.1e}, of total energy {drift['total_energy']:.1e} (below 1e-12)")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
