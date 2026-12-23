"""Turbulent flow in an immersed round pipe with the equilibrium wall model, against the friction law of smooth pipes.

    python cases/validation/benchmarks/les_pipe.py --quick      # do the closure and the wall model act? (about a minute)
    python cases/validation/benchmarks/les_pipe.py              # the scored run (long: a batch job)
    python cases/validation/benchmarks/les_pipe.py --octree     # the same on an adaptive mesh whose core is one level coarser (also with --quick)
    python cases/validation/benchmarks/les_pipe.py --mpi 8      # on MPI ranks (the uniform mesh splits into strips of its 46 rows, two at least)
    python cases/validation/benchmarks/les_pipe.py --octree --together --threads 12     # both scored runs side by side

A body force along the periodic z axis fixes the friction velocity (0.05) and the friction Reynolds number (1000 on the radius); the bulk
velocity is the result. The friction law 1 / sqrt(f) = 2 log10(Re sqrt(f)) - 0.8 gives U_bulk / u_tau = 18.97. 16 cells per radius, bulk Mach about 0.2.

Bands, set before the first run:
* --quick: the wall model's sample exists on at least 95 % of the wall cells, its height is above 30 wall units (median), and the
  mean eddy viscosity in the fluid is above the molecular one.
* scored (the run starts on the log profile, so a short run passes without showing anything: only the full length, some 450 R / U_bulk, counts), mean
  over the second half of the run: U_bulk / u_tau within 5 % of the law; mean wall shear within 2 % of the one that balances the body force; its change
  between the third and the fourth quarter below 1 %; cross-stream velocity (rms) above 0.3 u_tau: the flow is still turbulent.
* --octree: the bands above and U_bulk within 2 % of the uniform run's; with --quick, at least 5 % of the pipe's volume on the coarser level.
"""
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fenice
from fenice import study

STUDY = "les_pipe"
# (the block's outer sides cut their cells to the fluid fraction 0.6: small cells in the narrow gap to the domain's sides are unstable)
R, HALF, UT, RET, LZ = 0.35, 0.5 - 3.6 / 46, 0.05, 1000.0, 2.0
MU, G = UT * R / RET, 2.0 * UT ** 2 / R
LAW = float(np.sqrt(8.0) * (2.0 * np.log10(2.0 * RET * np.sqrt(8.0)) - 0.8))
P = 25.0 / 1.4
WALL = f"({R} - sqrt((x-0.5)^2+(y-0.5)^2))"
FADE = f"(1 - ((x-0.5)^2+(y-0.5)^2)/{R ** 2!r})"
MEAN = f"{UT}*(2.44*ln(1+{0.4 * UT / MU!r}*{WALL})+7.3*(1-exp(-{UT / MU / 11.0!r}*{WALL})))"
CASE = f"""[case]
name = "Pipe LES"
description = "turbulent flow in an immersed round pipe, equilibrium wall model"
gui = false
requires_3d = true
[mesh]
Lx = 1.0
Ly = 1.0
Lz = {LZ}
nx = 46
ny = 46
nz = 92
[physics]
use_viscous = true
use_les = true
les_model = "smagorinsky"
ibm_wall_model = "equilibrium"
mu = {MU!r}
use_bodyforce = true
gx = 0.0
gy = 0.0
gz = {G!r}
[source]
source_E = "{-G * UT * LAW!r}"
[boundaries]
bc_xmin = "no_slip"
bc_xmax = "no_slip"
bc_ymin = "no_slip"
bc_ymax = "no_slip"
bc_zmin = "periodic"
bc_zmax = "periodic"
rho_in = 1.0
p_out = {P!r}
[numerics]
riemann_solver = "HLLC (Low-Mach Thornber)"
reconstruction = "muscl"
muscl_limiter = "Van Leer"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.45
[run]
t_end = 160.0
write_interval_time = 2.0
save_interval = 1000000000
monitor_interval = 100
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_shape = "Airfoil"
ibm_file = "block.dat"
ibm_chord = {2 * HALF!r}
ibm_cx = {0.5 - 0.5 * HALF!r}
ibm_cy = 0.5
[initial]
state = {{ rho = 1.0, u = 0.0, v = 0.0, p = {P!r}, w = 0.0 }}
[[initial.region]]
shape = "cylinder"
center = [0.5, 0.5]
radius = {R!r}
state = {{ rho = 1.0, p = {P!r}, u = "0.1*{FADE}*sin(15*x)*sin(15*y)*sin(6.283185307179586*z)", v = "0.1*{FADE}*cos(15*x)*cos(15*y)*sin(6.283185307179586*z)", w = "{MEAN}+0.12*{FADE}*sin(20*x)*sin(20*y)" }}
"""


def block():
    """The polygon: a square, a slit of no width to the hole, the hole the other way round, and back."""
    a = np.linspace(np.pi, -np.pi, 1441)
    hole = np.column_stack([R * np.cos(a), R * np.sin(a)])
    hole[0] = hole[-1] = (-R, 0.0)
    square = np.array([(-HALF, 0.0), (-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF), (-HALF, 0.0)])
    return np.vstack([square, hole])


def sections(n):
    """Per cell of a layer of n x n: its area inside the hole over the cell's, whether the hole's wall can cross it, whether it lies whole in the hole."""
    sub = 32
    x = (np.arange(n * sub) + 0.5) / (n * sub) - 0.5
    area = (np.hypot(*np.meshgrid(x, x)) < R).reshape(n, sub, n, sub).mean((1, 3))
    c = (np.arange(n) + 0.5) / n - 0.5
    return area, np.hypot(*np.meshgrid(c, c)) < R + 0.03, area == 1.0


def frame(path):
    """The cells of a snapshot as flat arrays: `flow` (volume inside the hole), `hole` (cells its wall can cross), `whole` (cells whole in it), the
    velocity and the wall's fields."""
    if path.suffix == ".vtr":
        a = fenice.read_vtr(path)
        nz, n = a["Density"].shape[:2]
        cut = [np.broadcast_to(s, (nz, n, n)).ravel() for s in sections(n)]
        out = {k: v.reshape(-1, 3) if k == "Velocity" else np.ravel(v) for k, v in a.items() if np.ndim(v) >= 3}
        volume = np.full(nz * n * n, LZ / nz / n ** 2)
    else:
        out = fenice.read_vtu(path)
        cut = [np.zeros(len(out["x0"]), t) for t in (float, bool, bool)]
        for level in np.unique(out["level"]):
            pick, n = out["level"] == level, 23 * 2 ** int(level)
            i, j = (np.rint(out[k][pick] * n).astype(int) for k in ("x0", "y0"))
            for got, s in zip(cut, sections(n)):
                got[pick] = s[j, i]
        volume = np.prod([out[f"{q}1"] - out[f"{q}0"] for q in "xyz"], axis=0)
    out.update(flow=cut[0] * volume, volume=volume, hole=cut[1], whole=cut[2])
    return out


def verdict(ok, text, state={"bad": 0}):
    state["bad"] += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    return state["bad"]


def snapshots(folder):
    """(time, file) of every snapshot, from the index: the step numbers in the names do not sort."""
    pvd = next(study.case_output(folder).glob("*.pvd"))
    return sorted((float(e.get("timestep")), pvd.parent / e.get("file")) for e in ET.parse(pvd).iter("DataSet"))


def quick(folder):
    a = frame(snapshots(folder)[-1][1])
    # (the block's outer sides carry a wall too: only the hole's cells count)
    wall = (a["WallMask"] > 0) & a["hole"]
    good = 1.0 - float((a["WallModelFallback"][wall] > 0).mean())
    yp = float(np.median(a["MatchingYPlus"][wall & (a["WallModelFallback"] == 0)])) if good > 0 else 0.0
    bad = verdict(good >= 0.95, f"wall model's sample on {100 * good:.1f} % of {int(wall.sum())} wall cells (at least 95 %)")
    bad = verdict(yp > 30, f"median height of the sample {yp:.0f} wall units (above 30)")
    if "SGSViscosityRatio" in a:   # (uniform meshes only)
        ratio = float(a["SGSViscosityRatio"][a["whole"]].mean())
        bad = verdict(ratio > 1.0, f"mean eddy viscosity over the molecular one {ratio:.1f} (above 1)")
    if "level" in a:
        coarse = float(a["flow"][a["level"] == 0].sum() / a["flow"].sum())
        bad = verdict(coarse > 0.05, f"{100 * coarse:.0f} % of the pipe's volume one level coarser (above 5 %)")
    return bad


def scored(folder):
    frames = snapshots(folder)
    rows = []
    for t, path in frames:
        if t < 0.5 * frames[-1][0]:
            continue
        a = frame(path)
        W, flow, whole = a["Velocity"], a["flow"], a["volume"] * a["whole"]
        cross = np.sqrt(((W[:, :2] ** 2).sum(1) * whole).sum() / whole.sum() / 2.0)
        rows.append((t, float((W[:, 2] * flow).sum() / flow.sum() / UT), float(cross / UT), float(a["WallShear"][a["hole"] & (a["WallMask"] > 0)].mean())))
    t, bulk, cross, shear = np.array(rows).T
    n = len(t) // 2
    first, last = bulk[:n].mean(), bulk[n:].mean()
    verdict(abs(bulk.mean() / LAW - 1) < 0.05, f"U_bulk / u_tau {bulk.mean():.2f} against {LAW:.2f} (within 5 %), t = {t[0]:g} to {t[-1]:g}")
    verdict(abs(shear.mean() / (0.5 * G * R) - 1) < 0.02, f"wall shear over the body force's {shear.mean() / (0.5 * G * R):.3f} (within 2 %)")
    verdict(abs(last / first - 1) < 0.01, f"third quarter {first:.2f}, fourth {last:.2f} (change below 1 %)")
    return verdict(cross.mean() > 0.3, f"cross-stream velocity {cross.mean():.2f} u_tau (above 0.3)"), bulk.mean()


OCTREE = ["use_amr=true", "nx=23", "ny=23", "nz=46", "amr_max_level=1", "amr_criterion=1e6"]


def main():
    p = study.parser(__doc__)
    p.add_argument("--octree", action="store_true", help="the core of the pipe one level coarser, the wall's cells the same")
    p.add_argument("--quick", action="store_true", help="a short run: do the closure and the wall model act?")
    p.add_argument("--together", action="store_true", help="with --octree: its run and the uniform one at the same time, each on --threads threads")
    args = p.parse_args()
    folder = study.write_case(STUDY, "pipe", CASE)
    np.savetxt(folder / "block.dat", block(), fmt="%.17g")

    def run(name, *sets, octree=args.octree):
        return study.run_cached(STUDY, name + "_octree" * octree, folder, *(OCTREE if octree else []), *sets, mpi=args.mpi,
                                threads=args.threads or (None if args.mpi else 4 if args.quick else 8), force=args.force)

    if args.quick:
        return int(bool(quick(run("quick", "t_end=0.1", "write_interval_time=0.1"))))
    if args.octree and args.together:
        os.environ["FENICE_NO_PIN"] = "1"   # each run would pin its threads to the same cores
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda octree: run("scored", octree=octree), (True, False)))
        args.force = False
    bad, bulk = scored(run("scored"))
    if args.octree:
        print("the uniform run:")
        bad, uniform = scored(run("scored", octree=False))
        bad = verdict(abs(bulk / uniform - 1) < 0.02, f"U_bulk with the coarser core over the uniform run's {bulk / uniform:.4f} (within 2 %)")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
