"""LES of the flow past a sphere read from an STL file, on the octree, against direct simulations: drag and shedding frequency.

    python cases/validation/benchmarks/les_sphere.py --quick      # do the two runs and the start of one from the other work? (about a minute)
    python cases/validation/benchmarks/les_sphere.py --coarse     # 40 cells per diameter only, t = 0 to 120 (long: a batch job)
    python cases/validation/benchmarks/les_sphere.py              # ... then 80 cells per diameter, started from its end, for 60 time units (longer)
    python cases/validation/benchmarks/les_sphere.py --re 10000   # the same at the higher Reynolds number

Mach 0.2, 16 x 10 x 10 diameters, slip side walls. The box round the sphere and its near wake stays at the finest level and nothing else is refined, so the
mesh is fixed. WALE closure (the eddy viscosity of a fixed Smagorinsky constant acts in the laminar boundary layer and keeps the flow attached to about 140
degrees); the wall is resolved, not modelled: the boundary layer is laminar up to separation. Time unit: diameter over velocity.

References (comparison tables of later papers): Re 3700, direct simulations, Cd 0.394 and 0.375, St 0.215 and 0.220; Re 10000, direct simulation 0.402
and 0.195, experiment 0.400 and 0.195.

Bands, set before the first scored run, on the 80-cell run over its last 40 time units:
* mean drag coefficient within 10 % of 0.385 (Re 3700) or 0.40 (Re 10000);
* Strouhal number of the side force within 10 % of 0.215 or 15 % of 0.195;
* the mean drag of the two halves of the window within 5 % of each other.
Reported: the same numbers for the 40-cell run (last 80 time units) and the separation angle, from the front, of the azimuthal mean of the wall shear.
Forty time units hold about nine shedding periods: the frequency is known to about one part in nine, no better than the band.
--quick: both runs end, the finer one starts with the kinetic energy of the coarser one's end (within 0.1 %), the drag stays finite.
"""
import sys
import xml.etree.ElementTree as ET

import numpy as np

import fenice
from fenice import geometry, study

STUDY = "les_sphere"
BANDS = {3700: (0.385, 0.10, 0.215, 0.10), 10000: (0.40, 0.10, 0.195, 0.15)}   # Cd, its band, St, its band
CX, CY, CZ = 5.0, 5.0, 5.0
P = 1.0 / (1.4 * 0.2 ** 2)
CASE = f"""[case]
name = "Sphere LES"
description = "flow past a sphere read from a file, fixed refined box"
gui = false
requires_3d = true
[mesh]
Lx = 16.0
Ly = 10.0
Lz = 10.0
nx = 80
ny = 50
nz = 50
[physics]
use_viscous = true
use_les = true
les_model = "wale"
ibm_wall_model = "resolved"
mu = {{mu!r}}
[boundaries]
bc_xmin = "vel_inlet"
bc_xmax = "transmissive"
bc_ymin = "wall"
bc_ymax = "wall"
bc_zmin = "wall"
bc_zmax = "wall"
u_in = 1.0
rho_in = 1.0
p_out = {P!r}
[numerics]
riemann_solver = "HLLC (Low-Mach Thornber)"
reconstruction = "muscl"
muscl_limiter = "Van Leer"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.45
[run]
t_end = 120.0
write_interval_time = 10.0
save_interval = 1000000000
monitor_interval = 5
[parallel]
use_mpi = false
[amr]
use_amr = true
amr_max_level = 3
amr_criterion = 1000000.0
amr_refine_every = 1000000
amr_force_box = "4.2 7.0 4.2 5.8 4.2 5.8"
[ibm]
use_ibm = true
ibm_shape = "Surface"
ibm_file = "sphere.stl"
ibm_chord = 1.0
ibm_area = {np.pi / 4!r}
ibm_cx = {CX}
ibm_cy = {CY}
ibm_cz = {CZ}
[initial]
state = {{{{ rho = 1.0, u = 1.0, v = "0.05*exp(-((x-6)^2+(y-5)^2+(z-5)^2))", p = {P!r}, w = 0.0 }}}}
"""


def write_stl(path):
    tri = geometry.sphere((0, 0, 0), 0.5, 160)
    rec = np.zeros(len(tri), np.dtype([("n", "<f4", 3), ("c", "<f4", (3, 3)), ("e", "<u2")]))
    rec["c"] = tri
    path.write_bytes(b"sphere, diameter 1".ljust(80) + len(tri).to_bytes(4, "little") + rec.tobytes())


def verdict(ok, text, state={"bad": 0}):
    state["bad"] += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    return state["bad"]


def strouhal(t, f):
    """Frequency of the highest peak of a force's spectrum (even samples, mean and trend removed, Hann window, padded 16 times)."""
    s = np.linspace(t[0], t[-1], 4096)
    y = np.interp(s, t, f)
    y = (y - np.polyval(np.polyfit(s, y, 1), s)) * np.hanning(len(s))
    a, k = np.abs(np.fft.rfft(y, 16 * len(s))), np.fft.rfftfreq(16 * len(s), s[1] - s[0])
    use = (k > 0.05) & (k < 1.0)
    return float(k[use][np.argmax(a[use])])


def separation(folder, start):
    """Angle from the front [deg] where the azimuthal and time mean of the streamwise wall shear changes sign (nan: it does not), and the snapshots used."""
    pvd = next(study.case_output(folder).glob("*.pvd"))
    files = [pvd.parent / e.get("file") for e in ET.parse(pvd).iter("DataSet") if float(e.get("timestep")) >= start - 1e-6]
    edges = np.arange(20.0, 177.0, 4.0)
    total, count = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
    for path in files:
        a = fenice.read_vtu(path)
        w = a["WallMask"] > 0
        x, y, z = (0.5 * (a[f"{q}0"][w] + a[f"{q}1"][w]) - c for q, c in zip("xyz", (CX, CY, CZ)))
        angle = np.degrees(np.arccos(np.clip(-x / np.sqrt(x * x + y * y + z * z), -1.0, 1.0)))
        total += np.histogram(angle, edges, weights=-a["WallShearX"][w])[0]   # (WallShearX is the wall's force on the gas: against the flow where it is attached)
        count += np.histogram(angle, edges)[0]
    full = count > 0   # (a coarse mesh has bins without a cell: they are no zero of the shear)
    mean, mid = total[full] / count[full], (0.5 * (edges[1:] + edges[:-1]))[full]
    flip = np.flatnonzero((mean[:-1] > 0) & (mean[1:] <= 0) & (mid[:-1] > 60))
    if not len(flip):
        return float("nan"), len(files)
    i = flip[0]
    return float(mid[i] + (mid[i + 1] - mid[i]) * mean[i] / (mean[i] - mean[i + 1])), len(files)


def numbers(folder, window):
    m = fenice.read_monitor(study.case_output(folder))
    start = m["t"][-1] - window
    m = m[m["t"] >= start]
    t, half = m["t"], 0.5 * (m["t"][0] + m["t"][-1])

    def mean(pick):   # over time: the steps are not equal
        return float(np.trapezoid(m["Cd"][pick], t[pick]) / (t[pick][-1] - t[pick][0]))
    cd, a, b, st = mean(t >= start), mean(t <= half), mean(t >= half), strouhal(t, m["Fy"])
    angle, n = separation(folder, start)
    print(f"{folder.name}: t = {t[0]:.1f} to {t[-1]:.1f}, Cd {cd:.4f} (halves {a:.4f}, {b:.4f}), St {st:.3f}, separation {angle:.1f} deg ({n} snapshots)")
    return cd, a, b, st


def main():
    p = study.parser(__doc__)
    p.add_argument("--re", type=int, choices=sorted(BANDS), default=3700, help="Reynolds number (default 3700)")
    p.add_argument("--coarse", action="store_true", help="the 40-cell run only")
    p.add_argument("--quick", action="store_true", help="a few steps at 20 and 40 cells per diameter")
    args = p.parse_args()
    folder = study.write_case(STUDY, f"re{args.re}", CASE.format(mu=1.0 / args.re))
    write_stl(folder / "sphere.stl")
    threads = args.threads or 8

    def run(cells, *sets, start=None, quick=""):
        level = {20: 2, 40: 3, 80: 4}[cells]
        if start is not None:
            source = next(study.case_output(start).glob("*_restart.npz"))
            sets += ("use_hot_start=true", f"hot_start_file={source.as_posix()}")
        return study.run_cached(STUDY, f"re{args.re}_d{cells}{quick}", folder, f"amr_max_level={level}", *sets, threads=threads, force=args.force)

    if args.quick:
        first = run(20, "t_end=0.3", "write_interval_time=0.3", quick="_quick")
        second = run(40, "t_end=0.05", "write_interval_time=0.05", start=first, quick="_quick")
        a, b = (fenice.read_monitor(study.case_output(d)) for d in (first, second))
        ratio = b["kinetic_energy"][0] / a["kinetic_energy"][-1]
        verdict(abs(ratio - 1) < 1e-3, f"kinetic energy at the finer run's start over the coarser run's end {ratio:.6f} (within 0.1 %)")
        return int(bool(verdict(bool(np.isfinite(a["Cd"]).all() and np.isfinite(b["Cd"]).all()), f"finite drag at all {len(a)} + {len(b)} monitored times")))

    coarse = run(40, "t_end=120")
    numbers(coarse, 80.0)
    if args.coarse:
        return 0
    cd, a, b, st = numbers(run(80, "t_end=60", start=coarse), 40.0)
    ref, tol, ref_st, tol_st = BANDS[args.re]
    verdict(abs(cd / ref - 1) < tol, f"mean Cd {cd:.4f} against {ref} (within {100 * tol:.0f} %)")
    verdict(abs(st / ref_st - 1) < tol_st, f"St {st:.3f} against {ref_st} (within {100 * tol_st:.0f} %)")
    return int(bool(verdict(abs(b / a - 1) < 0.05, f"mean Cd of the window's halves {a:.4f}, {b:.4f} (within 5 %)")))


if __name__ == "__main__":
    sys.exit(main())
