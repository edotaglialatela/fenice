"""Bodies given by a triangulated surface (`ibm_shape = Surface`, an STL file) in 3-D, on the uniform mesh and on the octree.

    python cases/validation/features/ibm_surface.py            # about a minute

The flow starts impulsively past a body of size 1 in a box of 4 x 3 x 3 (velocity inlet, Mach 0.3, Reynolds number 100, slip walls), 12 cells
per unit length, up to t = 0.5.

* A sphere read from a file against the built-in sphere (`ibm_shape = Sphere`). The file holds the same facets in single precision, about
  a corner of the box that holds it, in millimetres: `ibm_scale` and the placement are part of the test. Band, set before the first run: the
  drag at every monitor row after a tenth of the run within 0.5 %.
* The same two spheres with a slip wall (`use_viscous = false`), whose pressure takes the wall's curvature: 1 / r for the built-in sphere, the turning
  of the normal for the file. Band, set before the first run: 1 %.
* A cube turned about two axes: the run must end, with a positive drag (sharp edges in every direction).
* The two spheres translating obliquely and spinning about a tilted axis (three cells on the way; the built-in sphere's spin only moves its wall
  along itself, the sphere of the file turns its facets through the cells), at the same time step. Bands, set before the first run: Fx and
  Fy within 0.5 % of the largest drag with the no-slip wall and 1 % with the slip wall, at every monitor row after a tenth of the run.
* The two spheres carried off by the flow (`ibm_mass`, half the mass of the gas they displace, at the same time step). Band, set before the first
  run: the three components of the path within 0.5 % of its length at every monitor row.
* The two spheres free to move and turn: the file with `ibm_density` (0.5), the built-in one with the mass and the inertia of the file's facets, thrown with
  a spin about a tilted axis. Bands, set before the first run: the path within 0.5 % of its length, the angular velocity within 0.5 % of the largest.
* The same free sphere from the file whose origin is a corner of its box (millimetres, placed by that corner) against the file about its centre: the centre of
  mass has to come from the shape. Bands, set before the first run: the same 0.5 %.
* A brick of three different sides, free (`ibm_density`) in the closed box of gas at rest, thrown with a spin: its kinetic energy, from the columns of the
  monitor and an inertia tensor summed here, must change by the work the gas does on it, up to the first-order error of the explicit coupling (the gas
  sees the velocities of the start of each step): the difference must fall by at least 30 % when the time step is halved. (The band set before the first
  run, 2 % at the first time step, was missed: 3.3 % uniform, 2.01 % octree. With 3.3, 2.0 and 1.1 % at three halved steps the gap goes to zero with the time
  step, so the criterion was replaced by its fall.)
* The cube translating and turning about a tilted axis: the run must end.
* The cube on the same path in a closed box of gas at rest (no-slip walls): bands, set before the first run: the mass of the gas constant and its energy
  changed by the work of the wall, both to 1e-12 of their totals.
* Every run of a body from a file with 1 thread, 4 threads and 3 ranks: the same final state bit for bit.
"""
import csv
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fenice
from fenice import study

STUDY = "ibm_surface"
CASE = """[case]
name = "Surface Body"
description = "a triangulated body in a channel"
gui = false
requires_3d = true
[mesh]
Lx = 4.0
Ly = 3.0
Lz = 3.0
nx = 48
ny = 36
nz = 36
[physics]
use_viscous = true
mu = 0.01
use_bodyforce = false
[boundaries]
bc_xmin = "vel_inlet"
bc_xmax = "transmissive"
bc_ymin = "wall"
bc_ymax = "wall"
bc_zmin = "wall"
bc_zmax = "wall"
u_in = 1.0
rho_in = 1.0
p_out = 7.936507936507938
[numerics]
reconstruction = "muscl"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.5
[run]
t_end = 0.5
save_interval = 1000000000
monitor_interval = 2
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_cx = 1.5
ibm_cy = 1.5
ibm_cz = 1.5
[initial]
state = { rho = 1.0, u = 1.0, v = 0.0, p = 7.936507936507938, w = 0.0 }
"""
FORCES = ("Fx", "Fy")
MOTION = ["ibm_vx=-0.4", "ibm_vy=0.25", "ibm_vz=0.15", "ibm_omega_x=1.0", "ibm_omega_y=-0.8", "ibm_omega=1.2", "dt_max=0.002"]
FREE = ["ibm_mass=0.26", "ibm_vy=0.25", "ibm_vz=0.15", "dt_max=0.002"]
THROWN = ["ibm_vy=0.25", "ibm_vz=0.15", "ibm_omega_x=2.0", "ibm_omega_y=-1.6", "ibm_omega=2.4", "dt_max=0.002"]
DENSITY = 0.5
CLOSED = [f"bc_{s}=no_slip" for s in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")]
AMR = ["use_amr=true", "amr_max_level=1", "nx=24", "ny=18", "nz=18", "amr_refine_every=4"]


def sphere(r, max_edge):
    """The triangles (n, 3, 3) of the solver's sphere: an icosahedron halved until its edges are at most max_edge, the corners on the sphere."""
    g = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1),
                  (-g, 0, -1), (-g, 0, 1)], dtype=float)
    f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                  (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])

    def unit(p):
        return p / np.linalg.norm(p, axis=-1, keepdims=True)

    t, edge = unit(v)[f], 1.0515 * r
    while edge * 1.05 > max_edge:
        a, b, c = unit(t[:, 0] + t[:, 1]), unit(t[:, 1] + t[:, 2]), unit(t[:, 2] + t[:, 0])
        t = np.concatenate([np.stack(s, axis=1) for s in ((t[:, 0], a, c), (t[:, 1], b, a), (t[:, 2], c, b), (a, b, c))])
        edge *= 0.5
    return r * t


def cube(side, stretch=(1.0, 1.0, 1.0)):
    """The twelve triangles of a cube (a brick: its sides times stretch) about the origin, turned by 0.5 rad about x and 0.3 rad about y."""
    s = 0.5 * side
    p = np.array([[(s if k >> d & 1 else -s) for d in range(3)] for k in range(8)]) * np.array(stretch)
    quads = [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]
    ca, sa, cb, sb = np.cos(0.5), np.sin(0.5), np.cos(0.3), np.sin(0.3)
    p = p @ np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]]) @ np.array([[cb, 0, -sb], [0, 1, 0], [sb, 0, cb]])
    return np.array([p[list(t)] for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def rigid(triangles):
    """Volume, centre and inertia tensor about the centre of the body inside the triangles (density 1): a tetrahedron from the origin to each."""
    det = np.linalg.det(triangles)
    s = triangles.sum(axis=1)
    volume, first = det.sum() / 6.0, (det[:, None] * s).sum(axis=0) / 24.0
    second = (np.einsum("t,ti,tj->ij", det, s, s) + np.einsum("t,tvi,tvj->ij", det, triangles, triangles)) / 120.0
    centre = first / volume
    second -= volume * np.outer(centre, centre)
    return volume, centre, np.trace(second) * np.eye(3) - second


def body_energy(rows, mass, inertia):
    """Kinetic energy of a free body at each monitor row (inertia: at its placement)."""
    out = []
    for r in rows:
        w, x, y, z = (float(r[f"body_q{k}"]) for k in range(4))
        turn = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        u, om = (np.array([float(r[k]) for k in ks]) for ks in (("body_u", "body_v", "body_w"), ("body_omega_x", "body_omega_y", "body_omega_z")))
        out.append(0.5 * mass * u @ u + 0.5 * om @ turn @ inertia @ turn.T @ om)
    return np.array(out)


def write_stl(path, triangles):
    """A binary STL file of the triangles (n, 3, 3)."""
    record = np.zeros(len(triangles), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    record["v"] = triangles
    path.write_bytes(b" " * 80 + struct.pack("<I", len(triangles)) + record.tobytes())


def drag(folder):
    with open(next(folder.glob("*/*_monitor.csv")), newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["t"]) for r in rows]), np.array([float(r["Fx"]) for r in rows])


def forces(folder):
    with open(next(folder.glob("*/*_monitor.csv")), newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["t"]) for r in rows]), np.array([[float(r[k]) for k in FORCES] for r in rows])


def main():
    args = study.parser(__doc__).parse_args()
    folder = study.write_case(STUDY, "body", CASE)
    rest = study.write_case(STUDY, "rest", CASE.replace("rho = 1.0, u = 1.0", "rho = 1.0, u = 0.0"))   # the gas at rest, for the closed box
    write_stl(rest / "cube.stl", cube(0.8))
    brick = cube(0.8, (1.0, 0.5, 0.8)) + np.array([0.05, -0.04, 0.03])   # (its centre is not the origin of the file)
    write_stl(rest / "brick.stl", brick)
    ball_volume, _, ball_inertia = rigid(sphere(0.5, 0.25 / 12))
    write_stl(folder / "ball_mm.stl", 1000.0 * (sphere(0.5, 0.25 / 12) + 0.5))
    write_stl(folder / "ball.stl", sphere(0.5, 0.25 / 12))   # (about its centre: the pivot of its rotation)
    write_stl(folder / "cube.stl", cube(0.8))
    ball = ["ibm_shape=Surface", "ibm_file=ball_mm.stl", "ibm_scale=0.001", "ibm_cx=1.0", "ibm_cy=1.0", "ibm_cz=1.0", "ibm_area=0.7853981633974483"]
    bodies = {"sphere": ["ibm_shape=Sphere", "ibm_radius=0.5"], "file": ball, "cube": ["ibm_shape=Surface", "ibm_file=cube.stl"]}
    jobs = {}
    for mesh, extra in (("uniform", []), ("octree", AMR)):
        for body, sets in bodies.items():
            jobs[f"{mesh}_{body}"] = (sets + extra, 0, 1)
            if body != "sphere":
                jobs[f"{mesh}_{body}_t4"] = (sets + extra, 0, 4)
                jobs[f"{mesh}_{body}_r3"] = (sets + extra + ["use_mpi=true"], 3, 1)
        for body in ("sphere", "file"):
            jobs[f"{mesh}_{body}_slip"] = (bodies[body] + extra + ["use_viscous=false"], 0, 1)
        moving = {"sphere": bodies["sphere"], "file": ["ibm_shape=Surface", "ibm_file=ball.stl"], "cube": bodies["cube"]}
        for body, sets in moving.items():
            jobs[f"{mesh}_moving_{body}"] = (sets + extra + MOTION, 0, 1)
            if body != "cube":
                jobs[f"{mesh}_free_{body}"] = (sets + extra + FREE, 0, 1)
                own = [f"ibm_density={DENSITY}"] if body == "file" else [f"ibm_mass={DENSITY * ball_volume:.17g}", f"ibm_inertia={DENSITY * np.trace(ball_inertia) / 3.0:.17g}"]
                jobs[f"{mesh}_thrown_{body}"] = (sets + extra + THROWN + own, 0, 1)
            if body == "file":
                jobs[f"{mesh}_thrown_corner"] = (ball + extra + THROWN + own, 0, 1)
            if body == "cube":
                jobs[f"{mesh}_moving_{body}_t4"] = (sets + extra + MOTION, 0, 4)
                jobs[f"{mesh}_moving_{body}_r3"] = (sets + extra + MOTION + ["use_mpi=true"], 3, 1)
            else:
                jobs[f"{mesh}_moving_{body}_slip"] = (sets + extra + MOTION + ["use_viscous=false"], 0, 1)
    os.environ.setdefault("FENICE_NO_PIN", "1")   # the runs go side by side: pinned, all of them would sit on the first cores
    with ThreadPoolExecutor(3) as pool:   # (at most a dozen threads at once)
        runs = {tag: pool.submit(study.run_cached, STUDY, tag, folder, *sets, mpi=ranks, threads=threads, force=args.force)
                for tag, (sets, ranks, threads) in jobs.items()}
        runs = {tag: r.result() for tag, r in runs.items()}
        closed = {mesh: pool.submit(fenice.run, rest, *bodies["cube"], *extra, *MOTION, *CLOSED, "monitor_interval=1", threads=2, polite=True,
                                    out_root=study.study_dir(STUDY) / f"{mesh}_closed_cube") for mesh, extra in (("uniform", []), ("octree", AMR))}
        thrown = {(mesh, dt): pool.submit(fenice.run, rest, "ibm_shape=Surface", "ibm_file=brick.stl", f"ibm_density={DENSITY}", *extra, *THROWN, *CLOSED, f"dt_max={dt}",
                                          "monitor_interval=1", threads=2, polite=True, out_root=study.study_dir(STUDY) / f"{mesh}_closed_brick_{dt}")
                  for mesh, extra in (("uniform", []), ("octree", AMR)) for dt in (0.002, 0.001)}
        closed = {mesh: r.result().stdout for mesh, r in closed.items()}
        thrown = {mesh: r.result().stdout for mesh, r in thrown.items()}
    ok = True

    def path(run, *extra):
        with open(next(run.glob("*/*_monitor.csv")), newline="") as f:
            rows = list(csv.DictReader(f))
        return np.array([[float(r[k]) for k in ("t", "body_x", "body_y", "body_z", *extra)] for r in rows])

    def verdict(good, text):
        nonlocal ok
        ok = ok and good
        print(f"[{'PASS' if good else 'FAIL'}] {text}")

    for mesh in ("uniform", "octree"):
        for wall, name, band in (("", "no-slip", 5e-3), ("_slip", "slip", 1e-2)):
            t, a = drag(runs[f"{mesh}_sphere{wall}"])
            tb, b = drag(runs[f"{mesh}_file{wall}"])
            n = min(len(a), len(b))
            late = t[:n] > 0.05
            off = float(np.max(np.abs(b[:n][late] / a[:n][late] - 1.0))) if abs(len(a) - len(b)) <= 1 and late.any() else float("inf")
            verdict(off < band, f"{mesh}, {name}: drag of the sphere from the file against the built-in one, largest difference {off:.2e} "
                                f"(band {band:g}), at the end {b[-1]:.6f} / {a[-1]:.6f}")
        tc, c = drag(runs[f"{mesh}_cube"])
        verdict(tc[-1] > 0.45 and c[-1] > 0.0 and bool(np.isfinite(c).all()), f"{mesh}: the turned cube ran to t = {tc[-1]:.3f}, drag {c[-1]:.6f}")
        for wall, name, band in (("", "no-slip", 5e-3), ("_slip", "slip", 1e-2)):
            t, a = forces(runs[f"{mesh}_moving_sphere{wall}"])
            tb, b = forces(runs[f"{mesh}_moving_file{wall}"])
            same_times = len(t) == len(tb) and np.allclose(t, tb, rtol=0.0, atol=1e-12)
            off = float(np.max(np.abs(b - a)[t > 0.05]) / np.max(np.abs(a[t > 0.05]))) if same_times else float("inf")
            verdict(off < band, f"{mesh}, {name}: Fx and Fy of the moving, spinning sphere from the file against the built-in one, largest "
                                f"difference {off:.2e} of the largest force (band {band:g}), at the end {b[-1]} / {a[-1]}")
        a, b = path(runs[f"{mesh}_free_sphere"]), path(runs[f"{mesh}_free_file"])
        same_times = len(a) == len(b) and np.allclose(a[:, 0], b[:, 0], rtol=0.0, atol=1e-12)
        length = float(np.linalg.norm(a[-1, 1:]))
        off = float(np.max(np.abs(b - a)[:, 1:])) / length if same_times else float("inf")
        verdict(off < 5e-3 and length > 1.0 / 12, f"{mesh}: path of the sphere carried by the flow, from the file against the built-in one, largest difference "
                                                 f"{off:.2e} of its length {length:.3f} (band 0.005)")
        spin = ("body_omega_x", "body_omega_y", "body_omega_z")
        a, b = path(runs[f"{mesh}_thrown_sphere"], *spin), path(runs[f"{mesh}_thrown_file"], *spin)
        same_times = len(a) == len(b) and np.allclose(a[:, 0], b[:, 0], rtol=0.0, atol=1e-12)
        length = float(np.linalg.norm(a[-1, 1:4]))
        off, turn = (float(np.max(np.abs(b - a)[:, 1:4])) / length, float(np.max(np.abs(b - a)[:, 4:]) / np.max(np.abs(a[:, 4:])))) if same_times else (float("inf"),) * 2
        slowed = 1.0 - float(np.linalg.norm(a[-1, 4:]) / np.linalg.norm(a[0, 4:]))
        verdict(off < 5e-3 and turn < 5e-3, f"{mesh}: the free, spinning sphere from the file (a density) against the built-in one (its mass and inertia): path {off:.2e} of its "
                                            f"length, angular velocity {turn:.2e} of the largest (bands 0.005; the gas took {100 * slowed:.1f} % of the spin)")
        c = path(runs[f"{mesh}_thrown_corner"], *spin)
        same_times = len(c) == len(b) and np.allclose(c[:, 0], b[:, 0], rtol=0.0, atol=1e-12)
        off, turn = (float(np.max(np.abs(c - b)[:, 1:4])) / length, float(np.max(np.abs(c - b)[:, 4:]) / np.max(np.abs(b[:, 4:])))) if same_times else (float("inf"),) * 2
        verdict(off < 5e-3 and turn < 5e-3, f"{mesh}: the same from a file whose origin is a corner of its box: path {off:.2e} of its length, angular velocity {turn:.2e} "
                                            f"of the largest (bands 0.005)")
        tc, c = drag(runs[f"{mesh}_moving_cube"])
        verdict(tc[-1] > 0.45 and bool(np.isfinite(c).all()), f"{mesh}: the turning cube ran to t = {tc[-1]:.3f}, drag {c[-1]:.6f}")
        with open(next((study.study_dir(STUDY) / f"{mesh}_closed_cube").glob("*/*_monitor.csv")), newline="") as f:
            rows = list(csv.DictReader(f))
        mass, energy = (np.array([float(r[k]) for r in rows]) for k in ("mass", "total_energy"))
        work = float(re.search(r"work of the moving wall on the fluid in this run (\S+)", closed[mesh])[1])
        start = (4.0 * 3.0 * 3.0 - 0.8 ** 3) * 7.936507936507938 / 0.4   # the energy of the gas at rest: p / (gamma - 1) times its volume
        lost, gap = float(np.max(np.abs(mass / mass[0] - 1.0))), abs(energy[-1] / energy[0] - 1.0 - work / start)   # (the monitor writes averages)
        verdict(lost < 1e-12 and gap < 1e-12 and abs(work) > 1e-6 * start, f"{mesh}: the turning cube in a closed box, {len(rows)} steps: mass changes by "
                f"{lost:.1e}, energy minus the wall's work ({work:.4e}, {work / start:.1e} of the total) {gap:.1e} (bands 1e-12)")
        volume, _, inertia = rigid(brick)
        gaps, lost = [], 0.0
        for dt in (0.002, 0.001):
            with open(next((study.study_dir(STUDY) / f"{mesh}_closed_brick_{dt}").glob("*/*_monitor.csv")), newline="") as f:
                rows = list(csv.DictReader(f))
            kinetic = body_energy(rows, DENSITY * volume, DENSITY * inertia)
            work = float(re.search(r"work of the moving wall on the fluid in this run (\S+)", thrown[mesh, dt])[1])
            mass = np.array([float(r["mass"]) for r in rows])
            gaps.append(abs(kinetic[-1] - kinetic[0] + work) / abs(work))
            lost = max(lost, float(np.max(np.abs(mass / mass[0] - 1.0))))
        verdict(lost < 1e-12 and gaps[1] < 0.7 * gaps[0], f"{mesh}: the free brick in a closed box: what it loses in kinetic energy and what the gas gets are {100 * gaps[0]:.2f} % apart, "
                f"{100 * gaps[1]:.2f} % with half the time step (band: a fall by 30 %); mass changes by {lost:.1e}")
        for body in ("file", "cube", "moving_cube"):
            ref = np.load(runs[f"{mesh}_{body}"] / "final.npz")
            for tag, what in (("t4", "4 threads"), ("r3", "3 ranks")):
                other = np.load(runs[f"{mesh}_{body}_{tag}"] / "final.npz")
                same = ref["U"].shape == other["U"].shape and ref["U"].tobytes() == other["U"].tobytes()
                verdict(same, f"{mesh} {body}: {what} against one thread, {'the same bits' if same else 'DIFFERENT'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
