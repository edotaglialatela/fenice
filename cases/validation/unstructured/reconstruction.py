"""Compare first-order and limited linear reconstruction on file meshes."""
import argparse
import hashlib
import math
from pathlib import Path
import subprocess

import numpy as np

from fenice import exe, study
from fenice.exact import riemann
from fenice.msh import rectangle
from shocks import weak_angle

METHODS = ("none", "muscl")
# The other file-mesh limiters, compared on the vortex ("muscl" runs the file-mesh default, MC).
LIMITED = ("muscl:Minmod", "muscl:Van Leer")
ROOT = Path(__file__).resolve().parents[3]
OUT = study.study_dir("unstructured") / "reconstruction"
BENCH = Path(exe()).with_name("bench_unstructured" + Path(exe()).suffix)
BUILD = hashlib.sha256(BENCH.read_bytes()).hexdigest()[:12]


def solve(problem, mesh, method, end, threads=1):
    tag = f"{BUILD}_{mesh.stem}_{method.replace(':', '-').replace(' ', '')}_{end}_{threads}"
    dump = OUT / (tag + ".npz")
    if not dump.exists():
        tmp = dump.with_suffix(".tmp.npz")
        subprocess.run([BENCH, problem, mesh, method, str(end), str(threads), tmp], check=True)
        tmp.replace(dump)
    with np.load(dump) as data:
        return dict(data)


def shock_width(distance, pressure, low, high):
    """10-90 width, extrema outside the jump and largest reverse step, in flow order."""
    f = (pressure-low)/(high-low)

    def crossing(target):
        ids = np.flatnonzero(f >= target)
        if not ids.size or ids[0] == 0:
            raise ValueError("unbracketed shock")
        j = ids[0]
        return np.interp(target, f[j-1:j+1], distance[j-1:j+1])

    return (abs(crossing(.9)-crossing(.1)), max(0., f.max()-1, -f.min())*100,
            max(0., -np.diff(f).min())*100, crossing(.5))


def shocks(problem, data):
    x, y = data["x"], data["y"]
    pressure = data["W"][:, 3]
    rows = []
    if problem == "sod":
        pstar = riemann(np.array([.78]), .2)[2][0]
        for row in np.linspace(.0025, .0975, 20):
            ids = np.flatnonzero(np.isclose(y, row) & (x > .76))
            ids = ids[np.argsort(-x[ids])]
            rows.append(shock_width(x[ids]/.005, pressure[ids], .1, pstar))
    else:
        beta = weak_angle()
        jump = 2*((2*math.sin(beta))**2-1)/2.4
        for col in np.arange(96):
            xc = (col+.5)*1.5/96
            if not .65 <= xc <= 1.25:
                continue
            ids = np.flatnonzero(np.abs(x-xc) < .007)
            ids = ids[np.argsort(-y[ids])]
            width, over, reverse, height = shock_width(y[ids], pressure[ids], 1/1.4, 1/1.4+jump)
            rows.append((width/np.median(-np.diff(y[ids])), over, reverse, height))
    values = np.array(rows)
    angle = ""
    if problem == "wedge":
        slope = np.polyfit(np.arange(len(rows))*1.5/96, values[:, 3], 1)[0]
        angle = f" angle={math.degrees(math.atan(slope)):.5f}"
    return (f"width={np.median(values[:, 0]):.3f} over={values[:, 1].max():.5f}% "
            f"reverse={values[:, 2].max():.5f}%" + angle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["vortex", "sod", "wedge", "cylinder"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.only in (None, "vortex"):
        for triangles in (False, True):
            for jitter in (0., .12):
                previous = {}
                for n in (40, 80, 160):
                    label = "tri" if triangles else "quad"
                    mesh = OUT / f"{label}_{jitter}_{n}.msh"
                    if not mesh.exists():
                        rectangle(mesh, n, n, width=14., height=14., triangles=triangles, jitter=jitter)
                    for method in METHODS + LIMITED:
                        d = solve("vortex", mesh, method, 1)
                        err = np.average(abs(d["U"][:, 0]-d["exact"]), weights=d["area"])
                        order = math.log2(previous.get(method, err)/err)
                        previous[method] = err
                        print(mesh.stem, method, f"L1={err:.7e} p={order:.3f} ns={d['ns']:.1f}", flush=True)
                        if jitter and n == 80:
                            other = solve("vortex", mesh, method, 1, 4)
                            if d["U"].tobytes() != other["U"].tobytes():
                                raise ValueError("thread mismatch")
    for problem, end in (("sod", .2), ("wedge", 3), ("cylinder", 24)):
        if args.only not in (None, problem):
            continue
        mesh = ROOT / "cases" / ("unstructured_" + problem) / (problem + ".msh")
        if problem == "sod":
            mesh = OUT / "sod.msh"
            if not mesh.exists():
                rectangle(mesh, 200, 20, height=.1)
        for method in METHODS:
            d = solve(problem, mesh, method, end)
            if problem == "cylinder":
                phi = np.arctan2(d["y"], -d["x"])
                r = np.hypot(d["x"], d["y"])
                ids = np.flatnonzero(phi < 2*phi.min())
                ids = ids[np.argsort(-r[ids])]
                distance = shock_width(r[ids]-1, d["W"][ids, 3], 1/1.4, 1/1.4+16/2.4)[3]
                result = f"distance={distance:.6f} error={100*(distance/(.386*math.exp(4.67/9))-1):.3f}%"
            else:
                result = shocks(problem, d)
            print(problem, method, result, f"ns={d['ns']:.1f}", flush=True)


if __name__ == "__main__":
    main()
