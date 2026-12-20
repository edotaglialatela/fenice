"""Laminar file-mesh checks. Use --check for the gates or --docs for the figures."""
import argparse
import hashlib
import math
import time
from pathlib import Path

import numpy as np

from fenice import exe, mms, read_vtu, study
from fenice.msh import rectangle

GROUP = "unstructured"
BASE = study.study_dir(GROUP) / "viscous" / hashlib.sha256(Path(exe()).read_bytes()).hexdigest()[:12]
CHANNEL = """[case]
name = "File mesh Poiseuille"
gui = false
[mesh]
Lx = 0.125
Ly = 1.0
[physics]
use_viscous = true
mu = 0.02
pr = 0.72
[source]
source_mx = 0.0024
[initial]
state = {rho = 1.0, p = 1.0, u = 0.0, v = 0.0}
"""
PLATE = """[case]
name = "File mesh flat plate"
gui = false
[mesh]
Lx = 2.0
Ly = 0.6
[physics]
use_viscous = true
mu = 0.00004
pr = 0.72
[boundaries]
u_in = 0.2
[initial]
state = {rho = 1.0, p = 0.7142857142857143, u = 0.2, v = 0.0}
"""


def solve(tag, case, bcs, end, nx, ny, **options):
    folder = BASE / tag
    folder.mkdir(parents=True, exist_ok=True)
    mesh = folder / "grid.msh"
    if not mesh.exists():
        rectangle(mesh, nx, ny, **options)
    case = case.replace("[mesh]", '[mesh]\nmesh_file = "grid.msh"')
    names = ("left", "right", "bottom", "top")
    if options.get("approach"):
        names += ("approach",)
    if len(bcs) != len(names):
        raise ValueError("one boundary condition is required for each patch")
    for name, bc in zip(names, bcs):
        case += f'\n[[patch]]\nname = "{name}"\nbc = "{bc}"\n'
    path = folder / "case.toml"
    content = case.replace("\n", "\r\n").encode()
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"{path} differs from the study settings")
    if not path.exists():
        path.write_bytes(content)
    start = time.perf_counter()
    d = study.run_cached(GROUP, "viscous/" + BASE.name + "/" + tag, path, "reconstruction=muscl",
                         "time_scheme=ssprk2", "cfl=0.30", "save_interval=1000000000",
                         f"t_end={end}", threads=4 if nx*ny >= 4096 else 1)
    with np.load(d / "final.npz") as result:
        u = result["U"]
        step = int(result["step"])
        if not np.isclose(result["t"], end):
            raise ValueError("incomplete study")
    print(f"{tag}: {step} steps, {time.perf_counter()-start:.3f}s including lookup", flush=True)
    snap = read_vtu(next(d.glob(f"*/*_{step}.vtu")))
    if not (np.all(np.isfinite(u)) and np.all(u[:, 0] > 0) and np.all(snap["Pressure"] > 0)):
        raise ValueError("invalid final state")
    corners = 3 if options.get("triangles") else 4
    xy = snap["points"][snap["connectivity"].reshape(-1, corners), :2].mean(axis=1)
    return xy[:, 0], xy[:, 1], u


def manufactured():
    solution = mms.Solution(kind="box")
    exact = solution.exact()
    # the file-mesh default limiter (the generated case names the Cartesian one)
    case = solution.case_toml().replace('muscl_limiter = "Van Leer"\n', "")
    boundaries = solution.boundaries()
    bcs = [boundaries[key] for key in ("bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax")]
    errors = []
    for n in (16, 32, 64):
        x, y, state = solve(f"box_{n}", case, bcs, .05, n, n, triangles=True)
        rho, u, v, _, p = exact(x, y)
        energy = p/(solution.gamma-1) + .5*rho*(u*u+v*v)
        ref = np.column_stack((rho, rho*u, rho*v, energy))
        # All triangles in this square have equal area.
        diff = np.mean(abs(state - ref), axis=0)
        errors.append(diff.sum())
        print(n, diff, errors[-1], flush=True)
    orders = np.log2(np.array(errors[:-1])/errors[1:])
    print("MMS orders", orders, flush=True)
    return all(orders > 0) and orders[-1] >= 1.5 and errors[-1] < .005, errors


def channel():
    ends = ("transmissive", "transmissive", "no_slip", "no_slip")
    _, y, state = solve("channel", CHANNEL, ends, 30, 4, 32, width=.125)
    u = state[:, 1]/state[:, 0]
    exact = .06*y*(1-y)
    rms = np.sqrt(np.mean((u-exact)**2))/.015
    mean = abs(u.mean()/.01-1)
    print(f"Poiseuille RMS {rms:.5%}, mean error {mean:.5%}", flush=True)
    return rms <= .02 and mean <= .02, (y, u)


def blasius(eta):
    """Integrate f''' = -f f''/2 with the Blasius wall curvature."""
    def derivative(q):
        return np.array([q[1], q[2], -.5*q[0]*q[2]])

    q = np.array([0., 0., .3320573362])
    grid = np.linspace(0, 10, 1001)
    h = grid[1]
    values = [0.]
    for _ in grid[1:]:
        a = derivative(q)
        b = derivative(q + .5*h*a)
        c = derivative(q + .5*h*b)
        d = derivative(q + h*c)
        q += h*(a + 2*b + 2*c + d)/6
        values.append(q[1])
    return np.interp(eta, grid, values)


def plate():
    def stretch(x, y):
        return 2*x - .5, .6*math.expm1(2.5*y)/math.expm1(2.5)

    bcs = ("vel_inlet", "transmissive", "no_slip", "transmissive", "wall")
    x, y, state = solve("plate_approach", PLATE, bcs, 15, 160, 80, mapping=stretch, approach=40)
    station = np.min(x[x >= 1])
    ids = np.flatnonzero(x == station)
    ids = ids[np.argsort(y[ids])]
    eta = y[ids]*math.sqrt(.2/(.00004*station))
    velocity = state[ids, 1]/state[ids, 0]/.2
    rms = np.sqrt(np.mean((velocity-blasius(eta))[eta <= 6]**2))
    cf = 2*.00004*velocity[0]/(.2*y[ids[0]])
    theory = .664/math.sqrt(5000*station)
    error = abs(cf/theory-1)
    print(f"Plate x={station:.6f} RMS {rms:.5%}, Cf {cf:.7f} vs {theory:.7f}, error {error:.5%}", flush=True)
    return rms <= .05 and error <= .10, (eta, velocity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--docs", action="store_true")
    args = parser.parse_args()
    valid, errors = manufactured()
    flow, (y, u) = channel()
    layer, (eta, velocity) = plate()
    if not (valid and flow and layer):
        raise SystemExit("Viscous validation failed")
    if args.check and not args.docs:
        return
    plt = study.use_style()
    fig, axes = plt.subplots(1, 3, figsize=(study.FULL, 2.5), layout="constrained")
    a, b, c = axes
    n = np.array([16, 32, 64])
    a.loglog(n, errors, "o-", label="Measured")
    a.loglog(n, errors[0]*(16/n)**2, "--", label="Order 2")
    a.set(xlabel="Subdivisions", ylabel="Total L1 error", title="Triangles")
    a.set_xticks(n, ["16", "32", "64"], minor=False)
    a.minorticks_off()
    grid = np.linspace(0, 1, 101)
    b.plot(.06*grid*(1-grid), grid, color="black", label="Exact")
    b.plot(u, y, ".", label="Computed")
    b.set(xlabel="Velocity", ylabel="Height", title="Poiseuille")
    c.plot(blasius(grid*7), grid*7, color="black", label="Blasius")
    c.plot(velocity, eta, ".", label="Computed")
    c.set(xlabel="Speed ratio", ylabel="Similarity coordinate", title="Flat plate", ylim=(0, 7))
    for ax in axes:
        ax.legend(fontsize=7, frameon=False)
    study.save(fig, GROUP, "unstructured_viscous.png", docs=args.docs)


if __name__ == "__main__":
    main()
