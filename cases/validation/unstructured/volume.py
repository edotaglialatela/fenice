"""3-D file meshes: convergence of the MUSCL scheme. Use --check to stop on a missed gate.

A manufactured Navier-Stokes solution between no-slip and slip walls (hexahedra and tetrahedra with displaced nodes), and a
Gaussian density bump carried by a uniform stream (the exact solution of the Euler equations while the boundaries see a
uniform state).
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from fenice import exe, mms, read_vtu
from fenice.msh import FACES, box

SIDES = ("left", "right", "bottom", "top", "back", "front")
KEYS = ("bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax", "bc_zmin", "bc_zmax")
TYPES = {10: 4, 12: 5}   # output cell type -> element type
VELOCITY = (.5, .3, .2)
START = np.array([.45, .45, .45])


def centres_and_volumes(path, snapshot):
    block = path.read_text().split("$Nodes\n")[1].split("$EndNodes")[0].splitlines()
    points = np.array([line.split() for line in block[2 + int(block[0].split()[1]):]], dtype=float)
    kinds = snapshot["types"]
    assert np.all(kinds == kinds[0])
    cells = snapshot["connectivity"].reshape(len(kinds), -1)
    corners = points[cells]
    inside = corners.mean(axis=1)
    volume, moment = np.zeros(len(kinds)), np.zeros((len(kinds), 3))
    for face in FACES[TYPES[int(kinds[0])]]:
        q = corners[:, list(face)]
        c = q.mean(axis=1)
        for i in range(len(face)):
            r, s = q[:, i], q[:, (i + 1) % len(face)]
            part = abs(np.einsum("ij,ij->i", np.cross(r - c, s - c), c - inside)) / 6
            volume += part
            moment += part[:, None] * (r + s + c + inside) / 4
    # the centroid of the volume, where the solver holds its values: not the mean of the corners of a skewed cell
    return moment / volume[:, None], volume


def solve(root, tag, mesh, case, end):
    """Run `case` on `mesh`; return the final state with the centres and volumes of the cells."""
    path = root / f"{tag}.toml"
    path.write_text(case.replace("[mesh]", f'[mesh]\nmesh_file = "{mesh.name}"'))
    dump, folder = root / f"{tag}.npz", root / tag
    threads = min(os.cpu_count() or 1, 8)
    result = subprocess.run([str(exe()), "--case", str(path), "--no-logo", "--threads", str(threads), "--set", "reconstruction=muscl",
                             "--set", "time_scheme=ssprk2", "--set", "cfl=0.30", "--set", f"t_end={end}",
                             "--set", "save_interval=1000000000", "--set", "write_interval_time=0",
                             "--set", f"output_root={folder}", "--set", f"dump_state={dump}"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
    with np.load(dump) as data:
        u, step = data["U"], int(data["step"])
        assert np.isclose(float(data["t"]), end)
    centres, volume = centres_and_volumes(mesh, read_vtu(next(folder.glob(f"*/*_{step}.vtu"))))
    return u, centres, volume


def body(solution):
    """The case file of the manufactured solution with the patches of the box instead of the Cartesian boundaries."""
    # the file-mesh default limiter (the generated case names the Cartesian one)
    text = solution.case_toml().replace('muscl_limiter = "Van Leer"\n', "")
    start, stop = text.index("[boundaries]"), text.index("[numerics]")
    text = text[:start] + text[stop:]
    for side, key in zip(SIDES, KEYS):
        bc = solution.boundaries()[key]
        text += f'\n[[patch]]\nname = "{side}"\nbc = "{bc if solution.viscous else "wall"}"\n'
    return text.replace("nx = 16\nny = 16\nnz = 16\n", "")


def conservative(rho, u, v, w, p, gamma=1.4):
    return np.column_stack((rho, rho*u, rho*v, p/(gamma - 1) + .5*rho*(u*u + v*v + w*w), rho*w))


def study(root, label, cells, sizes, case, exact, end):
    errors = []
    for n in sizes:
        mesh = root / f"{cells}_{n}.msh"
        if not mesh.exists():
            box(mesh, n, n, n, cells=cells, jitter=.15)
        u, centres, volume = solve(root, f"{label.replace(' ', '_')}_{n}", mesh, case, end)
        difference = volume @ abs(u - exact(centres, end)) / volume.sum()
        errors.append(difference.sum())
        print(f"{label}, {cells}, n = {n}: {len(u)} cells, L1 error {errors[-1]:.6e}", flush=True)
    sizes = np.array(sizes, dtype=float)
    orders = np.log(np.array(errors[:-1])/errors[1:]) / np.log(sizes[1:]/sizes[:-1])
    ok = all(orders > 0) and orders[-1] >= 1.5
    print(f"{label}, {cells}: observed orders {np.round(orders, 3).tolist()} {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    passed = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        solution = mms.Solution(3, True, kind="box")
        fields = solution.exact()
        passed.append(study(root, "manufactured", "hex", (8, 16, 32), body(solution),
                            lambda c, t: conservative(*fields(*c.T)), .05))
        passed.append(study(root, "manufactured", "tet", (8, 16, 32), body(solution),
                            lambda c, t: conservative(*fields(*c.T)), .05))

        u, v, w = VELOCITY
        x0, y0, z0 = START
        bump = (f'[case]\nname = "Density bump"\n[mesh]\nLx = 1.0\nLy = 1.0\nLz = 1.0\n[initial]\nstate = {{rho = "1+0.2*exp(-((x-{x0})^2'
                f'+(y-{y0})^2+(z-{z0})^2)/0.0169)", p = 1.0, u = {u}, v = {v}, w = {w}}}\n'
                + "".join(f'[[patch]]\nname = "{side}"\nbc = "transmissive"\n' for side in SIDES))

        def carried(c, t):
            r2 = ((c - START - t*np.array(VELOCITY))**2).sum(axis=1)
            one = np.ones(len(c))
            return conservative(1 + .2*np.exp(-r2/.0169), u*one, v*one, w*one, one)

        passed.append(study(root, "density bump", "hex", (16, 32, 64), bump, carried, .1))
        passed.append(study(root, "density bump", "tet", (8, 16, 32), bump, carried, .1))
    if not all(passed):
        if args.check:
            raise SystemExit("3-D file-mesh convergence failed")


if __name__ == "__main__":
    main()
