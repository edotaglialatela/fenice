"""File mesh checks on temporary cases."""
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from fenice import read_vtu
from fenice.msh import rectangle


def check(root):
    mesh = root / "grid.msh"
    case = root / "case.toml"
    dump = root / "dump.npz"
    exe = os.environ.get("FENICE_EXE", "build/release/fenice.exe")

    def run(threads=1, steps=8, resume=False, error=None, folder='tri', reconstruction='none'):
        cmd = [exe, "--case", str(case), "--threads", str(threads)]
        for key, value in dict(reconstruction=reconstruction, output_root=root / folder, dump_state=dump, max_steps=steps-4 if resume else steps,
                               resume=str(resume).lower(), save_interval=100).items():
            cmd.extend(["--set", f"{key}={value}"])
        result = subprocess.run(cmd, capture_output=True, text=True)
        if error:
            assert result.returncode and error in result.stderr, result.stderr
            return
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        with np.load(dump) as data:
            assert int(data["step"]) == steps
            u = data["U"]
        vtu = read_vtu(next((root / folder).glob(f"*/*_{steps}.vtu")))
        np.testing.assert_allclose(vtu["Density"], u[:, 0], rtol=1e-6)
        return u, vtu

    def setup(angle=0., bc="wall"):
        rectangle(mesh, 50, 42, triangles=True, jitter=.15, angle=angle)
        c, s = math.cos(angle), math.sin(angle)
        text = ('[case]\nname = "Mesh test"\n[mesh]\nmesh_file = "grid.msh"\n'
                '[run]\nt_end = 1.0\n[numerics]\ncfl = 0.3\n[initial]\n'
                f'state = {{rho = 1.0, p = 1.0, u = {c*.2-s*.1}, v = {c*.1+s*.2}}}\n')
        for side in ("left", "right", "bottom", "top"):
            text += f'[[patch]]\nname = "{side}"\nbc = "{bc}"\n'
        case.write_text(text)
        return np.array([[c, -s], [s, c]])

    def difference(label, a, b):
        error = np.max(np.abs(a-b))
        print(label, error)
        assert error < 1e-12

    setup(bc="periodic")
    run(error="unsupported mesh_file patch")
    setup(bc="transmissive")
    free, _ = run()
    initial = np.array([1., .2, .1, 2.525])
    difference("free stream", free, initial)

    setup()
    u, view = run()
    assert np.all(view["types"] == 5)
    assert np.array_equal(u.view("u8"), run(4)[0].view("u8"))
    print("1 vs 4 threads identical")
    run(steps=4)
    assert np.array_equal(u.view("u8"), run(resume=True)[0].view("u8"))
    print("restart identical")

    run(reconstruction="weno5", error="mesh_file supports reconstruction")
    linear = dict(folder="muscl", reconstruction="muscl")
    second, _ = run(**linear)
    assert not np.array_equal(second, u)
    assert second.tobytes() == run(4, **linear)[0].tobytes()
    run(steps=4, **linear)
    assert second.tobytes() == run(4, resume=True, **linear)[0].tobytes()
    print("MUSCL thread and restart checks passed")

    def triangles(vtu):
        # Use the original coordinates for integral checks at double precision.
        block = mesh.read_text().split("$Nodes\n")[1].split("$EndNodes")[0].splitlines()
        n = int(block[0].split()[1])
        points = np.loadtxt(block[2+n:])[:, :2]
        return points[vtu["connectivity"].reshape(-1, 3)]

    tri = triangles(view)
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    area = (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2
    difference("wall mass and energy", area @ (u-initial)[:, [0, 3]], 0.)

    difference("MUSCL wall mass and energy", area @ (second-initial)[:, [0, 3]], 0.)

    rotation = setup(.41)
    run(resume=True, error="incompatible checkpoint")
    rotated, grid = run()
    rotated[:, 1:3] = rotated[:, 1:3] @ rotation

    def order(points):
        x, y = points.mean(axis=1).round(10).T
        return np.lexsort((x, y))

    difference("rotation", u[order(tri)], rotated[order(triangles(grid) @ rotation)])

    setup(bc="no_slip")
    case.write_text(case.read_text() + "\n[physics]\nuse_viscous = true\nmu = 0.02\n"
                    '[source]\nsource_E = "t"\n')
    physics = dict(folder="viscous", reconstruction="muscl")
    visc, view = run(**physics)
    with np.load(dump) as data:
        end = float(data["t"])
    # The adiabatic walls leave only the exact stage integral of the uniform source.
    difference("viscous wall mass and stage-integrated energy",
               area @ (visc-initial)[:, [0, 3]], np.array([0., .5*end**2]))
    assert visc.tobytes() == run(4, **physics)[0].tobytes()
    run(steps=4, **physics)
    assert visc.tobytes() == run(4, resume=True, **physics)[0].tobytes()
    print("Viscous thread and restart checks passed")

    sod = (Path(__file__).resolve().parents[2] / "cases/sod_shock_tube/case.toml").read_text()
    sod = sod.replace("nx = 200", "nx = 60").replace("ny = 20", "ny = 6")
    case.write_text(sod)
    cart = run_cartesian(exe, case, root, dump)
    rectangle(mesh, 60, 6, height=.1)
    sod = sod.replace("[mesh]", '[mesh]\nmesh_file = "grid.msh"')
    for side in ("left", "right", "bottom", "top"):
        bc = "wall" if side in ("bottom", "top") else "transmissive"
        sod += f'\n[[patch]]\nname = "{side}"\nbc = "{bc}"\n'
    case.write_text(sod)
    quads, grid = run(folder='quad')
    assert np.all(grid["types"] == 9)
    xy = grid["points"][grid["connectivity"].reshape(-1, 4)].mean(axis=1)
    indices = (xy[:, 0]*60).astype(int) + 60*(xy[:, 1]*60).astype(int)
    difference("Sod", quads, cart[indices])


def run_cartesian(exe, case, root, dump):
    subprocess.run([exe, "--case", str(case), "--threads", "1", "--set", "max_steps=8",
                    "--set", f"output_root={root}", "--set", f"dump_state={dump}"],
                   check=True, stdout=subprocess.DEVNULL)
    with np.load(dump) as data:
        return data["U"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
