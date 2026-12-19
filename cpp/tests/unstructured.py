"""File mesh checks on temporary cases: planar and volume meshes, threads, restarts and 2-4 MPI ranks against serial."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np

from fenice import exe as solver_path, read_vtu
from fenice.msh import FACES, box, rectangle

SIDES = ("left", "right", "bottom", "top", "back", "front")
TYPES = {10: 4, 12: 5, 13: 6, 14: 7}   # output cell type -> element type


def check(root):
    mesh = root / "grid.msh"
    case = root / "case.toml"
    dump = root / "dump.npz"
    exe = solver_path()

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

    # On a displaced mesh the fit must be active. Thin triangles must revert to the linear flux.
    opts = dict(reconstruction="muscl", use_viscous="true", mu=.02, max_steps=8)
    for thin in (False, True):
        if thin:
            rectangle(mesh, 20, 20, triangles=True, height=.05)
        baseline = solve(exe, case, root, folder="linear", **opts)[0]
        fit = dict(opts, viscous_gradient="quadratic")
        trial = solve(exe, case, root, threads=4, folder="quadratic", **fit)[0]
        assert np.isfinite(trial).all()
        assert (trial.tobytes() == baseline.tobytes()) == thin
        with patch.dict(os.environ, FENICE_NO_SIMD="1"):
            scalar = solve(exe, case, root, folder="scalar", **fit)[0]
        assert scalar.tobytes() == trial.tobytes()
    setup()
    print("quadratic gradient, stretched fallback and scalar agreement passed")
    linear = dict(folder="muscl", reconstruction="muscl")
    second, _ = run(**linear)
    assert not np.array_equal(second, u)
    assert second.tobytes() == run(4, **linear)[0].tobytes()
    for flag in ("FENICE_NO_FUSED", "FENICE_NO_SIMD"):
        with patch.dict(os.environ, {flag: "1"}):
            assert second.tobytes() == run(4, **linear)[0].tobytes(), flag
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


def solve(exe, case, root, *, ranks=1, threads=1, **sets):
    """Run the case and return (final state, time, output of the run, output folder)."""
    dump = root / "dump.npz"
    dump.unlink(missing_ok=True)
    folder = root / sets.pop("folder", "out")
    cmd = [exe, "--case", str(case), "--no-logo", "--threads", str(threads)]
    for key, value in dict(output_root=folder, dump_state=dump, save_interval=1000000, write_interval_time=0, **sets).items():
        cmd.extend(["--set", f"{key}={value}"])
    if ranks > 1:
        cmd = ["mpiexec", "-n", str(ranks)] + cmd + ["--set", "use_mpi=true", "--set", f"n_cpus={ranks}", "--mpi-child"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    if ranks > 1:
        assert f"on {ranks} rank(s)" in result.stdout, result.stdout
    with np.load(dump) as data:
        return data["U"], float(data["t"]), result.stdout, folder


def nodes_of(mesh):
    """Node coordinates of an MSH file written by fenice.msh, in node order (the order of the output points)."""
    block = mesh.read_text().split("$Nodes\n")[1].split("$EndNodes")[0].splitlines()
    n = int(block[0].split()[1])
    return np.array([line.split() for line in block[2+n:]], dtype=float)


def geometry(mesh, vtu):
    """Volumes and vertex-mean centres of the cells of a 3-D snapshot, from the double coordinates of the mesh file."""
    points = nodes_of(mesh)
    volumes, centres = [], []
    start = 0
    for end, kind in zip(vtu["offsets"], vtu["types"]):
        ids = vtu["connectivity"][start:end]
        start = end
        inside = points[ids].mean(axis=0)
        total = 0.
        for face in FACES[TYPES[int(kind)]]:
            q = points[ids[list(face)]]
            c = q.mean(axis=0)
            part = sum(np.dot(np.cross(a - c, b - c), c - inside) for a, b in zip(q, np.roll(q, -1, axis=0))) / 6
            total += abs(part)
        volumes.append(total)
        centres.append(inside)
    return np.array(volumes), np.array(centres)


def rotation_matrix():
    def turn(axis, a):
        m = np.eye(3)
        i, j = [k for k in range(3) if k != axis]
        m[i, i] = m[j, j] = math.cos(a)
        m[i, j], m[j, i] = -math.sin(a), math.sin(a)
        return m
    return turn(2, .41) @ turn(1, .73) @ turn(0, -.29)


def volume_case(root, name, mesh, bc, *, frame=None, extra=""):
    """A blast-like non-uniform start; `frame` turns the expressions and the velocity with a turned mesh."""
    r = np.eye(3) if frame is None else frame
    # coordinates of the unturned box: r^T x
    X, Y, Z = (f"(({r[0, i]:.17g})*x+({r[1, i]:.17g})*y+({r[2, i]:.17g})*z)" for i in range(3))
    base = (f"0.2+0.1*{Y}", f"-0.1+0.05*{Z}", f"0.15*{X}")
    u, v, w = ("+".join(f"({r[i, j]:.17g})*({base[j]})" for j in range(3)) for i in range(3))
    text = (f'[case]\nname = "{name}"\n[mesh]\nmesh_file = "{mesh.name}"\n[run]\nt_end = 10.0\n[numerics]\ncfl = 0.3\n'
            f'[initial]\nstate = {{rho = "1+0.2*sin(3*{X})*cos(2*{Y})*cos(2*{Z})", p = "1+0.5*exp(-8*(({X}-0.4)^2+({Y}-0.3)^2+({Z}-0.6)^2))", '
            f'u = "{u}", v = "{v}", w = "{w}"}}\n{extra}')
    for side in SIDES:
        text += f'[[patch]]\nname = "{side}"\nbc = "{bc}"\n'
    path = root / f"{name}.toml"
    path.write_text(text)
    return path


def check_volume(root, exe):
    for cells in ("hex", "prism", "tet", "pyramid"):
        mesh = root / f"{cells}.msh"
        box(mesh, 5, 4, 3, cells=cells, jitter=.15, width=1.25)
        case = volume_case(root, f"free_{cells}", mesh, "transmissive")
        case.write_text(case.read_text().split("[initial]")[0] + "[initial]\nstate = {rho = 1.0, p = 1.0, u = 0.3, v = -0.2, w = 0.1}\n"
                        + "".join(f'[[patch]]\nname = "{side}"\nbc = "transmissive"\n' for side in SIDES))
        walls = volume_case(root, f"walls_{cells}", mesh, "wall")
        for rec in ("none", "muscl"):
            u = solve(exe, case, root, max_steps=8, reconstruction=rec)[0]
            error = np.abs(u - u[0]).max()
            exact = np.abs(u[0] - [1., .3, -.2, 1/.4 + .5*.14, .1]).max()
            print(f"3-D free stream {cells} {rec}", max(error, exact))
            assert max(error, exact) < 1e-12
            start, _, _, folder = solve(exe, walls, root, t_end=1e-300, reconstruction=rec, folder=f"w_{cells}_{rec}")
            vtu = read_vtu(sorted(folder.glob("*/*.vtu"))[0])
            volume = geometry(mesh, vtu)[0]
            end = solve(exe, walls, root, max_steps=8, reconstruction=rec)[0]
            if rec == "muscl":
                with patch.dict(os.environ, FENICE_NO_FUSED="1", FENICE_NO_SIMD="1"):
                    reference = solve(exe, walls, root, max_steps=8, reconstruction=rec)[0]
                assert end.tobytes() == reference.tobytes(), cells
            drift = np.abs(volume @ (end - start)[:, [0, 3]]).max()
            print(f"3-D wall mass and energy {cells} {rec}", drift)
            assert drift < 1e-12 and np.abs(end - start).max() > 1e-3

    # The mesh and the state turned together give the turned result. The limiter of MUSCL acts on each velocity component
    # by itself, so with it only turns that permute the axes are exact.
    general, permuted = rotation_matrix(), np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
    viscous = "[physics]\nuse_viscous = true\nmu = 0.02\n"
    for label, rec, turn, extra in (("first order", "none", general, ""), ("viscous", "none", general, viscous),
                                    ("MUSCL, axes permuted", "muscl", permuted, "")):
        results = []
        for name, frame in (("straight", None), ("turned", turn)):
            mesh = root / f"{name}.msh"
            box(mesh, 6, 5, 4, cells="tet", jitter=.15, rotation=None if frame is None else frame.tolist())
            case = volume_case(root, name, mesh, "no_slip" if extra else "wall", frame=frame, extra=extra)
            u, _, _, folder = solve(exe, case, root, max_steps=8, reconstruction=rec, folder=f"{name}_{rec}_{bool(extra)}")
            centres = geometry(mesh, read_vtu(sorted(folder.glob("*/*_8.vtu"))[0]))[1]
            if frame is not None:
                centres = centres @ frame
                u = u.copy()
                u[:, [1, 2, 4]] = u[:, [1, 2, 4]] @ frame
            results.append(u[np.lexsort(centres.round(9).T)])
        difference = np.abs(results[0] - results[1]).max()
        print(f"3-D rotation, {label}", difference)
        assert difference < 1e-12

    # a box of hexahedra against the Cartesian solver, at the same fixed time step
    common = ('[case]\nname = "{name}"\n[mesh]\nLx = 1.6\nLy = 1.2\nLz = 1.0\n{mesh}\n[numerics]\ncfl = 0.9\nreconstruction = "none"\n'
              'time_scheme = "Explicit Euler"\n[run]\nt_end = 10.0\ndt_max = 0.002\n'
              '[initial]\nstate = {{rho = 1.0, p = 1.0, u = 0.0, v = 0.0, w = 0.0}}\n'
              '[[initial.region]]\nshape = "sphere"\ncenter = [0.55, 0.45, 0.35]\nradius = 0.31\nstate = {{p = 10.0, rho = 2.0}}\n')
    cart = root / "cartesian.toml"
    # (a Cartesian case not marked 3-D starts from its 2-D field, extruded)
    cart.write_text(common.format(name="Cartesian box", mesh="nx = 16\nny = 12\nnz = 10").replace("[mesh]", "requires_3d = true\n[mesh]")
                    + "[boundaries]\n" + "".join(f'bc_{side} = "wall"\n' for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")))
    mesh = root / "cube_cells.msh"
    box(mesh, 16, 12, 10, width=1.6, height=1.2)
    file_case = root / "file_box.toml"
    file_case.write_text(common.format(name="File box", mesh=f'mesh_file = "{mesh.name}"')
                         + "".join(f'[[patch]]\nname = "{side}"\nbc = "wall"\n' for side in SIDES))
    a, ta = solve(exe, cart, root, max_steps=30)[:2]
    b, tb, _, folder = solve(exe, file_case, root, max_steps=30, folder="filebox")
    centres = geometry(mesh, read_vtu(sorted(folder.glob("*/*_30.vtu"))[0]))[1]
    i, j, k = (centres/.1).astype(int).T
    difference = np.abs(b - a[(k*12 + j)*16 + i]).max()
    print("3-D hexahedra against Cartesian", difference, "times", ta, tb)
    assert difference < 1e-12 and ta == tb and np.abs(a[:, 4]).max() > .1

    # Resolve the threshold after the case, config and command-line reconstruction overrides.
    opts = dict(max_steps=8, reconstruction="muscl", time_scheme="ssprk2")
    default = solve(exe, file_case, root, **opts)[0]
    assert default.tobytes() == solve(exe, file_case, root, shock_blend=.1, **opts)[0].tobytes()
    assert default.tobytes() != solve(exe, file_case, root, shock_blend=.2, **opts)[0].tobytes()
    config = root / "threshold.cfg"
    config.write_text("reconstruction=muscl\nshock_blend=0.2\n")
    for args, expected in (([], .2), (["--set", "shock_blend=auto"], .1), (["--set", "shock_blend=0"], 0.)):
        text = subprocess.check_output([exe, "--case", file_case, "--config", config, "--print-config", *args], text=True)
        assert float(next(row.split("=")[1] for row in text.splitlines() if row.startswith("shock_blend ="))) == expected

    # Compare uncapped steps on an anisotropic box with a uniform gas at rest.
    box(mesh, 8, 12, 10, width=1.6, height=1.2)
    rest = ('[case]\nname = "Rest"\nrequires_3d = true\n[mesh]\nLx = 1.6\nLy = 1.2\nLz = 1.0\n{mesh}\n'
            '[initial]\nstate = {{rho = 1.0, p = 1.0, u = 0.0, v = 0.0, w = 0.0}}\n')
    cart.write_text(rest.format(mesh="nx = 8\nny = 12\nnz = 10"))
    file_case.write_text(rest.format(mesh=f'mesh_file = "{mesh.name}"')
                         + "".join(f'[[patch]]\nname = "{side}"\nbc = "wall"\n' for side in SIDES))
    for mu in (0., .02, 1.):
        opts = dict(max_steps=1, use_viscous=str(mu > 0).lower(), mu=mu, cfl=.5, t_end=1.)
        ta = solve(exe, cart, root, **opts)[1]
        tb = solve(exe, file_case, root, **opts)[1]
        print("3-D box step ratio", mu, tb/ta)
        assert abs(tb/ta - 1.) < 1e-12

    # threads and resume, on a mesh large enough for the threaded loops
    mesh = root / "many.msh"
    box(mesh, 10, 10, 8, cells="tet", jitter=.15)
    case = volume_case(root, "many", mesh, "wall")
    for rec in ("none", "muscl"):
        one = solve(exe, case, root, max_steps=8, reconstruction=rec, folder=f"many_{rec}")[0]
        assert one.tobytes() == solve(exe, case, root, threads=4, max_steps=8, reconstruction=rec)[0].tobytes()
        solve(exe, case, root, max_steps=4, reconstruction=rec, folder=f"resume_{rec}")
        again = solve(exe, case, root, max_steps=4, resume="true", reconstruction=rec, folder=f"resume_{rec}")[0]
        assert one.tobytes() == again.tobytes()
    print("3-D thread and restart checks passed")


def check_ranks(root, exe):
    """Distributed runs against serial: the final state and the files, byte for byte; resume on another rank count."""
    box(root / "rank_tet.msh", 8, 6, 5, cells="tet", jitter=.15)
    box(root / "rank_hex.msh", 9, 7, 6, jitter=.15)
    rectangle(root / "rank_tri.msh", 50, 42, triangles=True, jitter=.15, angle=.3)
    viscous = "[physics]\nuse_viscous = true\nmu = 0.02\n"
    flat = ('[case]\nname = "rank_tri"\n[mesh]\nmesh_file = "rank_tri.msh"\n[run]\nt_end = 10.0\n[numerics]\ncfl = 0.3\n'
            '[source]\nsource_E = "t*x"\n[initial]\nstate = {rho = "1+0.1*sin(3*x)*cos(2*y)", p = 1.0, u = "0.2+0.1*y", v = "0.1*x"}\n'
            + viscous + "".join(f'[[patch]]\nname = "{side}"\nbc = "{bc}"\n' for side, bc in
                                (("left", "vel_inlet"), ("right", "outlet"), ("bottom", "no_slip"), ("top", "wall"))))
    (root / "rank_tri.toml").write_text(flat)
    runs = [("triangles, viscous, MUSCL", root / "rank_tri.toml", dict(reconstruction="muscl")),
            ("triangles, first order", root / "rank_tri.toml", dict(reconstruction="none", use_viscous="false")),
            ("tetrahedra, viscous, MUSCL", volume_case(root, "rank_tet", root / "rank_tet.msh", "no_slip", extra=viscous),
             dict(reconstruction="muscl")),
            ("hexahedra, first order", volume_case(root, "rank_hex", root / "rank_hex.msh", "wall"), dict(reconstruction="none"))]
    for label, case, sets in (runs[0], runs[2]):
        runs.append((label + ", quadratic", case, dict(sets, viscous_gradient="quadratic")))
    for label, case, sets in runs:
        serial, t, _, folder = solve(exe, case, root, max_steps=8, folder=f"s_{case.stem}_{sets['reconstruction']}", **sets)
        files = {f.name: f.read_bytes() for pattern in ("*/*.vtu", "*/*_restart.npz") for f in folder.glob(pattern)}
        assert any(name.endswith(".npz") for name in files) and any(name.endswith(".vtu") for name in files), sorted(files)
        for ranks in (2, 3, 4):
            u, tr, _, other = solve(exe, case, root, ranks=ranks, max_steps=8, folder=f"r{ranks}_{case.stem}_{sets['reconstruction']}",
                                    **sets)
            assert (u.tobytes(), tr) == (serial.tobytes(), t), (label, ranks, np.abs(u - serial).max())
            written = {f.name: f.read_bytes() for pattern in ("*/*.vtu", "*/*_restart.npz") for f in other.glob(pattern)}
            assert written == files, (label, ranks, sorted(written))
        print(f"2, 3 and 4 ranks equal serial: {label}")
    for run in (runs[2], runs[-1]):
        check_rank_resume(root, exe, run)


def check_rank_resume(root, exe, run):
    _, case, sets = run
    serial = solve(exe, case, root, max_steps=8, folder="rs", **sets)[0]
    for ranks in (3, 1):
        folder = f"resume_ranks_{ranks}_{sets.get('viscous_gradient', 'linear')}"
        solve(exe, case, root, ranks=2, max_steps=4, folder=folder, **sets)
        again = solve(exe, case, root, ranks=ranks, max_steps=4, resume="true", folder=folder, **sets)[0]
        assert serial.tobytes() == again.tobytes()
    print("checkpoint of 2 ranks resumed on 3 and on 1", sets.get("viscous_gradient", "linear"))


if __name__ == "__main__":
    exe = solver_path()
    with tempfile.TemporaryDirectory() as directory:
        check(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        check_volume(Path(directory), exe)
    if shutil.which("mpiexec"):
        with tempfile.TemporaryDirectory() as directory:
            check_ranks(Path(directory), exe)
    elif os.environ.get("CI"):
        raise SystemExit("no mpiexec: the distributed checks cannot run")
    else:
        print("[skip] no mpiexec: the distributed checks did not run")
