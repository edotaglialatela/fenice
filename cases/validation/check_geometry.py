"""check_geometry.py -- the immersed-body preview (fenice.geometry) against the solver.

For every case with an immersed body: the number of solid cells of the preview's mask on the case's mesh must equal the one the solver
prints at setup (``[IBM] ... -> N solid cells``), for the case as it is and at a coarser and a finer mesh. A body from an STL file (text and
binary, scaled, turned and moved): its triangles, extent and volume. Exit code 0 if all agree.

    python cases/validation/check_geometry.py
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import numpy as np  # noqa: E402

import fenice  # noqa: E402
from fenice import geometry  # noqa: E402

COUNT = re.compile(r"\[IBM\] .*-> (\d+) solid cells")


def solver_count(case: str, sets: list[str]) -> int | None:
    """Solid cells the solver reports for the case with `sets` applied (one step is enough: the count is printed at setup)."""
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [str(fenice.exe()), "--case", case, "--no-logo", "--set", "max_steps=1", "--set", f"output_root={tmp}"]
        for s in sets:
            cmd += ["--set", s]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    m = COUNT.search(r.stdout)
    if not m:   # say why: a crash or a kill (exit code, stderr) is not a disagreement of the counts
        tail = " | ".join((r.stderr.strip().splitlines() or r.stdout.strip().splitlines() or ["no output"])[-3:])
        print(f"      solver run of {case} {' '.join(sets)} printed no solid-cell count: exit code {r.returncode}; {tail}")
    return int(m[1]) if m else None


def resolved(case: str) -> dict:
    out = subprocess.run([str(fenice.exe()), "--case", case, "--print-config"], capture_output=True, text=True, cwd=ROOT).stdout
    return dict(line.split(" = ", 1) for line in out.splitlines() if " = " in line)


def airfoil_file_checks() -> tuple[int, int]:
    """A Selig and a Lednicer file of a NACA 4412 section, placed with a chord and an angle, against the solver."""
    u = geometry.naca4("4412", 60)
    n = 60
    up, lo = u[: n + 1][::-1], u[n:]
    nl = chr(10)
    ok_count = 0
    with tempfile.TemporaryDirectory() as tmp:
        selig = Path(tmp) / "selig.dat"
        selig.write_text("section" + nl + nl.join(f"{x:.6f} {y:.6f}" for x, y in u) + nl)
        led = Path(tmp) / "lednicer.dat"
        led.write_text("section" + nl + f"{len(up)}. {len(lo)}." + nl + nl + nl.join(f"{x:.6f} {y:.6f}" for x, y in up) + nl + nl
                       + nl.join(f"{x:.6f} {y:.6f}" for x, y in lo) + nl)
        for path in (selig, led):
            q = {"use_ibm": "true", "ibm_shape": "Airfoil", "ibm_file": str(path), "ibm_cx": "3.0", "ibm_cy": "3.0", "ibm_chord": "1.3",
                 "ibm_aoa": "7.5"}
            mine = int(geometry.solid_mask(geometry.body_from_params(q, ROOT), 12.0, 6.0, 480, 240).sum())
            theirs = solver_count("IBM Airfoil", ["use_amr=false", "nx=480", "ny=240", "Lx=12", "Ly=6", "ibm_shape=Airfoil",
                                                  f"ibm_file={path}", "ibm_cx=3.0", "ibm_cy=3.0", "ibm_chord=1.3", "ibm_aoa=7.5"])
            ok = mine == theirs
            ok_count += ok
            print(f"[{'OK' if ok else 'FAIL'}] airfoil file {path.name:14s}              preview {mine:7d}  solver {theirs}")
    return ok_count, 2


def surface_file_checks() -> tuple[int, int]:
    """A text and a binary STL file, scaled, turned and moved: the triangles, extent and volume of the preview against the solver's."""
    unit = geometry.sphere((0.3, 0.0, 0.0), 1.0, 12) * [2.0, 1.0, 0.7]   # (an egg off its origin, so that the angle and the scale both show)
    line = re.compile(r"\[IBM\] .*: (\d+) triangles, x (\S+) to (\S+), y (\S+) to (\S+), z (\S+) to (\S+), volume (\S+)")
    good = 0
    with tempfile.TemporaryDirectory() as tmp:
        text, binary = Path(tmp) / "text.stl", Path(tmp) / "binary.stl"
        text.write_text("solid egg\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {x!r} {y!r} {z!r}\n" for x, y, z in t.tolist())
                                                + "endloop\nendfacet\n" for t in unit) + "endsolid egg\n")
        rec = np.zeros(len(unit), np.dtype([("n", "<f4", 3), ("c", "<f4", (3, 3)), ("e", "<u2")]))
        rec["c"] = unit
        binary.write_bytes(b"solid (a binary file may start with this word)".ljust(80) + len(unit).to_bytes(4, "little") + rec.tobytes())
        for path in (text, binary):
            q = {"use_ibm": "true", "ibm_shape": "Surface", "ibm_file": str(path), "ibm_cx": "1.0", "ibm_cy": "0.9", "ibm_cz": "0.5", "ibm_scale": "0.2",
                 "ibm_aoa": "25", "ibm_chord": "0.4", "nx": "80", "ny": "40", "nz": "20", "Lx": "4", "Ly": "2", "Lz": "1", "use_amr": "false"}
            tri = geometry.body_triangles(q, ROOT)
            points = tri.reshape(-1, 3)
            mine = [len(tri), *np.column_stack([points.min(0), points.max(0)]).ravel(), geometry.mesh_volume(tri)]
            cmd = [str(fenice.exe()), "--case", "IBM Flow over Cylinder", "--no-logo", "--set", "max_steps=1", "--set", f"output_root={tmp}"]
            r = subprocess.run(cmd + [a for k, v in q.items() for a in ("--set", f"{k}={v}")], capture_output=True, text=True, cwd=ROOT)
            m = line.search(r.stdout)
            theirs = [float(v) for v in m.groups()] if m else []
            ok = bool(m) and np.allclose(mine, theirs, rtol=1e-5, atol=1e-5)   # (six printed digits)
            good += ok
            print(f"[{'OK' if ok else 'FAIL'}] surface file {path.name:12s} {len(tri)} triangles, volume {mine[-1]:.6g}  solver {theirs[-1] if theirs else r.stderr[-300:]}")
    return good, 2


def main() -> int:
    cases = subprocess.run([str(fenice.exe()), "--list-cases"], capture_output=True, text=True, cwd=ROOT).stdout.split(chr(10))
    bad, n = 0, 0
    for case in (c.strip() for c in cases if c.strip()):
        p = resolved(case)
        if p.get("use_ibm", "false").lower() != "true" or int(p.get("nz", "1")) > 1:
            continue   # (the preview is a 2-D mask: a 3-D body is checked by the sphere studies)
        for scale in (1.0, 0.5, 1.5):
            nx, ny = int(int(p["nx"]) * scale), int(int(p["ny"]) * scale)
            q = dict(p, nx=str(nx), ny=str(ny))
            body = geometry.body_from_params(q, ROOT)
            mine = int(geometry.solid_mask(body, float(p["Lx"]), float(p["Ly"]), nx, ny).sum())
            theirs = solver_count(case, [f"nx={nx}", f"ny={ny}"] + (["use_amr=false"] if p.get("use_amr", "false") == "true" else []))
            ok = theirs == mine
            n += 1
            bad += not ok
            print(f"[{'OK' if ok else 'FAIL'}] {case:34s} {nx:5d} x {ny:<5d} preview {mine:7d}  solver {theirs}")
    for check in (airfoil_file_checks, surface_file_checks):
        good, m = check()
        n, bad = n + m, bad + (m - good)
    print(f"{n - bad}/{n} agree")
    return 1 if bad or n == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
