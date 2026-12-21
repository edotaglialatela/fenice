"""positivity_fallback on MPI ranks: bitwise equal to serial.

    python cases/validation/features/positivity_mpi.py --check     # serial against 2 to 4 ranks, strips in x and in y

Two periodic jets collide head on (Mach ~ 90 against a pressure of 0.4: the stage leaves the admissible set and is repeated with
first-order faces around the cells that lost density or pressure). The jump sits at a few places around the interface of two
strips: the flags of the cells across the interface are exchanged like the states, and the "the set grew" decision is the OR over
the ranks, so the ranks repeat a stage together. Serial and ranks must give the same bits whatever the position of the jump.
The same on the adaptive mesh (three levels, a forced finest region): there the flags travel along the stage lists of each level.

The cut-cell wall: the jets pull apart round a cylinder (a sphere in 3-D) at the opening of the vacuum, static or moving, uniform and
adaptive. The repair must reach the wall (its band cells reconstructed first order), the ranks must give the serial bits, and with
the key on a run that never repairs must give the bits of the key off.
"""
import re
import sys

import numpy as np

import fenice
from fenice import study

STUDY = "positivity_mpi"
CASE = """[case]
name = "jets_{axis}"
[mesh]
Lx = {lx}
Ly = {ly}
nx = {nx}
ny = {ny}
[boundaries]
bc_xmin = "periodic"
bc_xmax = "periodic"
bc_ymin = "periodic"
bc_ymax = "periodic"
[numerics]
riemann_solver = "HLLC"
reconstruction = "weno5"
time_scheme = "SSP Runge-Kutta 3"
cfl = 0.8
positivity_fallback = true
[run]
t_end = 0.0006
save_interval = 1000000000
[initial]
state = {{ rho = 1.0, u = {u0}, v = {v0}, p = 0.4 }}
[[initial.region]]
shape = "halfspace"
point = [{px}, {py}]
normal = [{nx_}, {ny_}]
state = {{ rho = 1.0, u = {u1}, v = {v1}, p = 0.45 }}
"""


def case_file(axis, jump):
    """A 400 x 4 (axis x) or 4 x 400 (axis y) strip; the jump at cell `jump` of the long axis."""
    x = axis == "x"
    s = CASE.format(axis=axis, lx=1.0 if x else 0.01, ly=0.01 if x else 1.0, nx=400 if x else 4, ny=4 if x else 400,
                    u0=-80.0 if x else 0.0, v0=0.0 if x else -80.0, u1=72.0 if x else 0.0, v1=0.0 if x else 72.0,
                    px=jump / 400 if x else 0.0, py=0.0 if x else jump / 400, nx_=1.0 if x else 0.0, ny_=0.0 if x else 1.0)
    d = study.study_dir(STUDY) / f"case_{axis}{jump}"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "case.toml", "w", newline="\n") as f:
        f.write(s)
    return d


# the adaptive mesh: three levels, the middle fifth of the strip forced to the finest level (the opening of the vacuum sits in it for
# the jump at the middle; with the jump at 0.3 / 0.7 of the length the opening is on coarser leaves and a seam of levels)
AMR = ["use_amr=true", "amr_max_level=2", "amr_force_box=0.4 0.6 0.0 0.01", "cfl=0.95"]


# the cut-cell wall in the jets: a cylinder of radius 0.1 at the opening of the vacuum, across the strips' interfaces
CUT_CASE = """[case]
name = "jets_cut"
[mesh]
Lx = 1.0
Ly = 1.0
nx = 60
ny = 60
[boundaries]
bc_xmin = "periodic"
bc_xmax = "periodic"
bc_ymin = "periodic"
bc_ymax = "periodic"
bc_zmin = "periodic"
bc_zmax = "periodic"
[numerics]
riemann_solver = "HLLC"
reconstruction = "weno5"
time_scheme = "SSP Runge-Kutta 3"
cfl = 0.6
positivity_fallback = true
[run]
t_end = 0.002
save_interval = 1000000000
[ibm]
use_ibm = true
ibm_shape = "Cylinder"
ibm_radius = 0.1
ibm_cx = 0.5
ibm_cy = 0.5
[initial]
state = { rho = 1.0, u = -80.0, v = 0.0, p = 0.4 }
[[initial.region]]
shape = "halfspace"
point = [0.5, 0.0]
normal = [1.0, 0.0]
state = { rho = 1.0, u = 72.0, v = 0.0, p = 0.45 }
"""
SPHERE = ["ibm_shape=Sphere", "ibm_radius=0.15", "ibm_cz=0.25", "nx=40", "ny=40", "nz=20", "Lz=0.5"]
MOVE = ["ibm_vx=2.0", "ibm_vy=0.7"]
CUT_RUNS = {"cut": [], "cut_moving": MOVE, "cut3_sphere": SPHERE, "cut3_moving_sphere": SPHERE + MOVE + ["ibm_vz=0.3"],
            "cut_amr": ["use_amr=true", "amr_max_level=2", "nx=30", "ny=30"],
            "cut3_amr": ["use_amr=true", "amr_max_level=2"] + SPHERE[:3] + ["nx=20", "ny=20", "nz=10", "Lz=0.5"]}
# A fixed number of steps, not an end time: several of these set-ups still hold cells without density or pressure after them (next
# to the wall, where the repair does not reach), which the solver accepts from a run stopped before t_end and refuses at t_end.
# What is compared is serial against ranks; the number of such cells is printed.
CUT_STEPS = ["t_end=1.0", "max_steps=25"]
# a run with the key on and no repair has the bits of the key off (the cut wall's checks and redistribution in the guarded stages)
QUIET = ["use_viscous=false", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3", "max_steps=20"]
QUIET_RUNS = {"cylinder": ["nx=200", "ny=100"], "moving_cylinder": ["nx=200", "ny=100", "ibm_vx=2.0", "ibm_vy=0.7"],
              "amr_cylinder": ["use_amr=true", "amr_max_level=2", "nx=100", "ny=50"],
              "amr_moving_cylinder": ["use_amr=true", "amr_max_level=2", "nx=50", "ny=25", "ibm_vx=0.5", "ibm_vy=0.2"],
              "moving_sphere": ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=64", "ny=32", "nz=16", "Lz=1.0", "bc_zmin=wall",
                                "bc_zmax=wall", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.1"]}


def check_cut(ranks):
    ok = True
    d = study.study_dir(STUDY) / "case_cut"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "case.toml", "w", newline="\n") as f:
        f.write(CUT_CASE)
    for tag, sets in CUT_RUNS.items():
        out = study.study_dir(STUDY) / "check" / tag
        out.mkdir(parents=True, exist_ok=True)
        r = fenice.run(str(d), *sets, *CUT_STEPS, out_root=out / "serial", dump=out / "serial.npz")
        fired = re.search(r"\[POSITIVITY\] (\d+) repair passes", r.stdout)
        bad = re.search(r"(\d+) cell\(s\) have a density or pressure that is not positive", r.stdout)
        band = re.search(r"(\d+) first-order band cells at the cut-cell wall", r.stdout)
        if not fired or int(fired.group(1)) == 0 or not band or int(band.group(1)) == 0:   # the repair must reach the wall
            print(f"{tag}: the repair did not reach the cut-cell wall")
            ok = False
        ref = fenice.read_dump(out / "serial.npz")["U"]
        line = (f"{tag:20s} serial ({band.group(1) if band else 0} first-order band cells, "
                f"{bad.group(1) if bad else 0} without density or pressure)")
        for n in range(2, ranks + 1):
            fenice.run(str(d), *sets, *CUT_STEPS, out_root=out / f"np{n}", mpi=n, dump=out / f"np{n}.npz")
            same = np.array_equal(fenice.read_dump(out / f"np{n}.npz")["U"], ref)
            ok = ok and same
            line += f" | np{n} {'==' if same else 'DIFFERS'}"
        print(line, flush=True)
    for tag, sets in QUIET_RUNS.items():
        out = study.study_dir(STUDY) / "check" / f"quiet_{tag}"
        out.mkdir(parents=True, exist_ok=True)
        dumps = {}
        for key in ("false", "true"):
            r = fenice.run("IBM Flow over Cylinder", *QUIET, *sets, f"positivity_fallback={key}", "use_mpi=false", out_root=out / key,
                           dump=out / f"{key}.npz")
            dumps[key] = fenice.read_dump(out / f"{key}.npz")["U"]
            if key == "true" and not re.search(r"\[POSITIVITY\] 0 repair passes", r.stdout):
                print(f"quiet_{tag}: the repair fired (no check of the quiet path)")
                ok = False
        same = np.array_equal(dumps["false"], dumps["true"])
        ok = ok and same
        print(f"quiet {tag:20s} key on, no repair {'==' if same else 'DIFFERS FROM'} key off", flush=True)
    return ok


def check(ranks):
    ok = True
    runs = [("x", j, []) for j in (133, 198, 199, 200, 201, 202)]   # the strips of 2 and 4 ranks meet at 200 and 100 / 300; 3 ranks at 133 / 267
    runs += [("y", j, []) for j in (133, 198, 199, 200, 201, 202)]
    runs += [("x", j, AMR) for j in (120, 200, 280)]
    for axis, jump, sets in runs:
        folder = case_file(axis, jump)
        tag = f"{axis}{jump}{'_amr' if sets else ''}"
        out = study.study_dir(STUDY) / "check" / tag
        out.mkdir(parents=True, exist_ok=True)
        r = fenice.run(str(folder), *sets, out_root=out / "serial", dump=out / "serial.npz")
        fired = re.search(r"\[POSITIVITY\] (\d+) repair passes", r.stdout)
        if not fired or int(fired.group(1)) == 0:   # a run that never repairs proves nothing
            print(f"{tag}: the repair did not fire")
            ok = False
        ref = fenice.read_dump(out / "serial.npz")["U"]
        line = f"{axis} jump {jump:3d}{' AMR' if sets else '    '} serial"
        for n in range(2, ranks + 1):
            fenice.run(str(folder), *sets, out_root=out / f"np{n}", mpi=n, dump=out / f"np{n}.npz")
            same = np.array_equal(fenice.read_dump(out / f"np{n}.npz")["U"], ref)
            ok = ok and same
            line += f" | np{n} {'==' if same else 'DIFFERS'}"
        print(line, flush=True)
    ok = check_cut(ranks) and ok
    print("ALL MATCH (bitwise)" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(check(4) if "--check" in sys.argv else print(__doc__) or 0)
