"""A cylinder released in a stratified gas: weight and buoyancy of a body driven by the flow.

    python cases/validation/features/ibm_gravity.py              # three mass ratios at 20 cells per diameter (seconds)
    python cases/validation/features/ibm_gravity.py --wall cut   # the same with the cut-cell wall (default: the ghost-cell wall)

A rigid cylinder of radius R = 0.1 (inviscid, MUSCL, SSP-RK2, closed box of 2.4 x 2.4, gravity g = 0.2 downwards) sits at rest in an isothermal gas
in hydrostatic balance, p / rho = 1, rho = rho0 exp(-g y), so that the pressure the wall sees gives the buoyancy: the force of the pressure on the body
is the weight of the gas it displaces (Archimedes) and the solver adds the weight m g of the body. The net force F = -(m - rho_c V) g (V = pi R^2,
rho_c = the gas density at the body's centre) is a step at t = 0, and until the sound reflected by the walls returns (t about 2) the exact linear
response of a cylinder in a gas at rest is the inverse Laplace transform of

    Y(s) = F / (s^3 (m + m_a(s))),        m_a(s) = rho_c V K1(x) / (x K0(x) + K1(x)),  x = s R / c

(`fenice.exact.cylinder_force_release`). The constant added mass of a steady oscillation (1.0535 rho V at kR = 0.169) is not the answer to a step: the
added mass builds up over the acoustic time, and a constant-acceleration fit read against it is 1.3 - 2 % (sinking) and 4 - 7 % (rising) fast for
either wall. The mass ratio m / (rho_c V) is 3 (it sinks), 1 (neutral: it must stay, the check of the buoyancy itself) and 0.5 (it rises). The
hydrostatic state is not exactly balanced by the scheme (a transient of the second order in the cell size) and the neutral body measures that.

Bands, set after the exploratory runs against the exact response (20 cells per diameter, both walls) and before the study runs: the displacement at t = 0.6, 0.9 and 1.2 within 2 % of the exact one for the
sinking body and within 5 % for the rising one; the neutral body displaced at most 5 % of the sinking body's displacement at t = 1.2. With the
ghost-cell wall the rising body stays about 3 % ahead (+2.8 / +2.9 / +3.9 % at t = 1.2 and 10 / 20 / 40 cells per diameter): about 0.6 % of excess
static buoyancy (the held body's load) multiplied by the small net force of the light body.
"""
import argparse
import math

import numpy as np

import fenice
from fenice import exact, study

STUDY = "ibm_gravity"
R, G = 0.1, 0.2
V = math.pi * R * R
M_ADDED_RATIO = 1.0535
YC = 1.2
RHO_C = math.exp(-G * YC)
C_SOUND = math.sqrt(1.4)   # isothermal, p / rho = 1
T_CHECK = (0.6, 0.9, 1.2)
CASE = """[case]
name = "Gravity Cylinder"
description = "a cylinder released in a stratified gas (inviscid)"
gui = false
[mesh]
Lx = 2.4
Ly = 2.4
nx = 240
ny = 240
[physics]
use_viscous = false
use_bodyforce = true
gx = 0.0
gy = -0.2
[boundaries]
bc_xmin = "wall"
bc_xmax = "wall"
bc_ymin = "wall"
bc_ymax = "wall"
rho_in = 1.0
p_out = 1.0
[numerics]
reconstruction = "muscl"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.4
[run]
t_end = 1.4
save_interval = 100000
monitor_interval = 1
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_shape = "Cylinder"
ibm_radius = 0.1
ibm_cx = 1.2
ibm_cy = 1.2
[initial]
state = { rho = "exp(-0.2 * y)", u = 0.0, v = 0.0, p = "exp(-0.2 * y)" }
"""


def run(ratio, cells=240, wall="ghost"):
    out = study.study_dir(STUDY) / (f"mu{ratio:g}_n{cells}" + ("" if wall == "ghost" else f"_{wall}"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "case.toml").write_text(CASE)
    fenice.run(str(out), f"nx={cells}", f"ny={cells}", f"ibm_mass={ratio * RHO_C * V!r}", f"ibm_wall={wall}", out_root=out / "run")
    d = fenice.read_monitor(study.case_output(out / "run"))
    return d["t"], d["body_y"]


def fit(t, y, t0=0.3, t1=1.2):
    """Least-squares y = y0 + a t^2 / 2 over the window: (a, y0) (the constant-acceleration reading)."""
    w = (t >= t0) & (t <= t1)
    A = np.stack([0.5 * t[w] ** 2, np.ones(int(w.sum()))], axis=1)
    sol, *_ = np.linalg.lstsq(A, y[w], rcond=None)
    return float(sol[0]), float(sol[1])


def exact_drop(ratio):
    """The exact displacement of the released body at the times T_CHECK."""
    m = ratio * RHO_C * V
    return exact.cylinder_force_release(np.array(T_CHECK), m, -(m - RHO_C * V) * G, R, RHO_C, C_SOUND)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wall", choices=("ghost", "cut"), default="ghost", help="the immersed wall (ibm_wall)")
    wall = ap.parse_args().wall
    ok = True
    drop = {}
    for ratio in (3, 1, 0.5):
        t, y = run(ratio, wall=wall)
        y = y - y[0]
        i = int(np.searchsorted(t, 1.2))
        drop[ratio] = float(y[min(i, len(y) - 1)])
        if ratio == 1:
            continue
        rel = np.interp(T_CHECK, t, y) / exact_drop(ratio) - 1.0
        good = float(np.max(np.abs(rel))) < (0.02 if ratio > 1 else 0.05)
        ok = ok and good
        print(f"{wall}, mass ratio {ratio:4g}: displacement at t = 0.6 / 0.9 / 1.2 {' / '.join(f'{100 * r:+.2f}' for r in rel)} % of the exact one  "
              f"{'ok' if good else 'OUT OF BAND'}", flush=True)
    neutral = abs(drop[1]) / abs(drop[3])
    good = neutral < 0.05
    ok = ok and good
    print(f"{wall}, mass ratio    1: displacement at t = 1.2 is {100 * neutral:.1f} % of the sinking body's  {'ok' if good else 'OUT OF BAND'}", flush=True)
    print("ALL IN BAND" if ok else "OUT OF BAND")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
