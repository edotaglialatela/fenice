"""Curved immersed wall against an exact solution: the supersonic vortex around a cylinder.

    python cases/validation/verification/ibm_vortex.py            # results/validation/ibm_vortex/  (40, 80, 160 cells per radius)

The steady irrotational vortex u_theta = A / r around a cylinder of radius R = 1 is an exact solution of the Euler equations
(isentropic, Mach 2.25 at the wall, c = 1 there): p grows outwards with dp/dr = rho u_theta^2 / r. The run starts from the exact
field with the full cylinder at the centre of a 4 x 4 box (slip wall, transmissive sides) and is read at t = 0.4, before the
sides can matter: the error of the cells 2.5 to 5 cells from the wall is the error the wall makes. A wall that takes a zero
normal pressure gradient puts a systematic overpressure on the whole ring that falls only as the first power of h; the wall's fit
carries the normal momentum balance dp/dn = rho kappa u_t^2, and its ghost values inside the body follow it.

Bands:
  1. at the finest mesh the RMS of the relative pressure error is at most 2e-3 and its signed mean at most 2e-3 either way, and the RMS falls with each
     refinement. These are regression criteria, set after the results were seen (RMS 3.1e-3, 2.3e-3, 1.3e-3), not predictions. The RMS leads because
     errors of both signs cancel in the mean. The observed orders of both between the two finest meshes are printed and kept in the summary, without
     a band: 0.87 (RMS) and 1.12 (mean), first order beside the curved wall;
  2. start-up: the Mach 2 cylinder (the case of the repository, 25 cells per diameter, started from the uniform state, t = 4) forms a
     detached bow shock, its stand-off distance over the diameter within 20 % of the correlation for a cylinder,
     Delta / R = 0.386 exp(4.67 / M^2), 0.62 diameters at Mach 2 (set before the run; the curved-wall ghost values are weighted by how
     well the flow follows the wall, so an impulsive start does not pin the shock to the wall).
"""
import math

import numpy as np

import fenice
from fenice import study

STUDY = "ibm_vortex"
GAMMA, MACH, R, C, L, T_END = 1.4, 2.25, 1.0, 2.0, 4.0, 0.4
BAND_RMS, BAND_MEAN = 2e-3, 2e-3
STANDOFF_REF = 0.5 * 0.386 * math.exp(4.67 / 4.0)   # Delta / D at Mach 2
BAND_STANDOFF = (0.8 * STANDOFF_REF, 1.2 * STANDOFF_REF)

CASE = """[case]
name = "Supersonic vortex"
description = "irrotational vortex around a cylinder, exact steady solution"
[mesh]
Lx = {L}
Ly = {L}
nx = {n}
ny = {n}
[physics]
use_viscous = false
use_bodyforce = false
[boundaries]
bc_xmin = "transmissive"
bc_xmax = "transmissive"
bc_ymin = "transmissive"
bc_ymax = "transmissive"
[numerics]
riemann_solver = "HLLC"
reconstruction = "muscl"
muscl_limiter = "Van Leer"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.4
[run]
t_end = {t_end}
save_interval = 1000000000
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_shape = "Cylinder"
ibm_radius = {R}
ibm_cx = {C}
ibm_cy = {C}
[initial]
state = {{ rho = "pow({c2},2.5)", u = "-{M}*{R}*(y-{C})/{r2}", v = "{M}*{R}*(x-{C})/{r2}", p = "pow({c2},3.5)/1.4" }}
"""


def exact(x, y):
    """rho, u, v, p of the vortex (x, y measured from the cylinder centre; r clipped at 0.7 R inside the body)."""
    r2 = np.maximum(x * x + y * y, (0.7 * R) ** 2)
    c2 = 1.0 + 0.5 * (GAMMA - 1.0) * MACH ** 2 * (1.0 - R * R / r2)
    rho = c2 ** (1.0 / (GAMMA - 1.0))
    return rho, -MACH * R * y / r2, MACH * R * x / r2, rho * c2 / GAMMA


def vortex_case(n):
    dx, dy, m = f"(x-{C})", f"(y-{C})", (0.7 * R) ** 2
    raw = f"({dx}*{dx}+{dy}*{dy})"
    r2 = f"(0.5*({raw}+{m}+abs({raw}-{m})))"   # max(r^2, m): the continuation inside the body stays finite
    c2 = f"(1+0.2*{MACH ** 2}*(1-{R * R}/{r2}))"
    text = CASE.format(L=L, n=n, t_end=T_END, R=R, C=C, M=MACH, r2=r2, c2=c2)
    return study.write_case(STUDY, f"vortex_{n}", text)


def pressure_error(run_dir, cells_per_radius):
    """Mean and RMS of the relative pressure error of the cells 2.5 to 5 cells from the wall."""
    n = int(L * cells_per_radius)
    h = 1.0 / cells_per_radius
    x = (np.arange(n) + 0.5) * h - C
    X, Y = np.meshgrid(x, x)
    X, Y = X.ravel(), Y.ravel()
    r = np.hypot(X, Y)
    _, _, _, p = fenice.primitive(fenice.read_dump(run_dir / "final.npz")["U"])
    pe = exact(X, Y)[3]
    sel = (r - R > 2.5 * h) & (r - R < 5.0 * h)
    e = p[sel] / pe[sel] - 1.0
    return float(np.mean(e)), float(np.sqrt(np.mean(e * e)))


def standoff(run_dir, nx, ny, h):
    """Bow-shock stand-off distance over the diameter of the Mach 2 cylinder (centre row, density half way to the post-shock value), None if no shock."""
    rho = fenice.read_dump(run_dir / "final.npz")["U"][:, 0].reshape(ny, nx)
    row = rho[ny // 2 - 1: ny // 2 + 1].mean(axis=0)
    x = (np.arange(nx) + 0.5) * h
    mid = 0.5 * (1.0 + 2.667)
    found = (row > mid) & (x < 1.75 - 0.5 * h)
    i = int(np.argmax(found))
    if not found.any() or i == 0:
        return None
    return (1.75 - (x[i - 1] + (mid - row[i - 1]) / (row[i] - row[i - 1]) * h)) / 0.5


def main():
    ap = study.parser(__doc__.splitlines()[0])
    args = ap.parse_args()
    sizes = (40, 80, 160)
    out = {"sizes": list(sizes), "t": T_END}
    errs, rms = [], []
    for k in sizes:
        d = study.run_cached(STUDY, f"wall_{k}", vortex_case(int(L * k)), mpi=args.mpi, force=args.force)
        mean, r = pressure_error(d, k)
        errs.append(mean)
        rms.append(r)
    out["wall"], out["rms"] = errs, rms
    print(f"mean relative pressure error at {sizes} cells per radius: " + "  ".join(f"{e:+.3e}" for e in errs))
    print("RMS of the same cells: " + "  ".join(f"{e:.3e}" for e in rms))
    out["order_mean"], out["order_rms"] = (math.log2(abs(e[-2]) / abs(e[-1])) for e in (errs, rms))
    out["pass_rms"] = bool(rms[-1] <= BAND_RMS)
    out["pass_mean"] = bool(abs(errs[-1]) <= BAND_MEAN)
    out["pass_falls"] = all(b < a for a, b in zip(rms, rms[1:]))
    nx, ny, h = 400, 600, 0.02   # the Mach 2 cylinder, 25 cells per diameter
    d = study.run_cached(STUDY, "mach2", "IBM Supersonic Flow over Cylinder", f"nx={nx}", f"ny={ny}",
                         "t_end=4", "save_interval=1000000000", mpi=args.mpi, force=args.force)
    so = standoff(d, nx, ny, h)
    out["standoff"] = so
    out["pass_standoff"] = bool(so is not None and BAND_STANDOFF[0] <= so <= BAND_STANDOFF[1])
    print(f"Mach 2 cylinder, t = 4: stand-off / D {so} (band {BAND_STANDOFF[0]:.3f}-{BAND_STANDOFF[1]:.3f}, "
          f"{'pass' if out['pass_standoff'] else 'FAIL'})")
    out["passed"] = out["pass_rms"] and out["pass_mean"] and out["pass_falls"] and out["pass_standoff"]
    print(f"finest mesh: RMS {rms[-1]:.2e} (band {BAND_RMS:.0e}, {'pass' if out['pass_rms'] else 'FAIL'}), "
          f"mean {errs[-1]:+.2e} (band {BAND_MEAN:.0e} either way, {'pass' if out['pass_mean'] else 'FAIL'}); "
          f"the RMS falls with each refinement: {'pass' if out['pass_falls'] else 'FAIL'}")
    print(f"observed order between the two finest meshes (reported): RMS {out['order_rms']:.2f}, mean {out['order_mean']:.2f}")
    fenice.write_summary(STUDY, out)
    print("ALL BANDS PASSED" if out["passed"] else "SOME BANDS FAILED")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
