"""A cylinder on a spring in a gas at rest: the body driven by the flow against the exact linear response.

    python cases/validation/features/ibm_spring.py                 # three mass ratios at 20 cells per diameter (minutes; the exact responses are cached)
    python cases/validation/features/ibm_spring.py --full          # ... and at 40 cells per diameter, and the time-step check
    python cases/validation/features/ibm_spring.py --wall cut      # the same with the cut-cell wall (default: the ghost-cell wall)

A rigid cylinder of radius R = 0.1 (inviscid, MUSCL, SSP-RK2, non-reflecting sides of a 2.4 x 2.4 box) is given the velocity v0 = 0.04 (Mach 0.034)
at t = 0 and held by a spring of stiffness k. For a steady oscillation at kR = 0.169 (w = 2, c = sqrt(1.4)) the fluid acts as an added mass and a
radiation damping, F = -(1.0535 rho pi R^2) x'' - (0.0467 rho pi R^2 w) x', and k is chosen so that sqrt(k / (m + m_a)) = 2. The mass ratio
m / (rho pi R^2) is 10, 1 and 0.3: the last one is where an explicit loose coupling is most exposed (the added mass is three times the body's).

The reference is the exact linear response of the impulsive start, x(s) = m v0 / (s^2 (m + m_a(s)) + k) with the added mass of a cylinder in a gas,
m_a(s) = rho pi R^2 K1(x) / (x K0(x) + K1(x)), x = s R / c (`fenice.exact.cylinder_spring_release`, cached next to the runs). A constant added mass
misses how the start shares the body's momentum with the gas over the acoustic time: its trajectory is 2.5 / 3.6 % of the amplitude (rms) away
from the exact one at mass ratios 1 / 0.3, and the exact trajectory leads it by a few degrees of phase. The run and the exact trajectory are fitted
alike, x = exp(-s t) (a sin(w t) + b cos(w t)) over t = 0.1 .. 7 (two periods: the sides do not reflect), and compared by frequency and amplitude;
the rms error of x(t) is in units of the exact amplitude.

Bands, set after the exploratory runs against this reference (uniform mesh, 20 cells per diameter, mass ratios 1 and 0.3, both walls) and before the
study runs (both walls): at 20 cells per diameter the frequency within 1.5 %, the amplitude within 3 %, the
rms error within 10 %; at 40 cells per diameter the frequency within 1 % and the rms error within 6 %, and at most 0.8 of the one at 20 (mass ratios
1 and 0.3); no divergence at any mass ratio; the whole time-step error (fluid scheme and coupling together: the same run at CFL 0.4 and 0.1) at most
2 % of the amplitude; time outputs that clamp a step move the trajectory by at most 1 %. On the adaptive mesh (60^2 base cells and two levels, the
finest level the same 240^2 mesh): frequency within 2 %, amplitude within 4 %, rms error within 12 %, within 5 % of the uniform run.
Measured at 20 cells per diameter, mass ratios 10 / 1 / 0.3: cut wall frequency +0.04 / +0.20 / +0.32 %, rms error 0.2 / 1.1 / 1.5 %; ghost wall
-0.18 / -0.81 / -1.08 %, 0.9 / 5.1 / 7.6 %. Missed, recorded as open: the ghost wall on the adaptive mesh at mass ratio 0.3, amplitude +5.4 % (band 4 %).
"""
import argparse
import math

import numpy as np

import fenice
from fenice import exact, study

STUDY = "ibm_spring"
R = 0.1
RHO_PR2 = math.pi * R * R
C_SOUND = math.sqrt(1.4)
M_ADDED, C_RAD, W = 1.0535 * RHO_PR2, 0.0467 * RHO_PR2 * 2.0, 2.0   # added mass and radiation damping of a steady oscillation at kR = 0.169
V0 = 0.04
T_END = 7.0
T_FIT = np.round(np.arange(0.1, T_END + 1e-9, 0.1), 10)   # the times the exact response is evaluated at
CASE = """[case]
name = "Spring Cylinder"
description = "a cylinder on a spring in a gas at rest (inviscid)"
gui = false
[mesh]
Lx = 2.4
Ly = 2.4
nx = 240
ny = 240
[physics]
use_viscous = false
[boundaries]
bc_xmin = "non_reflecting"
bc_xmax = "non_reflecting"
bc_ymin = "non_reflecting"
bc_ymax = "non_reflecting"
rho_in = 1.0
p_out = 1.0
[numerics]
reconstruction = "muscl"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.4
[run]
t_end = 7.0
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
state = { rho = 1.0, u = 0.0, v = 0.0, p = 1.0 }
"""


def run(ratio, cells, cfl=0.4, *extra, tag="", wall="ghost"):
    """Run one mass ratio; returns the monitor (t, body_x)."""
    m = ratio * RHO_PR2
    k = (m + M_ADDED) * W * W
    wtag = "" if wall == "ghost" else f"_{wall}"
    out = study.study_dir(STUDY) / f"mu{ratio:g}_n{cells}_cfl{cfl:g}{tag}{wtag}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "case.toml").write_text(CASE)
    fenice.run(str(out), f"nx={cells}", f"ny={cells}", f"ibm_mass={m!r}", f"ibm_stiff_x={k!r}", f"ibm_vx={V0}", f"cfl={cfl}", f"ibm_wall={wall}",
               *extra, out_root=out / "run")
    d = fenice.read_monitor(study.case_output(out / "run"))
    return d["t"], d["body_x"]


def reference(ratio, t):
    """x(t) of the linear ODE with the constant added mass and radiation damping of a steady oscillation, and its frequency, decay rate and amplitude."""
    m = ratio * RHO_PR2
    meff = m + M_ADDED
    sigma = C_RAD / (2.0 * meff)
    wd = math.sqrt(W * W - sigma * sigma)
    amp = V0 * m / meff / wd
    return amp * np.exp(-sigma * t) * np.sin(wd * t), wd, sigma, amp


def exact_response(ratio):
    """The exact linear x(t) of the impulsive start at the times T_FIT (computed once, cached in the study folder)."""
    key = f"mu{ratio:g}_v{V0:g}_R{R:g}_c{C_SOUND:.6g}_t{T_FIT[0]:g}-{T_FIT[-1]:g}x{len(T_FIT)}"   # the settings the curve depends on
    path = study.study_dir(STUDY) / f"exact_{key}.npy"
    if path.exists():
        return np.load(path)
    m = ratio * RHO_PR2
    x = exact.cylinder_spring_release(T_FIT, m, (m + M_ADDED) * W * W, V0, R, 1.0, C_SOUND)
    np.save(path, x)
    return x


def fit(t, x, wd, sigma):
    """Least-squares x = a exp(-s t) sin(w t) around the reference frequency and decay rate: (w, s, a)."""
    best = (math.inf, 0.0, 0.0, 0.0)
    for w in np.linspace(0.9 * wd, 1.1 * wd, 201):
        for s in np.linspace(-0.5, 3.0, 71) * sigma:
            b = np.exp(-s * t) * np.sin(w * t)
            a = (b @ x) / (b @ b)
            r = float(np.sum((x - a * b) ** 2))
            if r < best[0]:
                best = (r, w, s, a)
    return best[1:]


def fit_free(t, x, w0=W):
    """Least-squares x = exp(-s t) (a sin(w t) + b cos(w t)), the phase free: (w, s, amplitude sqrt(a^2 + b^2)). A grid, then a finer grid round its best."""
    def search(ws, ss):
        best = (math.inf, 0.0, 0.0, 0.0)
        for w in ws:
            for s in ss:
                e = np.exp(-s * t)
                A = np.stack([e * np.sin(w * t), e * np.cos(w * t)], axis=1)
                ab, *_ = np.linalg.lstsq(A, x, rcond=None)
                r = float(np.sum((x - A @ ab) ** 2))
                if r < best[0]:
                    best = (r, w, s, math.hypot(ab[0], ab[1]))
        return best
    dw, ds = 0.002 * w0, 0.005
    _, w, s, _ = search(np.arange(0.9 * w0, 1.1 * w0, dw), np.arange(-0.05, 0.3, ds))
    _, w, s, a = search(np.linspace(w - dw, w + dw, 81), np.linspace(s - ds, s + ds, 41))
    return w, s, a


def compare(ratio, t, x):
    """(frequency error, amplitude error, rms error in units of the amplitude) of a run against the exact response, both fitted alike."""
    xe = exact_response(ratio)
    xn = np.interp(T_FIT, t, x)
    we, _, ae = fit_free(T_FIT, xe)
    wn, _, an = fit_free(T_FIT, xn)
    return wn / we - 1.0, an / ae - 1.0, float(np.sqrt(np.mean((xn - xe) ** 2))) / ae, ae


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="also 40 cells per diameter and the time-step check")
    ap.add_argument("--wall", choices=("ghost", "cut"), default="ghost", help="the immersed wall (ibm_wall)")
    args = ap.parse_args()
    wall = args.wall
    ok = True
    err = {}
    for cells in (240, 480) if args.full else (240,):
        for ratio in (10, 1, 0.3):
            t, x = run(ratio, cells, wall=wall)
            dw, da, rms, _ = compare(ratio, t, x)
            err[ratio, cells] = rms
            fine = cells == 480
            good = (abs(dw) < (0.01 if fine else 0.015) and (fine or abs(da) < 0.03) and rms < (0.06 if fine else 0.10) and t[-1] > T_END - 0.1)
            ok = ok and good
            print(f"{wall}, mass ratio {ratio:4g}, {cells // 12:2d} cells/D: frequency {100 * dw:+5.2f} %, amplitude {100 * da:+5.2f} %, "
                  f"rms error {100 * rms:4.1f} % of the amplitude  {'ok' if good else 'OUT OF BAND'}", flush=True)
    # the same body on an adaptive mesh: 60^2 base cells and two levels (the finest level is the 240^2 mesh); the band follows the body
    for ratio in (10, 1, 0.3):
        t, x = run(ratio, 60, 0.4, "use_amr=true", "amr_max_level=2", "amr_refine_every=4", tag="_amr", wall=wall)
        dw, da, rms, amp = compare(ratio, t, x)
        tu, xu = run(ratio, 240, wall=wall)
        dev = float(np.sqrt(np.mean((np.interp(T_FIT, t, x) - np.interp(T_FIT, tu, xu)) ** 2))) / amp
        good = abs(dw) < 0.02 and abs(da) < 0.04 and rms < 0.12 and dev < 0.05 and t[-1] > T_END - 0.1
        ok = ok and good
        print(f"{wall}, AMR, mass ratio {ratio:4g}: frequency {100 * dw:+5.2f} %, amplitude {100 * da:+5.2f} %, rms error {100 * rms:4.1f} % of the amplitude, "
              f"{100 * dev:.2f} % from the uniform run  {'ok' if good else 'OUT OF BAND'}", flush=True)
    if args.full:
        for ratio in (1, 0.3):
            fall = err[ratio, 480] / err[ratio, 240]
            ok = ok and fall < 0.8
            print(f"mass ratio {ratio:4g}: error 20 -> 40 cells per diameter x {fall:.2f}  {'ok' if fall < 0.8 else 'OUT OF BAND'}", flush=True)
        ta, xa = run(0.3, 240, 0.4, wall=wall)
        tb, xb = run(0.3, 240, 0.1, wall=wall)
        _, _, _, amp = compare(0.3, ta, xa)
        diff = float(np.sqrt(np.mean((xa - np.interp(ta, tb, xb)) ** 2))) / amp
        ok = ok and diff < 0.02
        print(f"mass ratio 0.3, CFL 0.4 against 0.1: rms difference {100 * diff:.2f} % of the amplitude (time step of the fluid and the coupling together)  "
              f"{'ok' if diff < 0.02 else 'OUT OF BAND'}", flush=True)
        # time outputs clamp a step to the time left before them, a much shorter step than its neighbours: the trajectory must not feel it
        tc, xc = run(0.3, 240, 0.4, "write_interval_time=0.0517", "save_interval=1000000000", tag="_outputs", wall=wall)
        diff = float(np.sqrt(np.mean((xa - np.interp(ta, tc, xc)) ** 2))) / amp
        ok = ok and diff < 0.01
        print(f"mass ratio 0.3, with time outputs every 0.0517 (clamped steps): rms difference {100 * diff:.2f} % of the amplitude  "
              f"{'ok' if diff < 0.01 else 'OUT OF BAND'}", flush=True)
    print("ALL IN BAND" if ok else "OUT OF BAND")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
