"""Order of the cut-cell wall for a viscous flow in 2-D: a steady flow in a square cavity against its exact solution.

    python cases/validation/verification/cut_wall_order_2d.py            # results/validation/cut_wall_order_2d/

The 2-D twin of cut_wall_order.py: the same solid square with a square hole, aligned with the grid (the cells the wall cuts have the
fluid fraction f = 0.2, 0.45 or 0.8 on 40, 52 and 64 cells) or turned 30 degrees. The exact flow is the stream function
A b (1 - (x/b)^2)^2 (1 - (y/b)^2)^2 (zero velocity on the walls, largest velocity 0.1) with density 1 and uniform pressure, held by
the momentum and energy sources that make it an exact steady solution (mu = 0.1). Error: RMS of the velocity error over the cells
farther than 0.125 from the wall, over 0.1.

Bands, fixed before the first run of this script: the aligned cavity's fitted order between 1.5 and 2.5 at each f; its error at 64
cells with f = 0.2 and 0.45 at most 6 times that with f = 0.8; the fitted order of the turned cavity at least 1.5.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sympy as sp

import fenice
from fenice import study

import cut_wall_order as duct_study
from cut_wall_order import B, C, FRACTIONS, GRIDS, INTERIOR, L, MU, ORDER_MAX, ORDER_MIN, SMALL_RATIO, TURN

STUDY = "cut_wall_order_2d"
UMAX, T_END = 0.1, 10.0
AMP = UMAX * 3 * np.sqrt(3) / 8   # |u| of the stream function above is largest where y/b = 1/sqrt(3): 8 AMP / (3 sqrt 3)

CASE = """[case]
name = "{name}"
[mesh]
Lx = {L!r}
Ly = {L!r}
nx = {n}
ny = {n}
[physics]
use_viscous = true
mu = {mu}
use_bodyforce = false
[boundaries]
bc_xmin = "wall"
bc_xmax = "wall"
bc_ymin = "wall"
bc_ymax = "wall"
[numerics]
riemann_solver = "HLLC"
reconstruction = "muscl"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.5
[run]
t_end = {t_end}
save_interval = 1000000000
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_shape = "Airfoil"
ibm_file = "{dat}"
ibm_chord = {chord!r}
ibm_cx = {cx!r}
ibm_cy = {cy!r}
[source]
source_mx = "{smx}"
source_my = "{smy}"
source_E = "{sE}"
[initial]
state = {{ rho = 1.0, u = 0.0, v = 0.0, p = 1.0 }}
[[initial.region]]
shape = "box"
min = [{inside0!r}, {inside0!r}]
max = [{inside1!r}, {inside1!r}]
state = {{ u = "{u0}", v = "{v0}" }}
"""


def exact_local(b):
    """(u, v, momentum source x and y, energy source) of the cavity of half width b, in the cavity's own axes p, q."""
    p, q = sp.symbols("p q")
    psi = sp.Float(AMP) * b * (1 - (p / b) ** 2) ** 2 * (1 - (q / b) ** 2) ** 2
    u, v = sp.diff(psi, q), -sp.diff(psi, p)
    smx = u * sp.diff(u, p) + v * sp.diff(u, q) - MU * (sp.diff(u, p, 2) + sp.diff(u, q, 2))
    smy = u * sp.diff(v, p) + v * sp.diff(v, q) - MU * (sp.diff(v, p, 2) + sp.diff(v, q, 2))
    # uniform pressure and temperature: div(u (E + p)) - div(tau u) = u . (momentum source) - tau : grad u
    sE = u * smx + v * smy - MU * (2 * sp.diff(u, p) ** 2 + 2 * sp.diff(v, q) ** 2 + (sp.diff(u, q) + sp.diff(v, p)) ** 2)
    return (p, q), (u, v, smx, smy, sE)


def write(shape, n, f, tag):
    b = duct_study.half_width(shape, n, f)
    th = TURN if shape == "turned" else 0.0
    c, s = float(np.cos(th)), float(np.sin(th))
    (p, q), local = exact_local(float(b))
    P = f"({c!r}*(x-{C})+{s!r}*(y-{C}))"
    Q = f"({c!r}*(y-{C})-{s!r}*(x-{C}))"

    def text(e):
        return sp.ccode(e.subs({p: sp.Symbol("PP"), q: sp.Symbol("QQ")})).replace("PP", P).replace("QQ", Q)

    u, v, smx, smy, sE = (text(e) for e in local)
    lo = (int(0.2 / (L / n)) + 0.6) * (L / n)   # the outer faces, as in the duct study
    half = L / 2 - lo
    # 1 inside the outer square (solid and cavity), 0 in the gas outside it: no source there
    chi = "*".join(f"(0.5+0.5*({half!r}-abs({a}-{C}))/abs({half!r}-abs({a}-{C})))" for a in ("x", "y"))
    rotate = lambda a, b_: (f"{c!r}*({a})-{s!r}*({b_})", f"{s!r}*({a})+{c!r}*({b_})")
    u0, v0 = rotate(u, v)
    fx, fy = rotate(smx, smy)
    inner = [(float(x), float(y)) for x, y in duct_study.hole(shape, b)]
    hi = L - lo
    pts = [(lo, lo), (hi, lo), (hi, hi), (lo, hi), (lo, inner[0][1])] + inner + [(lo, inner[0][1])]
    d = study.study_dir(STUDY) / "cases" / tag
    d.mkdir(parents=True, exist_ok=True)
    dat = d / "body.dat"
    dat.write_text("".join(f"{x:.17g} {y:.17g}\n" for x, y in pts))
    chord = hi - lo
    return study.write_case(STUDY, tag, CASE.format(name=tag, L=L, n=n, mu=MU, t_end=T_END, dat=str(dat).replace("\\", "/"),
                                                    chord=chord, cx=lo + chord / 4, cy=lo, smx=f"{chi}*({fx})",
                                                    smy=f"{chi}*({fy})", sE=f"{chi}*({sE})", u0=u0, v0=v0, inside0=lo, inside1=hi))


def run(args, shape, n, f):
    tag = f"{shape}_n{n}" + (f"_f{f}" if shape == "aligned" else "")
    return tag, study.run_cached(STUDY, tag, write(shape, n, f, tag), threads=1, force=args.force)


def error(args, shape, n, f=0.0):
    tag, d = run(args, shape, n, f)
    U = fenice.read_dump(d / "final.npz")["U"]
    u, v = (U[:, k] / U[:, 0] for k in (1, 2))
    x = (np.arange(n) + 0.5) * (L / n) - C
    X, Y = np.meshgrid(x, x)
    b = duct_study.half_width(shape, n, f)
    th = TURN if shape == "turned" else 0.0
    xr, yr = np.cos(th) * X + np.sin(th) * Y, -np.sin(th) * X + np.cos(th) * Y
    (p, q), local = exact_local(float(b))
    ul, vl = (sp.lambdify((p, q), e, "numpy")(xr, yr) for e in local[:2])
    ue, ve = np.cos(th) * ul - np.sin(th) * vl, np.sin(th) * ul + np.cos(th) * vl
    far = b - np.maximum(np.abs(xr), np.abs(yr)) > INTERIOR
    du, dv = u.reshape(n, n) - ue, v.reshape(n, n) - ve
    e = float(np.sqrt(np.mean(du[far] ** 2 + dv[far] ** 2)) / UMAX)
    print(f"  {tag:24s} error {e:.3e}", flush=True)
    return e


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=8, help="runs at once, one thread each (default 8)")
    args = ap.parse_args()
    cases = [("aligned", n, f) for f in FRACTIONS for n in GRIDS] + [("turned", n, 0.0) for n in GRIDS]
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        list(pool.map(lambda c: run(args, *c), cases))
    args.force = False   # (run above: read below)
    out, ok = {}, []
    rows = ["| cavity | cells | errors | fitted order | band | result |", "|---|---|---|---|---|---|"]

    def row(name, errors, lo, hi=None):
        order = duct_study.order(GRIDS, errors)
        good = order >= lo and (hi is None or order <= hi)
        ok.append(good)
        rows.append(f"| {name} | {', '.join(map(str, GRIDS))} | {', '.join(f'{e:.3e}' for e in errors)} | {order:.2f} | "
                    f"{f'{lo} to {hi}' if hi else f'>= {lo}'} | {'OK' if good else 'FAIL'} |")
        out[name] = {"errors": errors, "order": order, "pass": bool(good)}

    aligned = {f: [error(args, "aligned", n, f) for n in GRIDS] for f in FRACTIONS}
    for f in FRACTIONS:
        row(f"aligned, f = {f}", aligned[f], ORDER_MIN, ORDER_MAX)
    for f in FRACTIONS[:-1]:
        ratio = aligned[f][-1] / aligned[FRACTIONS[-1]][-1]
        ok.append(ratio <= SMALL_RATIO)
        rows.append(f"| f = {f} over f = {FRACTIONS[-1]} at {GRIDS[-1]} cells | | ratio {ratio:.2f} | | <= {SMALL_RATIO:g} | "
                    f"{'OK' if ratio <= SMALL_RATIO else 'FAIL'} |")
        out[f"ratio_{f}"] = ratio
    row("turned 30 degrees", [error(args, "turned", n) for n in GRIDS], ORDER_MIN)
    (study.study_dir(STUDY) / "cut_wall_order_2d.md").write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    out["passed"] = bool(all(ok))
    fenice.write_summary(STUDY, out)
    print("\n".join(rows))
    print("ALL BANDS PASSED" if out["passed"] else "SOME BANDS FAILED")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
