"""Order of the cut-cell wall for a viscous flow: steady laminar flow along periodic z in a square duct and a pipe.

    python cases/validation/verification/cut_wall_order.py            # results/validation/cut_wall_order/  (the ducts)
    python cases/validation/verification/cut_wall_order.py --full     # adds the pipe (112 and 160 cells, about two hours)
    python cases/validation/verification/cut_wall_order.py --jobs 1   # one duct run at a time (default: 8 at once)

The body is a solid square with a hole of the duct's section (a polygon with a zero-width slit), so the gas inside has a no-slip cut
wall all round; a body force along z drives it and the exact steady profile is known. The square's outer faces cut their cells to the
fluid fraction 0.6 and the gas outside it starts at rest: it is not measured, and small cells in the narrow gap to the domain's sides
are unstable on their own. Error: RMS of w over the cells farther than
0.125 from the wall (the same region on every grid), over the largest velocity 0.1. The duct aligned with the grid has its half
width moved with the mesh, so that the row of cells the wall cuts has the same fluid fraction f on 40, 52 and 64 cells: the fitted
order is an order, and f < 1/2 (small cells, redistributed every stage) is read against f = 0.8 (not redistributed). The duct turned
30 degrees and the pipe cut their cells at every fraction. 3-D (4 cells along z), HLLC, MUSCL, SSP-RK2, CFL 0.5, mu = 0.1.

Bands, fixed before the first run of this script: the aligned duct's fitted order between 1.5 and 2.5 at each f; its error at
64 cells with f = 0.2 and 0.45 at most 6 times that with f = 0.8; the fitted order of the turned duct, and of the pipe, at least 1.5.
(The first runs, with the outer faces at 0.2 whatever the mesh, blew up in the outer gap at 64 cells; the bands are unchanged.)
Reported without a band: f = 0.2 at 52 cells with CFL 0.25 (the steady state depends on the time step where cells are redistributed).
The duct meshes are too small to gain from threads: --jobs of their runs go at once, one thread each. The pipe runs on 8 threads.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import fenice
from fenice import study

STUDY = "cut_wall_order"
MU, WMAX, L, C, R, B = 0.1, 0.1, 2.5, 1.25, 0.9, 0.7
GRIDS, PIPE_GRIDS = (40, 52, 64), (112, 160)
PIPE_THREADS = 8
FRACTIONS = (0.2, 0.45, 0.8)
TURN = np.pi / 6
INTERIOR = 0.125
ORDER_MIN, ORDER_MAX, SMALL_RATIO = 1.5, 2.5, 6.0

CASE = """[case]
name = "{name}"
[mesh]
Lx = {L!r}
Ly = {L!r}
Lz = {Lz!r}
nx = {n}
ny = {n}
nz = 4
[physics]
use_viscous = true
mu = {mu}
use_bodyforce = true
gx = 0.0
gy = 0.0
gz = {g!r}
[boundaries]
bc_xmin = "wall"
bc_xmax = "wall"
bc_ymin = "wall"
bc_ymax = "wall"
bc_zmin = "periodic"
bc_zmax = "periodic"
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
[initial]
state = {{ rho = 1.0, u = 0.0, v = 0.0, p = 1.0 }}
[[initial.region]]
shape = "box"
min = [{inside0!r}, {inside0!r}]
max = [{inside1!r}, {inside1!r}]
state = {{ w = "{w0}" }}
"""


def duct(x, y, b, g):
    """The exact axial velocity of the square duct |x|, |y| <= b under the force g (series in odd k)."""
    s = 0.0
    for k in range(1, 80, 2):
        a = k * np.pi / (2 * b)
        ratio = np.exp(a * (np.abs(y) - b)) * (1 + np.exp(-2 * a * np.abs(y))) / (1 + np.exp(-2 * a * b))   # cosh(ay)/cosh(ab)
        s = s + (-1) ** ((k - 1) // 2) / k ** 3 * (1 - ratio) * np.cos(a * x)
    return 16 * b * b * g / (MU * np.pi ** 3) * s


def hole(shape, b):
    """The section, clockwise from its leftmost point."""
    if shape == "pipe":
        return [(C + R * np.cos(t), C + R * np.sin(t)) for t in np.pi - np.linspace(0, 2 * np.pi, 721)]
    th = TURN if shape == "turned" else 0.0
    c, s = np.cos(th), np.sin(th)
    corners = [(-b, 0.0), (-b, b), (b, b), (b, -b), (-b, -b), (-b, 0.0)]
    return [(C + c * x - s * y, C + s * x + c * y) for x, y in corners]


def half_width(shape, n, f):
    """The aligned duct's: the walls cut their cells to the fluid fraction f (the centre is a cell face for even n)."""
    if shape != "aligned":
        return B
    h = L / n
    return (np.floor(B / h) + f) * h


def write(shape, n, f, tag):
    b = half_width(shape, n, f)
    if shape == "pipe":
        g = WMAX * 4 * MU / R ** 2
        w0 = f"{g / (4 * MU)!r}*({R ** 2!r}-(x-{C})^2-(y-{C})^2)"
        t_end = 7.0
    else:
        g = WMAX / duct(0.0, 0.0, b, 1.0)
        c, s = (np.cos(TURN), np.sin(TURN)) if shape == "turned" else (1.0, 0.0)
        xr = f"({float(c)!r}*(x-{C})+{float(s)!r}*(y-{C}))"
        yr = f"({float(c)!r}*(y-{C})-{float(s)!r}*(x-{C}))"
        w0 = f"{WMAX}*(1-{xr}^2/{float(b * b)!r})*(1-{yr}^2/{float(b * b)!r})"   # near the steady profile: a short transient
        t_end = 10.0
    inner = [(float(x), float(y)) for x, y in hole(shape, b)]
    lo = (int(0.2 / (L / n)) + 0.6) * (L / n)   # the outer faces: more than three cells from the sides, no small cells outside
    hi = L - lo
    pts = [(lo, lo), (hi, lo), (hi, hi), (lo, hi), (lo, inner[0][1])] + inner + [(lo, inner[0][1])]
    d = study.study_dir(STUDY) / "cases" / tag
    d.mkdir(parents=True, exist_ok=True)
    dat = d / "body.dat"
    dat.write_text("".join(f"{x:.17g} {y:.17g}\n" for x, y in pts))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    chord = max(xs) - min(xs)
    return study.write_case(STUDY, tag, CASE.format(name=tag, L=L, Lz=4 * L / n, n=n, mu=MU, g=float(g), t_end=t_end,
                                                    dat=str(dat).replace("\\", "/"), chord=chord, cx=min(xs) + chord / 4,
                                                    cy=min(ys), w0=w0, inside0=lo + L / n, inside1=hi - L / n))


def run(args, shape, n, f=0.0, cfl=None):
    """The run folder of one case (run now unless it already finished)."""
    tag = f"{shape}_n{n}" + (f"_f{f}" if shape == "aligned" else "") + (f"_cfl{cfl}" if cfl else "")
    sets = [f"cfl={cfl}"] if cfl else []
    threads = PIPE_THREADS if shape == "pipe" else 1
    return tag, study.run_cached(STUDY, tag, write(shape, n, f, tag), *sets, mpi=args.mpi, threads=threads, force=args.force)


def error(args, shape, n, f=0.0, cfl=None):
    tag, d = run(args, shape, n, f, cfl)
    U = fenice.read_dump(d / "final.npz")["U"]
    w = (U[:, 4] / U[:, 0]).reshape(4, n, n)[0]
    x = (np.arange(n) + 0.5) * (L / n) - C
    X, Y = np.meshgrid(x, x)
    b = half_width(shape, n, f)
    if shape == "pipe":
        exact = WMAX * (1 - (X ** 2 + Y ** 2) / R ** 2)
        wall = R - np.hypot(X, Y)
    else:
        th = TURN if shape == "turned" else 0.0
        xr, yr = np.cos(th) * X + np.sin(th) * Y, -np.sin(th) * X + np.cos(th) * Y
        inside = np.maximum(np.abs(xr), np.abs(yr)) <= b
        g = WMAX / duct(0.0, 0.0, b, 1.0)
        exact = duct(np.where(inside, xr, 0), np.where(inside, yr, 0), b, g)
        wall = b - np.maximum(np.abs(xr), np.abs(yr))
    e = float(np.sqrt(np.mean((w - exact)[wall > INTERIOR] ** 2)) / WMAX)
    print(f"  {tag:24s} error {e:.3e}", flush=True)
    return e


def order(grids, errors):
    return float(np.polyfit(np.log([L / n for n in grids]), np.log(errors), 1)[0])


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="add the pipe (112 and 160 cells)")
    ap.add_argument("--jobs", type=int, default=8, help="duct runs at once, one thread each (default 8)")
    args = ap.parse_args()
    cases = [("aligned", n, f) for f in FRACTIONS for n in GRIDS] + [("turned", n) for n in GRIDS] + [("aligned", GRIDS[1], FRACTIONS[0], 0.25)]
    cases.sort(key=lambda c: -c[1])   # the longest first
    with ThreadPoolExecutor(max(args.jobs, 1)) as pool:
        list(pool.map(lambda c: run(args, *c), cases))
    args.force = False   # (run above: read below)
    out, ok = {}, []
    rows = ["| section | cells | errors | fitted order | band | result |", "|---|---|---|---|---|---|"]

    def row(name, grids, errors, lo, hi=None):
        p = order(grids, errors)
        good = p >= lo and (hi is None or p <= hi)
        ok.append(good)
        band = f"{lo} to {hi}" if hi else f">= {lo}"
        rows.append(f"| {name} | {', '.join(map(str, grids))} | {', '.join(f'{e:.3e}' for e in errors)} | {p:.2f} | {band} | "
                    f"{'OK' if good else 'FAIL'} |")
        print(rows[-1], flush=True)
        out[name] = {"errors": errors, "order": p, "pass": bool(good)}

    aligned = {f: [error(args, "aligned", n, f) for n in GRIDS] for f in FRACTIONS}
    for f in FRACTIONS:
        row(f"duct, f = {f}", GRIDS, aligned[f], ORDER_MIN, ORDER_MAX)
    for f in FRACTIONS[:-1]:
        ratio = aligned[f][-1] / aligned[FRACTIONS[-1]][-1]
        ok.append(ratio <= SMALL_RATIO)
        rows.append(f"| f = {f} over f = {FRACTIONS[-1]} at {GRIDS[-1]} cells | | ratio {ratio:.2f} | | <= {SMALL_RATIO:g} | "
                    f"{'OK' if ratio <= SMALL_RATIO else 'FAIL'} |")
        print(rows[-1], flush=True)
        out[f"ratio_{f}"] = ratio
    row("duct turned 30 degrees", GRIDS, [error(args, "turned", n) for n in GRIDS], ORDER_MIN)
    out["cfl025"] = error(args, "aligned", GRIDS[1], FRACTIONS[0], cfl=0.25)
    rows.append(f"| duct, f = {FRACTIONS[0]}, CFL 0.25 | {GRIDS[1]} | {out['cfl025']:.3e} (CFL 0.5: {aligned[FRACTIONS[0]][1]:.3e}) "
                f"| | reported | |")
    if args.full:
        row("pipe", PIPE_GRIDS, [error(args, "pipe", n) for n in PIPE_GRIDS], ORDER_MIN)
    path = study.study_dir(STUDY) / "cut_wall_order.md"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    out["passed"] = bool(all(ok))
    fenice.write_summary(STUDY, out)
    print("\n".join(rows))
    print("ALL BANDS PASSED" if out["passed"] else "SOME BANDS FAILED")
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
