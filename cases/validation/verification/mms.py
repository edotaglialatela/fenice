"""Code verification by manufactured solutions: Euler and Navier-Stokes, 2-D and 3-D (Roache 2009, ch. 3).

    python cases/validation/verification/mms.py             # quick: up to 64^2 and 48^3, a few minutes
    python cases/validation/verification/mms.py --full      # up to 128^2 and 96^3 (about 20 minutes), as in the docs
    python cases/validation/verification/mms.py --full --docs      # also docs/img/mms.png

A smooth, non-separable, periodic solution is manufactured for each case (cases/manufactured_solution*/, written by
`python -m fenice.mms --write`): the source terms that make it an exact solution of the equations the solver
discretises are evaluated at the cell centres, the run starts from the exact state and the error against it is
measured at a fixed time on a sequence of grids refined by 2 in every direction, with the CFL fixed. Four steps:

0. the committed case files are what the generator writes;
1. transcription: on a uniform state one Explicit Euler step must move every cell by dt S(x, y, z), with S evaluated
   independently by sympy: this isolates the parsing of the expressions and their slots in the state;
2. residual: from the exact state, one Euler step gives (U1 - U0)/dt = R_h(U_m) + S, the local truncation error,
   which must fall with refinement (a floor would mean the generator's equations differ from the solver's);
3. order: the error of rho, u, v, (w), p at t = 0.5 in the L1, L2 and Linf norms and the observed orders, for the
   second-order scheme (MUSCL, Van Leer, SSP-RK2) and the first-order one (Godunov, SSP-RK2).

Expected orders, fixed before the first run: 1.0 +- 0.1 for the first-order scheme in every norm; for MUSCL
between 1.5 and 2.5 in L1 and L2 and between 1.0 and 2.5 in Linf (a TVD limiter clips the reconstruction at smooth
extrema, which costs order, most of all in Linf; an order above 2.5 would be suspicious). The orders are those of the
finest pair of grids. The quick mode stops at 64^2 and 48^3, where the errors are still pre-asymptotic (the first
order from below, the 3-D MUSCL Linf a little above 2.5): it allows 0.1 below the lower bounds and enforces no
upper bound, to catch gross regressions; the bands as fixed, and the diagnostic of the documented deviation, need
--full. The boundary behaviour of every scheme is the subject of mms_boundary.py.

The solutions with a velocity or mass-flow inlet and a pressure outlet, those of a stiffened gas and the 3-D box with
walls on six sides are held to the same bands.
Figure: mms.png; table: results/validation/mms/mms_table.md.
"""
import re
import sys

import numpy as np

import fenice
from fenice import mms, study
from fenice.convergence import observed_orders

STUDY = "mms"
T_END = 0.5
GRIDS_FULL = {2: (16, 32, 64, 128), 3: (12, 24, 48, 96)}
GRIDS_QUICK = {2: (16, 32, 64), 3: (12, 24, 48)}
GRIDS = GRIDS_QUICK
SCHEMES = {"MUSCL": ("reconstruction=muscl",),
           "1st order": ("reconstruction=none",)}
NORMS = ("L1", "L2", "Linf")
BANDS = {"1st order": {"L1": (0.9, 1.1), "L2": (0.9, 1.1), "Linf": (0.9, 1.1)},
         "MUSCL": {"L1": (1.5, 2.5), "L2": (1.5, 2.5), "Linf": (1.0, 2.5)}}
VARS = ("rho", "u", "v", "w", "p")
# Deviations from the bands above that were observed and explained (the bands stay as they were fixed): the
# first-order scheme on the Euler case approaches order 1 from below, because an h^2 term of opposite sign competes
# with the leading h term (Roache 2009, sec. 8.1.1); the truncation error of step 2 is first order, 0.95 to 0.99.
#
# The solutions with non-periodic sides lose order at the boundary with MUSCL (the face on the boundary is not
# reconstructed and the first interior face has a zero slope on the boundary side, so the closure is first order;
# the viscous pad of the moving wall copies the energy while it flips the momentum). Their orders are not within the
# bands, which were not moved; a floor, set after the first run, keeps a worse loss from passing: each such entry
# must still reach FLOOR in every variable and norm.
#
# The 3-D box loses order in the same way with MUSCL. The first-order scheme on the stiffened gas, the inlets and the
# 3-D box is pre-asymptotic on these grids: the orders climb towards 1 on finer ones (stiffened gas up to 512^2 Euler
# and 256^2 Navier-Stokes, inlets up to 256^2, box up to 96^3). The quick grids are coarser still, so the pre-asymptotic
# entries have the lower PRE_FLOOR.
FLOOR = 0.7
PRE_FLOOR = 0.4
KNOWN = {("Manufactured Solution Euler", "1st order"): None,   # pre-asymptotic, see the diagnostic below
         ("Manufactured Solution Walls", "MUSCL"): FLOOR, ("Manufactured Solution Walls", "1st order"): FLOOR,
         # the TVD limiter zeroes the slope at the zero-gradient outflow (results/validation/muscl_outflow_limiter)
         ("Manufactured Solution Outflow", "MUSCL"): FLOOR,
         ("Manufactured Solution Inflow", "1st order"): FLOOR, ("Manufactured Solution Mass Flow", "1st order"): FLOOR,
         ("Manufactured Solution Box 3D", "MUSCL"): FLOOR, ("Manufactured Solution Box 3D", "1st order"): PRE_FLOOR,
         ("Manufactured Solution Stiffened", "1st order"): PRE_FLOOR,
         ("Manufactured Solution Stiffened Euler", "1st order"): PRE_FLOOR}


def schemes_of(sol):
    """The schemes run on a solution."""
    return list(SCHEMES)


def centres(n, dim):
    xs = (np.arange(n) + 0.5) / n
    if dim == 2:
        X, Y = np.meshgrid(xs, xs)
        return X, Y, np.zeros_like(X)
    Z, Y, X = np.meshgrid(xs, xs, xs, indexing="ij")
    return X, Y, Z


def primitive(U, gamma, dim, p_inf=0.0):
    rho = U[:, 0]
    u, v = U[:, 1] / rho, U[:, 2] / rho
    w = U[:, 4] / rho if dim == 3 else np.zeros_like(rho)
    p = (gamma - 1) * (U[:, 3] - 0.5 * rho * (u ** 2 + v ** 2 + w ** 2)) - gamma * p_inf
    return rho, u, v, w, p


def exact_conservative(sol, n):
    X, Y, Z = centres(n, sol.dim)
    rho, u, v, w, p = sol.exact()(X, Y, Z)
    E = (p + sol.gamma * sol.p_inf) / (sol.gamma - 1) + 0.5 * rho * (u ** 2 + v ** 2 + w ** 2)
    cols = [rho, rho * u, rho * v, E] + ([rho * w] if sol.dim == 3 else [])
    return np.stack([c.ravel() for c in cols], axis=1)


def grid_sets(sol, n):
    # boundary_order = 1: this study documents the first-order boundary faces (the order-2 study is mms_boundary.py)
    return [f"nx={n}", f"ny={n}", "boundary_order=1"] + ([f"nz={n}"] if sol.dim == 3 else [])


def check_generator():
    cases = fenice.ROOT / "cases"
    ok = True
    for sol in mms.default_solutions():
        path = cases / sol.folder() / "case.toml"
        same = path.exists() and path.read_bytes().replace(b"\r\n", b"\n") == sol.case_toml().encode("utf8")   # CRLF checkout
        ok = ok and same
        print(f"      {sol.name():28s} case file {'matches the generator' if same else 'DIFFERS: run python -m fenice.mms --write'}")
    return ok


def transcription(sol, args):
    """One Euler step on a uniform state against sympy's S at the cell centres."""
    d = study.study_dir(STUDY) / f"transcription_{sol.folder()}"
    d.mkdir(parents=True, exist_ok=True)
    uniform = "state = { rho = 1.0, u = 0.0, v = 0.0, p = 1.0" + (", w = 0.0" if sol.dim == 3 else "") + " }"
    text = re.sub(r"^state = \{.*\}$", uniform, sol.case_toml(), flags=re.M)
    (d / "case.toml").write_bytes(text.encode("utf8"))
    n = 16 if sol.dim == 2 else 8
    fenice.run(str(d), *grid_sets(sol, n), "time_scheme=Explicit Euler", "max_steps=1", "save_interval=1000000000",
               out_root=d / "out", dump=d / "final.npz")
    dump = fenice.read_dump(d / "final.npz")
    U, dt = dump["U"], float(dump["t"])
    X, Y, Z = centres(n, sol.dim)
    S = sol.source_functions()
    names = ["source_rho", "source_mx", "source_my", "source_E"] + (["source_mz"] if sol.dim == 3 else [])
    U0 = np.array([1.0, 0.0, 0.0, (1.0 + sol.gamma * sol.p_inf) / (sol.gamma - 1)] + ([0.0] if sol.dim == 3 else []))
    err = scale = 0.0
    keep = sol.interior_mask(n).ravel() if sol.dim == 2 else np.ones(U.shape[0], bool)   # the boundary cells feel the BC
    for q, name in enumerate(names):
        want = np.broadcast_to(S[name](X, Y, Z), X.shape).ravel()
        err = max(err, np.abs((U[:, q] - U0[q]) / dt - want)[keep].max())
        scale = max(scale, np.abs(want).max())
    return err, scale


def run_error(sol, n, scheme, args):
    d = study.run_cached(STUDY, f"{sol.folder()}_{scheme.replace(' ', '')}_n{n}", sol.name(), *grid_sets(sol, n),
                         f"t_end={T_END}", "save_interval=1000000000", *SCHEMES[scheme], mpi=args.mpi, force=args.force)
    U = fenice.read_dump(d / "final.npz")["U"]
    got = primitive(U, sol.gamma, sol.dim, sol.p_inf)
    X, Y, Z = centres(n, sol.dim)
    want = sol.exact()(X, Y, Z)
    out = {}
    for k, (g, w) in enumerate(zip(got, want)):
        if VARS[k] == "w" and sol.dim == 2:
            continue
        e = np.abs(g - np.asarray(w).ravel())
        out[VARS[k]] = {"L1": e.mean(), "L2": np.sqrt(np.mean(e ** 2)), "Linf": e.max(), "at": int(np.argmax(e))}
    return out


def residual(sol, n, scheme, args):
    d = study.run_cached(STUDY, f"resid_{sol.folder()}_{scheme.replace(' ', '')}_n{n}", sol.name(), *grid_sets(sol, n),
                         "time_scheme=Explicit Euler", "max_steps=1", "save_interval=1000000000",
                         *SCHEMES[scheme], mpi=args.mpi, force=args.force)
    dump = fenice.read_dump(d / "final.npz")
    r = (dump["U"] - exact_conservative(sol, n)) / float(dump["t"])
    return float(np.sqrt(np.mean(r ** 2)))


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="the fine grids too (128^2, 96^3) and the Euler diagnostic")
    args = ap.parse_args()
    global GRIDS
    GRIDS = GRIDS_FULL if args.full else GRIDS_QUICK
    plt = study.use_style()
    # unsteady: mms_time.py; the 2-D box: mms_boundary.py
    sols = [s for s in mms.default_solutions() if not s.unsteady and (s.kind != "box" or s.dim == 3)]
    failed = False

    print("[0/3] generator and case files ...")
    failed |= not check_generator()

    print("[1/3] transcription of the source terms (uniform state, one Euler step) ...")
    for sol in sols:
        err, scale = transcription(sol, args)
        ok = err < 1e-12 * scale
        failed |= not ok
        print(f"      {sol.name():28s} max |(U1 - U0)/dt - S| = {err:.2e} (max |S| = {scale:.1f}) {'OK' if ok else 'FAIL'}")

    print("[2/3] truncation error: rms of (U1 - U0)/dt from the exact state ...")
    resid = {}
    for sol in sols:
        for scheme in schemes_of(sol):
            r = [residual(sol, n, scheme, args) for n in GRIDS[sol.dim]]
            resid[sol.name(), scheme] = r
            o = observed_orders([1.0 / n for n in GRIDS[sol.dim]], r)
            ok = r[-1] < 0.5 * r[0] and np.all(np.diff(r) < 0)
            failed |= not ok
            print(f"      {sol.name():28s} {scheme:9s} " + " ".join(f"{v:.3e}" for v in r) + "   orders " +
                  " ".join(f"{x:.2f}" for x in o) + f"  {'OK' if ok else 'FAIL: no convergence'}")

    print(f"[3/3] error at t = {T_END} against the manufactured solution ...")
    rows, curves = [], {}
    for sol in sols:
        grids = GRIDS[sol.dim]
        h = [1.0 / n for n in grids]
        for scheme in schemes_of(sol):
            errs = [run_error(sol, n, scheme, args) for n in grids]
            names = [v for v in VARS if v in errs[0]]
            for norm in NORMS:
                e = {v: np.array([er[v][norm] for er in errs]) for v in names}
                pair = {v: observed_orders(h, e[v])[-1] for v in names}   # finest pair
                fit = {v: float(np.polyfit(np.log(h), np.log(e[v]), 1)[0]) for v in names}
                worst = min(pair, key=pair.get)
                lo, hi = BANDS[scheme][norm]
                # quick mode, to catch gross regressions: 0.1 slack below the lower bound (the coarse grids approach
                # the order from below), no upper bound
                ok = all(lo - (0.0 if args.full else 0.1) <= pair[v] <= (hi if args.full else np.inf) for v in names)
                known = (sol.name(), scheme) in KNOWN and all(pair[v] >= (KNOWN[sol.name(), scheme] or -np.inf) for v in names)
                failed |= not ok and not known
                curves[sol.name(), scheme, norm] = (h, np.max([e[v] for v in names], axis=0), pair[worst])
                if norm == "Linf" and sol.kind != "periodic" and sol.dim == 2:
                    # where the finest-grid maximum sits: a boundary closure of lower order shows up here
                    vmax = max(names, key=lambda v: e[v][-1])
                    j, i = divmod(errs[-1][vmax]["at"], grids[-1])
                    dist = min(j, grids[-1] - 1 - j) if sol.kind == "walls" else min(i, grids[-1] - 1 - i)
                    print(f"      {sol.name():28s} {scheme:9s} Linf of {vmax} on the finest grid sits {dist} cells from the "
                          f"{'wall' if sol.kind == 'walls' else 'x = 0 / x = 1 side'} (cell {i}, {j} of {grids[-1]})")
                rows.append((sol.name(), scheme, norm, pair, fit, ok or known and "documented"))
                print(f"      {sol.name():28s} {scheme:9s} {norm:4s} orders " +
                      " ".join(f"{v} {pair[v]:.2f}" for v in names) + f"   finest-grid error (max over variables) "
                      f"{curves[sol.name(), scheme, norm][1][-1]:.2e}   expected [{lo}, {hi}] "
                      f"{'OK' if ok else 'OUTSIDE (documented)' if known else 'OUTSIDE'}")

    if args.full:   # diagnostic of the documented deviation: e = a h + b h^2 on the grids of the study and one finer
        sol = next(s for s in sols if s.name() == "Manufactured Solution Euler")
        grids = list(GRIDS[2]) + [2 * GRIDS[2][-1]]
        errs = [run_error(sol, n, "1st order", args) for n in grids]
        h = np.array([1.0 / n for n in grids])
        print(f"      diagnostic, {sol.name()}, 1st order, L1 error on {grids}:")
        for v in ("rho", "u", "v", "p"):
            e = np.array([er[v]["L1"] for er in errs])
            A = np.stack([h, h ** 2], axis=1)
            a, b = np.linalg.lstsq(A, e, rcond=None)[0]
            misfit = np.max(np.abs(A @ [a, b] / e - 1))
            print(f"        {v:3s} pair orders " + " ".join(f"{o:.2f}" for o in observed_orders(h, e)) +
                  f";  e = {a:.3f} h {b:+.2f} h^2 (largest misfit {misfit:.0%})")

    # table for the documentation
    lines = ["| case | scheme | norm | " + " | ".join(VARS) + " | expected | |", "|---|---|---|" + "---:|" * len(VARS) + "---|---|"]
    for name, scheme, norm, pair, fit, ok in rows:
        lo, hi = BANDS[scheme][norm]
        lines.append(f"| {name} | {scheme} | {norm} | " + " | ".join(f"{pair[v]:.2f}" if v in pair else "-" for v in VARS) +
                     f" | {lo} to {hi} | {'ok' if ok is True else 'outside (explained)' if ok == 'documented' else 'outside'} |")
    (study.study_dir(STUDY) / "mms_table.md").write_text("\n".join(lines) + "\n", encoding="utf8")

    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 3, figsize=(study.FULL, 2.75))
    colors = {"Manufactured Solution": "C0", "Manufactured Solution Euler": "C1", "Manufactured Solution 3D": "C2",
              "Manufactured Solution Walls": "C3", "Manufactured Solution Outflow": "C4"}
    marks = {"MUSCL": ("o", "-"), "1st order": ("s", "--")}
    short = {"Manufactured Solution": "NS 2-D", "Manufactured Solution Euler": "Euler 2-D", "Manufactured Solution 3D": "NS 3-D",
             "Manufactured Solution Walls": "walls", "Manufactured Solution Outflow": "outflow"}
    short_scheme = {"MUSCL": "MUSCL", "1st order": "first order"}
    used = []
    drawn = [s for s in sols if s.name() in colors]   # the figure keeps these five; every solution is in the table
    for sol in drawn:
        h = [1.0 / n for n in GRIDS[sol.dim]]
        for scheme in schemes_of(sol):
            m, ls = marks[scheme]
            kw = dict(marker=m, ls=ls, color=colors[sol.name()], ms=3.2, lw=1.0)
            used.append(scheme)
            ax[0].loglog(h, resid[sol.name(), scheme], **kw)
            for k, norm in enumerate(("L2", "Linf")):
                hh, e, p = curves[sol.name(), scheme, norm]
                ax[k + 1].loglog(hh, e, **kw)   # the observed orders are in mms_table.md
    for a, title in ((ax[0], "(a) truncation error"),
                     (ax[1], f"(b) $L_2$ error, $t = {T_END}$"),
                     (ax[2], f"(c) $L_\\infty$ error, $t = {T_END}$")):
        lim = a.get_xlim()
        for p, ls in ((1, (0, (1, 1.5))), (2, (0, (5, 2, 1, 2)))):
            y0 = a.get_ylim()[1] * 0.6
            a.loglog(lim, [y0 * (x / lim[1]) ** p for x in lim], color="0.45", ls=ls, lw=0.8)
        a.set_xlim(lim)
        a.set_title(title, loc="left")
        a.set_xlabel("$h$")
        a.set_xticks([0.01, 0.02, 0.05], ["0.01", "0.02", "0.05"])
        a.minorticks_off()
    # one legend for the three panels: colour = solution, line and marker = scheme, then the slope guides
    hs = [Line2D([], [], color=colors[sol.name()], lw=2.2, label=short[sol.name()]) for sol in drawn]
    hs += [Line2D([], [], color="0.25", marker=marks[k][0], ls=marks[k][1], ms=3.2, lw=1.0, label=short_scheme[k])
           for k in marks if k in used]
    hs += [Line2D([], [], color="0.45", ls=(0, (1, 1.5)), lw=0.8, label="slope 1"),
           Line2D([], [], color="0.45", ls=(0, (5, 2, 1, 2)), lw=0.8, label="slope 2")]
    fig.legend(handles=hs, loc="outside lower center", ncol=(len(hs) + 1) // 2, frameon=False, columnspacing=1.2,
               handlelength=2.0)
    study.save(fig, STUDY, "mms.png", args.docs)
    print("\nresult: " + ("FAILED (see above)" if failed else "all checks passed"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
