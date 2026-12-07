"""Isentropic vortex: advection accuracy and order of convergence.

    python cases/validation/verification/isentropic_vortex.py [--docs]

Runs the solver on the periodic isentropic vortex for one
full period (t = 10, the vortex returns to its start) at N = 20, 40, 80, 160, and
compares the density with the exact solution.  Also compares the four TVD limiters at
N = 80. Runs and figure in results/validation/isentropic_vortex/:
isentropic_vortex_validation.png.
"""
import numpy as np

import fenice
from fenice import study

STUDY = "isentropic_vortex"
L, GAMMA, BETA, T_END = 10.0, 1.4, 5.0, 10.0


def exact_rho(x, y, t):
    dx = (x - (0.5 * L + t) + 0.5 * L) % L - 0.5 * L
    dy = (y - (0.5 * L + t) + 0.5 * L) % L - 0.5 * L
    T = 1.0 - (GAMMA - 1.0) * BETA ** 2 / (8.0 * GAMMA * np.pi ** 2) * np.exp(1.0 - dx ** 2 - dy ** 2)
    return T ** (1.0 / (GAMMA - 1.0))


def run(n, args, limiter="MC"):
    d = study.run_cached(STUDY, f"n{n}_{limiter.replace(' ', '').lower()}", "Isentropic Vortex", f"nx={n}", f"ny={n}",
                         f"t_end={T_END}", f"muscl_limiter={limiter}", "save_interval=1000000000",
                         mpi=args.mpi, force=args.force)
    rho = fenice.read_dump(d / "final.npz")["U"][:, 0].reshape(n, n)
    xc = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(xc, xc)
    return xc, rho, exact_rho(X, Y, T_END)


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    ns = np.array([20, 40, 80, 160])
    errs, profiles = [], {}
    for n in ns:
        xc, rho, ex = run(n, args)
        errs.append(np.mean(np.abs(rho - ex)))
        profiles[n] = (xc, rho[n // 2, :], ex[n // 2, :])
        print(f"N = {n:4d}: L1 density error {errs[-1]:.3e}")
    errs = np.array(errs)
    orders = np.log2(errs[:-1] / errs[1:])
    print("observed orders:", " ".join(f"{o:.2f}" for o in orders))
    lim_err = {}
    for lim in ("Minmod", "Van Leer", "Koren", "MC"):
        _, rho, ex = run(80, args, lim)
        lim_err[lim] = np.mean(np.abs(rho - ex))
        print(f"limiter {lim:8s} (N = 80): L1 error {lim_err[lim]:.3e}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(study.FULL, 2.6))
    xf = np.linspace(0, L, 400)
    a1.plot(xf, exact_rho(xf, 0.5 * L * np.ones_like(xf) + 0.5 * L / 160, T_END), color="#191919", lw=1.1, label="exact")
    for n, color, marker in ((40, "#93c1f2", "s"), (80, "#4f97e4", "^"), (160, "#0b3a75", "o")):
        xc, num, _ = profiles[n]
        a1.plot(xc, num, marker, color=color, ms=2.6 if n == 160 else 3.4, mec="white", mew=0.3, label=f"$N = {n}$")
    a1.set_xlim(2, 8)
    a1.set_xlabel("$x$ through the vortex centre")
    a1.set_title(r"(a) density $\rho$ at $t = 10$", loc="left")
    a1.legend(loc="lower right", frameon=False)

    a2.loglog(ns, errs, "o-", color="#0b3a75", lw=1.2, ms=3.6, label="MC")
    a2.loglog(ns, errs[0] * (ns[0] / ns) ** 2, color="0.45", ls=(0, (4, 2)), lw=0.8, label="second order")
    for n, e, o in zip(ns[1:], errs[1:], orders):
        a2.annotate(f"{o:.2f}", (n, e), textcoords="offset points", xytext=(-4, -2), fontsize=8, ha="right", va="top")
    for lim, mk, c in zip(("Minmod", "Van Leer", "Koren"), ("v", "s", "D"), ("#f47230", "#2a9d55", "#8e44ad")):
        a2.loglog([80], [lim_err[lim]], mk, color=c, ms=4, mec="white", mew=0.4, ls="none", label=f"{lim}, $N = 80$")
    a2.set_xticks(ns, [str(n) for n in ns])
    a2.minorticks_off()
    a2.set_xlabel("cells per direction $N$")
    a2.set_title(r"(b) $L_1$ density error", loc="left")
    a2.legend(loc="lower left", frameon=False, fontsize=8)
    study.save(fig, STUDY, "isentropic_vortex_validation.png", args.docs)


if __name__ == "__main__":
    main()
