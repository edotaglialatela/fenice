"""Taylor-Green vortex: viscous decay and grid convergence against the exact solution.

    python cases/validation/verification/taylor_green.py [--docs]

Runs the solver on the periodic Taylor-Green vortex:

1. 64x64 to t = 5 with snapshots, to compare the kinetic-energy decay KE(t)/KE(0)
   with the exact exp(-4 nu k^2 t), with and without viscous fluxes (the inviscid run
   isolates the scheme's numerical dissipation);
2. N = 16, 32, 64, 128 to t = 1, for the velocity L2 error against the exact field.

Runs and figure in results/validation/taylor_green/: taylor_green_validation.png.
"""
import numpy as np

import fenice
from fenice import study

STUDY, CASE = "taylor_green", "Taylor-Green Vortex"
MU, L = 0.02, 2.0 * np.pi
K = 2.0 * np.pi / L


def ke_history(run_dir):
    t, ke = [], []
    for ti, path in fenice.read_pvd(study.case_output(run_dir)):
        f = fenice.read_vtr(path)
        t.append(ti)
        ke.append(np.sum(0.5 * f["Density"] * (f["Velocity"][..., 0] ** 2 + f["Velocity"][..., 1] ** 2)))
    return np.array(t), np.array(ke) / ke[0]


def velocity_error(n, t_end, args):
    d = study.run_cached(STUDY, f"n{n}", CASE, f"nx={n}", f"ny={n}", f"mu={MU}", f"t_end={t_end}",
                         "save_interval=1000000000", mpi=args.mpi, force=args.force)
    U = fenice.read_dump(d / "final.npz")["U"]
    xc = (np.arange(n) + 0.5) * L / n
    X, Y = np.meshgrid(xc, xc)
    F = np.exp(-2.0 * MU * K ** 2 * t_end)
    ue, ve = -np.cos(K * X) * np.sin(K * Y) * F, np.sin(K * X) * np.cos(K * Y) * F
    u, v = (U[:, 1] / U[:, 0]).reshape(n, n), (U[:, 2] / U[:, 0]).reshape(n, n)
    return np.sqrt(np.sum((u - ue) ** 2 + (v - ve) ** 2) / np.sum(ue ** 2 + ve ** 2))


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    print("[1/2] Kinetic-energy decay, 64x64 ...")
    t_v, ke_v = ke_history(study.run_cached(STUDY, "decay_viscous", CASE, "save_interval=20",
                                            mpi=args.mpi, force=args.force))
    t_i, ke_i = ke_history(study.run_cached(STUDY, "decay_inviscid", CASE, "save_interval=20", "use_viscous=false",
                                            mpi=args.mpi, force=args.force))
    nu_eff = -np.polyfit(t_v, np.log(ke_v), 1)[0] / (4 * K ** 2)
    nu_num = -np.polyfit(t_i, np.log(ke_i), 1)[0] / (4 * K ** 2)
    print(f"      nu = {MU}: fitted total {nu_eff:.5f}, numerical {nu_num:.5f}, physical {nu_eff - nu_num:.5f}")

    print("[2/2] Grid convergence, t = 1 ...")
    ns = np.array([16, 32, 64, 128])
    errs = np.array([velocity_error(n, 1.0, args) for n in ns])
    orders = np.log2(errs[:-1] / errs[1:])
    for n, e in zip(ns, errs):
        print(f"      N = {n:4d}: velocity L2 error {e:.3e}")
    print("      observed orders:", " ".join(f"{o:.2f}" for o in orders))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(study.FULL, 2.6))
    tt = np.linspace(0, t_v[-1], 200)
    a1.plot(tt, np.exp(-4 * MU * K ** 2 * tt), color="#191919", lw=1.1, label=r"exact, $e^{-4\nu k^2 t}$")
    a1.plot(t_v[::3], ke_v[::3], "o", color="#257de0", ms=3.4, mec="white", mew=0.4,
            label=f"Navier-Stokes $64^2$, fitted $\\nu = {nu_eff:.4f}$")
    a1.plot(t_i[::3], ke_i[::3], "s", color="#f47230", ms=3.2, mec="white", mew=0.4,
            label=f"Euler $64^2$, numerical $\\nu = {nu_num:.4f}$")
    a1.set_xlabel("$t$")
    a1.set_title(rf"(a) kinetic energy $E_k(t)/E_k(0)$, $\nu = {MU:g}$", loc="left")
    a1.legend(loc="lower left", frameon=False, fontsize=8)

    a2.loglog(ns, errs, "o-", color="#0b3a75", lw=1.2, ms=3.6, label="MUSCL, Van Leer, SSP-RK2")
    a2.loglog(ns, errs[0] * (ns[0] / ns) ** 2, color="0.45", ls=(0, (4, 2)), lw=0.8, label="second order")
    for n, e, o in zip(ns[1:], errs[1:], orders):
        a2.annotate(f"{o:.2f}", (n, e), textcoords="offset points", xytext=(-4, -2), fontsize=8, ha="right", va="top")
    a2.set_xticks(ns, [str(n) for n in ns])
    a2.minorticks_off()
    a2.set_xlabel("cells per direction $N$")
    a2.set_title("(b) relative $L_2$ velocity error, $t = 1$", loc="left")
    a2.legend(loc="lower left", frameon=False, fontsize=8)
    study.save(fig, STUDY, "taylor_green_validation.png", args.docs)


if __name__ == "__main__":
    main()
