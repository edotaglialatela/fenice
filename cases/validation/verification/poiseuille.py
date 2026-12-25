"""Hagen-Poiseuille channel flow: developed profile, grid convergence and serial vs MPI.

    python cases/validation/verification/poiseuille.py            # results/validation/poiseuille/
    python cases/validation/verification/poiseuille.py --docs     # also docs/img/poiseuille_*.png

Runs the "Poiseuille Flow" case (t = 80) on ny = 10, 20, 40 (nx = 3 ny) and
compares u(y) at x = 0.95 Lx with the parabola u = 6 u_in y (Ly - y) / Ly^2. Runs the ny = 20
grid again on 4 MPI ranks (needs mpiexec) and checks it against the serial run, which must
give the same bits. Figure: poiseuille_convergence.png.
"""
import sys

import numpy as np

import fenice
from fenice import study

STUDY, CASE = "poiseuille", "Poiseuille Flow"
GRIDS, U_IN, LX, LY = [10, 20, 40], 0.01, 3.0, 1.0
MPI_RANKS = 4


def profile(run_dir, ny):
    """u(y) on the column at x = 0.95 Lx, cell centres y, and the analytic profile there."""
    nx = 3 * ny
    U = fenice.read_dump(run_dir / "final.npz")["U"]
    u = (U[:, 1] / U[:, 0]).reshape(ny, nx)[:, int(0.95 * nx)]
    y = (np.arange(ny) + 0.5) * LY / ny
    return y, u, 6 * U_IN * y * (LY - y) / LY ** 2


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    run = lambda tag, ny, mpi: study.run_cached(STUDY, tag, CASE, f"nx={3 * ny}", f"ny={ny}", mpi=mpi,
                                                force=args.force)
    prof, err = {}, []
    for ny in GRIDS:
        prof[ny] = profile(run(f"ny{ny}", ny, args.mpi), ny)
        y, u, ue = prof[ny]
        err.append(np.sqrt(np.mean((u - ue) ** 2)) / ue.max())
        print(f"ny = {ny:3d}: relative L2 error {err[-1]:.3e}, flow rate {np.sum(u) * LY / ny / (U_IN * LY):.5f} u_in Ly")
    err = np.array(err)
    print("observed orders:", " ".join(f"{o:.2f}" for o in np.log2(err[:-1] / err[1:])))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(study.FULL, 2.52))
    yf = np.linspace(0, LY, 300)
    a1.plot(6 * U_IN * yf * (LY - yf) / LY ** 2, yf, color="#2c3e50", lw=2.2, label="Exact")
    for ny, c, m in zip(GRIDS, ("#85c1e9", "#2e86c1", "#1b4f72"), ("s", "^", "o")):
        y, u, _ = prof[ny]
        a1.plot(u, y, m, color=c, ms=5, mec="white", mew=0.5, label=f"$n_y = {ny}$")
    a1.set_xlabel("$u$")
    a1.set_ylabel("$y$")
    a1.set_title(r"(a) velocity $u$ at $x = 0.95\,L_x$", loc="left")
    a1.set_xticks([0, 0.005, 0.01, 0.015], ["0", "0.005", "0.010", "0.015"])
    a1.legend()
    h = LY / np.array(GRIDS, dtype=float)
    p = np.polyfit(np.log(h), np.log(err), 1)[0]
    a2.loglog(h, err, "o-", color="#0b3a75", lw=1.2, ms=3.6, mec="white", mew=0.4, label=f"fitted slope {p:.2f}")
    a2.loglog(h, err[0] * (h / h[0]) ** 2, color="0.45", ls=(0, (4, 2)), lw=0.8, label="second order")
    a2.set_xticks(h, [f"{v:g}" for v in h])
    a2.minorticks_off()
    a2.set_xlabel(r"grid spacing $\Delta y$")
    a2.set_title("(b) relative $L_2$ error of $u$", loc="left")
    a2.grid(True, which="both", ls="--", alpha=0.5)
    a2.legend()
    study.save(fig, STUDY, "poiseuille_convergence.png", args.docs)

    ny = 20
    run(f"ny{ny}_mpi{MPI_RANKS}", ny, MPI_RANKS)
    U_s = fenice.read_dump(study.study_dir(STUDY) / f"ny{ny}" / "final.npz")["U"]
    U_p = fenice.read_dump(study.study_dir(STUDY) / f"ny{ny}_mpi{MPI_RANKS}" / "final.npz")["U"]
    same = np.array_equal(U_s, U_p)
    print(f"serial vs {MPI_RANKS} MPI ranks, whole field: {'the same bits' if same else f'DIFFER, max |dU| = {np.max(np.abs(U_s - U_p)):.3e}'}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
