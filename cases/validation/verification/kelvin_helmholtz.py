"""A5: Kelvin-Helmholtz instability of a smooth tanh shear layer: linear growth rate against the analytic value.

    python cases/validation/verification/kelvin_helmholtz.py            # results/validation/kelvin_helmholtz/
    python cases/validation/verification/kelvin_helmholtz.py --docs     # also docs/img/kelvin_helmholtz.png

Case "Kelvin-Helmholtz": u = U tanh(y/delta), U = 0.2, delta = 1, sound speed 1 (Mach 0.2 on each side), one wavelength of the
fastest mode, alpha delta = 0.4446. The incompressible tanh layer grows at sigma = 0.1897 U / delta (Michalke 1964; the layer
is u = tanh(y), velocity jump 2U). The growth of the transverse kinetic energy K(t) = sum rho v^2 is fitted as
K ~ exp(2 sigma t) on 30 <= t <= 80. The run uses 96 x 109 and 144 x 163 cells.
Bands, fixed before the first run:
  1. sigma within 20 % of 0.1897 U / delta on the finer grid (the compressibility at Mach 0.2 lowers it by a few percent,
     the scheme's dissipation by more on the coarser grid);
  2. the two grids' sigma differ by at most 10 % of the finer one;
  3. mass and total energy conserved to a relative 1e-11 (periodic in x, walls in y);
  4. finite, rho > 0, p > 0.
Like-for-like reference: the compressible Euler equations linearised about the layer, between the case's walls, from the case's own seed
(`linear_energy`), fitted over the same window. The incompressible value of band 1 is the rate of the growing mode alone, at Mach 0 and without
walls. Band 5, added with this reference (2026-12-23, after the rates of the two grids were known): sigma within 2 % of it on both grids.
"""
import numpy as np
from scipy.linalg import expm

import fenice
from fenice import study

STUDY, CASE = "kelvin_helmholtz", "Kelvin-Helmholtz"
U, DELTA = 0.2, 1.0
SIGMA_THEORY = 0.1897 * U / DELTA
GRIDS = ((96, 109), (144, 163))
FIT = (30.0, 80.0)
BAND_SIGMA, BAND_GRIDS, BAND_CONS, BAND_LINEAR = 0.20, 0.10, 1e-11, 0.02
LX, LY = 14.1319, 16.0   # the case's box: one wavelength of the mode, walls 8 delta from the layer


def linear_energy(times, n=160):
    """(K up to a factor, growth rate of the unstable mode): (u, v, p) exp(i alpha x) on Chebyshev points clustered at the layer,
    rho = c = 1, v = 0 at the walls, started from v = exp(-y^2) alone as in the case. `times` equally spaced from 0."""
    k = np.arange(n + 1)
    s = np.cos(np.pi * k / n)
    c = np.r_[2.0, np.ones(n - 1), 2.0] * (-1.0) ** k
    D = np.outer(c, 1 / c) / (s[:, None] - s[None, :] + np.eye(n + 1))
    D -= np.diag(D.sum(axis=1))
    b, h = 2.0 * DELTA, 0.5 * LY
    q = 1 + (b / h) ** 2
    y, dyds = b * s / np.sqrt(q - s ** 2), b * q / (q - s ** 2) ** 1.5
    D = D / dyds[:, None]
    mean, shear = U * np.tanh(y / DELTA), U / DELTA / np.cosh(y / DELTA) ** 2
    ia, eye, zero = 2j * np.pi / LX, np.eye(n + 1), np.zeros((n + 1, n + 1))
    A = np.block([[-ia * np.diag(mean), -np.diag(shear), -ia * eye], [zero, -ia * np.diag(mean), -D], [-ia * eye, -D, -ia * np.diag(mean)]])
    keep = np.ones(3 * (n + 1), bool)
    keep[[n + 1, 2 * n + 1]] = False   # v = 0 at the walls
    A = A[np.ix_(keep, keep)]
    th, w = np.pi * k / n, np.zeros(n + 1)   # Clenshaw-Curtis weights
    w[1:-1] = 2.0 / n * (1 - sum(2 * np.cos(2 * j * th[1:-1]) / (4 * j * j - 1) for j in range(1, n // 2)) - np.cos(n * th[1:-1]) / (n * n - 1))
    w[0] = w[-1] = 1 / (n * n - 1)
    state = np.zeros(3 * (n + 1), complex)
    state[n + 1:2 * n + 2] = np.exp(-y ** 2)
    step, K = expm(A * (times[1] - times[0])), []
    for _ in times:
        K.append(float(np.sum(w * dyds * np.abs(state[n + 1:2 * n + 2]) ** 2)))
        state[keep] = step @ state[keep]
    return np.array(K), float(np.linalg.eigvals(A).real.max())


def fit(t, K):
    sel = (t >= FIT[0]) & (t <= FIT[1])
    return float(0.5 * np.polyfit(t[sel], np.log(K[sel]), 1)[0])


def growth(run_dir, nx, ny):
    """sigma from the snapshots, and the series."""
    t, K = [], []
    for ti, path in fenice.read_pvd(study.case_output(run_dir)):
        f = fenice.read_vtr(path)
        v = f["Velocity"][..., 1]
        t.append(ti)
        K.append(float(np.sum(f["Density"] * v * v)))
    t, K = np.array(t), np.array(K)
    return fit(t, K), t, K


def initial_energy(nx, ny, lx=LX, ly=LY):
    """Mean total energy density of the initial field (the case's expressions at the cell centres)."""
    x = (np.arange(nx) + 0.5) * lx / nx
    y = (np.arange(ny) + 0.5) * ly / ny
    X, Y = np.meshgrid(x, y)
    u = 0.2 * np.tanh(Y - 8)
    v = 0.0002 * np.sin(2 * np.pi * X / lx) * np.exp(-(Y - 8) ** 2)
    return float(np.mean(0.7142857142857143 / 0.4 + 0.5 * (u * u + v * v)))


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    out, series, ok = {"sigma_theory": SIGMA_THEORY, "grids": {}}, {}, True
    t_lin = np.linspace(0.0, 90.0, 361)
    K_lin, mode = linear_energy(t_lin)
    out["sigma_mode"] = mode
    print(f"linear theory (Mach 0.2, walls): sigma = {mode:.5f} for the unstable mode alone")
    for nx, ny in GRIDS:
        # about 30 snapshots whatever the grid: the step count scales with nx
        d = study.run_cached(STUDY, f"{nx}x{ny}", CASE, f"nx={nx}", f"ny={ny}", f"save_interval={int(70 * nx / 96)}",
                             mpi=args.mpi, force=args.force)
        sigma, t, K = growth(d, nx, ny)
        series[nx] = (t, K)
        sigma_lin = fit(t, np.exp(np.interp(t, t_lin, np.log(K_lin))))   # at the run's own times: K oscillates, so they matter
        dump = fenice.read_dump(d / "final.npz")
        Ud = dump["U"]
        rho, _, _, p = fenice.primitive(Ud)
        e0 = initial_energy(nx, ny)
        rec = {"sigma": sigma, "mass_error": abs(Ud[:, 0].sum() / (nx * ny) - 1.0),
               "energy_error": abs(Ud[:, 3].sum() / (nx * ny) / e0 - 1.0), "relative_error": sigma / SIGMA_THEORY - 1, "sigma_linear": sigma_lin, "linear_error": sigma / sigma_lin - 1,
               "finite": bool(np.isfinite(Ud).all()), "rho_min": float(rho.min()), "p_min": float(p.min()),
               }
        out["grids"][f"{nx}x{ny}"] = rec
        print(f"{nx}x{ny}: sigma = {sigma:.5f}  (theory {SIGMA_THEORY:.5f}, {100 * rec['relative_error']:+.1f} %; linear from the same seed {sigma_lin:.5f}, {100 * rec['linear_error']:+.1f} %)  "
              f"rho_min {rec['rho_min']:.3g}  p_min {rec['p_min']:.3g}")
    fine = out["grids"][f"{GRIDS[1][0]}x{GRIDS[1][1]}"]
    coarse = out["grids"][f"{GRIDS[0][0]}x{GRIDS[0][1]}"]
    out["pass_theory"] = bool(abs(fine["relative_error"]) <= BAND_SIGMA)
    out["pass_grids"] = bool(abs(coarse["sigma"] - fine["sigma"]) <= BAND_GRIDS * fine["sigma"])
    out["pass_conservation"] = bool(all(r["mass_error"] < BAND_CONS and r["energy_error"] < BAND_CONS
                                        for r in out["grids"].values()))
    out["pass_positive"] = all(r["finite"] and r["rho_min"] > 0 and r["p_min"] > 0 for r in out["grids"].values())
    out["pass_linear"] = all(abs(q["linear_error"]) <= BAND_LINEAR for q in out["grids"].values())
    ok = out["pass_linear"] and out["pass_theory"] and out["pass_grids"] and out["pass_positive"] and out["pass_conservation"]
    out["passed"] = bool(ok)
    fenice.write_summary(STUDY, out)

    plt = study.use_style()
    fig, ax = plt.subplots(figsize=(2.3, 2.45))   # as high as the implosions figure: shown beside it
    shades = ["#6aa8ee", "#0b3a75"]   # coarse light, fine dark
    for k, (nx, (t, K)) in enumerate(series.items()):
        ax.semilogy(t, K, "o-", ms=2.2, lw=0.9, color=shades[min(k, len(shades) - 1)], label=f"{nx} cells")
    k0 = series[GRIDS[1][0]][1][0]   # both start from the same seed
    ax.semilogy(t_lin, k0 * K_lin / K_lin[0], color="#f47230", ls="--", lw=1.2, label="linear theory, same seed")
    ax.set_xlabel("$t$")
    ax.set_title(r"transverse kinetic energy $\Sigma\,\rho v^2$", loc="left")
    fig.legend(loc="outside lower center", ncol=1, frameon=False, columnspacing=0.8, handlelength=1.8)
    study.save(fig, STUDY, "kelvin_helmholtz.png", docs=args.docs)
    print("ALL BANDS PASSED" if ok else "SOME BANDS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
