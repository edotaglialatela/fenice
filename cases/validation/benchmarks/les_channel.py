"""Periodic equilibrium-wall channel. --quick checks the startup budget only."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import fenice
from fenice import study

MU, GX = 5.e-5, 0.0025  # unit half-height
SAMPLE_CELLS = 2.5  # height of the wall-law sample above the wall in cell widths (the third cell)
STUDY = "les_channel"


def sample(path):
    a = fenice.read_vtr(path)
    mask = a["WallMask"] > 0
    expected = np.zeros_like(mask)
    expected[:, (0, -1), :] = True
    if not np.array_equal(mask, expected) or a["WallModelFallback"].any():
        raise ValueError(f"Unexpected channel wall mask or fallback in {path}")
    rho, u = a["Density"], a["Velocity"][..., 0]
    momentum = (rho * u).mean()
    bulk = momentum / rho.mean()
    tx = -a["WallShearX"][mask].mean()
    tau = a["WallShear"][mask]
    ut = a["FrictionVelocity"][mask]
    cf = a["SkinFrictionCoefficient"][mask]
    if not np.allclose(cf, 2 * tau / (rho.mean() * bulk**2), rtol=2.e-5):
        raise ValueError("Inconsistent skin friction")
    # Recover adiabatic wall density using the third-cell sampling height.
    yp = a["MatchingYPlus"][mask]
    h = SAMPLE_CELLS * (a["y"][1] - a["y"][0])
    positive = ut > 0
    if not positive.any():
        raise ValueError(f"No nonzero wall traction in {path}")
    rw = (yp[positive] * MU / (ut[positive] * h)).mean()
    planes = u.mean(axis=(0, 2))
    half = len(planes) // 2
    folded = 0.5 * (planes[:half] + planes[::-1][:half])
    rms = np.sqrt(((u - planes[None, :, None])**2).mean())
    row = [rho.mean(), momentum, bulk, tx, tau.mean(), rw, cf.mean(), yp.mean(),
           a["SGSViscosityRatio"].mean(), rms]
    return np.array(row), folded


def analyse(folder, start, dns):
    pvd = next(study.case_output(folder).glob("*.pvd"))
    frames = [(float(e.get("timestep")), pvd.parent / e.get("file"))
              for e in ET.parse(pvd).iter("DataSet") if float(e.get("timestep")) >= start]
    if len(frames) < 3:
        raise ValueError("Need at least three snapshots in the averaging window")
    t = np.array([time for time, _ in frames])
    if not np.all(np.diff(t) > 0):
        raise ValueError("Snapshot times must increase")
    rows, profiles = map(np.array, zip(*(sample(path) for _, path in frames)))
    if not np.isfinite(rows).all() or not np.isfinite(profiles).all():
        raise ValueError("Nonfinite channel output")
    weights = np.diff(t)
    def mean(a):
        return np.average((a[1:] + a[:-1]) / 2, axis=0, weights=weights)
    rho, _, bulk, tx, tau, rw, cf, yp, ratio, rms = mean(rows)
    ut = np.sqrt(tau / rw)
    ret = rw * ut / MU
    # Integrated x momentum per unit volume, including both wall stresses.
    drift = (rows[-1, 1] - rows[0, 1]) / (t[-1] - t[0])
    error = abs(drift - (rho * GX - tx)) / (rho * GX)
    stats = dict(start=t[0], end=t[-1], samples=len(t), bulk_velocity=bulk, wall_shear=tau,
                 bulk_velocity_plus=bulk / ut, bulk_velocity_plus_streamwise=bulk / np.sqrt(tx / rho),
                 friction_velocity=ut, Re_tau=ret, Re_bulk=rho * bulk / MU, Cf=cf, matching_y_plus=yp,
                 mean_sgs_ratio=ratio, streamwise_spatial_rms=rms, momentum_error=error,
                 mean_drag_over_forcing=tx / (rho * GX), Cf_over_LM1000=cf / 0.005)
    y = (np.arange(profiles.shape[1]) + 0.5) / profiles.shape[1]
    up = mean(profiles) / ut
    np.savetxt(folder / "profile.csv", np.c_[y, y * ret, up], delimiter=",", header="y_over_delta,y_plus,U_plus", comments="")
    np.savetxt(folder / "history.csv", np.c_[t, rows], delimiter=",",
               header="t,rho,rho_u,U_bulk,drag,tau,rho_wall,Cf,matching_y_plus,sgs_ratio,u_rms", comments="")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ax.semilogx(y * ret, up, "o-", label="LES")
    if dns:
        ref = np.loadtxt(dns, comments="%")
        if ref.ndim != 2 or ref.shape[1] < 3 or not np.all(np.diff(ref[:, 0]) > 0) or not 950 < ref[-1, 1] < 1050:
            raise ValueError("Expected LM1000 columns y/delta, y+, U+")
        ax.semilogx(ref[:, 1], ref[:, 2], label="LM1000")
        stats["profile_rmse_wall_units"] = np.sqrt(np.mean((up - np.interp(y, ref[:, 0], ref[:, 2]))**2))
    ax.set(xlabel="y+", ylabel="U+", title="Folded mean velocity")
    ax.legend()
    bx.plot(t, rows[:, 6], label="LES")
    bx.axhline(0.005, ls="--", color="k", label="LM1000 nominal")
    bx.set(xlabel="Time", ylabel="Skin friction coefficient", title="Wall friction")
    bx.legend()
    fig.suptitle("Startup check" if start == 0 else "Periodic channel")
    fig.savefig(folder / "channel.png", dpi=160)
    plt.close(fig)
    report = json.dumps(stats, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    if start > 0 and (abs(stats["mean_drag_over_forcing"] - 1) > 0.05 or rms < 0.01 * bulk):
        raise RuntimeError("Mean drag or fluctuations inconsistent with developed turbulence. Inspect history.csv")
    if error > 0.02 or not (ut > 0 and tx > 0 and ratio > 0):
        raise RuntimeError("Check channel forcing, wall drag or sampling frequency")


if __name__ == "__main__":
    ap = study.parser(__doc__)
    ap.add_argument("--quick", action="store_true", help="small startup run, no turbulence statistics")
    ap.add_argument("--dns", type=Path, help="Lee and Moser LM_Channel_1000_mean_prof.dat")
    ap.add_argument("--ny", type=int, help="wall-normal cells of the production run (the case has 32); it runs in its own folder")
    args = ap.parse_args()
    settings = ["nx=16", "ny=12", "nz=8", "t_end=0.6", "save_interval=5"] if args.quick else []
    tag = "quick" if args.quick else "production"
    if args.ny and not args.quick:
        settings, tag = [f"ny={args.ny}"], f"production_ny{args.ny}"
    directory = study.run_cached(STUDY, tag,
                                 "LES Turbulent Channel", *settings, mpi=args.mpi, force=args.force)
    analyse(directory, 0.0 if args.quick else 100.0, args.dns)
