"""Periodic LES channel started from a box-filtered DNS snapshot and scored against the DNS averaged over the LES cells.

Reference: Johns Hopkins channel DNS at Re_tau 1000 (Graham et al. 2016, doi:10.1080/14685248.2015.1088656; box 8 pi x 2 x 3 pi,
nu = 5e-5, 2048 x 512 x 1536 nodes, bulk velocity held at one), snapshot id0001 of the BLASTNet copy
https://www.kaggle.com/datasets/blastnet/channelflow-dns-Re1000-seq-p1 (the files UX, UY, UZ under data/ and the grid files
X_m.dat, Y_m.dat, Z_m.dat; 6.4 GB each, little-endian float32, C order x, y, z; no login needed). The data are CC BY-NC-SA
(the source states ODC-By; see les_channel_dns_LICENSE.md): the raw and filtered fields stay out of the repository, only the statistics next to this script are kept,
under that licence.

    python cases/validation/benchmarks/les_channel_dns.py prepare --raw DIR --data DIR    # once, reads the raw snapshot
    python cases/validation/benchmarks/les_channel_dns.py run --data DIR --threads 8      # t = 40, about 20 min on 8 threads
    python cases/validation/benchmarks/les_channel_dns.py run --data DIR --threads 8 --full   # t = 120, scored over 40 .. 120
    python cases/validation/benchmarks/les_channel_dns.py score RUN --start 400 --end 500    # any run of the channel case, no data
    python cases/validation/benchmarks/les_channel_dns.py run --data DIR --tag hllc --set riemann_solver=HLLC   # a variant of the run
    python cases/validation/benchmarks/les_channel_dns.py run --data DIR --tag c10 --pressure-factor 4          # sound speed times two

prepare writes, into --data, the box-filtered velocity on the two grids (float32, the master copy: 256 x 32 x 96 cells, the
cell spacing of the 64 x 32 x 32 run in the small box, and 512 x 32 x 192) and, next to this script, four CSV files of statistics:
the JHU mean profile, the per-cell reference (cell-averaged mean, resolved fluctuations of the filtered snapshot, the subgrid
stresses of the filter and the Smagorinsky stress on the filtered field), one-dimensional spectra of the velocity, and an a
priori test of the wall law (the modelled wall shear from the filtered third cell against the DNS wall shear).
run builds the start state (density 1, p = 25 / gamma, the filtered velocity) and advances it with the case LES Turbulent Channel.

Marks, fixed before the first run: bulk U+ in [19.5, 20.5] and |U+ - DNS| <= 0.6 in cells 2 to 16 (cell 1 and the fluctuations
are reported, not judged), as time means over the window.

score also prints the global budget of the resolved kinetic energy K = mean(rho |u|^2 / 2), every term divided by the power of the forcing:
    dK/dt = forcing + pressure + molecular + subgrid + wall + numerical
(a sink is negative). The viscous, subgrid and wall terms are u . (the solver's discrete momentum fluxes), rebuilt from each snapshot
(viscous_momentum); pressure is -u . grad p with central differences; numerical is what remains: the dissipation of the flux and the time
step, and the difference between the central pressure gradient here and the pressure in the fluxes. No split into components is given: the
pressure-strain term only moves energy between them and is not measured. It needs snapshots: a time series cached without these terms
gives no budget.
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = "les_channel_dns"
CASE = "LES Turbulent Channel"
CASE_FOLDER = "les_turbulent_channel"
NU, UTAU, GX = 5.0e-5, 0.0499, 0.0025          # viscosity, DNS friction velocity (bulk velocity one), forcing of the case
GAMMA, P0 = 1.4, 25 / 1.4
NX, NY, NZ = 2048, 512, 1536                   # DNS nodes; x and z are periodic with the last node one spacing before the period
LX, LY, LZ = float(8 * np.pi), 2.0, float(3 * np.pi)
FINE = (512, 192)                              # LES cells in x and z of the finer grid; the coarse grid halves both
NYC = 32                                       # LES cells across the channel
CS = 0.18                                      # Smagorinsky constant of the solver
CI = 0.09                                      # isotropic part of its subgrid stress
SAMPLE_CELL = 2                                # the wall law reads the third cell from the wall
BUDGET = ("kinetic", "forcing", "pressure", "molecular", "subgrid", "wall")
KAPPA, APLUS = 0.41, 17.0                      # equilibrium wall law of the solver
SPECTRA_CELLS = (2, 4, 8, 16)                  # LES cells counted from a wall whose height the spectra are taken at
SPECTRA_MODES = {"x": 256, "z": 192}           # highest mode kept: the Nyquist mode of the fine grid
CHECKPOINT_FORMAT = 1                          # the solver refuses another value on read
BULK_BAND, PROFILE_TOL = (19.5, 20.5), 0.6
PROFILE = HERE / "les_channel_dns_profile.csv"
REFERENCE = HERE / "les_channel_dns_reference.csv"
SPECTRA = HERE / "les_channel_dns_spectra.csv"
WALL = HERE / "les_channel_dns_wall.csv"
SOURCE_NOTE = ("# Johns Hopkins channel DNS, Re_tau 1000, doi:10.1080/14685248.2015.1088656, snapshot id0001 of the BLASTNet copy; "
               "nu 5e-5, u_tau 0.0499, half-height 1")


def sample_height():
    """The wall-law sampling height of the solver in cell widths (the third cell), as the channel study states it."""
    sys.path.insert(0, str(HERE))
    import les_channel
    return les_channel.SAMPLE_CELLS


# ---------------------------------------------------------------------------------------------------------------- filtering
def y_weights(y):
    """(NYC, NY): cell average over each of the NYC uniform LES cells of the piecewise-linear interpolant on the DNS nodes."""
    w = np.zeros((NYC, y.size))
    for c in range(NYC):
        a, b = -1 + LY * c / NYC, -1 + LY * (c + 1) / NYC
        for k in range(y.size - 1):
            lo, hi = max(a, y[k]), min(b, y[k + 1])
            if hi <= lo:
                continue
            right = ((hi - y[k]) ** 2 - (lo - y[k]) ** 2) / (2 * (y[k + 1] - y[k]))
            w[c, k + 1] += right
            w[c, k] += (hi - lo) - right
        w[c] /= b - a
    assert np.allclose(w.sum(1), 1)
    return w


def block_weights(n, cells):
    """(cells, n): trapezoid average over each periodic block. The nodes include both faces of a cell, node 0 is a face."""
    m = n // cells
    assert n % cells == 0
    w = np.zeros((cells, n))
    for c in range(cells):
        for k in range(m + 1):
            w[c, (c * m + k) % n] += (0.5 if k in (0, m) else 1.0) / m
    return w


def wall_law(yp):
    """U+ at y+ of the equilibrium law the solver uses (unit density, no compressibility correction)."""
    grid = np.concatenate([[0.0], np.geomspace(1e-3, 6000.0, 30000)])
    slope = 1.0 / (1.0 + KAPPA * grid * (1.0 - np.exp(-grid / APLUS)) ** 2)
    up = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(grid))])
    return np.interp(yp, grid, up)


def modelled_shear(speed, h):
    """Wall shear tau_w (unit density) from the speed at height h, by bisection on u_tau."""
    lo, hi = np.full(speed.shape, 1e-4), np.full(speed.shape, 1.0)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        below = speed / mid > wall_law(h * mid / NU)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (0.5 * (lo + hi)) ** 2


def wall_derivative(u1, u2, d1, d2):
    """du/dy at the wall from the first two nodes, u(y) = a y + b y^2, u(0) = 0."""
    return (u1 * d2 ** 2 - u2 * d1 ** 2) / (d1 * d2 ** 2 - d2 * d1 ** 2)


def power(f, axis):
    """One-sided power per mode (the sum over m >= 1 is the variance), averaged over the other axes. f is (x, z) or (x, z) stack."""
    n = f.shape[axis]
    p = np.abs(np.fft.rfft(f, axis=axis)) ** 2 / n ** 2
    p[(slice(None),) * axis + (slice(1, (n + 1) // 2),)] *= 2
    return np.moveaxis(p, axis, 0)


def prepare(raw, data):
    raw, data = Path(raw), Path(data)
    y = np.fromfile(raw / "Y_m.dat", "<f4").astype(float)
    if y.size != NY or abs(y[0] + 1) > 1e-6 or abs(y[-1] - 1) > 1e-6 or np.any(np.diff(y) <= 0):
        raise ValueError("Y_m.dat is not the wall-normal grid of the channel snapshot")
    fields = []
    for name in ("UX", "UY", "UZ"):
        path = raw / f"{name}_ms-1_id0001.dat"
        if path.stat().st_size != NX * NY * NZ * 4:
            raise ValueError(f"{path} is not {NX * NY * NZ * 4} bytes: the download is incomplete")
        fields.append(np.memmap(path, "<f4", "r", shape=(NX, NY, NZ)))
    u0 = fields[0]
    planes = u0[:: NX // 16]
    wall, mid = max(float(np.abs(planes[:, 0]).max()), float(np.abs(planes[:, -1]).max())), float(planes[:, NY // 2].mean())
    print(f"layout x, y, z: |u| at the walls {wall:.1e}, mean at mid-height {mid:.3f}", flush=True)
    if wall > 1e-3 or not 0.9 < mid < 1.4:
        raise ValueError("The first velocity file is not the streamwise component in C order (x, y, z)")
    j15 = int(np.argmin(np.abs(y - (-1 + 15 * NU / UTAU))))
    f = np.array(u0[:, j15, :], dtype=float)
    f -= f.mean()
    corr = lambda axis, lag: float((f * np.roll(f, -lag, axis)).mean() / (f * f).mean())
    cx, cz = corr(0, round(0.1 / (LX / NX))), corr(1, round(0.1 / (LZ / NZ)))
    print(f"u' correlation at y+ 15 over a separation of 0.1: along x {cx:.2f}, along z {cz:.2f}", flush=True)
    if cx < cz + 0.3:
        raise ValueError("The streaks are not longer along x than along z: the axis order is not x, y, z")
    volume = lambda g: np.mean([np.trapezoid(np.mean(g[i], axis=1), y) / LY for i in range(0, NX, 128)])   # the nodes are stretched in y
    mean_u, mean_v = volume(u0), volume(fields[1])
    if not 0.95 < mean_u < 1.05 or abs(mean_v) > 1e-3:
        raise ValueError(f"Volume means {mean_u:.3f}, {mean_v:.4f}: the files are not UX, UY, UZ")

    wy, wx, wz = y_weights(y), block_weights(NX, FINE[0]), block_weights(NZ, FINE[1])
    m = NX // FINE[0]
    h0 = [int(np.argmin(np.abs(y - (-1 + (c - 0.5) * LY / NYC)))) for c in SPECTRA_CELLS]
    filtered = np.zeros((7, FINE[0], NYC, FINE[1]))        # u, v, w, uu, vv, ww, uv
    tau = np.zeros((2, NX, NZ))                            # DNS wall shear magnitude, bottom and top
    zpower = np.zeros((len(h0), SPECTRA_MODES["z"] + 1))
    lines = np.zeros((len(h0), NX, NZ), np.float32)
    d1, d2, e1, e2 = y[1] - y[0], y[2] - y[0], y[-1] - y[-2], y[-1] - y[-3]
    for c in range(FINE[0]):
        acc = np.zeros((7, NY, NZ))
        for k in range(m + 1):
            w = (0.5 if k in (0, m) else 1.0) / m
            i = (c * m + k) % NX
            u, v, s = (np.array(g[i], dtype=float) for g in fields)
            acc[0] += w * u
            acc[1] += w * v
            acc[2] += w * s
            acc[3] += w * u * u
            acc[4] += w * v * v
            acc[5] += w * s * s
            acc[6] += w * u * v
            if k < m:                                       # every node plane once
                tau[0, i] = NU * np.hypot(wall_derivative(u[1], u[2], d1, d2), wall_derivative(s[1], s[2], d1, d2))
                tau[1, i] = NU * np.hypot(wall_derivative(u[-2], u[-3], e1, e2), wall_derivative(s[-2], s[-3], e1, e2))
                for q, j in enumerate(h0):
                    lines[q, i] = u[j]
                    zpower[q] += power(u[j] - u[j].mean(), 0)[: SPECTRA_MODES["z"] + 1] / NX
        for q in range(7):
            filtered[q, c] = wy @ acc[q] @ wz.T
        if c % 64 == 0:
            print(f"filtered x cells {c} / {FINE[0]}", flush=True)
    del acc

    fine = np.moveaxis(filtered, 1, -1)                    # (q, y, z, x)
    fine = np.moveaxis(fine, 1, 2)                         # (q, z, y, x)
    coarse = fine.reshape(7, FINE[1] // 2, 2, NYC, FINE[0] // 2, 2).mean((2, 5))
    wall = wall_statistics(tau, wx, wz, fine, coarse)
    xpower = np.stack([power(lines[q] - lines[q].mean(), 0)[: SPECTRA_MODES["x"] + 1].mean(1) for q in range(len(h0))])
    data.mkdir(parents=True, exist_ok=True)
    for name, f_ in (("coarse", coarse), ("fine", fine)):
        np.savez(data / f"dns_filtered_{name}.npz", U=np.moveaxis(f_[:3], 0, -1).astype("<f4"), Lx=LX, Ly=LY, Lz=LZ,
                 note="box-filtered JHU channel snapshot id0001, velocity (z, y, x, component), u_tau 0.0499, doi:10.1080/14685248.2015.1088656")
    write_reference(coarse, fine)
    write_spectra(coarse, fine, xpower, zpower, [y[j] for j in h0])
    write_wall(wall)
    print("prepared: filtered fields in", data, "and the CSV files in", HERE, flush=True)


def read_csv(path):
    """The columns of a CSV file by name; lines starting with # are comments, the first other line holds the names."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    names = lines[0].split(",")
    cells = [ln.split(",") for ln in lines[1:]]
    def column(i):
        try:
            return np.array([float(c[i]) if c[i] else np.nan for c in cells])
        except ValueError:
            return np.array([c[i] for c in cells])
    return {n: column(i) for i, n in enumerate(names)}


def fold(a, parity=1):
    """Fold a profile over the 32 cells to the 16 cells from the bottom wall; parity -1 for an odd quantity."""
    return (a[: NYC // 2] + parity * a[::-1][: NYC // 2]) / 2


def smagorinsky_uv(u, v, w, dx, dy, dz):
    """(z, y, x) fields. Smagorinsky stress tau_xy = -2 nu_t S_xy on the filtered velocity, central differences, periodic x and z."""
    grad = lambda f, axis, d: (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2 * d) if axis != 1 else np.gradient(f, d, axis=1)
    g = [[grad(f, a, d) for a, d in ((2, dx), (1, dy), (0, dz))] for f in (u, v, w)]      # g[i][j] = d u_i / d x_j
    s = [[0.5 * (g[i][j] + g[j][i]) for j in range(3)] for i in range(3)]
    mag = np.sqrt(2 * sum(s[i][j] ** 2 for i in range(3) for j in range(3)))
    nut = (CS * (dx * dy * dz) ** (1 / 3)) ** 2 * mag
    return -2 * nut * s[0][1]


def stats(f, nx, nz):
    u, v, w, uu, vv, ww, uv = f
    plane = lambda a: a.mean((0, 2))
    mean = [plane(a) for a in (u, v, w)]
    fl = lambda a, m: plane((a - m[None, :, None]) ** 2)
    out = {"U_plus": fold(mean[0]) / UTAU}
    for name, a, m in (("u_rms", u, mean[0]), ("v_rms", v, mean[1]), ("w_rms", w, mean[2])):
        out[name] = np.sqrt(fold(fl(a, m))) / UTAU
    out["uv"] = fold(plane((u - mean[0][None, :, None]) * (v - mean[1][None, :, None])), -1) / UTAU ** 2
    for name, big, a, b in (("sgs_uu", uu, u, u), ("sgs_vv", vv, v, v), ("sgs_ww", ww, w, w)):
        out[name] = fold(plane(big - a * b)) / UTAU ** 2
    out["sgs_uv"] = fold(plane(uv - u * v), -1) / UTAU ** 2
    out["smag_uv"] = fold(plane(smagorinsky_uv(u, v, w, LX / nx, LY / NYC, LZ / nz)), -1) / UTAU ** 2
    return out


def write_reference(coarse, fine):
    prof = read_csv(PROFILE)
    yp, up = prof["y_plus"], prof["U_plus"]
    edges = np.linspace(0, yp[-1], NYC // 2 + 1)
    avg = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ys = np.r_[lo, yp[(lo < yp) & (yp < hi)], hi]
        avg.append(np.trapezoid(np.interp(ys, yp, up), ys) / (hi - lo))
    cols = ["cell", "y_over_delta", "y_plus_low", "y_plus_high", "U_plus_time_mean"]
    table = [np.arange(1, NYC // 2 + 1), (np.arange(NYC // 2) + 0.5) / (NYC // 2), edges[:-1], edges[1:], np.array(avg)]
    for label, f in (("coarse", coarse), ("fine", fine)):
        s = stats(f, f.shape[3], f.shape[1])
        for key, values in s.items():
            cols.append(f"{label}_{key}")
            table.append(values)
    head = [SOURCE_NOTE,
            "# U_plus_time_mean: the JHU time-mean profile averaged over each LES cell; cells are counted from a wall, 16 per half.",
            "# coarse_*, fine_*: this one snapshot box-filtered onto 256 x 32 x 96 and 512 x 32 x 192 cells, both walls folded, divided by u_tau 0.0499.",
            "# *_rms, uv: resolved fluctuations about the plane mean; sgs_*: filter(u_i u_j) - filter(u_i) filter(u_j), plane mean;",
            "# smag_uv: Smagorinsky stress (Cs 0.18, filter width (dx dy dz)^(1/3)) on the filtered velocity, plane mean.",
            ",".join(cols)]
    rows = [",".join(f"{v:.8g}" for v in r) for r in zip(*table)]
    REFERENCE.write_bytes(("\n".join(head + rows) + "\n").encode())


def write_spectra(coarse, fine, xpower, zpower, heights):
    rows = ["direction,cell,y_over_delta,mode,k,E_dns,E_fine,E_coarse"]
    grids = {"E_fine": fine, "E_coarse": coarse}
    for direction, length in (("x", LX), ("z", LZ)):
        dk = 2 * np.pi / length
        for q, cell in enumerate(SPECTRA_CELLS):
            raw = (xpower if direction == "x" else zpower)[q] / dk
            filt = {}
            for name, f in grids.items():
                line = f[0][:, cell - 1, :]                          # (z, x)
                filt[name] = power(line, 1 if direction == "x" else 0).mean(1) / dk
            for mode in range(1, SPECTRA_MODES[direction] + 1):
                cells = [f"{filt[n][mode]:.6g}" if mode < len(filt[n]) else "" for n in ("E_fine", "E_coarse")]
                rows.append(",".join([direction, str(cell), f"{(cell - 0.5) / 16:.6g}", str(mode), f"{mode * dk:.6g}",
                                      f"{raw[mode]:.6g}", *cells]))
    head = [SOURCE_NOTE,
            "# One-sided one-dimensional spectra E(k) of the streamwise velocity at the height of LES cell `cell` from the bottom wall "
            "(DNS: the node nearest its centre; filtered: the cell), in velocity^2 x length, mode 0 omitted.",
            "# E_fine, E_coarse are blank above the Nyquist mode of the 512 x 32 x 192 and 256 x 32 x 96 grids."]
    SPECTRA.write_bytes(("\n".join(head + rows) + "\n").encode())


def wall_statistics(tau, wx, wz, fine, coarse):
    """A priori wall-law test on the filtered third cell (rows: grid, wall)."""
    h = sample_height() * LY / NYC
    rows = []
    for label, f, (px, pz) in (("fine", fine, (1, 1)), ("coarse", coarse, (2, 2))):
        for wall, (side, cell, sign) in enumerate((("bottom", 2, 1), ("top", NYC - 3, 1))):
            t = wx @ tau[wall] @ wz.T                                   # (512, 192) block averages
            t = t.reshape(FINE[0] // px, px, FINE[1] // pz, pz).mean((1, 3))
            speed = np.hypot(f[0][:, cell, :], f[2][:, cell, :]).T        # (x, z)
            model = modelled_shear(speed, h)
            rows.append((label, side, t.mean(), t.std(), model.mean(), model.std(), float(np.corrcoef(t.ravel(), model.ravel())[0, 1])))
    return rows


def write_wall(rows):
    head = [SOURCE_NOTE,
            "# A priori test of the equilibrium wall law: the modelled wall shear from the speed of the filtered third cell (height 2.5 cells)",
            "# against the DNS wall shear (quadratic fit through the first two nodes) averaged over the same footprint. Units of u_tau^2 (unit density).",
            "# The shear is the magnitude of the streamwise and spanwise components: its mean is about 3.5 % above the streamwise mean, which is the forcing, 0.0025.",
            "grid,wall,tau_dns_mean,tau_dns_rms,tau_model_mean,tau_model_rms,correlation"]
    WALL.write_bytes(("\n".join(head + [",".join([r[0], r[1], *(f"{v / UTAU ** 2:.6g}" for v in r[2:6]), f"{r[6]:.6g}"]) for r in rows]) + "\n").encode())


# --------------------------------------------------------------------------------------------------------------- the run
def checkpoint(data, path, pressure_factor=1.0):
    f = np.load(Path(data) / "dns_filtered_coarse.npz")
    vel = f["U"].astype(float)
    nz, ny, nx = vel.shape[:3]
    state = np.empty((nz, ny, nx, 5))                 # slots rho, rho u, rho v, rho E, rho w: w is stored last
    state[..., 0] = 1.0
    state[..., 1], state[..., 2], state[..., 4] = vel[..., 0], vel[..., 1], vel[..., 2]
    state[..., 3] = P0 * pressure_factor / (GAMMA - 1) + 0.5 * (vel ** 2).sum(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, nx=nx, ny=ny, nz=nz, Lx=float(f["Lx"]), Ly=float(f["Ly"]), Lz=float(f["Lz"]), format_version=CHECKPOINT_FORMAT,
             U=state.reshape(-1, 5), t=0.0, step=np.int64(0))
    return nx, ny, nz


def run(args):
    from fenice import solver, study
    tag = args.tag or ("full" if args.full else "quick")
    d = study.study_dir(STUDY) / tag
    t_end, window = (120.0, (40.0, 120.0)) if args.full else (40.0, (20.0, 40.0))
    if args.start is not None:
        window = (args.start, window[1] if args.end is None else args.end)
    if not (d / "final.npz").exists():
        if d.exists():
            import shutil
            shutil.rmtree(d)
        nx, ny, nz = checkpoint(args.data, d / CASE_FOLDER / f"{CASE_FOLDER}_restart.npz", args.pressure_factor)
        print(f"[RUN] {STUDY}/{tag}: {nx} x {ny} x {nz} cells to t = {t_end}", flush=True)
        res = solver.run(CASE, f"nx={nx}", f"ny={ny}", f"nz={nz}", f"Lx={LX!r}", f"Ly={LY!r}", f"Lz={LZ!r}", "resume=true", f"t_end={t_end}",
                         "save_interval=1000000", "write_interval_time=1", *args.set, out_root=d, dump=d / "final.npz",
                         threads=args.threads or study.study_threads(), polite=True)
        (d / "solver.log").write_text(res.stdout, encoding="utf-8")
    report(d, *window, args.docs, figure=tag)


# ------------------------------------------------------------------------------------------------ resolved energy budget
AXIS = (2, 1, 0)   # numpy axis of x, y, z in a (z, y, x) field


def walled(f, sign):
    """f with one ghost row below and above in y: sign times the first and last rows (no-slip: -1 for momentum, +1 for density)."""
    return np.concatenate((sign * f[:, :1], f, sign * f[:, -1:]), axis=1)


def viscous_momentum(vel, rho, shear, h):
    """The solver's discrete viscous momentum residual of the walled channel, split into (molecular, subgrid, wall).

    vel (z, y, x, 3), rho and shear (z, y, x; the wall-law shear stress in the wall cells), h = (dx, dy, dz). The face fluxes are those
    of the 3-D viscous residual: compact normal differences, face means of the central cell gradients for the cross terms, the
    Smagorinsky stress on the faces; on the walls the molecular normal stress and the wall law's shear along the velocity of the third
    cell. Each result has the shape of vel."""
    u = [vel[..., a] for a in range(3)]
    momentum = [rho * ua for ua in u]
    padded = [walled(m, -1) for m in momentum]
    rho_y = walled(rho, 1)

    def gradient(f, f_y, d):
        if d == 1:
            return (f_y[:, 2:] - f_y[:, :-2]) / (2 * h[1])
        return (np.roll(f, -1, AXIS[d]) - np.roll(f, 1, AXIS[d])) / (2 * h[d])

    drho = [gradient(rho, rho_y, d) for d in range(3)]
    G = [[(gradient(momentum[a], padded[a], b) - u[a] * drho[b]) / rho for b in range(3)] for a in range(3)]
    mol, sgs, wall = (np.zeros(vel.shape) for _ in range(3))
    delta2 = float(h[0] * h[1] * h[2]) ** (2 / 3)
    for d in range(3):
        if d == 1:
            left, right = (lambda f: f[:, :-1]), (lambda f: f[:, 1:])
        else:
            left, right = (lambda f: f), (lambda f, ax=AXIS[d]: np.roll(f, -1, ax))
        cross = lambda a, b: 0.5 * (left(G[a][b]) + right(G[a][b]))
        normal = [(right(u[a]) - left(u[a])) / h[d] for a in range(3)]
        dev = []
        for a in range(3):
            if a == d:
                dev.append(4 / 3 * normal[d] - 2 / 3 * sum(cross(o, o) for o in range(3) if o != d))
            else:
                dev.append(normal[a] + cross(d, a))
        b, c = (o for o in range(3) if o != d)
        s2 = 2 * (normal[d] ** 2 + cross(b, b) ** 2 + cross(c, c) ** 2) + dev[b] ** 2 + dev[c] ** 2 + (cross(c, b) + cross(b, c)) ** 2
        face_rho = 0.5 * (left(rho) + right(rho))
        mu_t = face_rho * CS * CS * delta2 * np.sqrt(s2)
        trace = CI * face_rho * delta2 * s2
        for a in range(3):
            stresses = [NU * dev[a], mu_t * dev[a] - (trace / 3 if a == d else 0)]
            for target, stress in zip((mol, sgs), stresses):
                if d != 1:
                    target[..., a] += (stress - np.roll(stress, 1, AXIS[d])) / h[d]
                    continue
                full = np.zeros((stress.shape[0], stress.shape[1] + 2, stress.shape[2]))
                full[:, 1:-1] = stress
                if a == 1 and target is mol:     # the walls keep the molecular normal stress (ghost velocity: minus the cell's)
                    full[:, 0], full[:, -1] = NU * 4 / 3 * 2 * u[1][:, 0] / h[1], -NU * 4 / 3 * 2 * u[1][:, -1] / h[1]
                target[..., a] += np.diff(full, axis=1) / h[1]
    for row, sample in ((0, SAMPLE_CELL), (-1, -1 - SAMPLE_CELL)):
        speed = np.hypot(u[0][:, sample], u[2][:, sample])
        drag = np.divide(shear[:, row], speed, out=np.zeros_like(speed), where=speed > 0)
        for a in (0, 2):
            wall[:, row, :, a] -= drag * u[a][:, sample] / h[1]
    return mol, sgs, wall


def budget_terms(a):
    """The instantaneous terms of the resolved kinetic-energy budget of one snapshot (fenice.read_vtr), per unit volume, in BUDGET order."""
    vel, rho, p, shear = (np.asarray(a[k], float) for k in ("Velocity", "Density", "Pressure", "WallShear"))
    h = tuple(float(a[c][1] - a[c][0]) for c in ("x", "y", "z"))
    p_y = walled(p, 1)
    grad_p = (np.roll(p, -1, 2) - np.roll(p, 1, 2)) / (2 * h[0]), (p_y[:, 2:] - p_y[:, :-2]) / (2 * h[1]), \
        (np.roll(p, -1, 0) - np.roll(p, 1, 0)) / (2 * h[2])
    work = [float((vel * r).sum(-1).mean()) for r in viscous_momentum(vel, rho, shear, h)]
    return [float((0.5 * rho * (vel ** 2).sum(-1)).mean()), float(GX * (rho * vel[..., 0]).mean()),
            float(-sum(vel[..., d] * grad_p[d] for d in range(3)).mean()), *work]


def budget(series, start, end):
    """The budget of the window, every term over the forcing power (a sink is negative); None without the terms in the series."""
    if not all(k in series for k in BUDGET):
        return None
    t = series["t"]
    k0, k1 = (float(np.interp(x, t, series["kinetic"])) for x in (start, end))
    terms = {k: float(window_mean(t, series[k], start, end)) for k in BUDGET[1:]}
    storage = (k1 - k0) / (end - start)
    out = {k: v / terms["forcing"] for k, v in terms.items()}
    out["storage"] = storage / terms["forcing"]
    out["numerical"] = (storage - sum(terms.values())) / terms["forcing"]
    out["forcing_power"] = terms["forcing"]
    return out


# -------------------------------------------------------------------------------------------------------------- scoring
def frames_of(folder):
    """(time, path) of every existing snapshot of a run folder, a case output folder or a folder holding the .pvd."""
    folder = Path(folder)
    pvd = next(folder.glob("*.pvd"), None) or next(folder.glob("*/*.pvd"))
    found = [(float(e.get("timestep")), pvd.parent / e.get("file")) for e in ET.parse(pvd).iter("DataSet")]
    return [(t, path) for t, path in found if path.exists()]            # snapshots of an early part of a run may have been deleted


def timeseries(folder):
    """Plane means of every snapshot, cached in the run folder as timeseries.npz (the snapshots can then be deleted)."""
    import fenice
    cache = Path(folder) / "timeseries.npz"
    if cache.exists():
        return dict(np.load(cache))
    rows = {k: [] for k in ("t", "density", "bulk", "drag", "mean", "square", "uv", "temperature", *BUDGET)}
    for t, path in frames_of(folder):
        a = fenice.read_vtr(path)
        vel, rho = a["Velocity"], a["Density"]
        mask = a["WallMask"] > 0
        expected = np.zeros_like(mask)
        expected[:, (0, -1), :] = True
        if not np.array_equal(mask, expected) or a["WallModelFallback"].any():
            raise ValueError(f"Unexpected wall mask or wall-model fallback in {path}")
        if not (np.isfinite(vel).all() and np.isfinite(rho).all() and (rho > 0).all()):
            raise ValueError(f"Invalid state in {path}")
        rows["t"].append(t)
        rows["density"].append(rho.mean())
        rows["bulk"].append((rho * vel[..., 0]).mean() / rho.mean())
        rows["drag"].append(-a["WallShearX"][mask].mean())
        rows["mean"].append(vel.mean((0, 2)))
        rows["square"].append((vel ** 2).mean((0, 2)))
        rows["uv"].append((vel[..., 0] * vel[..., 1]).mean((0, 2)))
        rows["temperature"].append(a["Temperature_nondim"].mean((0, 2)))
        for name, value in zip(BUDGET, budget_terms(a)):
            rows[name].append(value)
    series = {k: np.array(v) for k, v in rows.items()}
    np.savez(cache, **series)
    return series


def window_mean(t, data, start, end):
    if not np.all(np.diff(t) > 0) or not t[0] <= start < end <= t[-1]:
        raise ValueError(f"The time series [{t[0]}, {t[-1]}] does not cover [{start}, {end}]")
    inside = (t > start) & (t < end)
    ends = np.array([[np.interp(x, t, col) for col in data.reshape(len(t), -1).T] for x in (start, end)])
    values = np.vstack((ends[0], data.reshape(len(t), -1)[inside], ends[1]))
    times = np.r_[start, t[inside], end]
    return np.average((values[1:] + values[:-1]) / 2, axis=0, weights=np.diff(times)).reshape(data.shape[1:])


def load_reference():
    return read_csv(REFERENCE)


def score(folder, start, end):
    ref = load_reference()
    s = timeseries(folder)
    t = s["t"]
    density, bulk, drag = (float(window_mean(t, s[k], start, end)) for k in ("density", "bulk", "drag"))
    mean, square, uv = (window_mean(t, s[k], start, end) for k in ("mean", "square", "uv"))
    ny = mean.shape[0]
    utau = np.sqrt(drag / density)
    fold_ = lambda a, p=1: (a[: ny // 2] + p * a[::-1][: ny // 2]) / 2
    up = fold_(mean[:, 0]) / utau
    delta = up - ref["U_plus_time_mean"]
    rms = np.sqrt(np.maximum(0, fold_(square - mean ** 2))) / utau
    uvp = fold_(uv - mean[:, 0] * mean[:, 1], -1) / utau ** 2
    worst = int(np.argmax(np.abs(delta[1:]))) + 2
    failing = (np.flatnonzero(np.abs(delta[1:]) > PROFILE_TOL) + 2).tolist()
    n = int(((t >= start) & (t <= end)).sum())
    return dict(cells=ny, start=start, end=end, frames=n, bulk_Uplus=bulk / utau, bulk_pass=bool(BULK_BAND[0] <= bulk / utau <= BULK_BAND[1]),
                cell1_error=float(delta[0]), worst_cell_2_to_16=worst, worst_abs_error_2_to_16=float(abs(delta[worst - 1])),
                failing_cells=failing, profile_pass=not failing, bulk_velocity=bulk, friction_velocity=utau,
                mean_drag_over_forcing=drag / (density * GX), Uplus=up.tolist(), Uplus_minus_dns=delta.tolist(),
                u_rms_plus=rms[:, 0].tolist(), v_rms_plus=rms[:, 1].tolist(), w_rms_plus=rms[:, 2].tolist(), uv_plus=uvp.tolist(),
                reference_bulk_Uplus=float(ref["U_plus_time_mean"].mean()), reference_doi="10.1080/14685248.2015.1088656",
                budget=budget(s, start, end))


def plot(result, name, docs):
    from fenice import study
    ref = load_reference()
    plt = study.use_style()
    fig, axes = plt.subplots(2, 3, figsize=(study.FULL, 4.8))
    x = ref["y_over_delta"]
    series = (("Uplus", r"Mean $U^+$", "U_plus"), ("uv_plus", r"$u'v'^+$", "uv"), ("u_rms_plus", r"$u'_{rms}{}^+$", "u_rms"),
              ("v_rms_plus", r"$v'_{rms}{}^+$", "v_rms"), ("w_rms_plus", r"$w'_{rms}{}^+$", "w_rms"))
    for ax, (key, title, col) in zip(axes.flat, series):
        ax.plot(x, ref["coarse_" + col], color="#222831", ls="--", label="filtered DNS, coarse cells")
        ax.plot(x, ref["fine_" + col], color="#222831", ls=":", label="filtered DNS, fine cells")
        if key == "Uplus":
            ax.plot(x, ref["U_plus_time_mean"], color="#222831", lw=1.1, label="DNS time mean, cell averaged")
        ax.plot(x, result[key], color="#006da8", marker=".", label="LES")
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel(r"$y/\delta$")
    ax = axes.flat[5]
    ax.axhspan(-PROFILE_TOL, PROFILE_TOL, color="#dddddd")
    ax.plot(x, result["Uplus_minus_dns"], color="#006da8", marker=".")
    ax.set_title(r"LES $-$ DNS mean $U^+$", loc="left", fontsize=9)
    ax.set_xlabel(r"$y/\delta$")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    study.save(fig, STUDY, name, docs)
    plt.close(fig)


def report(folder, start, end, docs=False, figure=None):
    result = score(folder, start, end)
    marks = f"bulk {'pass' if result['bulk_pass'] else 'MISS'}, profile {'pass' if result['profile_pass'] else 'MISS in cells ' + str(result['failing_cells'])}"
    Path(folder, "score.json").write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
    print({k: v for k, v in result.items() if not isinstance(v, (list, dict))}, flush=True)
    b = result["budget"]
    if b:
        print("[BUDGET] dK/dt over forcing power {forcing_power:.4e}: forcing {forcing:+.3f}, pressure {pressure:+.3f}, wall {wall:+.3f}, "
              "molecular {molecular:+.3f}, subgrid {subgrid:+.3f}, numerical {numerical:+.3f}; storage {storage:+.3f}".format(**b), flush=True)
    print(f"[MARKS] t = {start} .. {end}: {marks}", flush=True)
    if figure:
        plot(result, f"channel_dns_{figure}.png", docs)
    return result


def main():
    from fenice import study
    ap = study.parser(__doc__)
    ap.add_argument("action", choices=("prepare", "run", "score"))
    ap.add_argument("path", nargs="?", type=Path, help="score: the run folder")
    ap.add_argument("--raw", type=Path, help="prepare: folder with X_m.dat, Y_m.dat, Z_m.dat and the three velocity files")
    ap.add_argument("--data", type=Path, help="folder of the filtered fields (written by prepare, read by run)")
    ap.add_argument("--full", action="store_true", help="run to t = 120 and score over 40 .. 120")
    ap.add_argument("--start", type=float, help="start of the scoring window (default: 20 for score and a quick run, 40 for --full)")
    ap.add_argument("--end", type=float, help="end of the scoring window (default: 40, or 120 for --full)")
    ap.add_argument("--tag", help="run: the run folder, for a variant (default quick or full)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="run: extra solver setting, e.g. riemann_solver=HLLC (repeatable)")
    ap.add_argument("--pressure-factor", type=float, default=1.0,
                    help="run: multiply the start pressure, the sound speed by its square root (the Mach number of the flow by the inverse)")
    args = ap.parse_args()
    if args.action == "prepare":
        if not (args.raw and args.data):
            ap.error("prepare needs --raw and --data")
        prepare(args.raw, args.data)
    elif args.action == "run":
        if not args.data or not (args.data / "dns_filtered_coarse.npz").exists():
            ap.error("run needs --data with dns_filtered_coarse.npz; make it with 'prepare' from the raw snapshot (see the docstring)")
        run(args)
    else:
        if not args.path:
            ap.error("score needs the run folder")
        report(args.path, 20.0 if args.start is None else args.start, 40.0 if args.end is None else args.end, args.docs)


if __name__ == "__main__":
    main()
