"""Matched broadband channel starts. Keep each experiment in its own restart folder."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import fenice
from fenice import study
from channel_spectra import symmetry_error

CASE = "les_turbulent_channel"
SEED = 20261214


def derivative(f, axis, spacing):
    if axis == 1:
        # Odd reflection of normal velocity into the no-slip ghost.
        padded = np.concatenate((-f[:, :1], f, -f[:, -1:]), axis=1)
        return (padded[:, 2:] - padded[:, :-2]) / (2 * spacing)
    return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / (2 * spacing)


def initial(scale):
    nx, ny, nz = 64 * scale, 32, 32 * scale
    dx = dz = np.pi / 32
    dy = 2 / ny
    x = (np.arange(nx) + 0.5)[None, None, :] * dx
    z = (np.arange(nz) + 0.5)[:, None, None] * dz
    y = (np.arange(ny) + 0.5)[None, :, None] * dy
    mean = 0.125 * np.log1p(500 * y * (2-y)) + 0.27 * (1 - np.exp(-40*y*(2-y)))
    # Exact domain RMS of the three velocity perturbations in the case file.
    target = np.array([0.06, 0.08 * np.sqrt(3/32), 0.01 * np.pi / np.sqrt(8)])
    shape = (nz, ny, nx)
    streak = np.zeros(shape)
    potentials = np.zeros((2, *shape))
    # Independent phases keyed by physical wavenumber. Common modes keep their
    # phases on the larger domain, which also admits intermediate wavelengths.
    for j in range(1, 5 * scale + 1):
        kz = 2 * j / scale
        for i in range(-6 * scale, 6 * scale + 1):
            kx = i / scale
            rng = np.random.default_rng([SEED, int(2*kx + 12), int(kz)])
            phase, skew = rng.uniform(0, 2*np.pi, 2)
            wave = np.cos(kx*x + kz*z + phase)
            if i == 0:
                streak += np.sin(np.pi*y/2) * np.sin(np.pi*y + skew) * wave
            else:
                envelope = np.sin(np.pi*y/2)**2 * (1 + 0.35*np.cos(np.pi*y + skew))
                potentials[int(kz > 4)] += envelope * wave / kz
    # Two disjoint bands of streamwise vector potential. Their discrete curls
    # have different w/v ratios, so both transverse variances can be matched.
    rolls = [np.stack((derivative(f, 0, dz), -derivative(f, 1, dy)), axis=-1)
             for f in potentials]
    variances = np.stack([(v*v).mean((0, 1, 2)) for v in rolls], axis=1)
    weights = np.linalg.solve(variances, target[1:]**2)
    if np.any(weights <= 0):
        raise ValueError("The chosen bands cannot match the component energies")
    transverse = sum(np.sqrt(q) * r for q, r in zip(weights, rolls))
    u = streak * (target[0] / np.sqrt(np.mean(streak**2)))
    v, w = transverse[..., 0], transverse[..., 1]
    perturb = np.stack((u, v, w), axis=-1)
    div = derivative(u, 2, dx) + derivative(v, 1, dy) + derivative(w, 0, dz)
    rms = np.sqrt((perturb**2).mean((0, 1, 2)))
    np.testing.assert_allclose(rms, target, atol=1e-13, rtol=0)
    np.testing.assert_allclose(perturb.mean((0, 2)), 0, atol=1e-13)
    np.testing.assert_allclose(div, 0, atol=1e-12)
    defect = symmetry_error(perturb)
    if defect < 0.5:
        raise ValueError("Seed retains the channel shift-reflection symmetry")
    state = np.empty((*shape, 5))
    state[..., 0], state[..., 1], state[..., 2], state[..., 4] = 1., mean+u, v, w
    state[..., 3] = 25/1.4/(1.4-1) + 0.5*((mean+u)**2 + v*v + w*w)
    params = dict(nx=nx, ny=ny, nz=nz, Lx=scale*2*np.pi, Ly=2., Lz=scale*np.pi)
    stats = dict(seed=SEED, grid=params, rms=rms.tolist(), max_divergence=float(abs(div).max()),
                 symmetry_defect=float(defect), bulk=float(state[..., 1].mean()))
    return state.reshape(-1, 5), params, stats


def prepare(root, scale):
    state, params, stats = initial(scale)
    folder = root / ("broadband" if scale == 1 else "broadband_double")
    folder.mkdir(exist_ok=True)
    (folder / CASE).mkdir(exist_ok=True)
    path = folder / CASE / (CASE + "_restart.npz")
    meta = folder / "initial.json"
    if not path.exists():
        with np.load(root / "through300" / CASE / path.name) as old:
            version = old["format_version"]
        with path.with_suffix(".tmp").open("xb") as f:
            np.savez(f, **params, format_version=version, U=state, t=0., step=np.int64(0))
        meta.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        path.with_suffix(".tmp").replace(path)
    elif not meta.exists() or json.loads(meta.read_text(encoding="utf-8")) != stats:
        raise ValueError("Existing restart has different initialization metadata")
    print(folder, stats, flush=True)
    return folder, params, path


def run(root, scale, threads):
    folder, params, path = prepare(root, scale)
    with np.load(path) as a:
        start = float(a["t"])
    if start < 300:
        with (folder / "solver.log").open("a") as log:
            cmd = [str(fenice.exe()), "--case", "LES Turbulent Channel", "--threads", str(threads),
                   "--no-logo", "--set", "resume=true", "--set", "t_end=300", "--set", f"output_root={folder}"]
            for key, value in params.items():
                cmd += ["--set", f"{key}={value}"]
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    with np.load(path) as a:
        if float(a["t"]) != 300:
            raise RuntimeError(f"Interrupted at t={a['t']}, rerun to resume")
    script = Path(__file__).with_name("channel_stationarity.py")
    for start in [100, 200]:
        code = subprocess.call([sys.executable, "-B", str(script), str(folder), "--start", str(start),
                                "--out", str(folder / f"stationarity_{start}")])
        if code not in (0, 1):
            raise RuntimeError("Insufficient or unreadable output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    base = study.study_dir("les_channel")
    for size in (1, 2):
        if args.prepare_only:
            prepare(base, size)
        else:
            run(base, size, args.threads)
