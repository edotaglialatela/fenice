"""Compare channel initial conditions and box sizes, including frozen-field damping."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import fenice
from fenice import study
from channel_spectra import frames, fluctuation, mean, spectrum, symmetry_error

LABELS = ["through300", "broadband", "broadband_double"]


def refine(v, axis, factor):
    # Evaluate the same periodic Fourier polynomial at the new cell centres.
    # Drop the ambiguous Nyquist mode on all grids, including the original.
    n = v.shape[axis]
    m = round(factor * n)
    coeff = np.fft.rfft(v, axis=axis, norm="forward")
    k = np.arange(n//2 + 1)
    phase = np.exp(1j * np.pi * k * (1/m - 1/n))
    phase[-1] = 0
    shape = [1] * v.ndim
    shape[axis] = len(k)
    return np.fft.irfft(coeff * phase.reshape(shape), n=m, axis=axis, norm="forward")


def decay(v, scale, tmp):
    exe = Path(fenice.exe())
    tool = exe.with_name("channel_decay" + exe.suffix)
    path = tmp / "velocity.bin"
    rates = []
    for factor in (1, 1.5, 2):
        data = refine(refine(v, 0, factor), 2, factor)
        energy = np.mean(data**2)
        if factor == 1:
            base = energy
        np.testing.assert_allclose(energy, base, rtol=2.e-12)
        data.astype("float64", copy=False).tofile(path)
        nz, _, nx, _ = data.shape
        r = subprocess.run([tool, str(nx), str(nz), str(scale * 2*np.pi), str(scale * np.pi), path, tmp],
                           env=dict(os.environ, OMP_NUM_THREADS="2"), check=True, capture_output=True, text=True)
        rates.extend(map(float, r.stdout.strip().splitlines()[-1].split()))
    return rates


def analyze(folder, tmp):
    scale = 2 if folder.name == "broadband_double" else 1
    history, rates = [], []
    for t, a in frames(folder):
        if t < 199.999:
            continue
        v = fluctuation(a)
        wall = a["WallMask"] > 0
        density = a["Density"]
        bulk = np.average(a["Velocity"][..., 0], weights=density)
        drag = -a["WallShearX"][wall].mean()
        x, z = [spectrum(v, axis).mean(1) for axis in (2, 0)]
        history.append([t, bulk, drag, density.mean(), symmetry_error(v),
                        x.sum(), x[0], x[1], z[1], x[len(x)//2:].sum(), z[len(z)//2:].sum()])
        if (len(history)-1) % 4 == 0:
            rates.append([t, *decay(a["Velocity"], scale, tmp)])
    h, r = np.array(history), np.array(rates)
    if len(h) < 20 or h[-1, 0] != 300:
        raise ValueError(f"{folder} has insufficient statistics")
    np.savetxt(folder / "decay.csv", r, delimiter=",", comments="",
               header="time,conv_1,visc_wall_1,conv_1.5,visc_wall_1.5,conv_2,visc_wall_2")
    np.savetxt(folder / "box_history.csv", h, delimiter=",", comments="",
               header="time,bulk,drag,density,symmetry_error,tke,x_uniform,x_first,z_first,x_upper,z_upper")
    bulk, drag, rho, defect, tke, x0, x1, z1, xhigh, zhigh = mean(h[:, 0], h[:, 1:])
    station = folder / ("stationarity" if folder.name == "through300" else "stationarity_200")
    screen = json.loads((station / "summary.json").read_text(encoding="utf-8"))
    return dict(window=[h[0, 0], h[-1, 0]], samples=len(h), bulk=bulk, streamwise_Cf=2*drag/(rho*bulk**2),
                drag_over_forcing=drag/(rho*0.0025), symmetry_error=defect, tke=tke, x_uniform=x0/tke,
                x_first=x1/tke, z_first=z1/tke, x_upper=xhigh/tke, z_upper=zhigh/tke,
                stationarity=screen["status"], block_ranges=screen["block_relative_ranges"],
                mean_frozen_convective_loss=r[:, 1::2].mean(0).tolist(),
                mean_frozen_viscous_wall_loss=r[:, 2::2].mean(0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=LABELS)
    args = parser.parse_args()
    root = study.study_dir("les_channel")
    folder = root / args.label
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        result = analyze(folder, Path(tmp))
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder / "box_summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for label in LABELS:
        if not (root / label / "box_summary.json").exists():
            continue
        data = json.loads((root / label / "box_summary.json").read_text())
        h = np.loadtxt(root / label / "box_history.csv", delimiter=",", skiprows=1)
        name = {"through300": "Original", "broadband": "Broadband", "broadband_double": "Broadband, larger box"}[label]
        axes[0].semilogy(h[:, 0], h[:, 4], ".-", label=name)
        axes[1].plot(h[:, 0], h[:, 5], ".-")
        axes[2].plot([1, 1.5, 2], data["mean_frozen_convective_loss"], "o-")
    for ax, title in zip(axes, ["Shift-reflection defect", "Resolved fluctuation energy", "Frozen convective energy loss rate"]):
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Time" if ax != axes[2] else "Horizontal refinement factor")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.savefig(root / "broadband_comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
