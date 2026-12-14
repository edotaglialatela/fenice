"""Directional channel spectra, shift-reflection symmetry and force normalization.

Reads through300. If a box_probe PVD is present, also measure modes that do
not fit the original box. The two velocity components used as seeds differ.
"""
import json
import xml.etree.ElementTree as ET

import numpy as np
import fenice
from fenice import study

CASE = "les_turbulent_channel"


def frames(folder):
    index = folder / CASE / (CASE + ".pvd")
    for e in ET.parse(index).iter("DataSet"):
        yield float(e.get("timestep")), fenice.read_vtr(index.parent / e.get("file"))


def fluctuation(a):
    v = a["Velocity"]
    return v - v.mean((0, 2), keepdims=True)


def symmetry_error(v):
    reflected = np.roll(v[:, ::-1], (v.shape[0] // 2, v.shape[2] // 2), axis=(0, 2))
    return np.sqrt(np.mean((v - reflected * [1, -1, 1])**2) / np.mean(v**2))


def spectrum(v, axis):
    # Mean energy per direction, summed over velocity components, per wall-normal layer.
    e = np.abs(np.fft.rfft(v, axis=axis, norm="forward"))**2
    e = np.moveaxis(e, axis, 0).sum(axis=-1)
    if axis == 2:
        e = e.mean(axis=1)
    else:
        e = e.mean(axis=2)
    e[1:(v.shape[axis] + 1) // 2] *= 2
    np.testing.assert_allclose(e.sum(0), (v**2).sum(-1).mean((0, 2)), rtol=2.e-10, atol=1.e-16)
    return 0.5 * e


def mean(t, a):
    return np.average(0.5 * (a[:-1] + a[1:]), axis=0, weights=np.diff(t))


def analyze_direction(t, e, output, label, ax):
    # The directional zero mode includes structures uniform along just this axis.
    averaged = mean(t, e)
    modes = np.arange(len(averaged))
    half = (-1.)**modes
    wall = np.minimum(np.arange(e.shape[2]), np.arange(e.shape[2])[::-1])
    groups = {"all": wall >= 0, "wall_pair": wall == 0, "core": wall >= 12}
    result = {}
    saved = [modes]
    for key, mask in groups.items():
        energy = averaged[:, mask].mean(axis=-1)
        frac = energy / energy.sum()
        saved.append(frac)
        corr = np.fft.irfft(energy / np.where((modes == 0) | (modes == modes[-1]), 1, 2), norm="forward")
        corr /= corr[0]
        np.testing.assert_allclose(corr[len(corr)//2], half @ frac, atol=1.e-12)
        result[key] = dict(uniform=frac[0], fundamental=frac[1], modes_0_to_2=frac[:3].sum(),
                           upper_half=frac[modes >= modes[-1] / 2].sum(),
                           half_box_correlation=half @ frac)
        ax.loglog(modes[1:], frac[1:], ".-", label=key.replace("_", " "))
    np.savetxt(output / (label + "_spectrum.csv"), np.stack(saved, axis=1),
               delimiter=",", header="mode,all,wall_pair,core", comments="")
    ax.set(title=label.capitalize() + " spectrum", xlabel="Mode number", ylabel="Energy fraction per mode")
    ax.legend(fontsize=8)
    return result


def probe(folder, output):
    rows = []
    for t, a in frames(folder):
        v = fluctuation(a)
        # Half-period antisymmetric projection isolates all odd Fourier modes.
        row = [t]
        for axis in (2, 0):
            odd = 0.5 * (v - np.roll(v, v.shape[axis] // 2, axis=axis))
            rms = np.sqrt((odd**2).sum(-1).mean())
            row.extend([rms, np.sqrt(2 * spectrum(v, axis)[1].mean())])
        rows.append(row)
    data = np.array(rows)
    np.savetxt(output / "probe.csv", data, delimiter=",", comments="",
               header="t,x_odd_rms,x_fundamental_rms,z_odd_rms,z_fundamental_rms")
    return data


def stresses(a):
    """Interior y-face traction using the channel sweep's compact normal and tangential derivatives."""
    rho = a["Density"]
    v = a["Velocity"]
    dx, dy, dz = [np.diff(a[key]).mean() for key in "xyz"]

    def face(f):
        return 0.5 * (f[:, 1:] + f[:, :-1])

    def tangent(axis, h):
        plus = np.roll(rho, -1, axis)[..., None] * (np.roll(v, -1, axis) - v)
        minus = np.roll(rho, 1, axis)[..., None] * (np.roll(v, 1, axis) - v)
        return face((plus - minus) / (2 * h * rho[..., None]))

    x = tangent(2, dx)
    y = np.diff(v, axis=1) / dy
    z = tangent(0, dz)
    shear = y[..., 0] + x[..., 1]
    s2 = 2 * (x[..., 0]**2 + y[..., 1]**2 + z[..., 2]**2)
    s2 += shear**2 + (x[..., 2] + z[..., 0])**2 + (y[..., 2] + z[..., 1])**2
    mut = face(rho) * (0.18 * np.cbrt(dx * dy * dz))**2 * np.sqrt(s2)
    plane = (0, 2)
    favre = (rho[..., None] * v).mean(plane, keepdims=True) / rho.mean(plane, keepdims=True)[..., None]
    fluct = v - favre
    resolved = -face(rho * fluct[..., 0] * fluct[..., 1])
    return np.stack([q.mean(plane) for q in (resolved, shear * 5.e-5, shear * mut)], axis=1)


def stress_profile(t, values, output):
    # The steady forcing profile is a reference. The difference also includes
    # sampling, unsteadiness and face reconstruction; it cannot isolate numerical diffusion.
    s = mean(t, values)
    half = len(s) // 2
    folded = 0.5 * (s[:half] - s[::-1][:half])
    y = np.arange(1, half + 1) / (half + 1)
    target = 0.0025 * (1 - y)
    np.savetxt(output / "stress.csv", np.c_[y, target, folded, target - folded.sum(axis=1)],
               delimiter=",", comments="", header="y_over_delta,steady_reference,resolved,molecular,sgs,difference")
    return dict(zip(["resolved", "molecular", "sgs"], folded.sum(axis=0) / target.sum()))


def main():
    import matplotlib.pyplot as plt
    root = study.study_dir("les_channel")
    output = root / "through300" / "spectra"
    output.mkdir(exist_ok=True)
    records, xs, zs, stress, flow = [], [], [], [], []
    for t, a in frames(root / "through300"):
        v = fluctuation(a)
        x, z = spectrum(v, 2), spectrum(v, 0)
        if t >= 200:
            stress.append(stresses(a))
            wall = a["WallMask"] > 0
            rho = a["Density"]
            bulk = (rho * a["Velocity"][..., 0]).mean() / rho.mean()
            flow.append([rho.mean(), bulk, -a["WallShearX"][wall].mean(),
                         a["SkinFrictionCoefficient"][wall].mean()])
        xs.append(x)
        zs.append(z)
        records.append([t, symmetry_error(v), x[0].sum() / x.sum(), x[1].sum() / x.sum(),
                        z[0].sum() / z.sum(), z[1].sum() / z.sum()])
    records = np.array(records)
    np.savetxt(output / "history.csv", records, delimiter=",", comments="",
               header="t,relative_symmetry_defect,x_zero,x_first,z_zero,z_first")
    keep = records[:, 0] >= 200
    t = records[keep, 0]
    if len(t) < 3 or t[0] > 205 or t[-1] != 300:
        raise ValueError("Need snapshots spanning t=200 to 300 at the channel case cadence")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    report = {"symmetry_defect_final": records[-1, 1], "samples": len(t), "window": [t[0], t[-1]]}
    report["interior_shear_over_steady_reference"] = stress_profile(t, np.array(stress), output)
    for label, e, ax in zip(["streamwise", "spanwise"], [xs, zs], axes[0]):
        report[label] = analyze_direction(t, np.array(e)[keep], output, label, ax)
    rho, bulk, drag, cf = mean(t, np.array(flow))
    report["friction"] = dict(mean_local_magnitude=cf,
                              streamwise_bulk=2 * drag / (rho * bulk**2),
                              forcing_at_measured_bulk=2 * 0.0025 / bulk**2,
                              drag_over_forcing=drag / (rho * 0.0025), bulk=bulk)
    ax = axes[1, 0]
    for i, label in [(2, "x uniform"), (3, "x first"), (5, "z first")]:
        ax.plot(t, records[keep, i], ".-", label=label)
    ax.set(title="Large structures", xlabel="Time", ylabel="Energy fraction", ylim=(0, 1))
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    if (root / "box_probe" / CASE / (CASE + ".pvd")).exists():
        data = probe(root / "box_probe", output)
        if data[0, 0] != 300 or data[-1, 0] != 304:
            raise ValueError("Incomplete doubled-box test")
        np.testing.assert_allclose(data[0, 1:], 5.e-5, rtol=0.001)
        report["probe"] = {"start": data[0, 0], "end": data[-1, 0]}
        for i, label in [(1, "x"), (3, "z")]:
            gain = data[:, i] / data[0, i]
            first = data[:, i+1] / data[0, i+1]
            report["probe"][label] = dict(odd_rms_gain=gain[-1], fundamental_rms_gain=first[-1])
            ax.plot(data[:, 0] - 300, gain, ".-", label=label + " odd modes")
            ax.plot(data[:, 0] - 300, first, "--", label=label + " first mode")
        ax.axhline(1, color="0.5", lw=0.8)
        ax.set(title="Doubled box response", xlabel="Time after perturbation", ylabel="Velocity RMS / initial RMS")
        ax.legend(fontsize=8)
    else:
        ax.semilogy(records[:, 0], np.maximum(records[:, 1], 1.e-16))
        ax.set(title="Shift-reflection symmetry", xlabel="Time", ylabel="Relative defect")
    for ax in axes.flat:
        ax.grid(alpha=0.2)
    fig.savefig(output / "channel_spectra.png", dpi=160)
    plt.close(fig)
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
