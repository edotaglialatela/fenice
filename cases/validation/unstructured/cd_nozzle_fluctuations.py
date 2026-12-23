"""Restart the nozzle from the mesh study and diagnose pressure fluctuations.

The pressure RMS is the spatial RMS of temporal standard deviations of
cross-section means over 3 < x < 3.99, normalized by the back pressure.
The limiter replay uses saved cell fields, not intermediate stage states.
"""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import shutil

import numpy as np
from fenice import read_vtu, run, study
from cd_nozzle import BACK, cut
from cd_nozzle_convergence import STUDY as MESH_STUDY, generate, simulate

STUDY = "unstructured/cd_nozzle_fluctuations"
CASES = {
    "baseline": ("1.0", 240, .45, 2, .05),
    "half_cfl": ("1.0", 100, .225, 2, .05),
    "boundary_one": ("1.0", 100, .45, 1, .05),
    "fine": ("0.5625", 100, .45, 2, .05),
}


LATE = {
    "control": (),
    "dense": (),
    "blend_020": ("shock_blend=0.2",),
    "blend_005": ("shock_blend=0.05",),
    "late_boundary_one": ("boundary_order=1",),
    "late_half_cfl": ("cfl=0.225",),
}
CASES.update({name: ("1.0", 270, .45, 2, .05) for name in LATE})


CASES["dense"] = ("1.0", 270, .45, 2, .025)
CASES["fine_late"] = ("0.5625", 180, .45, 2, .05)


FINE = {"fine_half": ("cfl=0.225",), "fine_blend": ("shock_blend=0.2",),
        "fine_release": ("patch.OUTLET=transmissive",), "fine_control": ()}
CASES.update({name: ("0.5625", 102 if name == "fine_release" else 115, .45, 2, .01)
              for name in FINE})


def restart(name):
    scale, end, cfl, order, interval = CASES[name]
    if name == "fine_late" or name in FINE:
        source = study.study_dir(STUDY) / "fine"
    elif name in LATE:
        source = study.study_dir(STUDY) / "baseline"
    else:
        source = simulate((scale, "MUSCL"))
    mesh = study.study_dir(MESH_STUDY) / f"mesh_{scale}.msh"
    dest = study.study_dir(STUDY) / name
    dump = dest / "final.npz"
    if not dump.exists():
        print("Resuming", name, flush=True)
        (dest / "converging-diverging_nozzle").mkdir(parents=True, exist_ok=True)
        ckpt = "converging-diverging_nozzle/converging-diverging_nozzle_restart.npz"
        shutil.copyfile(source / ckpt, dest / ckpt)
        options = dict(boundary_order=order, cfl=cfl)
        for setting in LATE.get(name, FINE.get(name, ())):
            key, value = setting.split("=", 1)
            options[key] = value
        run("cd_nozzle", "reconstruction=muscl", "time_scheme=ssprk2", "resume=true",
            f"mesh_file={mesh.resolve().as_posix()}", *(f"{k}={v}" for k, v in options.items()),
            f"write_interval_time={interval}", f"t_end={end}", threads=1, out_root=dest, dump=dump)
    return dest


def simulations():
    for scale in ("1.0", "0.5625"):
        mesh = study.study_dir(MESH_STUDY) / f"mesh_{scale}.msh"
        if not mesh.exists():
            generate(Path(__file__).resolve().parents[2] / "cd_nozzle/cd_nozzle.geo", mesh, scale)
    with ThreadPoolExecutor(max_workers=3) as pool:
        early = list(pool.map(restart, ("baseline", "fine", "boundary_one", "half_cfl")))
        return early + list(pool.map(restart, ("fine_late", *LATE, *FINE)))


def start_time(name):
    if name == "fine_late" or name in FINE:
        return 100
    return 240 if name in LATE else 60


X = np.r_[np.arange(-1.975, 4., .05), 3.999]


def probes(dest):
    cache = dest / "probes.npz"
    if cache.exists():
        return np.load(cache)["probes"]
    files = sorted(dest.glob("*/*.vtu"), key=lambda f: int(f.stem.split("_")[-1]))
    _, end, _, _, dt = CASES[dest.name]
    count = round((end-start_time(dest.name))/dt)
    # A final roundoff-sized step can write a second snapshot at the end.
    if len(files) == count + 1 and int(files[-1].stem.split("_")[-1]) == int(files[-2].stem.split("_")[-1])+1:
        files.pop()
    if len(files) != count:
        raise ValueError(f"{dest}: {len(files)} outputs, expected {count}")
    mesh = read_vtu(files[0])
    cuts = [cut(mesh, x) for x in X]
    cells = np.concatenate([i for i, _ in cuts])
    weights = np.concatenate([w/w.sum() for _, w in cuts])
    offsets = np.cumsum([0] + [len(i) for i, _ in cuts[:-1]])

    def mean(a):
        return np.add.reduceat(a[cells]*weights, offsets)

    def read(path):
        data = read_vtu(path)
        return mean(data["Pressure"]), mean(data["Velocity"][:, 0]), mean(data["Density"])

    values = np.asarray([read(f) for f in files])
    if (dest / "final.npz").exists():
        np.savez(cache, probes=values)
    return values


def spectrum(v, dt):
    window = np.hanning(len(v))
    fft = np.fft.rfft((v-v.mean(axis=0))*window[:, None], axis=0)
    return np.fft.rfftfreq(len(v), dt), 2*fft/window.sum()


def neighbours(tri, i):
    return np.flatnonzero(np.isin(tri, tri[i]).sum(1) == 2)


def trace(mesh, p, i, j):
    """Replay the interior pressure reconstruction on a shared edge."""
    tri = mesh["connectivity"].reshape(-1, 3)
    vertices = mesh["points"][tri, :2]
    centres = vertices.mean(1)
    adjacent = neighbours(tri, i)
    assert len(adjacent) == 3
    d = centres[adjacent] - centres[i]
    w = d / np.sum(d*d, axis=1)[:, None]
    op = np.linalg.solve(w.T @ d, w.T)
    diff = p[:, adjacent] - p[:, i, None]
    delta = (diff @ op.T) @ ((centres[i] - vertices[i])*.5).T
    bound = np.where(delta > 0, np.maximum(0, diff.max(1))[:, None],
                     np.minimum(0, diff.min(1))[:, None])
    phi = np.divide(bound, delta, out=np.ones_like(delta), where=delta != 0).min(1).clip(0, 1)
    side = np.flatnonzero(~np.isin(tri[i], tri[j])).item()
    return p[:, i] + phi*delta[:, side], phi


def pressure_frames(dest, count):
    files = sorted(dest.glob("*/*.vtu"), key=lambda f: int(f.stem.split("_")[-1]))[-count:]
    return read_vtu(files[0]), np.stack([read_vtu(f)["Pressure"] for f in files])




def report(dest):
    name = dest.name
    dt = CASES[name][-1]
    a = probes(dest)
    rows = []
    size = round(20/dt)
    for end in reversed(range(len(a), min(size, len(a))-1, -size)):
        start = max(0, end-size)
        p = a[start:end, 0]
        y = p[:, (X > 3) & (X < 3.99)]
        freq, s = spectrum(y, dt)
        power = np.mean(abs(s)**2, axis=1)
        k = 1 + np.argmax(power[1:])
        rows.append(dict(case=name, start=start_time(name)+start*dt, end=start_time(name)+end*dt,
                         rms_pct=100*np.sqrt(y.var(0).mean())/BACK, frequency=freq[k],
                         max_rms_x=X[p.std(0).argmax()]))
    print(name, rows[-1], flush=True)
    return rows


def main():
    root = study.study_dir(STUDY)
    results = [r for dest in simulations() if dest.name != "fine_release" for r in report(dest)]
    with (root / "windows.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)

    mesh, p = pressure_frames(root / "fine_control", 500)
    tri = mesh["connectivity"].reshape(-1, 3)
    xy = mesh["points"][tri, :2].mean(1)
    i = p.std(0).argmax()
    adj = neighbours(tri, i)
    j = adj[np.argmin(p[:, adj].mean(0))]
    right, phi = trace(mesh, p, i, j)
    left, _ = trace(mesh, p, j, i)
    sensor = abs(right-left)/np.minimum(right, left)
    print("Shock pair", i, j, xy[i], xy[j], "correlation", np.corrcoef(p[:, i], p[:, j])[0, 1])
    print("Zero slope fraction", np.mean(phi == 0), "jump range", sensor.min(), sensor.max())
    t = 110 + np.arange(1, 501)*.01
    np.savetxt(root / "shock_pair.csv", np.c_[t, p[:, i], p[:, j], phi, sensor], delimiter=",",
               header="time,p_downstream,p_upstream,pressure_limiter,relative_jump", comments="")
    # Compare only the short interval before the change of outlet alters the operating point.
    release = probes(root / "fine_release")
    delta = release[:, 0] - probes(root / "fine_control")[:len(release), 0]
    print("Outlet release: peak pressure changes at exit and shock",
          abs(delta[:, -1]).max(), abs(delta[:, (X > 2.45) & (X < 2.55)]).max())

    plt = study.use_style()
    fig, axes = plt.subplots(3, 1, figsize=(study.FULL, 6.1))
    for label, names, colour in (("2,132 cells", ("baseline",), "#166998"),
                                 ("6,580 cells", ("fine", "fine_late"), "#b34919")):
        rows = [r for r in results if r["case"] in names]
        axes[0].plot([(r["start"]+r["end"])/2 for r in rows], [r["rms_pct"] for r in rows],
                     "o-", color=colour, mfc="white", label=label)
        a = probes(root / names[-1])[-1200:, 0]
        freq, s = spectrum(a[:, (X > 3) & (X < 3.99)], .05)
        axes[1].plot(freq, 100*np.sqrt(np.mean(abs(s)**2, axis=1))/BACK, color=colour)
    axes[0].set(xlabel=r"Window centre $t$", ylabel=r"Pressure RMS (\%)", ylim=(0, None))
    axes[0].legend(ncol=2)
    axes[1].set(xlabel="Frequency", ylabel=r"Amplitude (\%)", xlim=(0, 5), ylim=(0, None))
    for cell, label, colour in ((i, "Downstream cell", "#b34919"), (j, "Upstream cell", "#166998")):
        axes[2].plot(t, p[:, cell]-p[:, cell].mean(), color=colour, label=label)
    axes[2].set(xlim=(114, 115), xlabel=r"$t$", ylabel=r"$p-\bar p$")
    axes[2].legend(ncol=2, loc="lower center")
    axes[2].set_ylim(-.128, .065)
    study.save(fig, STUDY, "fluctuations.png")


if __name__ == "__main__":
    main()

