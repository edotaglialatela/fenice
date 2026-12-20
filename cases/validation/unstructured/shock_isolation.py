"""Controlled nozzle topology and stationary normal-shock tests on file meshes.

Split A uses the lower left to upper right diagonal. Split B uses the other
diagonal on the same vertices. Track the section pressure crossing p=0.41
in the nozzle and the jump midpoint in the duct. Statistics use the final
20 time units in the nozzle and the final 10 in the duct. A moving shock
contributes to the fixed-station RMS. The duct has transmissive ends, so
the initial shock location is free to drift.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv

import numpy as np
from fenice import read_vtu, study
from fenice.msh import rectangle
from cd_nozzle import height, BACK

STUDY = "unstructured/shock_isolation"
BASE = Path(__file__).resolve().parents[2] / "cd_nozzle" / "case.toml"
LAYOUTS = ("quad", "split", "reverse")
DT = .05


def prepare(kind, layout):
    nozzle = kind == "nozzle"
    root = study.study_dir(STUDY) / (kind + "_" + layout)
    root.mkdir(exist_ok=True, parents=True)
    mesh = root / "grid.msh"
    nx, ny = (120, 20) if nozzle else (80, 20)

    if kind in ("exact", "seeded", "seeded_low", "exact_low", "seeded_half"):
        nx, ny = 64, 16

    def mapping(x, y):
        if nozzle:
            x = 6*x-2
            return x, float(height(x))*y
        shift = .18*np.sin(2*np.pi*y)*np.sin(np.pi*x) if kind == "skew" else 0.
        return 4*x+shift, y

    rectangle(mesh, nx, ny, mapping=mapping, triangles=layout != "quad")
    text = mesh.read_bytes()
    if layout == "reverse":
        # Reflect the diagonal within each logical quadrangle, preserving orientation.
        lines = text.splitlines(keepends=True)
        for k in range(len(lines)-2*nx*ny-1, len(lines)-1, 2):
            tag, a, b, e = map(int, lines[k].split())
            h = e-2
            lines[k] = f"{tag} {a} {b} {h}\r\n".encode()
            lines[k+1] = f"{tag+1} {b} {e} {h}\r\n".encode()
        text = b"".join(lines)
    for old, new in zip(("left", "right", "bottom", "top"), ("INLET", "OUTLET", "AXIS", "WALL")):
        text = text.replace(f'"{old}"'.encode(), f'"{new}"'.encode())
    mesh.write_bytes(text)
    case = BASE.read_text().replace("cd_nozzle.msh", "grid.msh")
    if not nozzle:
        # Mach 2 normal shock at x=2. Uniform states have identical Euler fluxes.
        case = case.split("[initial]")[0].replace('bc = "total_inlet"', 'bc = "transmissive"')
        case = case.replace('bc = "outlet"', 'bc = "transmissive"').replace("Lx = 6.0", "Lx = 4.0")
        case = case.replace("Ly = 1.2", "Ly = 1.0") + """[initial]
state = {rho = 2.6666666666666665, u = 0.75, v = 0.0, p = 3.2142857142857144}

[[initial.region]]
shape = "halfspace"
point = [2.0, 0.0]
normal = [-1.0, 0.0]
state = {rho = 1.0, u = 2.0, p = 0.7142857142857143}
"""
    if kind.startswith("seeded"):
        # A tiny alternating streamwise disturbance in the last upstream column.
        case = case.replace("u = 2.0,", 'u = "2+1e-10*sin(16*pi*y)*exp(-10000*(x-1.96875)^2)",')
    path = root / "case.toml"
    path.write_bytes(case.replace("\n", "\r\n").encode())
    return path


def simulate(pair):
    kind, layout = pair
    path = prepare(kind, layout)
    reconstruction = "none" if kind.endswith("_low") else "muscl"
    cfl = .225 if kind == "seeded_half" else .45
    return study.run_cached(STUDY, path.parent.name, str(path.resolve()), f"reconstruction={reconstruction}",
                            "shock_blend=0.1", f"cfl={cfl}",
                            "time_scheme=ssprk2", f"t_end={120 if kind == 'nozzle' else 20}",
                            f"write_interval_time={DT}", threads=1)


def simulations():
    pairs = [(kind, layout) for kind in ("nozzle", "aligned", "skew") for layout in LAYOUTS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        return list(pool.map(simulate, pairs))





def analyze(folder):
    kind, layout = folder.name.rsplit("_", 1)
    nozzle = kind == "nozzle"
    end = 120 if nozzle else 20
    count = round(end/DT)
    files = sorted(folder.glob("*/*.vtu"), key=lambda f: int(f.stem.split("_")[-1]))
    if len(files) == count+2 and int(files[-1].stem.split("_")[-1])-int(files[-2].stem.split("_")[-1]) == 1:
        files.pop()
    assert len(files) == count+1
    data = read_vtu(files[0])
    vertices = data["points"][data["connectivity"].reshape(-1, 4 if layout == "quad" else 3), :2]
    xy = vertices.mean(1)
    if not nozzle:
        np.testing.assert_allclose(data["Pressure"], np.where(xy[:, 0] < 2, 1/1.4, 4.5/1.4), rtol=1e-6)
    x = np.arange(1.005, 3.999, .01)
    cells, weights = [], []
    a, b = vertices.transpose(2, 0, 1)
    for station in x:
        i, j = np.nonzero((a <= station) != (np.roll(a, -1, axis=1) <= station))
        k = (j+1) % a.shape[1]
        y = b[i, j]+(station-a[i, j])*(b[i, k]-b[i, j])/(a[i, k]-a[i, j])
        widths = np.abs(np.diff(y.reshape(-1, 2), axis=1)).ravel()
        cells.append(i[::2])
        weights.append(widths/widths.sum())
    offsets = np.cumsum([0]+[len(c) for c in cells[:-1]])
    ids, dy = np.concatenate(cells), np.concatenate(weights)
    def section(p):
        return np.add.reduceat(p[ids]*dy, offsets)

    steps = 400 if nozzle else 200
    p = np.array([read_vtu(f)["Pressure"] for f in files[-steps:]])
    profiles = np.stack([section(row) for row in p])
    # Separate whole-front motion from fluctuations measured at a fixed point.
    window = (x > (1.7 if nozzle else 1.2)) & (x < (3.4 if nozzle else 3.))
    level = .41 if nozzle else (1 + 4.5)/2/1.4
    def locate(profile):
        z, r = x[window], profile[window]
        hits = np.where((r[:-1] < level) & (r[1:] >= level))[0]
        if not len(hits):
            return np.nan
        j = hits[np.argmax(np.diff(r)[hits])]
        return np.interp(level, r[j:j+2], z[j:j+2])
    location = np.array([locate(row) for row in profiles])
    ref = BACK if nozzle else 4.5/1.4
    idx = np.argmax(p.std(0))
    downstream = profiles[:, x > 3.]
    amp = np.abs(np.fft.rfft((downstream-downstream.mean(0))*np.hanning(steps)[:, None], axis=0))
    power = np.linalg.norm(amp[1:], axis=1)
    freq = np.fft.rfftfreq(steps, DT)[1+power.argmax()] if power.max() > 0 else np.nan
    avg = profiles.mean(0)
    if not np.all(np.isfinite(location)):
        raise ValueError(f"{folder}: shock left the measurement window")
    row = dict(kind=kind, layout=layout, cells=len(xy), shock=location.mean(), shock_std=location.std(),
               peak_cell_pct=100*p.std(0)[idx]/ref, peak_x=xy[idx, 0],
               downstream_pct=100*np.sqrt(downstream.var(0).mean())/ref, frequency=freq,
               inlet=avg[0], outlet=avg[-1])
    print(folder.name, *(f"{v:.6g}" for v in list(row.values())[2:]), flush=True)
    return row, end + np.arange(1-steps, 1)*DT, location, x, profiles.std(0)/ref*100


def controls():
    return [simulate((kind,"quad")) for kind in ("exact","seeded","seeded_half","seeded_low","exact_low")]


LIMITERS = {"minmod": "Minmod", "vanleer": "Van Leer", "mc": "MC", "none": "Van Leer"}
END = 8


def matched():
    from fenice import read_vtr
    signals = {}
    for kind in ("exact", "seeded"):
        path = prepare(kind, "quad")
        cart = path.with_name("cart.toml")
        text = path.read_text().replace('mesh_file = "grid.msh"', "nx = 64\nny = 16")
        text = text.split("[boundaries]")[0] + """[boundaries]
bc_xmin = "transmissive"
bc_xmax = "transmissive"
bc_ymin = "wall"
bc_ymax = "wall"
[numerics]
""" + text.split("[numerics]")[1]
        cart.write_bytes(text.replace("\n", "\r\n").encode())
        for mesh, case in (("Cartesian", cart), ("Mapped", path)):
            # The same limiter on both meshes: the file mesh reduces to the Cartesian slopes in 1-D.
            for mode, limiter in LIMITERS.items():
                name = f"{kind}_{mesh}_{mode}"
                d = study.run_cached(STUDY, f"{name}_t{END}", str(case.resolve()),
                                     f"reconstruction={'none' if mode == 'none' else 'muscl'}",
                                     f"muscl_limiter={limiter}", "shock_blend=0.1", "time_scheme=ssprk2",
                                     "dt_max=0.004", f"t_end={END}", f"write_interval_time={END/100}", threads=1)
                cartesian = mesh == "Cartesian"
                files = sorted(d.glob("*/*.vtr" if cartesian else "*/*.vtu"),
                               key=lambda f: int(f.stem.split("_")[-1]))
                read = read_vtr if cartesian else read_vtu
                signals[name] = np.array([np.max(abs(read(f)["Velocity"][..., 1])) for f in files[:101]])
                print(name, len(files), signals[name][[1, 25, 50, 100]],flush=True)
    return signals


def sensor_controls():
    path = prepare("seeded", "quad")
    for threshold in ("0.1", "0.01", "0.001", "1e-8", "1e-13"):
        folder = study.run_cached(STUDY, f"threshold_{threshold}_t{END}", str(path.resolve()),
                                  "reconstruction=muscl", "muscl_limiter=MC", "time_scheme=ssprk2",
                                  f"shock_blend={threshold}", "dt_max=0.004", f"t_end={END}",
                                  f"write_interval_time={END/100}", threads=1)
        files = sorted(folder.glob("*/*.vtu"), key=lambda f: int(f.stem.split("_")[-1]))
        v = np.array([np.max(abs(read_vtu(f)["Velocity"][:, 1])) for f in files[:101]])
        print("Threshold", threshold, v[[25, 50, 100]])
        yield threshold, v




def main():
    results = [analyze(folder) for folder in simulations()+controls()]
    root = study.study_dir(STUDY)
    with (root / "topology.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=results[0][0].keys())
        writer.writeheader()
        writer.writerows(r[0] for r in results)
    signals = matched()
    signals.update({"blend_"+key: val for key, val in sensor_controls()})
    t = np.arange(101)*END/100
    np.savetxt(root / "transverse.csv", np.column_stack([t, *signals.values()]),
               header="time,"+",".join(signals), comments="", delimiter=",")
    plt = study.use_style()
    fig, axes = plt.subplots(3, 1, figsize=(study.FULL, 6.1))
    for k, (title, ax) in enumerate(zip(("Nozzle", "Straight channel, aligned faces",
                                        "Straight channel, skewed faces"), axes)):
        for (row, times, location, _, _), label, colour in zip(
                results[3*k:3*k+3], ("Quadrangles", "Split A", "Split B"),
                ("#166998", "#b34919", "#268264")):
            ax.plot(times, location, label=label, color=colour)
        ax.set(title=title, ylabel=r"$x_s$", xlabel=r"$t$")
        ax.ticklabel_format(useOffset=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3, frameon=False)
    study.save(fig, STUDY, "topology.png")

    fig, axes = plt.subplots(1, 2, figsize=(study.FULL, 3.2), sharey=True)
    for ax, kind, title in zip(axes, ("exact", "seeded"), ("Unperturbed", r"Alternating $10^{-10}$ perturbation")):
        for mode, method, colour in (("minmod", "Minmod", "#268264"), ("vanleer", "Van Leer", "#166998"),
                                     ("mc", "MC", "#b34919"), ("none", "first order", "#777777")):
            for mesh, line, label in (("Mapped", "-", "file mesh"), ("Cartesian", "--", "Cartesian")):
                values = signals[f"{kind}_{mesh}_{mode}"]
                ax.semilogy(t, np.where(values > 0, values, np.nan), line,
                            label=f"{method}, {label}", color=colour)
        ax.set(title=title, xlabel=r"$t$", xlim=(0, END), ylim=(1e-18, 1))
    axes[0].set_ylabel(r"$\max |v|$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    study.save(fig, STUDY, "growth.png")


if __name__ == "__main__":
    main()

