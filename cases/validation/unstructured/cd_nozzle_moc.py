"""Compare the supersonic core of the planar nozzle with the method of characteristics.

The march (fenice.moc) starts on Sauer's transonic line at x = 0.25 and stops at the quasi-1D shock. It reads the
last snapshot of each run of cd_nozzle_convergence.py (run that first) and compares the Mach number in the cells
between x = 0.4 and 0.3 before the shock.
    python cd_nozzle_moc.py [--docs]
"""
import argparse
import csv

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation

from cd_nozzle import P0, T0, colormaps, height, invert, mach_norm, shock_location
from cd_nozzle_convergence import ORDERS, SCALES, STUDY as RUNS
from fenice import moc, read_vtu, study

STUDY = "unstructured/cd_nozzle_moc"
GAMMA = 1.4
RADIUS = 1 / (.3 * (np.pi / 4) ** 2)   # wall radius of curvature downstream of the throat
X0, LINE = .25, 81


def slope(x):
    return .3 * np.pi / 4 * np.sin(np.pi * x / 4)


def mass_flux(y, theta, mach):
    """Mass flow through a vertical line of isentropic states (reservoir P0, T0)."""
    t = 1 + (GAMMA - 1) / 2 * mach * mach
    rho = P0 / T0 * t ** (-1 / (GAMMA - 1))
    return np.trapezoid(rho * mach * np.sqrt(GAMMA * T0 / t) * np.cos(theta), y)


def characteristics(xs):
    line = moc.sauer_line(X0, .5, RADIUS, LINE, top=float(height(X0)))
    field = moc.march(line, height, slope, xs)
    x, y, theta, mach = field["points"]
    tri = Triangulation(x, y)
    return line, field, LinearTriInterpolator(tri, mach), LinearTriInterpolator(tri, theta)


def snapshot(order, scale):
    folder = study.study_dir(RUNS) / f"{order}_{scale}"
    files = sorted(folder.glob("*/*.vtu"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        raise SystemExit(f"no snapshots in {folder}: run cd_nozzle_convergence.py first")
    data = read_vtu(files[-1])
    points = data["points"][:, :2]
    cells = data["connectivity"].reshape(-1, 3)
    corner = points[cells]
    e1, e2 = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    area = .5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    edges = np.sort(np.stack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]], axis=1), axis=2).reshape(-1, 2)
    _, index, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    boundary = (count[index.ravel()] == 1).reshape(-1, 3)   # edges of one triangle only
    ends = points[edges].reshape(-1, 3, 2, 2)
    axis_edge = boundary & np.all(np.abs(ends[..., 1]) < 1e-9, axis=2)
    side = np.all(np.abs(ends[..., 0] + 2) < 1e-9, axis=2) | np.all(np.abs(ends[..., 0] - 4) < 1e-9, axis=2)
    on_axis, on_wall = axis_edge.any(axis=1), (boundary & ~axis_edge & ~side).any(axis=1)
    return corner.mean(axis=1), area, data["Mach"], on_axis, on_wall


def net(xs, n=9):
    """Segments of the C+ and C- characteristics of a march from n start points, cut at xs."""
    rows = moc.march(moc.sauer_line(X0, .5, RADIUS, n, top=float(height(X0))), height, slope, xs)["rows"]
    pieces = []
    for a, b in zip(rows[:-1], rows[1:]):
        lower, upper = (np.c_[a], np.c_[b]) if len(a[0]) > len(b[0]) else (np.c_[b], np.c_[a])
        start, end = (lower, upper) if len(a[0]) > len(b[0]) else (upper, lower)
        k = np.arange(len(upper))   # upper = the shorter row; lower point k and k + 1 meet it at k
        if start is lower:   # full row -> interior row
            pieces += [np.stack([start[k], end[k]], 1), np.stack([start[k + 1], end[k]], 1)]
        else:                 # interior row -> full row
            pieces += [np.stack([start[k], end[k + 1]], 1), np.stack([start[k], end[k]], 1)]
    segments = np.concatenate(pieces)
    return segments[segments[:, :, 0].max(axis=1) < xs]


def contours(plt, xs, mach_at, field, docs):
    """2-D Mach field with its iso-Mach lines and the characteristics' ones; the characteristic net."""
    from matplotlib.collections import LineCollection
    folder = study.study_dir(RUNS) / f"MUSCL_{SCALES[0]}"
    data = read_vtu(sorted(folder.glob("*/*.vtu"), key=lambda p: int(p.stem.split("_")[-1]))[-1])
    points, cells = data["points"][:, :2], data["connectivity"].reshape(-1, 3)
    corner = points[cells]
    area = .5 * np.abs((corner[:, 1, 0] - corner[:, 0, 0]) * (corner[:, 2, 1] - corner[:, 0, 1])
                       - (corner[:, 1, 1] - corner[:, 0, 1]) * (corner[:, 2, 0] - corner[:, 0, 0]))
    nodes, weight = np.zeros(len(points)), np.zeros(len(points))
    for k in range(3):   # node values: area-weighted mean of the cells around each node
        np.add.at(nodes, cells[:, k], area * data["Mach"])
        np.add.at(weight, cells[:, k], area)
    mesh = Triangulation(*points.T, cells)
    x, y, _, mach = field["points"]
    chars = Triangulation(x, y)
    centre = np.c_[x[chars.triangles].mean(axis=1), y[chars.triangles].mean(axis=1)]
    chars.set_mask(centre[:, 1] > height(centre[:, 0]))
    lines = Triangulation(*points.T, cells)
    lines.set_mask(corner[:, :, 0].mean(axis=1) > xs - .15)
    levels = np.arange(1.1, 2.05, .1)
    cmap, _ = colormaps()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(study.FULL, 4.3), layout="constrained", sharex=True)
    shown = top.tripcolor(mesh, facecolors=data["Mach"], cmap=cmap, norm=mach_norm(), rasterized=True)
    a = top.tricontour(lines, nodes / weight, levels, colors="k", linewidths=.8)
    from matplotlib import patheffects
    from matplotlib.patches import Rectangle
    outline = [patheffects.withStroke(linewidth=2.2, foreground=".15")]
    b = top.tricontour(chars, mach, levels, colors="w", linewidths=1.1, linestyles="dashed")
    b.set_path_effects(outline)
    top.clabel(a, levels[::2], fontsize=7, fmt="%.1f")
    top.plot([], [], color="k", lw=.8, label="2-D, MUSCL")
    top.plot([], [], color="w", lw=1.1, ls="--", path_effects=outline, label="Characteristics")
    top.legend(loc="upper left", fontsize=8, framealpha=1)
    top.set_title(r"Iso-Mach lines, $M = 1.1$ to $2.0$")
    core = Rectangle((X0, 0), xs - .05 - X0, 1, transform=bottom.transData)   # clean end before the shock
    bottom.tripcolor(chars, mach, cmap=cmap, norm=mach_norm(), shading="gouraud", rasterized=True).set_clip_path(core)
    bottom.add_collection(LineCollection(net(xs), colors="k", linewidths=.4, alpha=.55)).set_clip_path(core)
    b.set_clip_path(Rectangle((X0, 0), xs - .05 - X0, 1, transform=top.transData))
    bottom.set_title(r"Characteristic net from 9 points on the start line at $x = %.2f$" % X0)
    q = np.linspace(-.2, 2.8, 300)
    for ax in (top, bottom):
        ax.plot(q, height(q), color="k", lw=.8)
        ax.set(aspect="equal", xlim=(-.2, 2.8), ylim=(0, 1.), ylabel=r"$y$")
        ax.axvline(xs, color=".3", lw=.8, ls=":")
    bottom.set_xlabel(r"$x$")
    fig.colorbar(shown, ax=(top, bottom), label=r"$M$", shrink=.8)
    study.save(fig, STUDY, "cd_nozzle_moc_field.png", docs=docs)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", action="store_true", help="also copy the figure into docs/img/")
    args = parser.parse_args()
    xs = shock_location()
    line, field, mach_at, theta_at = characteristics(xs)
    flows = [mass_flux(line[1], line[2], line[3])]
    for x in (1., 2.):
        y = np.linspace(0, float(height(x)) * (1 - 1e-9), 801)
        flows.append(mass_flux(y, np.asarray(theta_at(np.full_like(y, x), y)), np.asarray(mach_at(np.full_like(y, x), y))))
    print(f"Mass flow: start line {flows[0]:.5f}, MOC at x = 1 and 2: {flows[1]:.5f} {flows[2]:.5f}")
    print(f"Start line: wall angle {np.arctan(slope(X0)):.5f}, line angle at the wall {line[2][-1]:.5f}")

    rows = []
    for order in ORDERS:
        for scale in SCALES:
            centre, area, mach, *_ = snapshot(order, scale)
            core = (centre[:, 0] > .4) & (centre[:, 0] < xs - .3)
            reference = np.asarray(mach_at(*centre[core].T))
            diff = mach[core] - reference
            w = area[core] / area[core].sum()
            rows.append(dict(order=order, scale=scale, cells=len(area), l1=float(w @ np.abs(diff)),
                             mean=float(w @ diff), max=float(np.abs(diff).max())))
            print(f"{order:5s} {len(area):5d} cells: L1 {rows[-1]['l1']:.2e}, mean {rows[-1]['mean']:+.2e}, "
                  f"max {rows[-1]['max']:.2e}")
    with (study.study_dir(STUDY) / "summary.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (study.study_dir(STUDY) / "mass_flow.csv").open("w", newline="") as out:
        out.write("start_line,moc_x1,moc_x2\n" + ",".join(f"{f:.6f}" for f in flows) + "\n")

    plt = study.use_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(study.FULL, 2.9), layout="constrained",
                                      gridspec_kw={"width_ratios": (1.6, 1)})
    xa, ma = field["axis"]
    xw, mw = field["wall"]
    q = np.linspace(X0, xs, 200)
    left.plot(q, invert(height(q) / .5, True), color=".2", ls="--", label="Quasi-1D")
    left.plot(xa[xa <= xs], ma[xa <= xs], color="#166998", label="MOC, axis")
    left.plot(xw[xw <= xs], mw[xw <= xs], color="#b34919", label="MOC, wall")
    centre, _, mach, on_axis, on_wall = snapshot("MUSCL", SCALES[0])
    for cells, color in ((on_axis, "#166998"), (on_wall, "#b34919")):
        keep = cells & (centre[:, 0] > X0) & (centre[:, 0] < xs - .3)
        order = np.argsort(centre[keep, 0])
        left.plot(centre[keep, 0][order], mach[keep][order], ls="none", marker="o", ms=3, mfc="white",
                  color=color, markevery=max(1, keep.sum() // 25))
    left.plot([], [], ls="none", marker="o", ms=3, mfc="white", color=".3", label="2-D cells next to it")
    left.set(xlabel=r"$x$", ylabel=r"$M$", xlim=(0, xs))
    left.legend(fontsize=8, loc="lower right")
    for order, color, marker in (("First", "#166998", "o"), ("MUSCL", "#b34919", "s")):
        part = sorted((r for r in rows if r["order"] == order), key=lambda r: r["cells"])
        cells = [r["cells"] for r in part]
        right.plot(cells, [r["l1"] for r in part], color=color, marker=marker, ms=4, mfc="white",
                   label="First order" if order == "First" else "MUSCL + SSP-RK2")
    right.set(xscale="log", xlabel="Half-domain cells (thousands)", ylabel=r"$\|M_{2D} - M_{MOC}\|_1$", ylim=(0, None))
    right.set_xticks(cells, [f"{n/1000:.{int(n < 1e4)}f}" for n in cells])
    right.minorticks_off()
    right.legend(fontsize=8)
    study.save(fig, STUDY, "cd_nozzle_moc.png", docs=args.docs)
    plt.close(fig)
    contours(plt, xs, mach_at, field, args.docs)


if __name__ == "__main__":
    main()
