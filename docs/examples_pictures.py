"""Pictures of the page *Examples* (docs/img/examples_*.webp), from the runs of the cases/example_* as shipped.

    build/release/fenice.exe --case "Example Bow Shock"      # and the other six, into results/
    python docs/examples_pictures.py                         # all pictures whose run is there
    python docs/examples_pictures.py --only flutter

Needs numpy, scipy, matplotlib and Pillow.
"""
import argparse
import io
import tomllib
from pathlib import Path

import matplotlib
import matplotlib.patches
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageChops
from scipy.ndimage import map_coordinates

import fenice
from fenice import geometry

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "docs" / "img"
BODY, INK = "#b64e40", "#173f50"
matplotlib.rcParams.update({"font.size": 10, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK})


def folder(name):
    return ROOT / "results" / f"example_{name}_amr"


def snapshot(name, t=None):
    """(time, leaves) of the snapshot nearest to t (the last one without t)."""
    s = fenice.read_pvd(folder(name))
    at, path = s[-1] if t is None else min(s, key=lambda q: abs(q[0] - t))
    return at, fenice.read_vtu(path)


def raster(f, values, view, z=None):
    """The leaves' values on pixels of the finest cell size, smooth within each refinement level, inside view = (x0, x1, y0, y1); of an octree: the
    leaves that hold the plane z. Returns the pixels and their size."""
    h = float((f["x1"] - f["x0"]).min())
    ox, oy = f["x0"].min(), f["y0"].min()
    nx, ny = round((f["x1"].max() - ox) / h), round((f["y1"].max() - oy) / h)
    flat, size = np.zeros((ny, nx)), np.zeros((ny, nx), int)
    use = np.ones(len(f["x0"]), bool) if z is None else (f["z0"] <= z) & (f["z1"] > z)
    i, j = np.rint((f["x0"][use] - ox) / h).astype(int), np.rint((f["y0"][use] - oy) / h).astype(int)
    width, v = np.rint((f["x1"] - f["x0"])[use] / h).astype(int), values[use]
    for s in np.unique(width):
        q = width == s
        for a in range(s):
            for b in range(s):
                flat[j[q] + b, i[q] + a], size[j[q] + b, i[q] + a] = v[q], s
    out = flat.copy()
    for s in np.unique(width):
        if s > 1:   # the averages over cells of this size, interpolated between their centres
            mean = flat.reshape(ny // s, s, nx // s, s).mean(axis=(1, 3))
            jj, ii = np.meshgrid((np.arange(ny) + 0.5) / s - 0.5, (np.arange(nx) + 0.5) / s - 0.5, indexing="ij")
            out = np.where(size == s, map_coordinates(mean, [jj, ii], order=3, mode="nearest"), out)
    a, b, c, d = (round((e - o) / h) for e, o in zip(view, (ox, ox, oy, oy)))
    return out[c:d, a:b], h


def schlieren(ax, f, view, hide, strong):
    """Darker where the density changes faster, black at `strong`; `hide` marks the pixels in and beside the body."""
    rho, h = raster(f, f["Density"], view)
    g = np.hypot(*np.gradient(rho, h))
    x, y = np.meshgrid(view[0] + (np.arange(rho.shape[1]) + 0.5) * h, view[2] + (np.arange(rho.shape[0]) + 0.5) * h)
    g[hide(x, y, h)] = 0.0
    ax.imshow(np.exp(-3.0 * g / strong), origin="lower", extent=view, cmap="gray", vmin=0, vmax=1, interpolation="bilinear")


def vorticity(ax, f, view, top=8.0):
    u, h = raster(f, f["Velocity"][:, 0], view)
    v, _ = raster(f, f["Velocity"][:, 1], view)
    w = np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0)
    ax.imshow(np.sign(w) * np.sqrt(np.clip(np.abs(w) - 0.15, 0, None)), origin="lower", extent=view, cmap="RdBu_r", vmin=-np.sqrt(top), vmax=np.sqrt(top), interpolation="bilinear")


def foil(ax, x, y, nose_up):
    """The NACA 0012, unit chord, its quarter chord at (x, y)."""
    t = np.linspace(0, 1, 200) ** 2
    h = 0.6 * (0.2969 * np.sqrt(t) - 0.1260 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
    px, py, c, s = np.r_[t, t[::-1]] - 0.25, np.r_[h, -h[::-1]], np.cos(nose_up), np.sin(nose_up)
    ax.fill(x + px * c + py * s, y - px * s + py * c, facecolor=BODY, edgecolor=INK, linewidth=0.8, zorder=3)


def turbulent_airfoil():
    fig = Figure(figsize=(9.6, 2.9))
    (left, right), view = fig.subplots(1, 2), (2.5, 4.9, 2.4, 3.5)
    _, f = snapshot("turbulent_airfoil")
    speed, _ = raster(f, np.hypot(f["Velocity"][:, 0], f["Velocity"][:, 1]), view)
    eddy, _ = raster(f, f["EddyViscosityRatio"], view)
    for ax, values, colours, top, title in ((left, speed, "viridis", 1.6, "speed / speed of the stream"), (right, eddy, "magma_r", 1500, "eddy viscosity / viscosity")):
        im = ax.imshow(values, origin="lower", extent=view, cmap=colours, vmin=0, vmax=top, interpolation="bilinear")
        foil(ax, 3.0, 3.0, np.radians(10))
        bare(ax, title)
        fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.04, aspect=40)
    return fig


def body_at(d, t, *names):
    return [float(np.interp(t, d["t"], d[k])) for k in names]


def bare(ax, title):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def bow_shock():
    fig = Figure(figsize=(6.4, 4.3))
    ax = fig.subplots()
    view = (1.0, 7.0, 4.0, 8.0)
    t, f = snapshot("bow_shock")
    schlieren(ax, f, view, lambda x, y, h: np.hypot(x - 2.0, y - 6.0) < 0.25 + 2 * h, 12.0)
    ax.add_patch(matplotlib.patches.Circle((2.0, 6.0), 0.25, facecolor=BODY, edgecolor=INK))
    bare(ax, f"density gradient at t = {t:.0f}")
    return fig


def pitching_airfoil():
    fig = Figure(figsize=(9.6, 2.6))
    ibm = tomllib.loads((ROOT / "cases" / "example_pitching_airfoil" / "case.toml").read_text(encoding="utf-8"))["ibm"]
    start, end = ibm["ibm_omega_from"], ibm["ibm_omega_until"]
    for ax, when in zip(fig.subplots(1, 3), (start, end, 19.0)):
        t, f = snapshot("pitching_airfoil", when)
        nose_up = -ibm["ibm_omega"] * (min(max(t, start), end) - start)
        vorticity(ax, f, (2.4, 5.2, 2.2, 4.0))
        foil(ax, 3.0, 3.0, nose_up)
        bare(ax, f"t = {t:.1f}, {np.degrees(nose_up):.0f}°")
    return fig


def flutter():
    fig = Figure(figsize=(9.6, 3.0))
    d = fenice.read_monitor(folder("flutter"))
    left, right = fig.subplots(1, 2, width_ratios=(1.35, 1.0))
    left.plot(d["t"], -np.degrees(d["body_angle"]), color=BODY, label="pitch [degrees, nose up]")
    left.plot(d["t"], 100 * d["body_y"], color="#1b5361", ls="--", label="plunge [% of the chord]")
    left.set_xlabel("time [chords travelled]")
    left.legend(frameon=False, fontsize=9, loc="upper left")
    left.grid(alpha=0.25)
    t, f = snapshot("flutter")
    y, a = body_at(d, t, "body_y", "body_angle")
    vorticity(right, f, (2.2, 6.8, 1.4, 4.6))
    foil(right, 3.0 + body_at(d, t, "body_x")[0], 3.0 + y, -a)
    bare(right, f"vorticity at t = {t:.0f}")
    return fig


def flutter_motion():
    """The animation of the flutter section of the page *Pitching airfoil*: the wake, and pitch and plunge up to the same time."""
    d = fenice.read_monitor(folder("flutter"))
    frames = []
    for t, path in fenice.read_pvd(folder("flutter")):
        if t < 12:   # (the motion is too small to see before)
            continue
        fig = Figure(figsize=(9.6, 3.3))
        FigureCanvasAgg(fig)
        left, right = fig.add_axes([0.01, 0.03, 0.55, 0.88]), fig.add_axes([0.635, 0.17, 0.35, 0.74])
        x, y, a = body_at(d, t, "body_x", "body_y", "body_angle")
        vorticity(left, fenice.read_vtu(path), (2.0, 7.0, 1.6, 4.4))
        foil(left, 3.0 + x, 3.0 + y, -a)
        bare(left, f"vorticity, t = {t:.1f}")
        left.set(xlim=(2.0, 7.0), ylim=(1.6, 4.4))
        for values, colour, style, label in ((-np.degrees(d["body_angle"]), BODY, "-", "pitch [degrees, nose up]"), (100 * d["body_y"], "#1b5361", "--", "plunge [% of the chord]")):
            right.plot(d["t"], values, color=colour, ls=style, alpha=0.2)
            right.plot(d["t"][d["t"] <= t], values[d["t"] <= t], color=colour, ls=style, label=label)
        right.set(xlim=(0, d["t"][-1]), ylim=(-65, 85), xlabel="time [chords travelled]")
        right.legend(frameon=False, fontsize=9, loc="upper left")
        right.grid(alpha=0.25)
        fig.set_dpi(110)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    path = IMG / "airfoil_pitch_flutter_motion.webp"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[70] * (len(frames) - 1) + [1200], loop=0, quality=82, method=4)
    print(f"docs/img/{path.name}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def shock_free_cylinder():
    name = "shock_on_a_free_cylinder"
    fig = Figure(figsize=(9.6, 3.0))
    d = fenice.read_monitor(folder(name))
    for ax, when in zip(fig.subplots(1, 3), (1.2, 3.0, 8.0)):
        t, f = snapshot(name, when)
        x = 4.0 + body_at(d, t, "body_x")[0]
        schlieren(ax, f, (2.5, 8.5, 1.0, 7.0), lambda a, b, h: np.hypot(a - x, b - 4.0) < 0.5 + 2 * h, 6.0)
        ax.add_patch(matplotlib.patches.Circle((x, 4.0), 0.5, facecolor=BODY, edgecolor=INK))
        ax.axvline(4.0, color="#1b5361", lw=0.8, ls=":")
        bare(ax, f"t = {t:.1f}, moved by {x - 4.0:.2f} diameters")
    return fig


def shaded(ax, triangles, light=(-0.4, -0.7, 0.6), alpha=1.0, edges=False):
    n = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    s = 0.55 + 0.45 * np.clip(n @ (np.array(light) / np.linalg.norm(light)), 0, 1)
    colour = np.c_[s[:, None] * matplotlib.colors.to_rgb(BODY), np.full(len(s), alpha)]
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=colour, edgecolors=INK if edges else colour, linewidths=0.3))


def stl_wind_tunnel():
    fig = Figure(figsize=(9.6, 3.4))
    left = fig.add_axes([0.0, 0.0, 0.46, 0.96], projection="3d")
    model = geometry.load_stl(ROOT / "cases" / "example_stl_wind_tunnel" / "model.stl")
    shaded(left, model)
    left.set(xlim=(0, 115), ylim=(-57, 57), zlim=(-57, 57))
    left.set_title("model.stl", fontsize=10, y=0.95)
    left.set_box_aspect((1, 1, 1), zoom=1.15)
    left.view_init(18, -125)
    left.set_axis_off()
    right = fig.add_axes([0.49, 0.06, 0.42, 0.84])
    _, f = snapshot("stl_wind_tunnel")
    view = (0.1, 0.5, 0.05, 0.35)
    mach, _ = raster(f, f["Mach"], view, z=0.2)
    im = right.imshow(mach, origin="lower", extent=view, cmap="viridis", vmin=0, vmax=2.6, interpolation="bilinear")
    p = 0.001 * model.reshape(-1, 3)
    x = np.unique(np.round(p[:, 0], 7))
    r = np.array([np.hypot(p[np.abs(p[:, 0] - v) < 1e-6, 1], p[np.abs(p[:, 0] - v) < 1e-6, 2]).max() for v in x])
    right.fill(np.r_[x, x[::-1]] + 0.15, np.r_[r, -r[::-1]] + 0.2, facecolor=BODY, edgecolor=INK)
    bare(right, "Mach number in the middle plane")
    fig.colorbar(im, cax=fig.add_axes([0.925, 0.12, 0.014, 0.72]))
    return fig


def tumbling_body():
    fig = Figure(figsize=(9.6, 3.3))
    ax = fig.add_axes([-0.1, -0.35, 1.2, 1.7], projection="3d")
    d = fenice.read_monitor(folder("tumbling_body"))
    plate = geometry.load_stl(ROOT / "cases" / "example_tumbling_body" / "plate.stl")
    x = 2.0 + d["body_x"]
    for k, at in enumerate(np.linspace(x[0], x[-1], 7)):   # evenly spaced along the way
        i = int(np.argmin(np.abs(x - at)))
        w, a, b, c = (float(d[f"body_q{q}"][i]) for q in range(4))
        turn = np.array([[1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)], [2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)],
                         [2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)]])
        where = np.array([x[i], 2.0 + d["body_y"][i], 2.0 + d["body_z"][i]])
        shaded(ax, plate @ turn.T + where, edges=True)
        ax.text(where[0], where[1], where[2] + 0.75, f"t = {d['t'][i]:.1f}", ha="center", fontsize=9)
    ax.plot(x, 2.0 + d["body_y"], 2.0 + d["body_z"], color=INK, lw=0.8, ls=":")
    ax.set(xlim=(x.min() - 0.6, x.max() + 0.6), ylim=(1.2, 2.8), zlim=(1.2, 2.8))
    ax.set_box_aspect((x.max() - x.min() + 1.2, 1.6, 1.6), zoom=1.0)
    ax.view_init(20, -75)
    ax.set_axis_off()
    return fig


PICTURES = {"bow_shock": bow_shock, "pitching_airfoil": pitching_airfoil, "flutter": flutter, "shock_free_cylinder": shock_free_cylinder,
            "stl_wind_tunnel": stl_wind_tunnel, "tumbling_body": tumbling_body, "turbulent_airfoil": turbulent_airfoil}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default="", help="part of the name of a picture")
    args = ap.parse_args()
    if args.only in "flutter_motion" and (folder("flutter")).exists():
        flutter_motion()
    for name, draw in PICTURES.items():
        if args.only not in name:
            continue
        try:
            fig = draw()
        except (FileNotFoundError, StopIteration):
            print(f"{name}: no run in results/ yet")
            continue
        if name not in ("stl_wind_tunnel", "tumbling_body"):   # (these two place their axes themselves)
            fig.set_layout_engine("tight")
        png = io.BytesIO()
        fig.savefig(png, dpi=170, facecolor="white")
        picture = Image.open(png).convert("RGB")
        x0, y0, x1, y1 = ImageChops.difference(picture, Image.new("RGB", picture.size, "white")).getbbox()   # without the empty border
        picture.crop((max(x0 - 12, 0), max(y0 - 12, 0), min(x1 + 12, picture.width), min(y1 + 12, picture.height))).save(IMG / f"examples_{name}.webp", quality=88)
        print(f"docs/img/examples_{name}.webp")


if __name__ == "__main__":
    main()
