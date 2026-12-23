"""Cover pictures of the gallery tiles and the animated flow of the landing page (docs/img/covers/).

    python docs/covers.py run               # simulations into results/covers/ (the low-Mach cavity and the turbulence box are long: --only skips them)
    python docs/covers.py render            # pictures from those results
    python docs/covers.py run --only sod    # one or more of the names in RUNS

Every cover is a field computed by Fenice with the shipped case (some on another mesh or to another time), drawn without axes
in one of a few colour maps (MAPS); the landing page and a few covers recolour animations of docs/img. They are illustrations: the figures that carry the numbers are on the case pages.
Needs numpy, scipy, matplotlib and Pillow.
"""
import argparse
import sys
import time
import tomllib
from pathlib import Path

import matplotlib
import matplotlib.patches
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from PIL import Image
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, gaussian_filter, map_coordinates, zoom
from scipy.spatial import cKDTree

import fenice

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
OUT = ROOT / "results" / "covers"
IMG = DOCS / "img" / "covers"
sys.path.insert(0, str(ROOT / "cases" / "validation" / "verification"))

SIZE = (1280, 800)   # covers, 16:10
HERO = (1200, 600)   # landing page, the 4 x 2 domain of the cylinder

BODY, RIM = "#b64e40", "#f6f6ef"   # a solid body: the terracotta of the site, with a cream outline
TEAL = LinearSegmentedColormap.from_list("teal", ["#04121a", "#08293a", "#0f4a5e", "#1f7485", "#4ba3ad", "#93cfd0", "#e6f6f2"], 1024)
EMBER = LinearSegmentedColormap.from_list("ember", ["#07090f", "#1b1830", "#45203f", "#7d2c42", "#b64e40", "#e08a4a", "#f6c97a", "#fff6dd"], 1024)
GRAY, VIRIDIS, MAGMA, SPECTRAL, SIGNED = (matplotlib.colormaps[n] for n in ("gray", "viridis", "magma", "Spectral_r", "coolwarm"))
# the colour map of each cover: neighbours in the gallery differ, the schlieren pictures are gray
MAPS = {
    "sod": SPECTRAL, "shu-osher": EMBER, "blast-waves": MAGMA, "implosions": TEAL, "riemann-2d": SPECTRAL, "kelvin-helmholtz": EMBER,
    "taylor-green": SIGNED, "isentropic-vortex": TEAL, "poiseuille": SPECTRAL, "cavity": TEAL, "compressible-hit": SPECTRAL, "taylor-green-3d": TEAL,
    "cylinder": TEAL, "cylinder-supersonic": GRAY.reversed(), "airfoil": VIRIDIS, "airfoil-pitch": EMBER, "sphere": MAGMA, "logo": GRAY,
    "cd-nozzle": VIRIDIS, "manufactured-solution": SIGNED,
}

MUSCL = ("reconstruction=muscl", "muscl_limiter=MC", "time_scheme=SSP Runge-Kutta 2")
WENO = ("reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3")


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------

def solve(name, case, *sets):
    t0 = time.time()
    fenice.run(case, *sets, out_root=OUT / name, threads=ARGS.threads)
    print(f"{name}: {time.time() - t0:.0f} s", flush=True)


def write_case(name, text):
    folder = OUT / "cases" / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "case.toml").write_text(text, encoding="utf-8")
    return folder


def run_riemann():
    import riemann_2d
    solve("riemann-2d", write_case("riemann", riemann_2d.config_case(3)), "nx=1000", "ny=1000", *MUSCL)


RUNS = {
    "sod": lambda: solve("sod", "Sod Shock Tube", "nx=800", "ny=4", "Ly=0.005", *MUSCL, "write_interval_time=0.0005"),
    "shu-osher": lambda: solve("shu-osher", "Shu-Osher Test", "nx=1600", "ny=2", *WENO, "write_interval_time=0.0045"),
    "blast-waves": lambda: solve("blast-waves", "Woodward-Colella Blast Waves", "nx=1000", "write_interval_time=0.0001"),
    "implosions": lambda: solve("implosions", "Noh Implosion", "nx=800", "ny=800"),
    "riemann-2d": run_riemann,
    "kelvin-helmholtz": lambda: solve("kelvin-helmholtz", "Kelvin-Helmholtz", "nx=240", "ny=272", "t_end=260", *WENO, "write_interval_time=10"),
    "taylor-green": lambda: solve("taylor-green", "Taylor-Green Vortex", "nx=256", "ny=256", "t_end=1"),
    "isentropic-vortex": lambda: solve("isentropic-vortex", "Isentropic Vortex", "nx=320", "ny=320"),
    "poiseuille": lambda: solve("poiseuille", "Poiseuille Flow", "nx=120", "ny=40", "t_end=20"),
    "cavity": lambda: solve("cavity", "Lid Driven Cavity", "nx=64", "ny=64", *MUSCL, "riemann_solver=HLLC", "t_end=40"),
    "compressible-hit": lambda: solve("compressible-hit", "LES Compressible HIT", "nx=128", "ny=128", "nz=128"),
    "cylinder-supersonic": lambda: solve("cylinder-supersonic", "IBM Supersonic Flow over Cylinder", "t_end=5"),
    "airfoil": lambda: solve("airfoil", "IBM Airfoil AMR", "t_end=5"),
    "airfoil-pitch": lambda: solve("airfoil-pitch", "IBM Airfoil Pitch", "nx=288", "ny=144", "ibm_omega_from=4", "ibm_omega_until=5.5", "t_end=12"),
    "taylor-green-3d": lambda: solve("taylor-green-3d", "Taylor-Green Vortex 3D", "nx=64", "ny=64", "nz=64", *WENO, "t_end=10"),
    "manufactured-solution": lambda: solve("manufactured-solution", "Manufactured Solution", "nx=256", "ny=256", "t_end=0.05"),
}


# ---------------------------------------------------------------------------
# Pictures
# ---------------------------------------------------------------------------

def snapshots(name):
    return fenice.read_pvd(next(p for p in (OUT / name).iterdir() if p.is_dir()))


def read(path):
    """A snapshot with x and y at the cell centres, exactly evenly spaced (streamplot insists on it)."""
    f = fenice.read_vtr(path)
    ny, nx = f["Density"].shape[-2:]
    for k, n in (("x", nx), ("y", ny)):
        lo, hi = f[k][0], f[k][-1]
        if f[k].size == n + 1:   # the grid nodes
            h = (hi - lo) / n
            lo, hi = lo + h / 2, hi - h / 2
        f[k] = np.linspace(lo, hi, n)
    return f


def last(name):
    return read(snapshots(name)[-1][1])


def curl(f):
    x, y = f["x"], f["y"]
    u, v = f["Velocity"][..., 0], f["Velocity"][..., 1]
    return np.gradient(v, x[1] - x[0], axis=1) - np.gradient(u, y[1] - y[0], axis=0)


def shadow(a, k):
    """Darkening factor of the strongest gradients of a (a numerical schlieren)."""
    g = np.hypot(*np.gradient(a))
    return np.exp(-k * g / np.percentile(g, 99.5))


def paint(a, cmap, lo, hi, shade=None):
    """Colour a (first row at the bottom) after a cubic resampling to the cover size, cropped to its shape."""
    (w, h), (ny, nx) = SIZE, a.shape
    s = min(nx / w, ny / h)
    j = (ny - 1) / 2 + (np.arange(h)[::-1] - (h - 1) / 2) * s
    i = (nx - 1) / 2 + (np.arange(w) - (w - 1) / 2) * s
    grid = np.meshgrid(j, i, indexing="ij")
    get = lambda q: map_coordinates(q, grid, order=1 if s > 1 else 3, mode="nearest")
    rgb = cmap(np.clip((get(a) - lo) / (hi - lo), 0, 1))[..., :3]
    if shade is not None:
        ground = 0.25 * np.array(cmap(0.0)[:3])
        k = np.clip(get(shade), 0, 1)[..., None]
        rgb = rgb * k + ground * (1 - k)
    return rgb


def store(name, rgb):
    IMG.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))
    im.save(IMG / f"{name}.webp", "WEBP", quality=92, method=6)
    print(f"{name}.webp {(IMG / f'{name}.webp').stat().st_size // 1024} kB")


def canvas():
    fig = Figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    return fig, ax


def store_figure(name, fig):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    c = FigureCanvasAgg(fig)
    c.draw()
    im = Image.fromarray(np.asarray(c.buffer_rgba())[..., :3]).resize(SIZE, Image.LANCZOS)
    store(name, np.asarray(im) / 255)


def space_time(name, window=(0.0, 1.0), log=False, field="Density", k=3.0, block=1):
    """A 1-D run as a picture: x across, time upwards."""
    rows = []
    for _, path in snapshots(name):
        q = fenice.read_vtr(path)[field]
        rows.append(q[q.shape[0] // 2])
    a = np.array(rows)
    n = a.shape[1]
    a = a[:, int(window[0] * n):int(window[1] * n)]
    a = a[:, :a.shape[1] // block * block].reshape(a.shape[0], -1, block).mean(2)   # a shock must not jump cells between two rows
    if log:
        a = np.log(a)
    a = zoom(a, (SIZE[1] / a.shape[0], SIZE[0] / a.shape[1]), order=1)
    lo, hi = np.percentile(a, (0.3, 99.7))
    store(name, paint(a, MAPS[name], lo, hi, shadow(a, k)))


def draw_implosions():
    f = last("implosions")
    q = f["Density"]
    full = np.block([[q[::-1, ::-1], q[::-1]], [q[:, ::-1], q]])
    n = full.shape[0]
    c = int(n * 0.18)
    full = full[n // 2 - c:n // 2 + c, n // 2 - c:n // 2 + c]
    store("implosions", paint(full, MAPS["implosions"], 0, 20))


def draw_riemann():
    q = last("riemann-2d")["Density"]
    n = q.shape[0]
    q = q[int(0.13 * n):int(0.60 * n), int(0.03 * n):int(0.68 * n)]
    lo, hi = np.percentile(q, (0.5, 99.5))
    store("riemann-2d", paint(q, MAPS["riemann-2d"], lo, hi, shadow(q, 2.0)))


def draw_kh():
    snaps = snapshots("kelvin-helmholtz")
    f = read(min(snaps, key=lambda s: abs(s[0] - ARGS.kh_time))[1])
    w = -curl(f)
    w = np.roll(np.hstack([w, w]), w.shape[1] // 2, axis=1)   # periodic in x: the vortex in the middle
    ny = w.shape[0]
    w = w[int(0.2 * ny):int(0.8 * ny)]
    store("kelvin-helmholtz", paint(w, MAPS["kelvin-helmholtz"], 0.0, np.percentile(w, 99.8)))


def draw_taylor_green():
    w = np.tile(curl(last("taylor-green")), (2, 2))
    m = np.abs(w).max()
    store("taylor-green", paint(w, MAPS["taylor-green"], -m, m))


def stream(f, name, a, cmap, lo, hi, density, view, lw=0.9):
    fig, ax = canvas()
    x, y = f["x"], f["y"]
    ax.imshow(a, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), cmap=cmap, vmin=lo, vmax=hi, interpolation="bicubic", aspect="auto")
    ax.streamplot(x, y, f["Velocity"][..., 0], f["Velocity"][..., 1], density=density, color=(1, 1, 1, 0.55), linewidth=lw, arrowsize=0.9)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    store_figure(name, fig)


def draw_vortex():
    f = last("isentropic-vortex")
    f["Velocity"] = f["Velocity"] - np.array([1.0, 1.0, 0.0])
    s = np.hypot(f["Velocity"][..., 0], f["Velocity"][..., 1])
    stream(f, "isentropic-vortex", s, MAPS["isentropic-vortex"], 0, s.max() * 1.05, 1.7, (1, 9, 2.5, 7.5))


def draw_cavity():
    f = last("cavity")
    s = np.hypot(f["Velocity"][..., 0], f["Velocity"][..., 1])
    stream(f, "cavity", s, MAPS["cavity"], 0, 0.75, 2.2, (0.01, 0.99, 0.365, 0.98))


def draw_poiseuille():
    f = last("poiseuille")
    u = f["Velocity"][..., 0]
    fig, ax = canvas()
    ax.imshow(np.clip(u, 0, None), origin="lower", extent=(0, 3, 0, 1), cmap=MAPS["poiseuille"], vmin=0, vmax=u.max() * 1.3, interpolation="bicubic", aspect="auto")
    y = np.concatenate([[0], f["y"], [1]])
    for x0 in np.linspace(0.15, 2.3, 5):
        i = min(int((x0 + 0.3) / 3 * u.shape[1]), u.shape[1] - 1)
        p = np.concatenate([[0], u[:, i], [0]]) / u.max() * 0.36
        ax.plot(x0 + p, y, color="#fbf7ea", lw=2.6)
        ax.plot([x0, x0], [0, 1], color="#fbf7ea", lw=0.9, alpha=0.5)
        for yy in np.linspace(0.1, 0.9, 9):
            tip = np.interp(yy, y, p)
            ax.annotate("", (x0 + tip, yy), (x0, yy), arrowprops={"arrowstyle": "-|>", "color": "#fbf7ea", "lw": 1.1, "alpha": 0.8, "shrinkA": 0, "shrinkB": 0})
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1)
    store_figure("poiseuille", fig)


def draw_hit():
    f = last("compressible-hit")
    v, h = f["Velocity"], f["x"][1] - f["x"][0]
    d = lambda c, ax: (np.roll(v[..., c], -1, ax) - np.roll(v[..., c], 1, ax)) / (2 * h)   # axes: 0 z, 1 y, 2 x
    w = np.sqrt((d(2, 1) - d(1, 0)) ** 2 + (d(0, 0) - d(2, 2)) ** 2 + (d(1, 2) - d(0, 1)) ** 2)
    a = zoom(w[w.shape[0] // 2], 8, order=3, mode="grid-wrap", grid_mode=True)
    store("compressible-hit", paint(np.sqrt(np.clip(a, 0, None)), MAPS["compressible-hit"], 0.3 * np.sqrt(np.percentile(a, 50)), np.sqrt(np.percentile(a, 99.7))))


def leaves(name, view):
    """The last adaptive field of a run: its leaves and the vorticity magnitude in the view (x0, x1, y0, y1), smooth between the leaves."""
    f = fenice.read_vtu(snapshots(name)[-1][1])
    x0, x1, y0, y1 = (f[k] for k in ("x0", "x1", "y0", "y1"))
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    near = (x > view[0] - 0.3) & (x < view[1] + 0.3) & (y > view[2] - 0.3) & (y < view[3] + 0.3)
    h = (view[1] - view[0]) / 640
    X, Y = np.meshgrid(np.arange(view[0], view[1], h), np.arange(view[2], view[3], h))
    velocity = CloughTocher2DInterpolator(np.c_[x, y][near], f["Velocity"][near, :2])(X, Y)
    u, v = (gaussian_filter(velocity[..., k], 1.5) for k in (0, 1))
    return x0, x1, y0, y1, np.abs(np.gradient(v, h, axis=1) - np.gradient(u, h, axis=0))


def foil(ax, degrees):
    """The NACA 0012 of the airfoil cases (unit chord, pivot at the quarter chord on (3, 3)), nose up by an angle."""
    a, t = np.radians(degrees), np.linspace(0, 1, 200) ** 2
    th = 0.6 * (0.2969 * np.sqrt(t) - 0.1260 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
    px, py = np.r_[t, t[::-1]] - 0.25, np.r_[th, -th[::-1]]
    ax.fill(3 + px * np.cos(a) + py * np.sin(a), 3 - px * np.sin(a) + py * np.cos(a), facecolor=BODY, edgecolor=RIM, linewidth=1.8, zorder=3)


def draw_airfoil(name, degrees, view, mesh, top):
    """Vorticity magnitude round an airfoil, with the leaves of the adaptive mesh on request."""
    view = (*view, view[2] + (view[1] - view[0]) * SIZE[1] / SIZE[0])
    x0, x1, y0, y1, w = leaves(name, view)
    fig, ax = canvas()
    ax.imshow(np.sqrt(np.clip(w - 0.5, 0, None)), origin="lower", extent=view, cmap=MAPS[name], vmin=0, vmax=np.sqrt(top), interpolation="bicubic", aspect="auto")
    if mesh:
        c = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1)], 1)   # two sides of each leaf
        ax.add_collection(LineCollection(c, colors=[(0.75, 0.93, 0.94, 0.28)], linewidths=0.45))
    foil(ax, degrees)
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    store_figure(name, fig)


def draw_supersonic():
    """Numerical schlieren of the Mach 2 cylinder: bright where the density changes."""
    f = last("cylinder-supersonic")
    q = f["Density"]
    g = np.hypot(*np.gradient(q))
    x, y = np.meshgrid(f["x"], f["y"])
    ibm = tomllib.loads((ROOT / "cases" / "ibm_supersonic_flow_over_cylinder" / "case.toml").read_text(encoding="utf-8"))["ibm"]
    cx, cy, r = float(ibm["ibm_cx"]), float(ibm["ibm_cy"]), float(ibm["ibm_radius"])
    h = f["x"][1] - f["x"][0]
    g[np.hypot(x - cx, y - cy) < r + 1.5 * h] = 0
    fig, ax = canvas()
    ext = (f["x"][0], f["x"][-1], f["y"][0], f["y"][-1])
    ax.imshow(1 - np.exp(-2.2 * g / np.percentile(g, 98.5)), origin="lower", extent=ext, cmap=MAPS["cylinder-supersonic"], vmin=0, vmax=1, interpolation="bicubic", aspect="auto")
    ax.add_patch(matplotlib.patches.Circle((cx, cy), r, facecolor=BODY, edgecolor=RIM, linewidth=1.8))
    w = ext[1] - ext[0]
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(cy - w * SIZE[1] / SIZE[0] / 2, cy + w * SIZE[1] / SIZE[0] / 2)
    store_figure("cylinder-supersonic", fig)


def draw_box():
    """Looking through the Taylor-Green box: the largest vorticity along each line of sight."""
    snaps = snapshots("taylor-green-3d")
    f = fenice.read_vtr(min(snaps, key=lambda s: abs(s[0] - 9.0))[1])
    v = f["Velocity"]
    d = lambda c, ax: np.roll(v[..., c], -1, ax) - np.roll(v[..., c], 1, ax)
    w = np.sqrt((d(2, 1) - d(1, 0)) ** 2 + (d(0, 0) - d(2, 2)) ** 2 + (d(1, 2) - d(0, 1)) ** 2)
    a = zoom(w[: w.shape[0] // 2], (2, 6, 6), order=3, mode="grid-wrap", grid_mode=True).max(0)
    store("taylor-green-3d", paint(a, MAPS["taylor-green-3d"], 0.6 * np.percentile(a, 5), np.percentile(a, 99.8)))


def draw_mms():
    q = last("manufactured-solution")["Density"]
    fig, ax = canvas()
    q = np.tile(q, (2, 2))
    ax.imshow(q, origin="lower", extent=(0, 2, 0, 2), cmap=MAPS["manufactured-solution"], interpolation="bicubic", aspect="auto")
    n = q.shape[0]
    g = (np.arange(n) + 0.5) * 2 / n
    ax.contour(g, g, q, 14, colors=[(1, 1, 1, 0.5)], linewidths=0.9)
    ax.set_xlim(0.2, 1.8)
    ax.set_ylim(0.3, 1.3)
    store_figure("manufactured-solution", fig)


def still(src, frame=2 / 3):
    im = Image.open(DOCS / "img" / src)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(min(int(im.n_frames * frame), im.n_frames - 1))
    return im.convert("RGB")


def recolour(src, box=None, invert=False, lo=0.0, hi=1.0, gamma=1.0, frame=2 / 3):
    """A frame of an animation of a case page as values from 0 to 1, by its lightness; box = (left, top, right, bottom) as fractions."""
    im = still(src, frame)
    w, h = im.size
    if box:
        im = im.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    im = im.crop(cover_box(im.size)).resize(SIZE, Image.LANCZOS)
    a = np.asarray(im, float) @ [0.299, 0.587, 0.114] / 255
    return np.clip(((1 - a if invert else a) - lo) / (hi - lo), 0, 1) ** gamma


def draw_sphere():
    """The vorticity round the sphere, a frame of its animation; the sphere itself in the colour of the bodies."""
    a = recolour("ibm_sphere_octree_vorticity.gif", (0.13, 0.0, 0.905, 0.861), lo=0.06, hi=0.8, gamma=0.8)
    x, y = np.meshgrid(np.arange(SIZE[0]), np.arange(SIZE[1]))
    disc = np.clip(93.5 - np.hypot(x - 433, y - 487), 0, 1)[..., None]
    light = LinearSegmentedColormap.from_list("body", ["#4a1a14", BODY, "#f0c4b4"], 1024)
    store("sphere", MAPS["sphere"](a)[..., :3] * (1 - disc) + light(np.clip(0.15 + 0.6 * a, 0, 1))[..., :3] * disc)


def draw_logo():
    """The blast past the logo, a frame of its animation: the three bodies are the only wide black areas."""
    src = "ibm_blast_logo.gif"
    black = np.asarray(still(src).convert("L")) < 12
    wide = binary_opening(black, np.hypot(*np.mgrid[-7:8, -7:8]) <= 7.5)
    black = binary_dilation(wide, iterations=9, mask=black)   # the sharp corners back
    body = Image.fromarray((black * 255).astype(np.uint8))
    body = np.asarray(body.crop(cover_box(body.size)).resize(SIZE, Image.LANCZOS), float)[..., None] / 255
    store("logo", MAPS["logo"](recolour(src, invert=True, lo=0.03, gamma=0.75))[..., :3] * (1 - body) + np.array(to_rgb(BODY)) * body)


def draw_nozzle():
    """The Mach number in the nozzle, read back from the colours of its animation; the walls in the colour of the bodies."""
    sys.path.insert(0, str(ROOT / "cases" / "validation" / "unstructured"))
    from cd_nozzle import colormaps
    im = still("cd_nozzle_mach.webp", 1)
    rgb = np.asarray(im, float)
    gas = rgb.min(2) < 251
    value = np.linspace(0, 1, 513)
    q = value[cKDTree(colormaps()[0](value)[:, :3] * 255).query(rgb)[1]]
    weight = gaussian_filter(gas.astype(float), 1.2)   # smoothed inside the gas only
    q = np.where(gas, gaussian_filter(q * gas, 1.2) / np.maximum(weight, 1e-6), 0)
    q = q[distance_transform_edt(~gas, return_distances=False, return_indices=True)[0], np.arange(q.shape[1])]
    fig, ax = canvas()
    ax.imshow(q, cmap=MAPS["cd-nozzle"], vmin=0.12, vmax=0.95, interpolation="bicubic", aspect="auto", extent=(0, 1, 1, 0))
    n, m = gas.shape
    x = (np.arange(m) + 0.5) / m
    x[0], x[-1] = 0, 1
    top, bottom = gas.argmax(0) / n, 1 - gas[::-1].argmax(0) / n
    for wall, far in ((top, 0), (bottom, 1)):
        wall = np.polynomial.Polynomial.fit(x, wall, 9)(x)   # without the pixel steps
        ax.fill_between(x, wall, far, facecolor="#14101f", linewidth=0)
        ax.plot(x, wall, color=BODY, lw=4)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    store_figure("cd-nozzle", fig)


def draw_cylinder():
    """The vorticity magnitude of the shedding cylinder, read back from the colours of its animation."""
    rgb = np.asarray(still("cylinder_vortices.gif"), float)
    value = np.linspace(-1, 1, 513)
    q = np.abs(value[cKDTree(matplotlib.colormaps["RdBu_r"](0.5 + 0.5 * value)[:, :3] * 255).query(rgb)[1]])
    n, m = q.shape
    X, Y = np.meshgrid((np.arange(m) + 0.5) * 4 / m, (np.arange(n) + 0.5) * 2 / n)
    q[np.hypot(X - 1.0, Y - 1.0) < 0.106] = 0
    q = np.clip(gaussian_filter(q, 0.8) - 0.03, 0, 1) ** 0.7
    fig, ax = canvas()
    ax.imshow(q, extent=(0, 4, 0, 2), cmap=MAPS["cylinder"], vmin=0, vmax=0.95, interpolation="bicubic", aspect="auto")
    ax.add_patch(matplotlib.patches.Circle((1, 1), 0.104, facecolor=BODY, edgecolor=RIM, linewidth=1.8))
    ax.set_xlim(0.7, 3.5)
    ax.set_ylim(1 - 0.875, 1 + 0.875)
    store_figure("cylinder", fig)


def cover_box(size):
    """The largest centred 16:10 box of a picture."""
    w, h = size
    s = min(w / SIZE[0], h / SIZE[1])
    dx, dy = (w - s * SIZE[0]) / 2, (h - s * SIZE[1]) / 2
    return round(dx), round(dy), round(w - dx), round(h - dy)


def draw_hero():
    """The vorticity animation of the cylinder page in the colours of the banner, over one shedding period: site.js
    shows it over the still. The colours are mapped back to the signed value through the map they were drawn with."""
    w, h = HERO
    ground = np.array([0x17, 0x3F, 0x50]) / 255   # the teal of the banner
    cmap = LinearSegmentedColormap.from_list("hero", ["#e6fbf8", "#8fd6d8", "#3f93a0", ground, "#a34a3c", "#e58369", "#ffe1cc"], 1024)
    value = np.linspace(-1, 1, 513)
    lookup = cKDTree(matplotlib.colormaps["RdBu_r"](0.5 + 0.5 * value)[:, :3] * 255)
    gif = Image.open(DOCS / "img" / "cylinder_vortices.gif")
    fields = []
    for n in range(gif.n_frames):
        gif.seek(n)
        rgb = np.asarray(gif.convert("RGB"), float)
        X, Y = np.meshgrid((np.arange(rgb.shape[1]) + 0.5) * 4 / rgb.shape[1], (np.arange(rgb.shape[0]) + 0.5) * 2 / rgb.shape[0])
        q = value[lookup.query(rgb)[1]]
        q[np.hypot(X - 1.0, Y - 1.0) < 0.106] = 0
        fields.append(np.sign(q) * np.clip(np.abs(gaussian_filter(q, 0.8)) - 0.03, 0, 1))
    diff = [np.abs(fields[-1] - f).mean() for f in fields]
    period = min(range(12, len(fields)), key=lambda k: diff[-1 - k])   # the frame that repeats the last one
    print(f"period {period} of {len(fields)} frames, mismatch {diff[-1 - period]:.4f}, largest {max(diff):.4f}")
    frames = []
    X, Y = np.meshgrid((np.arange(w) + 0.5) * 4 / w, (np.arange(h) + 0.5) * 2 / h)
    disc = np.clip((0.104 - np.hypot(X - 1.0, Y - 1.0)) * w / 4 + 0.5, 0, 1)[..., None]
    for q in fields[-period:]:
        q = np.clip(zoom(q, (h / q.shape[0], w / q.shape[1]), order=3), -1, 1)
        rgb = cmap(0.5 + 0.5 * np.sign(q) * np.abs(q) ** 0.8)[..., :3]
        rgb = rgb * (1 - disc) + np.array([0xB6, 0x4E, 0x40]) / 255 * disc
        frames.append(Image.fromarray((rgb * 255).round().astype(np.uint8)))
    IMG.mkdir(parents=True, exist_ok=True)
    frames[0].save(IMG / "hero.webp", "WEBP", quality=90, method=6)
    frames[0].save(IMG / "hero-loop.webp", "WEBP", save_all=True, append_images=frames[1:], duration=gif.info["duration"], loop=0, quality=88, method=6)
    for n in ("hero.webp", "hero-loop.webp"):
        print(n, (IMG / n).stat().st_size // 1024, "kB")


DRAW = {
    "sod": lambda: space_time("sod", k=2.0),
    "shu-osher": lambda: space_time("shu-osher", (0.05, 0.8), k=1.2, block=4),
    "blast-waves": lambda: space_time("blast-waves", (0.0, 1.0), log=True, k=1.6),
    "implosions": draw_implosions,
    "riemann-2d": draw_riemann,
    "kelvin-helmholtz": draw_kh,
    "taylor-green": draw_taylor_green,
    "isentropic-vortex": draw_vortex,
    "poiseuille": draw_poiseuille,
    "cavity": draw_cavity,
    "compressible-hit": draw_hit,
    "airfoil": lambda: draw_airfoil("airfoil", 10, (2.6, 5.6, 2.1), True, 22),
    "airfoil-pitch": lambda: draw_airfoil("airfoil-pitch", 15, (2.55, 6.15, 1.95), False, 18),
    "cd-nozzle": draw_nozzle,
    "cylinder": draw_cylinder,
    "cylinder-supersonic": draw_supersonic,
    "taylor-green-3d": draw_box,
    "manufactured-solution": draw_mms,
    "sphere": draw_sphere,
    "logo": draw_logo,
    "hero": draw_hero,
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "render"))
    ap.add_argument("--only", nargs="+", default=[])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--kh-time", type=float, default=220)
    ARGS = ap.parse_args()
    table = RUNS if ARGS.what == "run" else DRAW
    for key in ARGS.only or table:
        table[key]()
