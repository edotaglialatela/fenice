"""Cover pictures of the gallery tiles and the animated flow of the landing page (docs/img/covers/).

    python docs/covers.py run               # simulations into results/covers/ (the low-Mach cavity and the turbulence box are long: --only skips them)
    python docs/covers.py render            # pictures from those results
    python docs/covers.py run --only sod    # one or more of the names in RUNS

Every cover is a field computed by Fenice with the shipped case (some on another mesh or to another time), drawn without axes
in the colours of the site; the landing page and a few covers recolour or crop animations of docs/img. They are illustrations: the figures that carry the numbers are on the case pages.
Needs numpy, scipy, matplotlib and Pillow.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.spatial import cKDTree

import fenice

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
OUT = ROOT / "results" / "covers"
IMG = DOCS / "img" / "covers"
sys.path.insert(0, str(ROOT / "cases" / "validation" / "verification"))

SIZE = (1280, 800)   # covers, 16:10
HERO = (1200, 600)   # landing page, the 4 x 2 domain of the cylinder

DEEP = "#0f2c38"
# positive quantities: from the deep teal of the site to cream, then terracotta
SEQ = LinearSegmentedColormap.from_list("fenice", ["#0c2530", "#14404f", "#1f6473", "#4a9aa3", "#a5cfcd", "#f3ecdc", "#e9b493", "#cf6f55", "#a83f33"], 1024)
# signed quantities: teal and terracotta on the deep ground
DIV = LinearSegmentedColormap.from_list("fenice_signed", ["#d9f4f1", "#7cc9cf", "#2f8391", DEEP, "#9c4437", "#dd7a5f", "#ffd9c2"], 1024)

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
    "blast-waves": lambda: solve("blast-waves", "Woodward-Colella Blast Waves", "nx=1600", "write_interval_time=0.0001"),
    "implosions": lambda: solve("implosions", "Noh Implosion", "nx=800", "ny=800"),
    "riemann-2d": run_riemann,
    "kelvin-helmholtz": lambda: solve("kelvin-helmholtz", "Kelvin-Helmholtz", "nx=144", "ny=163", "t_end=220", *WENO, "write_interval_time=10"),
    "taylor-green": lambda: solve("taylor-green", "Taylor-Green Vortex", "nx=256", "ny=256", "t_end=1"),
    "isentropic-vortex": lambda: solve("isentropic-vortex", "Isentropic Vortex", "nx=320", "ny=320"),
    "poiseuille": lambda: solve("poiseuille", "Poiseuille Flow", "nx=120", "ny=40", "t_end=20"),
    "cavity": lambda: solve("cavity", "Lid Driven Cavity", "nx=64", "ny=64", *MUSCL, "riemann_solver=HLLC", "t_end=40"),
    "compressible-hit": lambda: solve("compressible-hit", "LES Compressible HIT", "nx=128", "ny=128", "nz=128"),
    "airfoil": lambda: solve("airfoil", "IBM Airfoil AMR", "t_end=5"),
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
        ground = np.array([0.047, 0.145, 0.188])
        k = np.clip(get(shade), 0, 1)[..., None]
        rgb = rgb * k + ground * (1 - k)
    return rgb


def store(name, rgb):
    IMG.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))
    im.save(IMG / f"{name}.webp", "WEBP", quality=88, method=6)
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
    store(name, paint(a, SEQ, lo, hi, shadow(a, k)))


def draw_implosions():
    f = last("implosions")
    q = f["Density"]
    full = np.block([[q[::-1, ::-1], q[::-1]], [q[:, ::-1], q]])
    n = full.shape[0]
    c = int(n * 0.18)
    full = full[n // 2 - c:n // 2 + c, n // 2 - c:n // 2 + c]
    store("implosions", paint(full, SEQ, 0, 20))


def draw_riemann():
    q = last("riemann-2d")["Density"]
    n = q.shape[0]
    q = q[int(0.13 * n):int(0.60 * n), int(0.03 * n):int(0.68 * n)]
    lo, hi = np.percentile(q, (0.5, 99.5))
    store("riemann-2d", paint(q, SEQ, lo, hi, shadow(q, 2.0)))


def draw_kh():
    snaps = snapshots("kelvin-helmholtz")
    f = read(min(snaps, key=lambda s: abs(s[0] - ARGS.kh_time))[1])
    w = -curl(f)
    w = np.roll(np.hstack([w, w]), w.shape[1] // 2, axis=1)   # periodic in x: the vortex in the middle
    ny = w.shape[0]
    w = w[int(0.2 * ny):int(0.8 * ny)]
    store("kelvin-helmholtz", paint(w, SEQ, 0.0, np.percentile(w, 99.8)))


def draw_signed(name, pct=99.5, tile=1):
    w = curl(last(name))
    w = np.tile(w, (tile, tile))
    m = np.percentile(np.abs(w), pct)
    store(name, paint(w, DIV, -m, m))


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
    stream(f, "isentropic-vortex", s, SEQ, 0, s.max() * 1.05, 1.7, (1, 9, 2.5, 7.5))


def draw_cavity():
    f = last("cavity")
    s = np.hypot(f["Velocity"][..., 0], f["Velocity"][..., 1])
    stream(f, "cavity", s, SEQ, 0, 0.75, 2.2, (0.01, 0.99, 0.365, 0.98))


def draw_poiseuille():
    f = last("poiseuille")
    u = f["Velocity"][..., 0]
    fig, ax = canvas()
    ax.imshow(np.clip(u, 0, None), origin="lower", extent=(0, 3, 0, 1), cmap=SEQ, vmin=0, vmax=u.max() * 1.12, interpolation="bicubic", aspect="auto")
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
    store("compressible-hit", paint(np.sqrt(np.clip(a, 0, None)), SEQ, 0.3 * np.sqrt(np.percentile(a, 50)), np.sqrt(np.percentile(a, 99.7))))


def draw_airfoil():
    """The adaptive mesh of the airfoil, each leaf coloured by the speed."""
    f = fenice.read_vtu(snapshots("airfoil")[-1][1])
    s = np.hypot(f["Velocity"][:, 0], f["Velocity"][:, 1])
    fig, ax = canvas()
    fig.set_facecolor(DEEP)
    from matplotlib.collections import PolyCollection
    x0, x1, y0, y1 = (f[k] for k in ("x0", "x1", "y0", "y1"))
    quads = np.stack([np.stack([x0, y0], 1), np.stack([x1, y0], 1), np.stack([x1, y1], 1), np.stack([x0, y1], 1)], 1)
    ax.add_collection(PolyCollection(quads, array=s, cmap=SEQ, clim=(0, 1.45), edgecolors=(0.05, 0.15, 0.2, 0.35), linewidths=0.35))
    from fenice import geometry
    a, t = np.radians(ARGS.aoa), np.linspace(0, 1, 200) ** 2
    th = 0.6 * (0.2969 * np.sqrt(t) - 0.1260 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
    px, py = np.r_[t, t[::-1]], np.r_[th, -th[::-1]]
    ax.fill(3 + (px - ARGS.pivot) * np.cos(a) + py * np.sin(a), 3 - (px - ARGS.pivot) * np.sin(a) + py * np.cos(a), facecolor="#b64e40", edgecolor="#f6f6ef", linewidth=2.2, zorder=3)
    ax.set_xlim(2.55, 5.75)
    ax.set_ylim(2.0, 4.0)
    store_figure("airfoil", fig)


def draw_mms():
    q = last("manufactured-solution")["Density"]
    fig, ax = canvas()
    q = np.tile(q, (2, 2))
    ax.imshow(q, origin="lower", extent=(0, 2, 0, 2), cmap=SEQ, interpolation="bicubic", aspect="auto")
    n = q.shape[0]
    g = (np.arange(n) + 0.5) * 2 / n
    ax.contour(g, g, q, 14, colors=[(1, 1, 1, 0.5)], linewidths=0.9)
    ax.set_xlim(0.2, 1.8)
    ax.set_ylim(0.3, 1.3)
    store_figure("manufactured-solution", fig)


def animation_frame(src, dst, box, width=720, quality=88):
    """A late frame of an animation of a case page, cut to its field: box = (left, top, right, bottom) as fractions."""
    im = Image.open(DOCS / "img" / src)
    im.seek(im.n_frames * 2 // 3)
    w, h = im.size
    f = im.convert("RGB").crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))
    f = f.resize((width, round(width * f.height / f.width)), Image.LANCZOS)
    IMG.mkdir(parents=True, exist_ok=True)
    f.save(IMG / dst, "WEBP", quality=quality, method=6)
    print(dst, (IMG / dst).stat().st_size // 1024, "kB")


def draw_bodies():
    """The bow shock of the Mach 2 cylinder, a late frame of the schlieren animation of its page."""
    im = Image.open(DOCS / "img" / "supersonic_cylinder_schlieren.gif")
    im.seek(im.n_frames - 1)
    g = np.asarray(im.convert("L")) / 255.0
    store("bodies", LinearSegmentedColormap.from_list("ink", ["#0c2530", "#1f6473", "#a5cfcd", "#fbf7ea"], 1024)(
        np.asarray(Image.fromarray((g * 255).astype(np.uint8)).crop(cover_box(im.size)).resize(SIZE, Image.LANCZOS)) / 255.0)[..., :3])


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
    "taylor-green": lambda: draw_signed("taylor-green", 100, 2),
    "isentropic-vortex": draw_vortex,
    "poiseuille": draw_poiseuille,
    "cavity": draw_cavity,
    "compressible-hit": draw_hit,
    "airfoil": draw_airfoil,
    "manufactured-solution": draw_mms,
    "bodies": draw_bodies,
    "airfoil-pitch": lambda: animation_frame("airfoil_pitch_vorticity.gif", "airfoil-pitch.webp", (0.235, 0.095, 0.605, 0.835)),
    "sphere": lambda: animation_frame("ibm_sphere_octree_vorticity.gif", "sphere.webp", (0.13, 0.0, 0.905, 0.861)),
    "hero": draw_hero,
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("run", "render"))
    ap.add_argument("--only", nargs="+", default=[])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--kh-time", type=float, default=220)
    ap.add_argument("--aoa", type=float, default=10)
    ap.add_argument("--pivot", type=float, default=0.25)
    ARGS = ap.parse_args()
    table = RUNS if ARGS.what == "run" else DRAW
    for key in ARGS.only or table:
        table[key]()
