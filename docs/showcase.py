"""Showcase animations for the README and the case pages (docs/img/*.gif).

    python docs/showcase.py run        # simulations into results/showcase/ (about 1.5 h on 16 cores without the pitching airfoil)
    python docs/showcase.py render     # GIFs from those results into docs/img/
    python docs/showcase.py run --only supersonic pitch      # one or more of: cylinder, supersonic, pitch, kelvin

Needs Python >= 3.11 (tomllib), numpy, scipy, matplotlib and Pillow.

Runs (fenice under MPI, one rank per core, binary VTK):

* IBM Flow over Cylinder (Re = 100): a 400 x 200 precursor to t = 10 (a copy of the case
  with a small transverse-velocity kick that starts the shedding) is hot-started on the
  unmodified case at 1200 x 600 (60 cells per diameter): t = 0..3 densely sampled for
  the GIFs, which loop exactly one shedding period (found from a wake probe), then
  resumed to t = 8.

The force histories of the cylinder page come from the validation studies
(cases/validation/benchmarks/ibm_loads.py, cases/validation/features/cylinder_mesh_transition.py).
* IBM Supersonic Flow over Cylinder (Mach 2): 1600 x 2400 on the 8 x 12 box of the case (100 cells per diameter), t = 0 to 5.

* IBM Airfoil Pitch (NACA 0012, Re = 1000): three refinement levels, run to t = 14, resumed to t = 34 with a snapshot every 0.1, then to t = 45
  for the loads. `render` also draws the figures of the fast pitch-up (airfoil_pitch_fast.svg, airfoil_pitch_stall.webp).
* Kelvin-Helmholtz: WENO5-Z on 1152 x 1306 cells to t = 260, past the end of the case, for the roll-up; on the graphics card (a build with it).

The README animations (supersonic schlieren, pitching airfoil vorticity and mesh) have axes and labels in the figure style of the
documentation (fenice.study.use_style: LaTeX when latex and dvipng are installed), each drawn for the width it is shown at.
The cylinder and supersonic speed animations of the case pages are the simulated field only, box-averaged from the mesh.
Every GIF uses one palette for all frames, so frames neither dither nor flicker.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import fenice
from fenice import study, vtk_array

OUT = os.path.join(ROOT, "results", "showcase")
IMG = os.path.join(ROOT, "docs", "img")

CYL = ("IBM Flow over Cylinder", "ibm_flow_over_cylinder")
SUP = ("IBM Supersonic Flow over Cylinder", "ibm_supersonic_flow_over_cylinder")


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------

def run_case(case, out_root, *sets):
    """Run one case: MPI with one rank per core when mpiexec is available (about 20 %
    faster than OpenMP threads on these meshes), else OpenMP threads."""
    cmd = [fenice.exe(), "--case", case, "--no-logo", "--set", f"output_root={out_root}"]
    ranks = int(os.environ.get("RANKS") or os.cpu_count() or 1)
    if ranks > 1 and shutil.which("mpiexec"):
        cmd = ["mpiexec", "-n", str(ranks)] + cmd + ["--set", "use_mpi=true", "--set", f"n_cpus={ranks}",
                                                     "--mpi-child"]
    else:
        cmd += ["--set", "use_mpi=false"]
    for s in sets:
        cmd += ["--set", s]
    print("[RUN]", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def precursor_case():
    """Copy of the cylinder case with a transverse-velocity kick behind the cylinder: a
    symmetric start takes very long to shed, the kick decays into periodic shedding."""
    folder = os.path.join(OUT, "precursor_case")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(ROOT, "cases", CYL[1], "case.toml"), encoding="utf-8") as f:
        text = f.read()
    text = text.replace('name = "IBM Flow over Cylinder"', 'name = "Cylinder Precursor"', 1)
    text += ('\n[[initial.region]]   # symmetry-breaking kick, decays once shedding starts\n'
             'shape = "box"\nmin = [1.1, 1.0]\nmax = [1.5, 1.3]\nstate = { v = 0.3 }\n')
    with open(os.path.join(folder, "case.toml"), "w", encoding="utf-8") as f:
        f.write(text)
    return folder


def last_time(name, key):
    """Last snapshot time of a run in OUT, or -1 if it has not finished."""
    pvd = os.path.join(OUT, name, key, f"{key}.pvd")
    return snapshots(os.path.dirname(pvd))[-1][0] if os.path.exists(pvd) else -1.0


def run_cylinder():
    # Coarse precursor, densely sampled
    pre = os.path.join(OUT, "precursor")
    ck = os.path.join(pre, "cylinder_precursor", "cylinder_precursor_restart.npz")
    if last_time("precursor", "cylinder_precursor") < 10:
        run_case(precursor_case(), pre, "t_end=10", "save_interval=64")
    # Fine cylinder: t = 0..3 densely sampled (the GIFs), then to t = 8 for the force history
    cyl = os.path.join(OUT, "cylinder")
    if last_time("cylinder", CYL[1]) < 3:
        run_case(CYL[0], cyl, "nx=1200", "ny=600", "t_end=3", "use_hot_start=true", f"hot_start_file={ck}",
               "save_interval=96")
    if last_time("cylinder", CYL[1]) < 8:
        run_case(CYL[0], cyl, "nx=1200", "ny=600", "t_end=8", "resume=true", "save_interval=192")


def run_supersonic():
    if last_time("supersonic", SUP[1]) < 5:
        run_case(SUP[0], os.path.join(OUT, "supersonic"), "nx=1600", "ny=2400", "save_interval=160")


# Pitching airfoil: base mesh, refinement levels, the animated window in time and the snapshot interval (the variables make a smoke run).
PITCH = ("IBM Airfoil Pitch", "ibm_airfoil_pitch")
PITCH_NX = int(os.environ.get("PITCH_NX", "720"))
# three levels (480 cells per chord), the resolution of the results and figures of the case page
PITCH_LEVELS = int(os.environ.get("PITCH_LEVELS", "3"))
PITCH_T0 = float(os.environ.get("PITCH_T0", "14"))
PITCH_T1 = float(os.environ.get("PITCH_T1", "34"))
PITCH_DT = float(os.environ.get("PITCH_DT", "0.1"))


def pitch_snapshots():
    """(t, path) of the snapshots of the pitching run from PITCH_T0 on."""
    pvds = glob.glob(os.path.join(OUT, "pitch", "*", "*.pvd"))
    return [s for s in snapshots(os.path.dirname(pvds[0])) if s[0] >= PITCH_T0 - 1e-9] if pvds else []


KELVIN = "Kelvin-Helmholtz"


def run_kelvin():
    if last_time("kelvin", "kelvin-helmholtz") < 259:
        fenice.run(KELVIN, "nx=1152", "ny=1306", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3", "t_end=260", "save_interval=1000000",
                   "write_interval_time=1.3", "device=gpu", out_root=os.path.join(OUT, "kelvin"))


def run_pitch():
    out = os.path.join(OUT, "pitch")
    snaps = pitch_snapshots()
    if snaps and snaps[-1][0] >= PITCH_T1 - PITCH_DT:
        return
    sets = (f"nx={PITCH_NX}", f"ny={PITCH_NX // 2}", f"amr_max_level={PITCH_LEVELS}")
    run_case(PITCH[0], out, *sets, f"t_end={PITCH_T0}")
    run_case(PITCH[0], out, *sets, f"t_end={PITCH_T1}", "resume=true", f"write_interval_time={PITCH_DT}")
    run_case(PITCH[0], out, *sets, "t_end=45", "resume=true", "write_interval_time=5")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def snapshots(case_dir):
    pvd = ET.parse(glob.glob(os.path.join(case_dir, "*.pvd"))[0]).getroot()
    return [(float(d.get("timestep")), os.path.join(case_dir, d.get("file"))) for d in pvd.iter("DataSet")]


def read_2d(path):
    """Cell fields of a 2-D .vtr as (ny, nx) arrays, plus the cell size."""
    root = ET.parse(path).getroot()
    nx, ny = (int(v) for v in root.find("RectilinearGrid").get("WholeExtent").split()[1:4:2])
    arr = lambda name: vtk_array(root.find(f'.//DataArray[@Name="{name}"]'))
    x = arr("x")
    vel = arr("Velocity").reshape(ny, nx, 3)
    return {"rho": arr("Density").reshape(ny, nx), "u": vel[..., 0], "v": vel[..., 1], "h": x[1] - x[0]}


def solid_mask(case_folder, shape):
    """The IBM cylinder of the case (same test as the solver: |centre - c| <= r)."""
    with open(os.path.join(ROOT, "cases", case_folder, "case.toml"), "rb") as f:
        cf = tomllib.load(f)
    ny, nx = shape
    lx, ly, ibm = cf["mesh"]["Lx"], cf["mesh"]["Ly"], cf["ibm"]
    xc = (np.arange(nx) + 0.5) * lx / nx
    yc = (np.arange(ny) + 0.5) * ly / ny
    X, Y = np.meshgrid(xc, yc)
    return np.sqrt((X - ibm["ibm_cx"]) ** 2 + (Y - ibm["ibm_cy"]) ** 2) <= ibm["ibm_radius"]


def vorticity(f):
    return np.gradient(f["v"], f["h"], axis=1) - np.gradient(f["u"], f["h"], axis=0)


def speed(f):
    return np.hypot(f["u"], f["v"])


def schlieren(f, gref, k=12.0):
    """Numerical schlieren exp(-k |grad rho| / gref) (Quirk 1994): 1 in smooth flow, 0 at shocks."""
    gy, gx = np.gradient(f["rho"], f["h"])
    return np.exp(-k * np.hypot(gx, gy) / gref)


WIDTH = {"cylinder": 1000, "supersonic": 840}   # GIF widths [px]; box-averaged from the mesh
SUP_VIEW = (1.0, 8.0, 3.0, 9.0)   # supersonic GIFs: x0, x1, y0, y1 of the part of the 8 x 12 box that is drawn


def frame(field, solid, vmin, vmax, width, fill=0.0):
    """Palette indices: 0..254 for the colormap, 255 for the solid.  The field (with
    `fill` inside the solid) and the solid mask are box-averaged to `width` pixels."""
    ny, nx = field.shape
    size = (width, round(width * ny / nx))
    f = np.where(solid, fill, field).astype(np.float32)
    f = np.asarray(Image.fromarray(f, "F").resize(size, Image.BOX))
    s = np.asarray(Image.fromarray(solid.astype(np.float32), "F").resize(size, Image.BOX)) >= 0.5
    idx = np.clip(np.rint((f - vmin) / (vmax - vmin) * 254), 0, 254).astype(np.uint8)
    idx[s] = 255
    return Image.fromarray(np.flipud(idx), "P")   # row 0 is y = 0: put it at the bottom


def write_gif(path, frames, cmap, solid_color, ms, hold_last_ms=None):
    pal = (np.array(plt.get_cmap(cmap)(np.linspace(0, 1, 255)))[:, :3] * 255).round().astype(np.uint8)
    pal = np.vstack([pal, np.array(to_rgb(solid_color)) * 255]).astype(np.uint8).ravel().tolist()
    for im in frames:
        im.putpalette(pal)
    durations = [ms] * len(frames)
    if hold_last_ms:
        durations[-1] = hold_last_ms
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False)
    print(f"[GIF] {os.path.relpath(path, ROOT)}  {frames[0].size[0]}x{frames[0].size[1]}, "
          f"{len(frames)} frames, {os.path.getsize(path) / 1e6:.1f} MB")


def one_period(snaps, probe):
    """Snapshots spanning the last full shedding period (upward zero crossings of the
    transverse velocity at `probe` = (j, i)), from t >= 1 after the hot start."""
    t = np.array([s[0] for s in snaps])
    vp = np.array([read_2d(p)["v"][probe] for _, p in snaps])
    vp -= vp[t >= 1.0].mean()
    up = [k for k in range(1, len(t)) if t[k] >= 1.0 and vp[k - 1] < 0 <= vp[k]]
    if len(up) < 2:
        raise RuntimeError("no full shedding period after t = 1: run longer")
    a, b = up[-2], up[-1]
    print(f"[CYL] shedding period {t[b] - t[a]:.3f} (t = {t[a]:.3f} .. {t[b]:.3f}, {b - a} snapshots)")
    return snaps[a:b]


def render_cylinder(n_frames):
    snaps = [s for s in snapshots(os.path.join(OUT, "cylinder", CYL[1])) if s[0] <= 3.0 + 1e-9]   # dense part
    first = read_2d(snaps[0][1])
    ny, nx = first["rho"].shape
    solid = solid_mask(CYL[1], (ny, nx))
    period = one_period(snaps, (ny // 2, int(nx * 0.6)))
    pick = [period[int(k)] for k in np.linspace(0, len(period), n_frames, endpoint=False)]
    fields = [read_2d(p) for _, p in pick]
    width = WIDTH["cylinder"]
    w = [vorticity(f) for f in fields]
    wmax = 0.5 * np.percentile(np.abs(w[0])[~solid], 99.9)   # saturate the boundary layer
    write_gif(os.path.join(IMG, "cylinder_vortices.gif"),
              [frame(x, solid, -wmax, wmax, width) for x in w], "RdBu_r", "#3a3a3a", 50)
    s = [speed(f) for f in fields]
    smax = max(np.percentile(x[~solid], 99.9) for x in s)
    write_gif(os.path.join(IMG, "cylinder_velocity.gif"),
              [frame(x, solid, 0, smax, width) for x in s], "magma", "#9aa0a6", 50)


# Figures of the README: the axes, labels and legend are drawn by matplotlib once per frame, the field is pasted into the axes as pixels.

def framed(plt, width_in, width_px, xlim, ylim, title, xlabel, ylabel, field, cmap=None, clim=None, label=None, legend=None):
    """One frame, `width_px` wide, built `width_in` inches wide (text sizes are those of the documentation's figures at that width).
    `field(w, h)` returns the (h, w, 3) uint8 pixels of the region xlim x ylim, row 0 at the top. Positions are fixed, so frames do not jitter."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    left, right, bottom, top = 0.50, (0.90 if cmap else 0.10), 0.42, (0.50 if legend else 0.28)
    w = width_in - left - right
    h = w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    height_in = bottom + h + top
    dpi = width_px / width_in
    with plt.rc_context({"figure.constrained_layout.use": False, "axes.grid": False}):
        fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
        ax = fig.add_axes([left / width_in, bottom / height_in, w / width_in, h / height_in])
        ax.set(xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel)
        ax.set_title(title, pad=20 if legend else 6)
        if cmap:
            cax = fig.add_axes([(left + w + 0.07) / width_in, bottom / height_in, 0.09 / width_in, h / height_in])
            fig.colorbar(ScalarMappable(Normalize(*clim), cmap), cax=cax).set_label(label)
        if legend:
            ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(legend), frameon=False,
                      borderaxespad=0.1, columnspacing=1.2)
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        box = ax.get_window_extent()
        x0, y0 = int(round(box.x0)), int(round(image.height - box.y1))
        pw, ph = int(round(box.width)), int(round(box.height))
        image.paste(Image.fromarray(field(pw, ph)), (x0, y0))
        ImageDraw.Draw(image).rectangle([x0 - 1, y0 - 1, x0 + pw, y0 + ph], outline=(0, 0, 0))
        plt.close(fig)
    return image


def write_rgb_gif(name, images, ms, hold_last_ms=None, budget_mb=12.0):
    """One palette for every frame, taken from four of them."""
    some = images[:: max(1, len(images) // 4)][:4]
    sample = Image.new("RGB", (some[0].width, sum(im.height for im in some)))
    for i, im in enumerate(some):
        sample.paste(im, (0, i * some[0].height))
    colours = sample.quantize(colors=253, method=Image.Quantize.MEDIANCUT).getpalette()[: 3 * 253]
    colours += [0] * (3 * 253 - len(colours)) + [255, 255, 255, 0, 0, 0]   # slots 253 and 254, however few colours the frames have
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours)
    frames = []
    for im in images:   # pure white and black are placed by hand (Pillow's lookup is approximate): a white background, black lettering
        rgb = np.asarray(im)
        index = np.array(im.quantize(palette=palette, dither=Image.Dither.NONE))
        index[(rgb == 255).all(axis=-1)] = 253
        index[(rgb == 0).all(axis=-1)] = 254
        frame = Image.fromarray(index, "P")
        frame.putpalette(colours)
        frames.append(frame)
    durations = [ms] * len(frames)
    if hold_last_ms:
        durations[-1] = hold_last_ms
    path = os.path.join(IMG, name)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    size = os.path.getsize(path) / 1e6
    print(f"[GIF] {os.path.relpath(path, ROOT)}  {frames[0].width}x{frames[0].height}, {len(frames)} frames, {size:.1f} MB"
          + (f"  [warn] above {budget_mb:g} MB" if size > budget_mb else ""))


def naca0012(t):
    """The airfoil of the pitching case at time t (chord 1, quarter chord at (3, 3), nose-up angle of ibm_omega from ibm_omega_from)."""
    with open(os.path.join(ROOT, "cases", PITCH[1], "case.toml"), "rb") as f:
        ibm = tomllib.load(f)["ibm"]
    a = max(min(t, ibm["ibm_omega_until"]) - ibm["ibm_omega_from"], 0.0) * -ibm["ibm_omega"]
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 201)))
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    px = np.concatenate([x[::-1], x[1:-1]]) - 0.25
    py = np.concatenate([yt[::-1], -yt[1:-1]])
    pts = np.column_stack([ibm["ibm_cx"] + px * np.cos(a) + py * np.sin(a), ibm["ibm_cy"] - px * np.sin(a) + py * np.cos(a)])
    return pts, np.degrees(a)


def to_pixels(pts, xlim, ylim, w, h):
    return [((x - xlim[0]) / (xlim[1] - xlim[0]) * w, (ylim[1] - y) / (ylim[1] - ylim[0]) * h) for x, y in pts]


def nearest(snaps, t0, t1, n):
    """n snapshots spread evenly over [t0, t1] (fewer when the run has fewer)."""
    pick = [s for s in snaps if t0 - 1e-9 <= s[0] <= t1 + 1e-9]
    return [pick[int(k)] for k in np.unique(np.rint(np.linspace(0, len(pick) - 1, n)).astype(int))]


def flow_and_lift(plt, field, title, t, time, lift, cmap, vmax, width_px=1280):
    """One frame: the vorticity pixels of `field` over 2.5 <= x <= 4.7, 2.35 <= y <= 3.65 beside Cl(t) up to t."""
    width_in = 6.3
    dpi = width_px / width_in
    w = 3.05                     # the flow panel, inches
    h = w * 1.3 / 2.2
    height_in = 0.42 + h + 0.32
    with plt.rc_context({"figure.constrained_layout.use": False}):
        fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
        ax = fig.add_axes([0.46 / width_in, 0.42 / height_in, w / width_in, h / height_in])
        ax.set(xlim=(2.5, 4.7), ylim=(2.35, 3.65), xlabel="$x/c$", ylabel="$y/c$")
        ax.grid(False)
        right = fig.add_axes([(0.46 + w + 0.55) / width_in, 0.42 / height_in, (width_in - w - 1.11) / width_in, h / height_in])
        right.plot(time, lift, color="#c4c4c4", linewidth=0.9)
        sofar = time <= t
        right.plot(time[sofar], lift[sofar], color=cmap(0.9))
        right.plot([t], [np.interp(t, time, lift)], "o", color="black", markersize=4)
        pad = 0.06 * (lift.max() - lift.min())
        right.set(xlim=(time[0], time[-1]), ylim=(lift.min() - pad, lift.max() + pad), xlabel=r"$t\, u_\mathrm{in}/c$", ylabel="$C_l$")
        fig.suptitle(title, y=1 - 0.04 / height_in, va="top")
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        box = ax.get_window_extent()
        x0, y0 = int(round(box.x0)), int(round(image.height - box.y1))
        pw, ph = int(round(box.width)), int(round(box.height))
        image.paste(Image.fromarray(field(pw, ph)), (x0, y0))
        ImageDraw.Draw(image).rectangle([x0 - 1, y0 - 1, x0 + pw, y0 + ph], outline=(0, 0, 0))
        plt.close(fig)
    return image


def write_webp(name, images, ms, hold_last_ms=None, quality=82):
    path = os.path.join(IMG, name)
    durations = [ms] * (len(images) - 1) + [hold_last_ms or ms]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, quality=quality, method=4)
    print(f"[WEBP] {os.path.relpath(path, ROOT)}  {images[0].width}x{images[0].height}, {len(images)} frames, {os.path.getsize(path) / 1e6:.1f} MB")


def render_kelvin(n_frames):
    """The vorticity over two wavelengths, from the last of the linear growth to the merged vortex."""
    plt = study.use_style()
    cmap = plt.get_cmap("magma")
    snaps = [s for s in snapshots(os.path.join(OUT, "kelvin", "kelvin-helmholtz")) if s[0] >= 90]
    if n_frames:
        snaps = nearest(snaps, 90, 260, n_frames)
    images = []
    for t, path in snaps:
        f = read_2d(path)
        w = np.gradient(f["u"], f["h"], axis=0) - np.gradient(f["v"], f["h"], axis=1)
        ny = w.shape[0]
        w = np.hstack([w, w])[ny // 4:ny - ny // 4]

        def field(pw, ph):
            shade = np.clip(w[::-1] / 0.2, 0, 1)
            return np.asarray(Image.fromarray((cmap(shade)[..., :3] * 255).astype(np.uint8)).resize((pw, ph), Image.Resampling.LANCZOS))
        images.append(framed(plt, 6.3, 1600, (0, 2 * 14.1319), (4, 12), rf"$t = {t:.0f}$", r"$x/\delta$", r"$y/\delta$", field, cmap, (0, 0.2), "vorticity"))
    write_webp("kelvin_helmholtz_rollup.webp", images, 60, 1200, quality=92)


# means of the static run at 15 degrees (the table of the case page)
STATIC_15 = {"Cl": 0.7073, "Cd": 0.2929, "Cm": -0.0425}


def fast_pitch_figures(plt, snaps, history, vorticity_field, cmap):
    """The loads of the fast pitch-up from just before the motion to the end, and the dynamic stall: the flow at four marked times of the lift."""
    t = history["t"]
    use = t >= PITCH_T0
    angle = np.array([naca0012(x)[1] for x in t[use][::20]])
    fig, axes = plt.subplots(4, 1, figsize=(study.FULL, 5.2), sharex=True, height_ratios=(0.6, 1, 1, 1))
    axes[0].plot(t[use][::20], angle)
    axes[0].set_ylabel(r"$\alpha$ [deg]")
    for ax, key, label in zip(axes[1:], ("Cl", "Cd", "Cm"), ("$C_l$", "$C_d$", "$C_m$")):
        ax.plot(t[use], history[key][use], lw=0.9)
        ax.axhline(STATIC_15[key], color="k", ls=":", lw=1.0)
        ax.set_ylabel(label)
    axes[-1].set(xlabel=r"$t\,u_{\rm in}/c$", xlim=(PITCH_T0, t[-1]))
    study.save(fig, "airfoil_pitch", "airfoil_pitch_fast.png", docs=True)
    plt.close(fig)

    marks = [(14.5, "before the motion"), (16.0, "turning, flow attached"), (18.5, "vortex growing, lift high"), (20.0, "vortex at the trailing edge, lift lost")]
    fig = plt.figure(figsize=(study.FULL, 4.75), layout="none")
    top = fig.add_axes([0.09, 0.66, 0.89, 0.31])
    window = (t >= PITCH_T0) & (t <= 26)
    top.plot(t[window], history["Cl"][window], lw=1.0, color="#1b5361")
    top.axhline(STATIC_15["Cl"], color="k", ls=":", lw=1.0)
    top.set(xlim=(PITCH_T0, 26), ylabel="$C_l$", xlabel=r"$t\,u_{\rm in}/c$")
    for k, (when, what) in enumerate(marks):
        at, path = min(snaps, key=lambda s: abs(s[0] - when))
        lift = float(np.interp(at, t, history["Cl"]))
        top.plot([at], [lift], "o", color="#b64e40", ms=5, zorder=5)
        top.annotate("abcd"[k], (at, lift), xytext=(5, 5), textcoords="offset points")
        ax = fig.add_axes([0.02 + 0.49 * (k % 2), 0.29 - 0.285 * (k // 2), 0.47, 0.235])
        outline, alpha = naca0012(at)
        ax.imshow(vorticity_field(fenice.read_vtu(path), outline, (2.5, 5.1), (2.45, 3.55))(1100, 465), extent=(2.5, 5.1, 2.45, 3.55), aspect="auto", interpolation="bilinear")
        ax.set(xticks=[], yticks=[])
        ax.set_title(rf"({'abcd'[k]}) $t = {at:.1f}$, {what}", pad=3)
    path = os.path.join(IMG, "airfoil_pitch_stall.webp")
    fig.savefig(os.path.join(OUT, "stall.png"), dpi=260)
    Image.open(os.path.join(OUT, "stall.png")).convert("RGB").save(path, quality=90)
    plt.close(fig)
    print("[WEBP]", os.path.relpath(path, ROOT))


def velocity_on_pixels(leaves, xlim, ylim, w, h):
    """The leaf velocities at the pixel centres (row 0 at the top) and the pixel coordinates. Level by level: the coarser levels interpolated by cubic splines, the leaves of the level put over them."""
    from scipy.ndimage import map_coordinates
    level = leaves["level"].astype(int)
    h0 = float((leaves["x1"] - leaves["x0"]).max())
    i0, i1 = max(0, int((xlim[0] - 0.3) / h0)), int((xlim[1] + 0.3) / h0)
    j0, j1 = max(0, int((ylim[0] - 0.3) / h0)), int((ylim[1] + 0.3) / h0)
    values = []
    for n in range(level.max() + 1):
        k = level == n
        size = h0 / 2 ** n
        i = np.rint(leaves["x0"][k] / size).astype(int) - i0 * 2 ** n
        j = np.rint(leaves["y0"][k] / size).astype(int) - j0 * 2 ** n
        grid = np.full((2, (j1 - j0) * 2 ** n, (i1 - i0) * 2 ** n), np.nan)
        inside = (i >= 0) & (i < grid.shape[2]) & (j >= 0) & (j < grid.shape[1])
        grid[:, j[inside], i[inside]] = leaves["Velocity"][k][inside, :2].T
        values.append(grid)
    for coarse, fine in zip(values[-2::-1], values[:0:-1]):   # a refined cell: the mean of its four children
        mean = 0.25 * (fine[:, ::2, ::2] + fine[:, 1::2, ::2] + fine[:, ::2, 1::2] + fine[:, 1::2, 1::2])
        coarse[:] = np.where(np.isnan(coarse), mean, coarse)
    full = values[0]
    for grid in values[1:]:
        at = np.meshgrid(*((np.arange(m) - 0.5) / 2 for m in grid.shape[1:]), indexing="ij")
        full = np.where(np.isnan(grid), [map_coordinates(q, at, order=3, mode="nearest") for q in full], grid)
    size = h0 / 2 ** (len(values) - 1)
    gx = xlim[0] + (np.arange(w) + 0.5) * (xlim[1] - xlim[0]) / w
    gy = ylim[1] - (np.arange(h) + 0.5) * (ylim[1] - ylim[0]) / h
    at = np.meshgrid((gy - j0 * h0) / size - 0.5, (gx - i0 * h0) / size - 0.5, indexing="ij")
    return [map_coordinates(q, at, order=1) for q in full], gx, gy


def render_pitch(n_frames):
    """The parts of the pitching airfoil side by side, one process each."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(render_pitch_part, ("vorticity", "lift", "stills", "mesh"), [n_frames] * 4))


def render_pitch_part(part, n_frames):
    from matplotlib.patches import Patch
    plt = study.use_style()
    snaps = pitch_snapshots()
    head = r"NACA 0012, Re = 1000: $t = %.1f$, $\alpha = %.1f^\circ$"

    # vorticity: the leaf velocities interpolated to the pixels (no blocks on the coarse leaves), then differentiated there
    xlim, ylim = (1.5, 8.5), (2.0, 4.0)
    cmap = plt.get_cmap("RdBu_r")
    lim = []

    def vorticity_field(leaves, outline, xlim=xlim, ylim=ylim):
        def field(w, h):
            (u, v), gx, gy = velocity_on_pixels(leaves, xlim, ylim, w, h)
            om = np.gradient(v, gx, axis=1) - np.gradient(u, gy, axis=0)
            if not lim:
                lim.append(float(np.ceil(0.5 * np.percentile(np.abs(om), 99.5))))
            image = Image.fromarray((cmap(np.clip(0.5 + 0.5 * om / lim[0], 0, 1))[..., :3] * 255).astype(np.uint8))
            ImageDraw.Draw(image).polygon(to_pixels(outline, xlim, ylim, w, h), fill=(0, 0, 0))
            return np.asarray(image)
        return field

    pick = nearest(snaps, PITCH_T0, PITCH_T0 + 13.0, n_frames or 100)
    mid = fenice.read_vtu(pick[len(pick) // 2][1])   # the colour range, from the middle of the window
    vorticity_field(mid, naca0012(pick[len(pick) // 2][0])[0])(600, 170)
    if part == "vorticity":
        images = []
        for t, path in pick:
            outline, alpha = naca0012(t)
            images.append(framed(plt, 6.3, 1280, xlim, ylim, head % (t, alpha), "$x/c$", "$y/c$",
                                 vorticity_field(fenice.read_vtu(path), outline), cmap, (-lim[0], lim[0]), r"$\omega c / u_\mathrm{in}$"))
        write_rgb_gif("airfoil_pitch_vorticity.gif", images, 65)

    # left: the flow round the airfoil; right: the lift coefficient so far
    monitor = glob.glob(os.path.join(OUT, "pitch", "*", "*_monitor.csv"))[0]
    history = np.genfromtxt(monitor, delimiter=",", names=True)
    t_end = pick[-1][0]
    window = (history["t"] >= PITCH_T0) & (history["t"] <= t_end)
    time, lift = history["t"][window], history["Cl"][window]
    if part == "lift":
        images = []
        for t, path in pick:
            outline, alpha = naca0012(t)
            images.append(flow_and_lift(plt, vorticity_field(fenice.read_vtu(path), outline, (2.5, 4.7), (2.35, 3.65)),
                                        head % (t, alpha), t, time, lift, cmap, lim[0]))
        write_webp("airfoil_pitch_lift.webp", images, 65)
    if part == "stills":
        lim[0] = 20.0   # wide enough to see the inside of the vortices
        fast_pitch_figures(plt, snaps, history, vorticity_field, cmap)
    if part != "mesh":
        return

    # the leaves round the airfoil: colour = level, lines = leaf edges, drawn on the pixel grid
    xlim, ylim = (2.7, 3.8), (2.75, 3.25)
    colours = [(255, 255, 255), (190, 212, 232), (100, 150, 200), (30, 70, 130)]
    handles = [Patch(facecolor=np.array(c) / 255, edgecolor="#555555", linewidth=0.5, label=f"level {k}")
               for k, c in enumerate(colours[:PITCH_LEVELS + 1])]

    def mesh_field(leaves, outline):
        def field(w, h):
            image = Image.new("RGB", (w, h), "white")
            draw = ImageDraw.Draw(image)
            sel = (leaves["x1"] > xlim[0]) & (leaves["x0"] < xlim[1]) & (leaves["y1"] > ylim[0]) & (leaves["y0"] < ylim[1])
            for x0, x1, y0, y1, level in zip(*(leaves[k][sel] for k in ("x0", "x1", "y0", "y1", "level"))):
                (a, b), (c, d) = to_pixels([(x0, y1), (x1, y0)], xlim, ylim, w, h)
                draw.rectangle([round(a), round(b), round(c), round(d)], fill=colours[min(int(level), 3)], outline=(120, 135, 150))
            draw.polygon(to_pixels(outline, xlim, ylim, w, h), fill=(0, 0, 0))
            return np.asarray(image)
        return field

    images = []
    for t, path in nearest(snaps, PITCH_T0, PITCH_T1, n_frames or 80):
        outline, alpha = naca0012(t)
        images.append(framed(plt, 5.0, 1600, xlim, ylim, head % (t, alpha), "$x/c$", "$y/c$",
                             mesh_field(fenice.read_vtu(path), outline), legend=handles))
    write_rgb_gif("airfoil_pitch_mesh.gif", images, 200)
    at20 = min(snaps, key=lambda s: abs(s[0] - 20.0))   # the leaf counts the case page quotes
    levels = np.bincount(fenice.read_vtu(at20[1])["level"].astype(int))
    print(f"[PITCH] t = {at20[0]:.2f}: {levels.sum()} leaves, per level {levels.tolist()}")


def render_supersonic(n_frames):
    snaps = snapshots(os.path.join(OUT, "supersonic", SUP[1]))
    pick = [snaps[int(k)] for k in np.rint(np.linspace(0, len(snaps) - 1, n_frames))]
    fields = [read_2d(p) for _, p in pick]
    solid = solid_mask(SUP[1], fields[0]["rho"].shape)
    gy, gx = np.gradient(fields[-1]["rho"], fields[-1]["h"])
    gref = np.percentile(np.hypot(gx, gy)[~solid], 99.9)
    width = WIDTH["supersonic"]
    # Only the region of interest is drawn: the body, the bow shock and the wake (the box is much larger so that the
    # transmissive sides do not reflect the shock; the fields are computed on the whole mesh, then cut)
    ny, nx = solid.shape
    x0, x1, y0, y1 = SUP_VIEW
    with open(os.path.join(ROOT, "cases", SUP[1], "case.toml"), "rb") as fh:
        mesh = tomllib.load(fh)["mesh"]
    cut = (slice(int(round(y0 / mesh["Ly"] * ny)), int(round(y1 / mesh["Ly"] * ny))),
           slice(int(round(x0 / mesh["Lx"] * nx)), int(round(x1 / mesh["Lx"] * nx))))
    solid_v = solid[cut]
    # the field alone, for the gallery and home-page tiles (they crop to 16:10: axes and title would be cut)
    write_gif(os.path.join(IMG, "supersonic_cylinder_field.gif"),
              [frame(schlieren(f, gref)[cut], solid_v, 0, 1, width, 1.0) for f in fields], "gray", "#56677a", 80, 1500)
    plt = study.use_style()

    def schlieren_field(values):
        def field(w, h):
            grey = Image.fromarray(np.where(solid_v, 1.0, values).astype(np.float32), "F").resize((w, h), Image.BOX)
            body = np.asarray(Image.fromarray(solid_v.astype(np.float32), "F").resize((w, h), Image.BOX)) >= 0.5
            rgb = np.repeat(np.clip(np.asarray(grey) * 255, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
            rgb[body] = (86, 103, 122)
            return np.flipud(rgb).copy()
        return field

    write_rgb_gif("supersonic_cylinder_schlieren.gif",
                  [framed(plt, 3.1, 1000, (x0, x1), (y0, y1), r"Mach 2 cylinder: $t = %.2f$" % t, "$x$", "$y$",
                          schlieren_field(schlieren(f, gref)[cut])) for (t, _), f in zip(pick, fields)], 80, 1500)
    s = [speed(f)[cut] for f in fields]
    smax = max(np.percentile(x[~solid_v], 99.9) for x in s)
    write_gif(os.path.join(IMG, "supersonic_cylinder_velocity.gif"),
              [frame(x, solid_v, 0, smax, width) for x in s], "magma", "#9aa0a6", 80, 1500)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["run", "render"])
    ap.add_argument("--frames", type=int, default=0, help="frames per GIF (default: 48; pitching airfoil 100 and 80)")
    ap.add_argument("--only", nargs="+", choices=["cylinder", "supersonic", "pitch", "kelvin"], default=["cylinder", "supersonic", "pitch", "kelvin"])
    args = ap.parse_args()
    for what in args.only:
        if args.stage == "run":
            {"cylinder": run_cylinder, "supersonic": run_supersonic, "pitch": run_pitch, "kelvin": run_kelvin}[what]()
        elif what in ("pitch", "kelvin"):
            {"pitch": render_pitch, "kelvin": render_kelvin}[what](args.frames)
        else:
            {"cylinder": render_cylinder, "supersonic": render_supersonic}[what](args.frames or 48)


if __name__ == "__main__":
    main()
