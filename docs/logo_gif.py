"""The GIF of the case "IBM Blast Waves on the Logo": numerical schlieren of the density, the body drawn flat from its polygon.

    python logo_gif.py RUN_FOLDER OUT.gif [--width 720] [--frames 51] [--style 3|2|1] [--palette blue|green] [--colors 255] [--sheet FILE.png]

RUN_FOLDER holds the .pvd of the run (or the folder above it); the case folder (case.toml, logo.dat) is read from $FENICE_SRC/cases/ibm_blast_logo
(default: the repository this file is in). Every frame: |grad rho| from the full mesh, box-averaged to the GIF width; the body is the polygon of logo.dat placed as the
solver places it (ibm_chord, ibm_cx, ibm_cy), rasterised with 4 x 4 samples per pixel; one fixed 255-colour palette for all frames (the card: --width 560 --colors 48, about 4 MB).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from PIL import Image

import fenice

try:
    import tomllib
except ImportError:     # Python before 3.11
    import tomli as tomllib


def palette_map(name):
    """Diverging colour map of the vorticity, white at zero: counter-clockwise (positive) red; clockwise blue, or dark green for the Christmas card."""
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap
    if name == "green":
        return LinearSegmentedColormap.from_list("red_green", ["#0b5a2a", "#ffffff", "#c8102e"])
    return colormaps["RdBu_r"]


OMEGA0 = 12.0      # vorticity of the compression: tanh(omega / OMEGA0) (the 90th to 99th percentile of |omega| in the run)


def placed_polygon(case_dir):
    cfg = tomllib.loads((case_dir / "case.toml").read_text(encoding="utf-8"))
    ibm = cfg["ibm"]
    rows = [l.split() for l in (case_dir / ibm["ibm_file"]).read_text().splitlines()[1:] if l.strip()]
    pts = np.array(rows, float)
    if np.allclose(pts[0], pts[-1]): pts = pts[:-1]
    i = int(np.argmin(pts[:, 0])); x0, y0 = pts[i]; c = pts[:, 0].max() - x0       # what load_airfoil does: leftmost vertex at the origin, width 1
    u = (pts - [x0, y0]) / c
    ch = ibm["ibm_chord"]
    xy = np.column_stack([ibm["ibm_cx"] + (u[:, 0] - 0.25) * ch, ibm["ibm_cy"] + u[:, 1] * ch])    # place_airfoil with no angle of attack
    return xy, cfg["mesh"]["Lx"], cfg["mesh"]["Ly"]


def solid_fraction(xy, lx, ly, w, h, ss=4):
    gx = (np.arange(w * ss) + 0.5) / (w * ss) * lx
    gy = ly - (np.arange(h * ss) + 0.5) / (h * ss) * ly                              # image rows run downwards
    X, Y = np.meshgrid(gx, gy)
    inside = MPath(xy).contains_points(np.column_stack([X.ravel(), Y.ravel()])).reshape(h * ss, w * ss)   # slits cancel: winding number 1 inside
    return inside.reshape(h, ss, w, ss).mean((1, 3))


def box(a, w, h):
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), Image.BOX))


def style_colour(rho, g, solid, style, om=None, palette="blue"):
    """rho: density on the GIF grid, g: schlieren darkness in [0, 1] (box-averaged from the full mesh), om: vorticity on the GIF grid (style 3)."""
    from matplotlib import colormaps
    if style == 3:      # black schlieren, its opacity the darkness g, over the vorticity (signed, compressed by tanh, white at zero)
        o0, k = (5.0, 1.0) if palette == "green" else (OMEGA0, 0.85)       # the card is more saturated: a lower omega0 and the full tint
        tint = palette_map(palette)(0.5 + 0.5 * np.tanh(om / o0))[..., :3]
        base = 1.0 - k * (1.0 - tint)
        rgb = base * (1.0 - g)[..., None]
    elif style == 1:      # black on white, the body black: the logo's own colours (style 2, the default: a pale tint by density under the lines)
        v = 1.0 - 0.92 * g
        rgb = np.stack([v, v, v], -1)
    else:               # a pale tint by density under the schlieren lines
        t = np.clip(0.5 + 0.5 * np.log(np.maximum(rho, 1e-3)) / np.log(6.0), 0, 1)
        tint = colormaps["RdBu_r"](0.5 + 0.38 * (t - 0.5) * 2)[..., :3]
        base = 1.0 - 0.5 * (1.0 - tint)
        rgb = base * (1.0 - 0.9 * g)[..., None]
    k = solid[..., None]
    return rgb * (1 - k) + np.array([0.0, 0.0, 0.0]) * k


def frames_of(run, n):
    pvd = next(Path(run).glob("**/*.pvd"))                                          # the run folder or the case output folder
    fr = [(t, p) for t, p in fenice.read_pvd(pvd) if Path(p).exists()]
    idx = np.unique(np.rint(np.linspace(0, len(fr) - 1, min(n, len(fr)))).astype(int))
    return [fr[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--width", type=int, default=720); ap.add_argument("--frames", type=int, default=51)
    ap.add_argument("--style", type=int, default=3); ap.add_argument("--palette", choices=("blue", "green"), default="blue"); ap.add_argument("--colors", type=int, default=255); ap.add_argument("--sheet"); ap.add_argument("--case-dir")
    a = ap.parse_args()
    src = Path(os.environ["FENICE_SRC"]) if "FENICE_SRC" in os.environ else next(p for p in Path(__file__).resolve().parents if (p / "cases").is_dir())
    case_dir = Path(a.case_dir) if a.case_dir else src / "cases" / "ibm_blast_logo"
    xy, lx, ly = placed_polygon(case_dir)
    w = a.width; h = int(round(w * ly / lx))
    solid = solid_fraction(xy, lx, ly, w, h)
    sel = frames_of(a.run, a.frames); print(f"{len(sel)} frames of {len(list(Path(a.run).glob('**/*.pvd')))} pvd, {w} x {h}", flush=True)
    imgs, gmax = [], None
    for k, (t, path) in enumerate(sel):
        d = fenice.read_vtr(path); rho = d["Density"]
        dy, dx = ly / rho.shape[0], lx / rho.shape[1]
        gy, gx = np.gradient(rho[::-1], dy, dx)                                       # rows flipped: image orientation
        g = np.hypot(gx, gy) / rho[::-1]
        # a fixed scale for all frames (a frame-wise maximum would make the picture flicker): 10 % of the gradient of a density jump of 1 over 3 cells
        gs = 1.0 / (3.0 * dx)
        dark = 1.0 - np.exp(-g / (0.35 * gs))
        om = None
        if a.style == 3:
            vel = d["Velocity"][::-1]
            om = box(np.gradient(vel[..., 1], dx, axis=1) - np.gradient(vel[..., 0], dy, axis=0) * -1.0, w, h)   # rows flipped, so d/dy changes sign
        imgs.append((t, style_colour(box(rho[::-1], w, h), box(dark, w, h), solid, a.style, om, a.palette)))
    pal_src = Image.new("RGB", (w, h * 4))
    for j, (t, im) in enumerate(imgs[:: max(1, len(imgs) // 4)][:4]):
        pal_src.paste(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)), (0, j * h))
    pal = pal_src.quantize(colors=a.colors, method=Image.Quantize.MEDIANCUT)
    gif = [Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).quantize(palette=pal, dither=Image.Dither.NONE) for t, im in imgs]
    if a.sheet:
        n = min(6, len(imgs)); pick = np.rint(np.linspace(0, len(imgs) - 1, n)).astype(int)
        sheet = Image.new("RGB", (w * 3, h * 2))
        for q, i in enumerate(pick):
            sheet.paste(Image.fromarray((np.clip(imgs[i][1], 0, 1) * 255).astype(np.uint8)), ((q % 3) * w, (q // 3) * h))
        sheet.save(a.sheet); print("sheet", a.sheet)
    if a.out != "-":
        gif[0].save(a.out, save_all=True, append_images=gif[1:], duration=[700] + [80] * (len(gif) - 2) + [1500], loop=0, optimize=False)
        print(f"[GIF] {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB, {len(gif)} frames)")


if __name__ == "__main__":
    main()
