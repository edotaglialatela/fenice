"""Explanatory schematics of the documentation (docs/img/ibm_*.png, amr_*, mpi_*) and the landing-page background.

    python docs/schematics.py            # every figure
    python docs/schematics.py fresh      # only the figures whose name contains "fresh"

Needs numpy and matplotlib. Nothing is simulated: the cells are classified with the rules of the
solver (the cut cells come from an exact clip of each cell square by the body polygon, a circle's
256-gon; a small cell has a fluid fraction below 1/2, a sliver below 0.05; the image point of a ghost
value lies at max(1.5 h, d + h) along the wall normal), so each picture shows the construction the
pages describe.

Figures:
  ibm_cut_overview.png     a body on the mesh: fluid, cut, small and sliver cells, the solid cells with ghost values
  ibm_cut_cell.png         one cut cell: fluid fraction, wetted faces, wall vector, centroid, and its balance
  ibm_cut_redistribution.png  a small cell and the neighbourhood its state is redistributed over
  ibm_cut_loads.png        the loads: the sum of the wall terms of the cut cells
  ibm_cut_motion.png       a moving wall: swept volume, covered and uncovered cells
  ibm_cut_sphere.png       a sphere as a subdivided icosahedron and its slice by a grid plane
  ibm_ghost_geometry.png   ghost values of a solid cell: wall point, image point and the velocity line through the wall
  ibm_kinematics.png       the rigid-body wall velocity of a pitching airfoil and the rest / turn / hold angle
  ibm_coupling.png         the fluid and the body exchange pose, wall velocity and load through the surface
  ibm_step.png             one coupled step n -> n+1: explicit, no sub-iterations
  amr_coarse_fine.png      a coarse-fine face: one face per fine leaf, the virtual cell, the flux register
  amr_subcycling.png       the order in which three levels advance in one coarse step
  mpi_strips.png           y-strips with their two-row halo, and x-strips for a flat mesh
  site_streamlines.svg     the landing-page background: potential flow past a cylinder, symmetric about it
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Circle

IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "img")
DPI = 250
sys.path.insert(0, os.path.join(os.path.dirname(IMG), "..", "python"))
from fenice import study  # noqa: E402  (the figure style of the documentation and the paper)

FULL = study.FULL   # every schematic is drawn at the text width, so its text prints at the size of the page's text

FLUID = "#ffffff"
SOLID = "#c9ced6"
DEEP = "#9aa3ae"
GHOST = "#f0a35e"
FRESH = "#5fb3e6"
WALL = "#1f3a5f"
ACCENT = "#c0392b"
GREEN = "#27864a"
GRID = "#b8bec7"
SMALL_INK = "#b0581b"   # text in the colour of the small cells

study.use_style()
plt.rcParams.update({"axes.grid": False, "figure.constrained_layout.use": False,   # drawings fill the width
                     "figure.subplot.left": 0.01, "figure.subplot.right": 0.99, "figure.subplot.bottom": 0.02,
                     "figure.subplot.top": 0.98})


def fit_width(fig, width=FULL):
    """Scale the figure (drawing, not text) until its tight bounding box is `width` wide: the text then prints at its size."""
    for _ in range(6):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        r = width / bb.width
        if abs(r - 1) < 0.005:
            break
        w, h = fig.get_size_inches()
        fig.set_size_inches(w * r, h * r)


def save(fig, name):
    """docs/img/<stem>.svg for the pages; the .png and .pdf (for the paper) go to results/schematics/."""
    fit_width(fig)
    out = os.path.join(os.path.dirname(IMG), "..", "results", "schematics")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, name)
    fig.savefig(png, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    study.save_vector(fig, png)
    svg = os.path.join(IMG, os.path.splitext(name)[0] + ".svg")
    os.replace(os.path.splitext(png)[0] + ".svg", svg)
    from PIL import Image
    saved = Image.open(png).size[0] / DPI
    plt.close(fig)
    warn = f"  [WARN saved {saved:.2f} in wide, not {FULL}]" if abs(saved / FULL - 1) > 0.02 else ""
    print("wrote", os.path.relpath(svg) + warn)


def arrow(ax, p, q, color="k", lw=1.4, style="-|>", ms=10, z=5, **kw):
    ax.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, **kw))


def dim(ax, p, q, text, off, color="k", fs=11):
    """A dimension line from p to q, its label shifted by off from the middle."""
    arrow(ax, p, q, color=color, lw=0.9, style="<|-|>", ms=7)
    m = (np.asarray(p) + np.asarray(q)) / 2 + np.asarray(off)
    ax.text(m[0], m[1], text, color=color, ha="center", va="center", fontsize=fs, zorder=7)


def naca00(t, n=200):
    """A symmetric 4-digit section of unit chord, leading edge at x = 0 (closed trailing edge)."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    return np.concatenate([x[::-1], x[1:]]), np.concatenate([yt[::-1], -yt[1:]])


def cells(ax, nx, ny, x0, y0, h, colour, lw=0.6):
    for j in range(ny):
        for i in range(nx):
            ax.add_patch(Rectangle((x0 + i * h, y0 + j * h), h, h, fc=colour(i, j), ec=GRID, lw=lw, zorder=1))


def classify(inside, nx, ny):
    """solid mask and ghost mask (solid with a fluid cell in the 5 x 5 box) of a cell array."""
    s = np.array([[inside(i, j) for i in range(nx)] for j in range(ny)])
    g = np.zeros_like(s)
    for j in range(ny):
        for i in range(nx):
            if s[j, i]:
                box = s[max(j - 2, 0):j + 3, max(i - 2, 0):i + 3]
                g[j, i] = not box.all()
    return s, g


# ------------------------------------------------------------------ the wall page

def ghost_geometry():
    h = 1.0
    nx, ny = 9, 9
    cx, cy, R = 2.0, -6.5, 10.6   # a large circle: the wall crosses the window as a gentle arc
    inside = lambda i, j: (i + 0.5 - cx) ** 2 + (j + 0.5 - cy) ** 2 < R * R
    s, g = classify(inside, nx, ny)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.9), gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.12})
    cells(ax, nx, ny, 0, 0, h, lambda i, j: (GHOST if g[j, i] else DEEP) if s[j, i] else FLUID)
    th = np.linspace(np.pi / 4, 3 * np.pi / 4, 400)
    ax.plot(cx + R * np.cos(th), cy + R * np.sin(th), color=WALL, lw=1.56, zorder=3)
    ax.text(2.25, 0.3, r"$\Omega_b$", fontsize=10.5, zorder=4)
    ax.text(7.35, 6.0, r"$\Omega_f$", fontsize=10.5, zorder=4)
    ax.text(2.15, cy + np.sqrt(R * R - (2.4 - cx) ** 2) + 0.2, r"$\Gamma$", color=WALL, fontsize=10.5, zorder=4)

    gi, gj = 5, 2                                 # the ghost cell shown
    assert s[gj, gi] and g[gj, gi]
    xg = np.array([gi + 0.5, gj + 0.5])
    v = xg - [cx, cy]
    n = v / np.linalg.norm(v)
    xw = np.array([cx, cy]) + R * n
    dg = np.linalg.norm(xw - xg)
    di = max(1.5 * h, dg + h)
    xi = xw + di * n
    # the four fluid cells of the bilinear interpolation around the image point
    i0, j0 = int(np.floor(xi[0] - 0.5)), int(np.floor(xi[1] - 0.5))
    for (a, b) in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        assert not s[j0 + b, i0 + a]
        c = np.array([i0 + a + 0.5, j0 + b + 0.5])
        ax.plot([xi[0], c[0]], [xi[1], c[1]], color=GREEN, lw=0.52, ls=":", zorder=4)
        ax.plot(*c, "s", color=GREEN, ms=3.5, zorder=5)
    ax.plot([xg[0], xi[0]], [xg[1], xi[1]], color="k", lw=0.52, ls="--", zorder=4)
    ax.plot(*xg, "o", color=ACCENT, ms=4.9, zorder=6)
    ax.plot(*xw, "o", color=WALL, ms=4.2, zorder=6)
    ax.plot(*xi, "o", color=GREEN, ms=4.9, mfc="white", mew=2, zorder=6)
    t = np.array([n[1], -n[0]])                   # the tangent pointing right
    dim(ax, xg + 0.55 * t, xw + 0.55 * t, r"$d_g$", 0.3 * t)
    dim(ax, xw + 0.55 * t, xi + 0.55 * t, r"$d_i$", 0.3 * t)
    arrow(ax, xw - 1.3 * t, xw - 1.3 * t + 0.8 * n, color=WALL, lw=1.04)
    ax.text(*(xw - 1.3 * t + 0.85 * n + [-0.3, 0.0]), r"$\mathbf{n}$", color=WALL, fontsize=9, zorder=6)
    ax.text(*(xg + [-0.75, -0.3]), r"$\mathbf{x}_g$", color=ACCENT, fontsize=9.5, zorder=6)
    ax.text(*(xw + [-0.85, 0.25]), r"$\mathbf{x}_w$", color=WALL, fontsize=9.5, zorder=6)
    ax.text(*(xi + [0.15, 0.15]), r"$\mathbf{x}_i$", color=GREEN, fontsize=9.5, zorder=6)
    ax.set_xlim(1.95, 8.05)   # the ghost cell, its wall point and the image stencil
    ax.set_ylim(-0.05, 6.55)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) ghost cell, wall point, image point", loc="left")
    handles = [Rectangle((0, 0), 1, 1, fc=c, ec=GRID) for c in (FLUID, GHOST, DEEP)]
    handles += [plt.Line2D([], [], marker="s", ls="", color=GREEN, ms=3.5)]
    ax.legend(handles, ["fluid", r"ghost ($\mathcal{G}$)", "deep solid (reset)", "image stencil"],
              loc="upper left", bbox_to_anchor=(0.0, -0.01), ncol=2, frameon=False, handlelength=1.2, columnspacing=1.0)

    # right: the velocity along the normal line
    ui, uw = 1.0, 0.25
    s_ = dg / di
    ug = uw - s_ * (ui - uw)
    bx.axvline(0, color=WALL, lw=1.56)
    bx.axhline(0, color="0.6", lw=0.39)
    bx.axvspan(-dg - 0.3, 0, color=SOLID, alpha=0.5, lw=0)
    bx.plot([-dg, di], [ug, ui], color="k", lw=0.85, ls="--")
    bx.plot([-dg], [ug], "o", color=ACCENT, ms=5.6)
    bx.plot([di], [ui], "o", color=GREEN, ms=5.6, mfc="white", mew=2)
    bx.plot([0], [uw], "o", color=WALL, ms=4.9)
    bx.text(-dg - 0.2, ug - 0.12, r"$\mathbf{u}_g=\mathbf{u}_w-\varsigma\,(\mathbf{u}_i-\mathbf{u}_w)$", fontsize=8, color=ACCENT, va="top")
    bx.text(di - 0.1, ui + 0.12, r"$\mathbf{u}_i$ (interpolated)", fontsize=8, color=GREEN, ha="right")
    bx.text(0.12, uw - 0.06, r"$\mathbf{u}_w$ on $\Gamma$", fontsize=8, color=WALL, va="top")
    bx.text(-dg / 2 - 0.15, 1.25, "solid", ha="center", color="0.35")
    bx.text(di / 2, 1.25, "fluid", ha="center", color="0.35")
    bx.text(0.98, 0.04, r"$\varsigma=d_g/d_i,\quad d_i\geq\max(1.5h,\ d_g+h)$" + "\n" + r"$\rho_g=\rho_i,\quad p_g=p_i$",
            transform=bx.transAxes, ha="right", va="bottom", fontsize=8)
    bx.set_xlim(-dg - 0.3, di + 0.3)
    bx.set_ylim(-1.45, 1.45)
    bx.set_xticks([-dg, 0, di], [r"$-d_g$", "0", r"$d_i$"])
    bx.set_yticks([])
    bx.set_xlabel("distance along the normal")
    bx.set_title(r"(b) velocity along the normal (no slip)", loc="left")
    for sp in ("top", "right", "left"):
        bx.spines[sp].set_visible(False)
    save(fig, "ibm_ghost_geometry.png")


# ------------------------------------------------------------------ the cut-cell wall (geometry as the solver builds it)

CUT = "#8fc5cf"      # a cut cell's fluid part
SMALL = "#f0a35e"    # a small cut cell (alpha < 1/2)
SLIVER = "#c0392b"   # a sliver (alpha < 0.05)
BODY = "#d5d9df"     # the body drawn over the cells


def circle_polygon(c, r, n=256):
    """The body polygon of a circle: its regular n-gon (as the solver uses)."""
    th = 2 * np.pi * np.arange(n) / n
    return np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], axis=1)


def clip_box(poly, x0, x1, y0, y1):
    """Sutherland-Hodgman: a convex polygon clipped to an axis-aligned box."""
    out = list(map(tuple, poly))
    for axis, val, keep_above in ((0, x0, True), (0, x1, False), (1, y0, True), (1, y1, False)):
        pts, out = out, []
        if not pts:
            break
        inside = (lambda p: p[axis] >= val) if keep_above else (lambda p: p[axis] <= val)
        for k in range(len(pts)):
            p, q = pts[k - 1], pts[k]
            if inside(q):
                if not inside(p):
                    t = (val - p[axis]) / (q[axis] - p[axis])
                    out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
                out.append(q)
            elif inside(p):
                t = (val - p[axis]) / (q[axis] - p[axis])
                out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return np.array(out) if out else np.zeros((0, 2))


def poly_area_centroid(p):
    if len(p) < 3:
        return 0.0, np.zeros(2)
    x, y = p[:, 0], p[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cr = x * ys - xs * y
    a = 0.5 * cr.sum()
    if abs(a) < 1e-300:
        return 0.0, np.zeros(2)
    return a, np.array([((x + xs) * cr).sum(), ((y + ys) * cr).sum()]) / (6 * a)


def seg_outside(p, q, c, r):
    """Fraction of the segment p-q outside the circle (c, r): the wetted fraction of a face."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    f = p - c
    A, B, C = d @ d, 2 * f @ d, f @ f - r * r
    disc = B * B - 4 * A * C
    if disc <= 0:
        return 1.0
    s = np.sqrt(disc)
    t0, t1 = sorted(((-B - s) / (2 * A), (-B + s) / (2 * A)))
    inside = max(0.0, min(1.0, t1) - max(0.0, t0))
    return 1.0 - inside


class CutGeometry:
    """alpha, beta, centroids, wall vectors of every cell of an nx x ny unit grid crossed by a circle (the solver's rules)."""

    def __init__(self, nx, ny, c, r):
        self.nx, self.ny, self.c, self.r = nx, ny, np.asarray(c, float), r
        poly = circle_polygon(c, r)
        self.alpha = np.ones((ny, nx))
        self.cen = np.zeros((ny, nx, 2))
        for j in range(ny):
            for i in range(nx):
                a, cin = poly_area_centroid(clip_box(poly, i, i + 1, j, j + 1))
                self.alpha[j, i] = 1.0 - a
                sq = np.array([i + 0.5, j + 0.5])
                self.cen[j, i] = (sq - a * cin) / (1.0 - a) if a < 1.0 - 1e-12 else sq
        # wetted fraction of the faces: bx[j, i] = x-face at x = i (from y = j to j + 1), by[j, i] = y-face at y = j
        self.bx = np.array([[seg_outside((i, j), (i, j + 1), self.c, r) for i in range(nx + 1)] for j in range(ny)])
        self.by = np.array([[seg_outside((i, j), (i + 1, j), self.c, r) for i in range(nx)] for j in range(ny + 1)])

    def solid(self, i, j):
        return self.alpha[j, i] < 1e-12

    def cut(self, i, j):
        return 1e-12 <= self.alpha[j, i] < 1.0 - 1e-12

    def wall_vector(self, i, j):
        """L_c = -sum beta_f A_f n_f over the cell's faces (outward n_f): the wall's length times its normal out of the fluid."""
        return -np.array([self.bx[j, i + 1] - self.bx[j, i], self.by[j + 1, i] - self.by[j, i]])

    def faces(self, i, j):
        """(neighbour, beta) across the four faces."""
        return [((i - 1, j), self.bx[j, i]), ((i + 1, j), self.bx[j, i + 1]), ((i, j - 1), self.by[j, i]), ((i, j + 1), self.by[j + 1, i])]


def draw_cut_cells(ax, g, colour, body=True):
    cells(ax, g.nx, g.ny, 0, 0, 1.0, colour)
    if body:
        ax.add_patch(Circle(tuple(g.c), g.r, fc=BODY, ec="none", zorder=1.6))
        for j in range(g.ny + 1):   # the grid lines over the body, faint
            ax.plot([0, g.nx], [j, j], color=GRID, lw=0.4, zorder=1.7)
        for i in range(g.nx + 1):
            ax.plot([i, i], [0, g.ny], color=GRID, lw=0.4, zorder=1.7)
    ax.add_patch(Circle(tuple(g.c), g.r, fc="none", ec=WALL, lw=2.0, zorder=3))


def cut_overview():
    nx, ny = 17, 13
    g = CutGeometry(nx, ny, (8.37, 6.62), 4.62)
    # the solid cells whose values a stencil may read: within two cells of a fluid or cut cell
    near = np.zeros((ny, nx), bool)
    for j in range(ny):
        for i in range(nx):
            if g.solid(i, j):
                near[j, i] = any(not g.solid(a, b) for a in range(max(i - 2, 0), min(i + 3, nx)) for b in range(max(j - 2, 0), min(j + 3, ny)))

    def colour(i, j):
        a = g.alpha[j, i]
        if g.solid(i, j):
            return DEEP if not near[j, i] else SOLID
        if a < 0.05:
            return SLIVER
        if a < 0.5:
            return SMALL
        if a < 1.0 - 1e-12:
            return CUT
        return FLUID

    fig, ax = plt.subplots(figsize=(FULL, 3.3))
    cells(ax, nx, ny, 0, 0, 1.0, colour)
    ax.add_patch(Circle(tuple(g.c), g.r, fc="white", ec="none", alpha=0.35, zorder=1.6))
    ax.add_patch(Circle(tuple(g.c), g.r, fc="none", ec=WALL, lw=1.4, zorder=3))
    # every sliver is linked to the neighbour across its most wetted face that is not small
    nsl = 0
    for j in range(ny):
        for i in range(nx):
            if g.cut(i, j) and g.alpha[j, i] < 0.05:
                best = max(((nb, b) for nb, b in g.faces(i, j) if 0 <= nb[0] < nx and 0 <= nb[1] < ny and g.alpha[nb[1], nb[0]] >= 0.5),
                           key=lambda t: t[1], default=None)
                if best:
                    nsl += 1
                    arrow(ax, g.cen[j, i], g.cen[best[0][1], best[0][0]], color=SLIVER, lw=1.1, style="-", z=6)
                    ax.plot(*g.cen[j, i], "o", color=SLIVER, ms=2.5, zorder=7)
                    ax.plot(*g.cen[best[0][1], best[0][0]], "o", color=SLIVER, ms=2.5, zorder=7)
    ax.text(*(g.c + [-0.9, -0.2]), r"$\Omega_b$", fontsize=11, zorder=5)
    ax.text(0.25, ny - 0.75, r"$\Omega_f$", fontsize=11, zorder=5)
    ax.set_xlim(-0.05, nx + 0.05)
    ax.set_ylim(-0.05, ny + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    tx = nx + 0.7
    rows = [(FLUID, "fluid cell"),
            (CUT, r"cut cell, $\alpha\geq 1/2$"),
            (SMALL, r"small cell, $\alpha<1/2$: redistributed"),
            (SLIVER, r"sliver, $\alpha<0.05$: linked (red line)"),
            (SOLID, "solid, read by a stencil: ghost values"),
            (DEEP, "solid, held at the body's state")]
    for k, (c, lab) in enumerate(rows):
        yy = ny - 0.8 - 1.45 * k
        ax.add_patch(Rectangle((tx, yy - 0.45), 0.9, 0.9, fc=c, ec=GRID, lw=0.6, clip_on=False))
        ax.text(tx + 1.3, yy, lab, va="center")
    ax.text(tx, ny - 0.8 - 1.45 * 6.2, r"$\alpha$: fluid fraction of the cell", va="center")
    save(fig, "ibm_cut_overview.png")
    assert nsl > 0, "no sliver on this mesh: move the circle"


def cut_cell_anatomy():
    nx, ny = 5, 4
    g = CutGeometry(nx, ny, (-1.2, -0.95), 4.3)   # a large circle: its wall crosses the window as a gentle arc
    ci, cj = 2, 1
    assert g.cut(ci, cj) and g.alpha[cj, ci] >= 0.5, g.alpha[cj, ci]

    def colour(i, j):
        if (i, j) == (ci, cj):
            return CUT
        return FLUID if not g.solid(i, j) else SOLID

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.04})
    draw_cut_cells(ax, g, colour)
    # wetted parts of the four faces of the cell (thick teal), closed parts (dashed)
    x0, y0 = ci, cj
    segs = [((x0, y0), (x0, y0 + 1)), ((x0 + 1, y0), (x0 + 1, y0 + 1)), ((x0, y0), (x0 + 1, y0)), ((x0, y0 + 1), (x0 + 1, y0 + 1))]
    for p, q in segs:
        p, q = np.array(p, float), np.array(q, float)
        ts = np.linspace(0, 1, 400)
        pts = p + ts[:, None] * (q - p)
        out = np.linalg.norm(pts - g.c, axis=1) >= g.r
        ax.plot(pts[out, 0], pts[out, 1], color="#1b5361", lw=2.6, solid_capstyle="butt", zorder=4)
    # the wall segment of the cell, its midpoint, the wall vector
    th = np.linspace(0, np.pi / 2, 2000)
    arc = g.c + g.r * np.stack([np.cos(th), np.sin(th)], axis=1)
    inc = (arc[:, 0] >= x0) & (arc[:, 0] <= x0 + 1) & (arc[:, 1] >= y0) & (arc[:, 1] <= y0 + 1)
    w = arc[inc]
    ax.plot(w[:, 0], w[:, 1], color=ACCENT, lw=2.2, zorder=5)
    xw = w[len(w) // 2]
    L = g.wall_vector(ci, cj)
    nL = L / np.linalg.norm(L)
    arrow(ax, xw, xw + 0.75 * nL, color=ACCENT, lw=1.3, ms=8, z=7)
    ax.text(*(xw + 0.78 * nL + [0.06, -0.12]), r"$\mathbf{L}_c$", color=ACCENT, fontsize=10.5, zorder=7)
    ax.plot(*xw, "o", color=ACCENT, ms=4, zorder=8)
    ax.text(*(xw + [-0.34, 0.06]), r"$\mathbf{x}_w$", color=ACCENT, fontsize=10, zorder=8)
    xc = g.cen[cj, ci]
    ax.plot(*xc, "o", color="k", ms=4, zorder=8)
    ax.text(*(xc + [0.07, -0.16]), r"$\mathbf{x}_c$", fontsize=10, zorder=8)
    ax.text(x0 + 0.42, y0 + 0.8, r"$\alpha_c V$", fontsize=10.5, zorder=8)
    # the face apertures
    ax.text(x0 - 0.06, y0 + 0.82, r"$\beta_W A$", ha="right", fontsize=9.5, color="#1b5361", zorder=8)
    ax.text(x0 + 1.06, y0 + 0.82, r"$\beta_E A$", ha="left", fontsize=9.5, color="#1b5361", zorder=8)
    ax.text(x0 + 0.5, y0 + 1.07, r"$\beta_N A$", ha="center", fontsize=9.5, color="#1b5361", zorder=8)
    ax.text(x0 + 0.95, y0 - 0.1, r"$\beta_S A$", ha="center", va="top", fontsize=9.5, color="#1b5361", zorder=8)
    ax.text(ci - 1.0, cj - 0.55, r"$\Omega_b$", fontsize=11, zorder=8)
    ax.text(ci + 1.7, cj + 1.65, r"$\Omega_f$", fontsize=11, zorder=8)
    ax.set_xlim(ci - 1.25, ci + 2.15)   # the cut cell and its neighbours
    ax.set_ylim(cj - 0.75, cj + 2.0)
    ax.set_aspect("equal")
    ax.axis("off")

    bx.axis("off")
    key = [(r"$\alpha_c V$", "volume of the fluid part"),
           (r"$\beta_f A$", r"open part of face $f$ (thick)"),
           (r"$\mathbf{L}_c$", "wall length times its normal"),
           (r"$\mathbf{x}_c$", "centroid of the fluid part"),
           (r"$\mathbf{x}_w$", "midpoint of the wall")]
    for k, (sym, text) in enumerate(key):
        y = 0.86 - 0.17 * k
        bx.text(0.02, y, sym, fontsize=10.5, va="center", transform=bx.transAxes)
        bx.text(0.24, y, text, va="center", transform=bx.transAxes)
    save(fig, "ibm_cut_cell.png")


def cut_redistribution():
    nx, ny = 6, 5
    g = CutGeometry(nx, ny, (-1.2, -0.95), 4.6)
    # a small cell next to the wall, and its neighbourhood: itself, the neighbour along the nearer normal direction, the other and the diagonal
    pick = None
    for j in range(ny):
        for i in range(nx):
            if g.cut(i, j) and 0.15 < g.alpha[j, i] < 0.45 and 1 <= i < nx - 1 and 1 <= j < ny - 1:
                pick = (i, j)
                break
        if pick:
            break
    assert pick, "no small cell"
    si, sj = pick
    L = g.wall_vector(si, sj)
    n = -L / np.linalg.norm(L)                     # toward the fluid
    di = 1 if n[0] > 0 else -1
    dj = 1 if n[1] > 0 else -1
    hood = [(si, sj), (si + di, sj), (si, sj + dj), (si + di, sj + dj)]

    def colour(i, j):
        if (i, j) == (si, sj):
            return SMALL
        if (i, j) in hood:
            return "#d9ecef"
        return SOLID if g.solid(i, j) else FLUID

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={"width_ratios": [0.85, 1.15], "wspace": 0.04})
    draw_cut_cells(ax, g, colour)
    x0 = min(h[0] for h in hood)
    y0 = min(h[1] for h in hood)
    ax.add_patch(Rectangle((x0, y0), 2, 2, fc="none", ec="#1b5361", lw=1.5, ls="--", zorder=6))
    xs = g.cen[sj, si]
    for (i, j) in hood[1:]:
        arrow(ax, g.cen[j, i], xs, color="#1b5361", lw=1.0, ms=7, z=7)
        ax.plot(*g.cen[j, i], "o", color="#1b5361", ms=3.5, zorder=8)
    ax.plot(*xs, "o", color="k", ms=4, zorder=8)
    xw = xs - 0.0
    arrow(ax, xs, xs + 0.9 * n, color=ACCENT, lw=1.2, ms=8, z=7)
    ax.text(*(xs + 0.95 * n + [0.03, 0.03]), r"$\mathbf{n}$", color=ACCENT, fontsize=10, zorder=8)
    ax.text(x0 + 1.12, y0 - 0.08, "small cell,\n" + rf"$\alpha={g.alpha[sj, si]:.2f}$", ha="left", va="top", zorder=8, color=SMALL_INK)
    ax.set_xlim(x0 - 0.7, x0 + 2.7)   # the neighbourhood and a ring of cells round it
    ax.set_ylim(y0 - 0.7, y0 + 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    bx.axis("off")
    steps = [r"forward-Euler part $\hat{\mathbf{U}} = \mathbf{U} + \Delta t\,\mathbf{R}$ in every cell",
             "neighbourhood of a small cell: itself and its\nneighbours toward the fluid (dashed square)",
             r"weights: $\alpha$ for the cell, $\beta_r$ for each neighbour",
             "a weighted mean and a limited slope per\nneighbourhood; every cell takes the mean of\nthe neighbourhoods it belongs to"]
    y = 0.95
    for k, t in enumerate(steps, 1):
        bx.text(0.0, y, f"{k}.", va="top", transform=bx.transAxes)
        bx.text(0.07, y, t, va="top", transform=bx.transAxes, linespacing=1.3)
        y -= 0.085 * (t.count("\n") + 1) + 0.075
    bx.text(0.0, y - 0.02, "conservative to roundoff, exact for linear states", va="top", color="#1b5361", transform=bx.transAxes)
    save(fig, "ibm_cut_redistribution.png")


def cut_motion():
    nx, ny = 14, 10
    R = 3.3
    c_old = np.array([6.37, 4.93])
    c_new = c_old + [0.6, 0.18]           # exaggerated: a body travels at most half a cell in a step
    go, gn = CutGeometry(nx, ny, c_old, R), CutGeometry(nx, ny, c_new, R)
    covered = np.array([[not go.solid(i, j) and gn.solid(i, j) for i in range(nx)] for j in range(ny)])
    uncovered = np.array([[go.solid(i, j) and not gn.solid(i, j) for i in range(nx)] for j in range(ny)])

    def colour(i, j):
        if uncovered[j, i]:
            return FRESH
        if gn.solid(i, j):
            return SOLID
        if gn.cut(i, j):
            return CUT
        return FLUID

    fig, ax = plt.subplots(figsize=(FULL, 3.0))
    cells(ax, nx, ny, 0, 0, 1.0, colour)
    for j in range(ny):
        for i in range(nx):
            if covered[j, i]:
                ax.add_patch(Rectangle((i, j), 1, 1, fc="none", ec="0.35", lw=0, hatch="//////", zorder=1.5))
    # the swept region: in the new body and not in the old one (front), in the old and not the new (back)
    yy, xx = np.mgrid[0:ny:400j, 0:nx:560j]
    in_o = (xx - c_old[0]) ** 2 + (yy - c_old[1]) ** 2 < R * R
    in_n = (xx - c_new[0]) ** 2 + (yy - c_new[1]) ** 2 < R * R
    ax.contourf(xx, yy, (in_n & ~in_o).astype(float), levels=[0.5, 1.5], colors=[ACCENT], alpha=0.35, zorder=2)
    ax.contourf(xx, yy, (in_o & ~in_n).astype(float), levels=[0.5, 1.5], colors=[GREEN], alpha=0.35, zorder=2)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(c_old[0] + R * np.cos(th), c_old[1] + R * np.sin(th), color="0.3", lw=1.0, ls="--", zorder=3)
    ax.plot(c_new[0] + R * np.cos(th), c_new[1] + R * np.sin(th), color=WALL, lw=1.4, zorder=3)
    arrow(ax, c_old, c_new + 1.3 * (c_new - c_old), color=WALL, lw=1.3, ms=8)
    ax.text(*(c_old + [-0.6, 0.3]), r"$\mathbf{u}_w\,\Delta t$", color=WALL, fontsize=10.5)
    ax.set_xlim(1.95, 12.05)   # the body and two rings of cells
    ax.set_ylim(0.45, 9.55)
    ax.set_aspect("equal")
    ax.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Line2D([], [], color="0.3", lw=1.0, ls="--", label="wall at the start of the step"),
          Line2D([], [], color=WALL, lw=1.4, label="wall at its end"),
          Patch(fc=ACCENT, alpha=0.35, ec=GRID, label="swept in: gas pushed to the neighbours"),
          Patch(fc=GREEN, alpha=0.35, ec=GRID, label="left behind: the cells grow"),
          Patch(fc=SOLID, hatch="//////", ec="0.35", lw=0, label="covered: gives its gas to a neighbour"),
          Patch(fc=FRESH, ec=GRID, label="uncovered: takes a share of a neighbour's"),
          Patch(fc=CUT, ec=GRID, label="cut cell at the new pose")]
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.6, handleheight=1.1,
              labelspacing=0.75)
    save(fig, "ibm_cut_motion.png")
    assert covered.any() and uncovered.any()


def cut_loads():
    nx, ny = 12, 9
    g = CutGeometry(nx, ny, (6.13, 4.41), 2.85)

    def colour(i, j):
        if g.solid(i, j):
            return SOLID
        return CUT if g.cut(i, j) else FLUID

    fig, ax = plt.subplots(figsize=(FULL, 3.53))
    draw_cut_cells(ax, g, colour)
    # flow from the left: the pressure on the front is higher (illustration: p_w = p0 + q cos(theta)^+ ...)
    for j in range(ny):
        for i in range(nx):
            if not g.cut(i, j):
                continue
            L = g.wall_vector(i, j)
            if np.linalg.norm(L) < 1e-9:
                continue
            xw = g.c + g.r * (g.cen[j, i] - g.c) / np.linalg.norm(g.cen[j, i] - g.c)
            th = np.arctan2(*(xw - g.c)[::-1])
            pw = 0.6 + 0.9 * max(0.0, -np.cos(th)) ** 2
            arrow(ax, xw - pw * L / np.linalg.norm(L) * 0.9 - 0.0 * L, xw, color=ACCENT, lw=0.85, ms=4.9, z=6)
    ax.set_xlim(-0.05, nx + 0.05)
    ax.set_ylim(-0.05, ny + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(nx + 0.4, ny - 0.4, r"$\mathbf{F}_f=\sum_{c\ \mathrm{cut}}\left(p_w\,\mathbf{L}_c-\boldsymbol{\tau}_w\mathbf{L}_c\right)$", fontsize=10.5, va="top")
    ax.text(nx + 0.4, ny - 1.7, "the force on the body is the sum of the\nwall terms of the cut cells: exactly what\nthe fluid loses, every step", fontsize=8, va="top")
    ax.text(nx + 0.4, ny - 3.6, r"$M_z=\sum_c (\mathbf{x}_w-\mathbf{x}_{\mathrm{ref}})\times\left(p_w\mathbf{L}_c-\boldsymbol{\tau}_w\mathbf{L}_c\right)$", fontsize=9, va="top")
    ax.text(nx + 0.4, ny - 4.8, "red: the pressure on each wall segment\n(here larger on the front of the body)", fontsize=8, va="top", color=ACCENT)
    save(fig, "ibm_cut_loads.png")


def cut_sphere():
    """A sphere as the solver builds it: a subdivided icosahedron, sliced by a grid plane."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(2):
        cache = {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = V[a] + V[b]
                V.append(m / np.linalg.norm(m))
                cache[k] = len(V) - 1
            return cache[k]
        F = [f for a, b, c in F for f in ((a, mid(a, b), mid(a, c)), (b, mid(b, c), mid(a, b)), (c, mid(a, c), mid(b, c)), (mid(a, b), mid(b, c), mid(a, c)))]
    V = np.array(V)
    z0 = 0.35
    fig = plt.figure(figsize=(FULL, 3))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    tris = [V[list(f)] for f in F]
    ax.add_collection3d(Poly3DCollection(tris, facecolor="#c9ced6", edgecolor="#6b7480", lw=0.2, alpha=0.9))
    # the slice of the grid plane z = z0: the chain of the triangles' edge crossings
    seg = []
    for f in F:
        p = V[list(f)]
        cr = []
        for a in range(3):
            q0, q1 = p[a], p[(a + 1) % 3]
            if (q0[2] >= z0) != (q1[2] >= z0):
                s_ = (z0 - q0[2]) / (q1[2] - q0[2])
                cr.append(q0 + s_ * (q1 - q0))
        if len(cr) == 2:
            seg.append(cr)
    for a, b in seg:
        ax.plot([a[0], b[0]], [a[1], b[1]], [z0, z0], color=ACCENT, lw=1.43)
    gx = np.linspace(-1.05, 1.05, 2)
    X, Y = np.meshgrid(gx, gx)
    ax.plot_surface(X, Y, np.full_like(X, z0), color="#1b5361", alpha=0.12, lw=0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(-1.05, 1.05)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-58)
    ax.set_axis_off()
    ax.set_title("(a) the surface: a subdivided icosahedron")
    bx = fig.add_subplot(1, 2, 2)
    for a, b in seg:
        bx.plot([a[0], b[0]], [a[1], b[1]], color=ACCENT, lw=1.3)
    h = 0.25
    for k in np.arange(-1.25, 1.26, h):
        bx.plot([k, k], [-1.25, 1.25], color=GRID, lw=0.39)
        bx.plot([-1.25, 1.25], [k, k], color=GRID, lw=0.39)
    bx.set_aspect("equal")
    bx.axis("off")
    bx.set_title(r"(b) its slice by the grid plane $z=z_0$")
    save(fig, "ibm_cut_sphere.png")


# ------------------------------------------------------------------ the moving-bodies page

def kinematics():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw={"width_ratios": [1.45, 1], "wspace": 0.12})
    xs, ys = naca00(0.12)
    xp = np.array([0.25, 0.0])
    ang = np.deg2rad(8.0)                          # nose up
    rot = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])   # clockwise = nose up
    pts = (rot @ (np.vstack([xs, ys]) - xp[:, None])) + xp[:, None]
    ax.add_patch(Polygon(pts.T, closed=True, fc=SOLID, ec=WALL, lw=1.17, zorder=2))
    ax.plot(*xp, "o", color="k", ms=4.2, zorder=6)
    ax.text(xp[0] - 0.03, xp[1] - 0.12, r"$\mathbf{x}_p$", fontsize=9, ha="center", zorder=6)
    Ub = np.array([0.0, 0.10])
    Om = -0.55
    arrow(ax, xp, xp + 2.2 * Ub, color=GREEN, lw=1.3)
    ax.text(*(xp + 2.2 * Ub + [0.03, -0.04]), r"$\mathbf{U}_b$", color=GREEN, fontsize=9.5)
    tt = np.linspace(np.deg2rad(200), np.deg2rad(330), 50)
    r0 = 0.17
    ax.plot(xp[0] + r0 * np.cos(tt), xp[1] + r0 * np.sin(tt), color=ACCENT, lw=0.91)
    arrow(ax, (xp[0] + r0 * np.cos(tt[-3]), xp[1] + r0 * np.sin(tt[-3])), (xp[0] + r0 * np.cos(tt[-1]), xp[1] + r0 * np.sin(tt[-1])),
          color=ACCENT, lw=0.91, ms=6.3)
    ax.text(xp[0] + 0.14, xp[1] - 0.24, r"$\Omega<0$" + "\n(nose up)", color=ACCENT, fontsize=8, ha="left")
    for k in np.r_[14:190:22, 215:395:22]:
        x = pts[:, k]
        uw = Ub + Om * np.array([-(x[1] - xp[1]), x[0] - xp[0]])
        arrow(ax, x, x + 0.45 * uw, color=WALL, lw=0.65, ms=4.9)
    ax.text(0.55, -0.4, r"$\mathbf{u}_w=\mathbf{U}_b+\Omega\,\hat{\mathbf{z}}\times(\mathbf{x}-\mathbf{x}_p)$", ha="center", color=WALL)
    ax.plot([xp[0], 1.08], [0, 0], color="0.6", lw=0.45, ls=":")
    ta = np.linspace(-ang, 0, 30)
    ax.plot(xp[0] + 0.78 * np.cos(ta), xp[1] + 0.78 * np.sin(ta), color="0.4", lw=0.59)
    ax.text(xp[0] + 0.81, -0.075, r"$-\theta$", fontsize=8, color="0.3")
    ax.set_xlim(-0.12, 1.15)
    ax.set_ylim(-0.45, 0.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) wall velocity, pivot at the quarter chord", loc="left")

    t0, t1, Om_ = 1.0, 3.0, np.deg2rad(-6.0) / 2.0
    t = np.linspace(0, 4.5, 400)
    theta = Om_ * (np.minimum(np.maximum(t, t0), t1) - t0)
    bx.plot(t, -np.rad2deg(theta), color=WALL, lw=1.3)
    bx.axvspan(t0, t1, color=ACCENT, alpha=0.08, lw=0)
    for x in (t0, t1):
        bx.axvline(x, color="0.5", lw=0.45, ls="--")
    bx.set_xticks([0, t0, t1], ["0", r"$t_0$", r"$t_1$"])
    bx.text(t0 / 2, 0.4, "rest", ha="center", color="0.3")
    bx.text((t0 + t1) / 2 - 0.35, 4.6, r"turn, $\dot\theta=\Omega$", ha="center", color=ACCENT)
    bx.text((t1 + 4.5) / 2, 5.4, "hold", ha="center", color="0.3")
    bx.set_ylim(-0.6, 7.0)
    bx.set_yticks([0, 6], ["0", r"$|\Omega|(t_1-t_0)$"])
    bx.set_xlabel("$t$")
    bx.set_title(r"(b) nose-up angle $-\theta$", loc="left")
    bx.yaxis.tick_right()
    for sp in ("top", "left"):
        bx.spines[sp].set_visible(False)
    save(fig, "ibm_kinematics.png")


def spring_path(p, q, n=7, w=0.09):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = np.linalg.norm(d)
    nrm = np.array([-d[1], d[0]]) / L
    s = np.linspace(0.18, 0.82, 2 * n + 1)
    zz = [p, p + 0.18 * d]
    for k, sk in enumerate(s[1:-1]):
        zz.append(p + sk * d + (w if k % 2 == 0 else -w) * nrm)
    zz += [p + 0.82 * d, q]
    return np.array(zz)


def coupling():
    fig, ax = plt.subplots(figsize=(FULL, 2.45))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0.35, 4.25)
    ax.set_aspect("equal")
    ax.axis("off")
    # fluid block
    ax.add_patch(FancyBboxPatch((0.15, 0.5), 4.55, 3.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#eef5fb", ec=WALL, lw=0.9))
    ax.text(2.42, 3.75, r"fluid on $\Omega_f(t)=\Omega\setminus\Omega_b(t)$", ha="center", color=WALL)
    ax.text(2.42, 3.0, r"$\partial_t\mathbf{U}+\nabla\cdot\mathbf{F}=\nabla\cdot\mathbf{F}_v+\rho\,[0,\mathbf{g},\mathbf{u}\cdot\mathbf{g}]^\top$",
            ha="center", fontsize=8.5)
    ax.text(2.42, 2.25, r"cut-cell wall on $\Gamma(t)$:", ha="center", fontsize=8.5)
    ax.text(2.42, 1.75, r"no slip $\mathbf{u}=\mathbf{U}_b$", ha="center", fontsize=8.5)
    ax.text(2.42, 1.3, r"or slip $(\mathbf{u}-\mathbf{U}_b)\cdot\mathbf{n}=0$", ha="center", fontsize=8.5)
    # body block
    ax.add_patch(FancyBboxPatch((6.9, 0.5), 4.55, 3.6, boxstyle="round,pad=0.02,rounding_size=0.15", fc="#fbf3ec", ec=ACCENT, lw=0.9))
    ax.text(9.17, 3.75, "rigid body", ha="center", color=ACCENT)
    ax.text(9.17, 3.2, r"$m\,\dot{\mathbf{U}}_b=\mathbf{F}_f+m\,\mathbf{g}$", ha="center", fontsize=8.5)
    ax.text(9.17, 2.78, r"$-\,\mathsf{K}(\mathbf{x}_b-\mathbf{x}_b(0))-\mathsf{C}\,\mathbf{U}_b$", ha="center", fontsize=8.5)
    # a mass on a spring and a damper, with its weight and the fluid load
    mx, my = 9.35, 1.55
    ax.add_patch(Circle((mx, my), 0.33, fc=SOLID, ec=WALL, lw=0.9, zorder=3))
    ax.text(mx, my, "$m$", ha="center", va="center", zorder=4)
    wall_x = 7.5
    ax.plot([wall_x, wall_x], [0.95, 2.15], color="k", lw=1.0)
    for yy in np.linspace(1.0, 2.1, 7):
        ax.plot([wall_x - 0.12, wall_x], [yy - 0.1, yy], color="k", lw=0.45)
    sp = spring_path((wall_x, my + 0.17), (mx - 0.33, my + 0.17), n=6, w=0.08)
    ax.plot(sp[:, 0], sp[:, 1], color="k", lw=0.7)
    ax.text((wall_x + mx) / 2 - 0.1, my + 0.38, r"$\mathsf{K}$", fontsize=8.5, ha="center")
    yd = my - 0.19
    ax.plot([wall_x, 8.0], [yd, yd], color="k", lw=0.7)
    ax.add_patch(Rectangle((8.0, yd - 0.1), 0.45, 0.2, fc="none", ec="k", lw=0.7))
    ax.plot([8.2, 8.62], [yd, yd], color="k", lw=0.7)
    ax.plot([8.2, 8.2], [yd - 0.08, yd + 0.08], color="k", lw=1.0)
    ax.plot([8.62, mx - 0.31], [yd, yd], color="k", lw=0.7)
    ax.text(8.22, yd - 0.33, r"$\mathsf{C}$", fontsize=8.5, ha="center")
    arrow(ax, (mx, my - 0.33), (mx, my - 0.85), color="k", lw=0.9, ms=7)
    ax.text(mx + 0.12, my - 0.85, r"$m\mathbf{g}$", fontsize=8.5)
    arrow(ax, (mx + 0.33, my), (mx + 1.0, my + 0.42), color=ACCENT, lw=1.1, ms=8)
    ax.text(mx + 1.03, my + 0.46, r"$\mathbf{F}_f$", color=ACCENT, fontsize=9.5)
    # exchanges through the surface
    arrow(ax, (6.85, 2.95), (4.75, 2.95), color=ACCENT, lw=1.3, ms=9)
    ax.text(5.8, 3.12, r"pose $\mathbf{x}_b$", ha="center", fontsize=8.5, color=ACCENT)
    ax.text(5.8, 2.75, r"velocity $\mathbf{U}_b$", ha="center", va="top", fontsize=8.5, color=ACCENT)
    arrow(ax, (4.75, 1.6), (6.85, 1.6), color=WALL, lw=1.3, ms=9)
    ax.text(5.8, 1.77, r"load $\mathbf{F}_f$", ha="center", fontsize=8.5, color=WALL)
    ax.text(5.8, 1.42, "pressure and\nshear on $\\Gamma$", ha="center", va="top", fontsize=8.5, color=WALL)
    save(fig, "ibm_coupling.png")


def box(ax, x, y, w, hgt, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=0.9, zorder=2))
    ax.text(x + w / 2, y + hgt - 0.2, title, ha="center", va="top", color=ec, zorder=3)
    ax.text(x + w / 2, y + hgt - 0.6, body, ha="center", va="top", fontsize=8, zorder=3, linespacing=1.3)


def step():
    fig, ax = plt.subplots(figsize=(FULL, 1.75))
    ax.set_xlim(-0.1, 15.1)
    ax.set_ylim(-0.75, 3.15)
    ax.axis("off")
    W, H, y = 2.7, 1.85, 1.2
    xs = [0.0, 3.07, 6.14, 9.21, 12.28]
    items = [
        ("1. pose", "the wall at\n$\\mathbf{x}_b^n$, moving\nwith $\\mathbf{U}_b^n$", "#f4f6f9", WALL),
        ("2. fluid step", "Runge-Kutta\nstages, the body\nfrozen", "#eef5fb", WALL),
        ("3. loads", "$\\mathbf{F}_f^n$: the wall\nterms of stage 1,\nserial order", "#fbf3ec", ACCENT),
        ("4. body update", "$\\mathbf{U}_b^{n+1}$ by AB2,\n$\\mathbf{x}_b^{n+1}$ by the\ntrapezoid rule", "#fbf3ec", ACCENT),
        ("5. move", "the wall rebuilt,\nswept volumes\npassed on", "#f4f6f9", WALL),
    ]
    for x, (t, b, fc, ec) in zip(xs, items):
        box(ax, x, y, W, H, t, b, fc, ec)
    for a, b_ in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + W + 0.03, y + H / 2), (b_ - 0.03, y + H / 2), color="0.3", lw=0.9, ms=7)
    # the read-out of stage 1
    arrow(ax, (xs[1] + W / 2, y - 0.05), (xs[2] + W / 2, y - 0.05), color=ACCENT, lw=0.8, ms=6.5,
          connectionstyle="arc3,rad=0.35", ls="--")
    ax.text((xs[1] + xs[2]) / 2 + W / 2, y - 0.82, "stage 1", ha="center", va="top", fontsize=8, color=ACCENT)
    # time axis
    ax.annotate("", (15.0, -0.55), (0.0, -0.55), arrowprops=dict(arrowstyle="-|>", color="0.4", lw=0.65))
    ax.text(0.0, -0.45, "$t^n$", fontsize=9, va="bottom")
    ax.text(14.9, -0.45, "$t^{n+1}$", fontsize=9, va="bottom", ha="right")
    save(fig, "ibm_step.png")


# ------------------------------------------------------------------ the AMR and MPI pages

def amr_coarse_fine():
    fig, ax = plt.subplots(figsize=(FULL, 1.9))
    # a coarse leaf (level l) next to four fine leaves (level l+1); two of them touch its right side
    ax.add_patch(Rectangle((0, 0), 2, 2, fc="#eef5fb", ec=WALL, lw=0.9))
    ax.text(0.8, 1, "coarse leaf\nlevel $\\ell$", ha="center", va="center", color=WALL)
    for (x, y) in ((2, 0), (2, 1), (3, 0), (3, 1)):
        ax.add_patch(Rectangle((x, y), 1, 1, fc="#fbf3ec", ec=ACCENT, lw=0.7))
    ax.text(2.7, 0.5, "$f_1$", ha="center", va="center", color=ACCENT)
    ax.text(2.7, 1.5, "$f_2$", ha="center", va="center", color=ACCENT)
    ax.text(3.5, 1.0, "level $\\ell+1$", ha="center", va="center", color=ACCENT, rotation=90)
    for yy in (0.5, 1.5):    # one face per fine leaf: its flux is computed once, by the owner of the fine leaf
        arrow(ax, (1.55, yy), (2.45, yy), color=GREEN, lw=1.1, ms=7.5)
    ax.plot([2, 2], [0, 2], color="k", lw=1.4, zorder=4)
    ax.text(1.75, 0.62, "$F_1$", color=GREEN, ha="center")
    ax.text(1.75, 1.62, "$F_2$", color=GREEN, ha="center")
    tx = 4.45
    ax.text(tx, 1.85, "a coarse-fine face is two faces,\none per fine leaf", va="top", linespacing=1.3)
    ax.text(tx, 1.05, "fine side: $F_k$ summed over the sub-steps\nwith the stage weights (the register)", va="top", linespacing=1.3)
    ax.text(tx, 0.25, r"coarse side: its flux replaced by $\sum_k A_k F_k$," + "\nso both sides exchange the same amount", va="top",
            linespacing=1.3)
    ax.set_xlim(-0.05, 9.4)
    ax.set_ylim(-0.1, 2.05)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "amr_coarse_fine.png")


def amr_subcycling():
    fig, ax = plt.subplots(figsize=(FULL, 2.18))
    cols = ["#4c78a8", "#e08e45", "#59a14f"]
    order = []                                  # (level, t0, length) in the order advance() performs them

    def advance(L, t0, dt, top=2):
        if L < top:
            advance(L + 1, t0, dt / 2, top)
            advance(L + 1, t0 + dt / 2, dt / 2, top)
        order.append((L, t0, dt))

    advance(0, 0.0, 1.0)
    for k, (L, t0, dt) in enumerate(order, 1):
        y = (2 - L) * 1.2
        ax.add_patch(Rectangle((t0 + 0.004, y), dt - 0.008, 0.9, fc=cols[L], ec="white"))
        ax.text(t0 + dt / 2, y + 0.45, str(k), ha="center", va="center", color="white", fontsize=9)
    for L in range(3):
        ax.text(-0.02, (2 - L) * 1.2 + 0.45, f"level {L}\n" + (r"$\Delta t_0$" if L == 0 else rf"$\Delta t_0/{2**L}$"), ha="right", va="center", fontsize=8)
    ax.annotate("", (1.0, -0.3), (0, -0.3), arrowprops=dict(arrowstyle="-|>", color="0.4"))
    ax.text(0.5, -0.65, "one step of the coarsest level; the numbers give the order in which the levels advance (finer first)", ha="center", fontsize=8)
    ax.text(0.5, 3.75, "the coarse leaves keep their value from the start of the step while the finer levels run;\nthe fluxes of the coarse-fine faces are replaced at the end", ha="center", fontsize=8, color="0.3")
    ax.set_xlim(-0.25, 1.02)
    ax.set_ylim(-0.9, 4.3)
    ax.axis("off")
    save(fig, "amr_subcycling.png")


def mpi_strips():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.63), gridspec_kw={"wspace": 0.1})
    N, nx, ny = 4, 8, 12
    cols = ["#dbe7f3", "#f6e3d3", "#dcefdc", "#eee0f1"]
    per = ny // N
    for j in range(ny):
        for i in range(nx):
            ax.add_patch(Rectangle((i, j), 1, 1, fc=cols[j // per], ec=GRID, lw=0.33))
    for r in range(N):
        ax.text(nx + 0.25, r * per + per / 2, f"rank {r}", va="center", fontsize=8)
        if r:
            ax.plot([0, nx], [r * per, r * per], color="k", lw=1.04, zorder=4)
    r = 1                                       # the two-cell halo of rank 1: the outer rows of its neighbours
    for y0 in (r * per - 2, (r + 1) * per):
        ax.add_patch(Rectangle((0, y0), nx, 2, fc="none", ec=ACCENT, lw=1.04, hatch="///", zorder=3))
    arrow(ax, (nx / 2, r * per + 0.5), (nx / 2, r * per - 1.4), color=ACCENT, lw=1.04)
    arrow(ax, (nx / 2, (r + 1) * per - 0.5), (nx / 2, (r + 1) * per + 1.4), color=ACCENT, lw=1.04)
    ax.set_xlim(-0.1, nx + 1.8)
    ax.set_ylim(-0.1, ny + 0.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("y-strips: rank 1 sends its two outer rows (arrows)\nand receives those of its neighbours (hatched)", fontsize=8)

    nx2, ny2 = 16, 2                            # a mesh too flat for y-strips: x-strips
    per2 = nx2 // 4
    for j in range(ny2):
        for i in range(nx2):
            bx.add_patch(Rectangle((i, j), 1, 1, fc=cols[i // per2], ec=GRID, lw=0.33))
    for r in range(1, 4):
        bx.plot([r * per2, r * per2], [0, ny2], color="k", lw=1.04)
    for r in range(4):
        bx.text(r * per2 + per2 / 2, -0.6, f"rank {r}", ha="center", fontsize=8)
    bx.text(nx2 / 2, 4.2, "x-strips when $n_y<2N$ (here $n_y=2$, $N=4$):\neach rank keeps at least two columns", ha="center", va="center", fontsize=8)
    bx.set_xlim(-0.2, nx2 + 0.2)
    bx.set_ylim(-1.2, 6)
    bx.set_aspect("equal")
    bx.axis("off")
    save(fig, "mpi_strips.png")


def site_streamlines():
    """The background of the landing page: streamlines of potential flow past a cylinder (the motif of the identity), as an SVG.
    Uniform flow along y, stream function psi = x (1 - R^2 / r^2) about the centre; the lines are psi = k * STEP for whole k,
    so they are symmetric about the cylinder (the axis line runs behind it)."""
    W, H, CX, CY, R, STEP, X_FROM = 1280, 640, 1010.0, 320.0, 70.0, 22.0, 300.0
    ys = np.linspace(-10, H + 10, 81)

    def line_x(x0):   # outside the cylinder: f(x) = x (1 - R^2 / r^2) - |x0| increases with x, so bisect on the side of x0
        if x0 == 0:
            return np.zeros_like(ys)
        out = []
        for dy in ys - CY:
            lo, hi = np.sqrt(max(R * R - dy * dy, 0.0)) + 1e-9, abs(x0) + R
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if mid * (1 - R * R / (mid * mid + dy * dy)) < abs(x0) else (lo, mid)
            out.append(np.copysign(0.5 * (lo + hi), x0))
        return np.array(out)

    paths = []
    for k in range(int(np.ceil((X_FROM - CX) / STEP)), int(np.floor((W - CX) / STEP)) + 2):
        x0 = k * STEP
        xs = line_x(x0) + CX
        bent = np.abs(xs - (x0 + CX)) > 0.4   # keep the bent part and one straight point on each side of it
        keep = bent | np.roll(bent, 1) | np.roll(bent, -1)
        keep[0] = keep[-1] = True
        paths.append('<path d="M' + " L".join(f"{x:.1f} {y:.0f}" for x, y in zip(xs[keep], ys[keep])) + '"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" preserveAspectRatio="xMaxYMid slice" aria-hidden="true">'
           '<g fill="none" stroke="#F6F6EF" stroke-opacity="0.13" stroke-width="1.2">' + "".join(paths) + "</g>"
           f'<circle cx="{CX:.0f}" cy="{CY:.0f}" r="{R:.0f}" fill="#B64E40"/></svg>\n')
    path = os.path.join(IMG, "site_streamlines.svg")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    print("wrote", os.path.relpath(path))


FIGURES = {"ibm_cut_overview": cut_overview, "ibm_cut_cell": cut_cell_anatomy, "ibm_cut_redistribution": cut_redistribution,
           "ibm_cut_loads": cut_loads, "ibm_cut_motion": cut_motion, "ibm_cut_sphere": cut_sphere,
           "ibm_ghost_geometry": ghost_geometry, "ibm_kinematics": kinematics, "ibm_coupling": coupling, "ibm_step": step,
           "amr_coarse_fine": amr_coarse_fine, "amr_subcycling": amr_subcycling, "mpi_strips": mpi_strips,
           "site_streamlines": site_streamlines}

if __name__ == "__main__":
    pick = sys.argv[1:]
    for name, f in FIGURES.items():
        if not pick or any(p in name for p in pick):
            f()
