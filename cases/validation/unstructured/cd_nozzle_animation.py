"""Animate the planar nozzle startup with a reflected half-domain.

Generate fine.msh in results/validation/unstructured/cd_nozzle_animation
from cases/cd_nozzle/cd_nozzle.geo with -2 -clscale 0.25 (33 013 triangles).
"""
import numpy as np
from PIL import Image

from cd_nozzle import colormaps, contours, cut, mach_norm, shock_location
from fenice import read_vtu, study
STUDY = "unstructured/cd_nozzle_animation"


def snapshots():
    mesh = study.study_dir(STUDY) / "fine.msh"
    runs = []
    for tag, settings in (("first", ()), ("second", ("reconstruction=muscl", "time_scheme=ssprk2"))):
        root = study.run_cached(STUDY, tag + "_fine", "cd_nozzle", f"mesh_file={mesh.resolve().as_posix()}", "t_end=40", "write_interval_time=0.1",
                                *settings, threads=3)
        files = sorted(root.glob("*/*.vtu"), key=lambda p: int(p.stem.split("_")[-1]))
        if len(files) != 401:
            raise ValueError(f"{tag}: expected 401 snapshots, got {len(files)}")
        runs.append(files)
    return runs


def history(data, mach):
    """Steepest section Mach drop in the diverging part after choking."""
    x = np.arange(.01, 4., .02)
    means = []
    for station in x:
        cells, widths = cut(data, station)
        means.append(np.average(mach[:, cells], weights=widths, axis=1))
    means = np.array(means).T
    shock = x[np.argmin(np.diff(means, axis=1), axis=1)] + .01
    shock[means.max(axis=1) < 1.1] = np.nan
    return shock


def fields(files):
    frames = [read_vtu(p) for p in files]
    mach, pressure = (np.stack([f[key] for f in frames]) for key in ("Mach", "Pressure"))
    shock = history(frames[0], mach)
    print(len(mach[0]), mach.max(), pressure.min(), pressure.max(), shock[::20])
    return mach, pressure, shock


def render(data, panels, name, dpi=160, stride=1):
    """Sample each output pixel in the original triangle, reflecting y only; every `stride`-th snapshot."""
    from matplotlib import cm, colors, tri
    plt = study.use_style()
    fig, axes = plt.subplots(2, 1, figsize=(study.FULL, 5.55), dpi=dpi, sharex=True,
                             layout="none", gridspec_kw={"hspace": .25})
    fig.subplots_adjust(left=.095, right=.865, bottom=.095, top=.885)
    mach_map, pressure_map = colormaps()
    # each panel: its colour map, its norm, its 112 palette slots
    scales = [(mach_map, mach_norm(limit)) if symbol == r"$M$" else (pressure_map, colors.Normalize(0, limit))
              for _, _, symbol, limit in panels]
    xs = shock_location()
    fig.text(.095, .957, rf"Steady shock (quasi-1D)   $x_s={xs:.3f}$", va="center")
    clock = fig.text(.86, .957, "", va="center", ha="right", usetex=False)
    for i, (ax, (values, title, symbol, limit)) in enumerate(zip(axes, panels)):
        ax.set(aspect="equal", xlim=(-2, 4), ylim=(-1.25, 1.25), ylabel=r"$y$")
        ax.set_yticks([-1, 0, 1])
        ax.grid(False)
        ax.set_title(title)
        if i:
            ax.set_xlabel(r"$x$")
        box = ax.get_position()
        bar = fig.add_axes([.89, box.y0, .018, box.height])
        fig.colorbar(cm.ScalarMappable(scales[i][1], scales[i][0]), cax=bar, label=symbol)
    fig.canvas.draw()
    base = fig.canvas.copy_from_bbox(fig.bbox)
    finder = tri.Triangulation(*data["points"][:, :2].T,
                               data["connectivity"].reshape(-1, 3)).get_trifinder()
    # Reserve the same colours for each frame to prevent palette flicker.
    palette = np.vstack([*(m(np.linspace(0, 1, 112))[:, :3] for m, _ in scales),
                         np.repeat(np.linspace(0, 1, 32)[:, None], 3, axis=1)])
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.rint(255*palette).astype("uint8").tobytes())
    background = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
    template = np.array(background.quantize(palette=pal, dither=Image.Dither.NONE))
    h, w = template.shape
    maps = []
    for slot, (ax, (values, _, _, limit), (_, norm)) in enumerate(zip(axes, panels, scales)):
        x0, y0, x1, y1 = np.rint(ax.bbox.extents).astype(int)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        x, y = ax.transData.inverted().transform(np.c_[xx.ravel()+.5, yy.ravel()+.5]).T
        cells = finder(x, np.abs(y))
        pixels = (h-1-yy.ravel())*w + xx.ravel()
        inside = cells >= 0
        marker = inside & (np.abs(x-xs) < .009) & (yy.ravel() % 16 < 10)
        maps.append((pixels[inside], cells[inside], pixels[marker],
                     (112*slot + np.rint(111*np.clip(norm(values), 0, 1))).astype("uint8")))

    def frames():
        for step in range(0, 261, stride):
            frame = template.copy()
            for pixels, cells, marker, values in maps:
                frame.flat[pixels] = values[step, cells]
                frame.flat[marker] = 255
            fig.canvas.restore_region(base)
            clock.set_text(rf"$t = {step/10:.1f}$")
            fig.draw_artist(clock)
            region = np.s_[:int(.07*h), int(.65*w):]
            grey = np.asarray(fig.canvas.buffer_rgba())[region][:, :, 0]
            frame[region] = 224 + grey//8
            image = Image.fromarray(frame)
            image.putpalette(pal.getpalette())
            yield image

    path = study.study_dir(STUDY) / name
    save(path, frames(), [40*stride]*(260//stride) + [1000])
    plt.close(fig)
    print(path)
    return path


def save(path, frames, durations, quality=None):
    """An animated GIF, or an animated WebP (lossless, or lossy at `quality`) when the name ends in .webp."""
    first = next(frames)
    if path.suffix == ".webp":
        options = dict(lossless=True) if quality is None else dict(quality=quality)
        first.convert("RGB").save(path, save_all=True, append_images=(f.convert("RGB") for f in frames),
                                  loop=0, duration=durations, method=6, **options)
    else:
        first.save(path, save_all=True, append_images=frames, optimize=False, loop=0, duration=durations, disposal=1)


def tile(data, mach, name, size=(720, 450), stride=2):
    """The Mach number alone, edge to edge and without axes: the gallery tile's animation (16:10)."""
    from matplotlib import tri
    width, height = size
    x0, x1 = -.9, 3.9
    half = (x1 - x0) * height / width / 2
    x = x0 + (np.arange(width) + .5) * (x1 - x0) / width
    y = half - (np.arange(height) + .5) * 2 * half / height
    xx, yy = np.meshgrid(x, y)
    cells = tri.Triangulation(*data["points"][:, :2].T, data["connectivity"].reshape(-1, 3)).get_trifinder()(
        xx.ravel(), np.abs(yy.ravel()))
    inside = cells >= 0
    cmap, _ = colormaps()
    table = np.vstack([np.rint(255 * cmap(np.linspace(0, 1, 255))[:, :3]), [255, 255, 255]]).astype("uint8")
    index = np.rint(254 * np.clip(mach_norm()(mach), 0, 1)).astype("uint8")

    def frames():
        for step in range(0, 261, stride):
            pixels = np.full(width * height, 255, dtype="uint8")
            pixels[inside] = index[step, cells[inside]]
            yield Image.fromarray(table[pixels.reshape(height, width)])

    path = study.study_dir(STUDY) / name
    save(path, frames(), [40 * stride] * (260 // stride) + [1500], quality=80)
    print(path)
    return path


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", action="store_true", help="also write the contours, the startup animation and the gallery tile into docs/img/")
    docs = parser.parse_args().docs
    first, second = snapshots()
    data = read_vtu(first[0])
    m1, _, s1 = fields(first)
    m2, p2, s2 = fields(second)
    np.savetxt(study.study_dir(STUDY) / "shock.csv", np.c_[np.arange(len(s1))/10, s1, s2],
               delimiter=",", header="t,x_first,x_second", comments="", fmt="%.3f")
    mach = (m2, "Mach number, MUSCL + SSP-RK2", r"$M$", 2.2)
    render(data, [mach, (p2, "Static pressure, MUSCL + SSP-RK2", r"$p$", 1.5)], "startup.gif")
    render(data, [(m1, "Mach number, first order", r"$M$", 2.2), mach], "orders.gif")
    if docs:
        contours(study.use_style(), read_vtu(second[-1]), STUDY, r"MUSCL + SSP-RK2 at $t=40$, 33\,013 triangles", "cd_nozzle_contours.png", docs=True)
        study.copy_to_docs(render(data, [mach, (p2, "Static pressure, MUSCL + SSP-RK2", r"$p$", 1.5)], "cd_nozzle_startup.webp"))
        study.copy_to_docs(tile(data, m2, "cd_nozzle_mach.webp"))


if __name__ == "__main__":
    main()

