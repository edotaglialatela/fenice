"""The fields of the 3-D Taylor-Green vortex (Re = 1600) on 192^3 cells, WENO5-Z and SSP-RK3: the vortices in motion and the vorticity.

    python cases/validation/benchmarks/taylor_green_3d_fields.py            # on the graphics card (24 min on an RTX 4060)
    python cases/validation/benchmarks/taylor_green_3d_fields.py --docs     # also docs/img/

Needs a solver built for the graphics card and PyVista (python prerequisites.py --viz3d). The run goes to
results/validation/taylor_green_3d/q192/ (reused when it is there; 102 snapshots, 27 GB). Pictures:

* taylor_green_3d_q.webp: the iso-surface Q = Q_LEVEL of the Q-criterion Q = (|Omega|^2 - |S|^2)/2, coloured by omega_z, while the
  camera turns 60 degrees;
* taylor_green_3d_vorticity_weno5.png: |omega| on the faces of the box and on the plane x = 0 at four times.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import fenice
from fenice import study

sys.path.insert(0, str(Path(__file__).resolve().parent))
from taylor_green_3d import CASE, FINE_N as N, FINE_RUN, L, STUDY, pick_snapshot, read_monitor, read_vtr, velocity_gradient, vorticity, vorticity_figure  # noqa: E402

Q_LEVEL, WZ_RANGE = 3.0, 8.0
T_START = 3.4         # Q first exceeds Q_LEVEL
WIDTH_IN, WIDTH_PX = 4.6, 1100


def frame(job):
    """One frame: the surface drawn by PyVista, set into a figure of the documentation's style."""
    import pyvista as pv
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    t, path, turn = job
    plt = study.use_style()
    g = velocity_gradient(read_vtr(path)[1])
    h = L / N
    grid = pv.ImageData(dimensions=(N, N, N), spacing=(h, h, h), origin=(h / 2, h / 2, h / 2))
    grid.point_data["Q"] = (-0.5 * sum(g[i][j] * g[j][i] for i in range(3) for j in range(3))).ravel()
    grid.point_data["wz"] = (g[1][0] - g[0][1]).ravel()
    left, right, bottom, top = 0.08, 0.62, 0.08, 0.28   # margins in inches
    side = WIDTH_IN - left - right
    height = side + bottom + top
    dpi = WIDTH_PX / WIDTH_IN
    pixels = int(round(side * dpi))
    p = pv.Plotter(off_screen=True, window_size=(pixels, pixels))
    p.set_background("white")
    p.enable_anti_aliasing("ssaa")
    iso = grid.contour([Q_LEVEL], scalars="Q")
    if iso.n_points:
        p.add_mesh(iso, scalars="wz", cmap="coolwarm", clim=(-WZ_RANGE, WZ_RANGE), smooth_shading=True, specular=0.3, show_scalar_bar=False)
    p.add_mesh(pv.Box(bounds=(0, L, 0, L, 0, L)).outline(), color="#4a4a4a", line_width=2)
    p.camera_position = "iso"
    p.camera.Azimuth(turn)
    p.camera.Zoom(0.97)   # the whole box at every angle
    picture = p.screenshot(return_img=True)
    p.close()
    with plt.rc_context({"figure.constrained_layout.use": False, "axes.grid": False}):
        fig = plt.figure(figsize=(WIDTH_IN, height), dpi=dpi)
        ax = fig.add_axes([left / WIDTH_IN, bottom / height, side / WIDTH_IN, side / height])
        ax.imshow(picture)
        ax.set_axis_off()
        fig.text((left + side / 2) / WIDTH_IN, 1 - 0.19 / height, rf"$t = {t:.1f}$", ha="center")
        cax = fig.add_axes([(left + side + 0.06) / WIDTH_IN, (bottom + 0.15 * side) / height, 0.09 / WIDTH_IN, 0.7 * side / height])
        fig.colorbar(ScalarMappable(Normalize(-WZ_RANGE, WZ_RANGE), "coolwarm"), cax=cax).set_label(r"$\omega_z$")
        fig.canvas.draw()
        image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    return image


def animation(shots, docs):
    shots = [s for s in shots if s[0] >= T_START - 1e-9]
    jobs = [(t, path, 60.0 * k / max(len(shots) - 1, 1)) for k, (t, path) in enumerate(shots)]
    with ProcessPoolExecutor(4) as pool:
        images = list(pool.map(frame, jobs))
    out = study.study_dir(STUDY) / "taylor_green_3d_q.webp"
    images[0].save(out, save_all=True, append_images=images[1:], duration=[80] * (len(images) - 1) + [1500], loop=0, quality=82, method=4)
    print(f"[WEBP] {out}  ({len(images)} frames, {out.stat().st_size / 1e6:.1f} MB)")
    if docs:
        study.copy_to_docs(out)


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    d = study.run_cached(STUDY, FINE_RUN, CASE, f"nx={N}", f"ny={N}", f"nz={N}", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3",
                         "save_interval=1000000", "write_interval_time=0.2", "monitor_interval=20", "device=gpu", force=args.force, done="*/*_monitor.csv")
    case = study.case_output(d)
    t, ke, eps = read_monitor(case)
    k = int(np.argmax(eps))
    print(f"{N}^3: peak dissipation {eps[k]:.4f} at t = {t[k]:.2f}, E_k(20)/E_k(0) = {ke[-1] / ke[0]:.3f}")
    shots = fenice.read_pvd(case)
    picked = {}
    for t, path in shots:
        if min(abs(t - 4.0 * m) for m in range(4)) < 0.11:
            pick_snapshot(picked, t, vorticity(read_vtr(path)[1]))
    study.save(vorticity_figure(study.use_style(), picked, vmax=8.0), STUDY, "taylor_green_3d_vorticity_weno5.png", args.docs)
    animation(shots, args.docs)


if __name__ == "__main__":
    main()
