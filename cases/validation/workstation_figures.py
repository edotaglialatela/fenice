"""Figures of the workstation scaling study: speed-up, parallel efficiency, time split by section, weak scaling.

    python cases/validation/workstation_figures.py                    # from results/validation/workstation_scaling/scaling.json
    python cases/validation/workstation_figures.py --docs             # also docs/img/workstation_*.png
    python cases/validation/workstation_figures.py --extra MORE.json  # add cases of an earlier batch (same layout as scaling.json)

The runs are those of the scaling stage of the workstation script (see workstation_postprocess.py); nothing is run here.
A case is {mode: {workers: {"wall": s, "profile": {section: [min, max] or s}}}} with mode ranks, threads or hybrid ("RxT");
the speed-up is the time loop on one rank over that of the run, the efficiency the speed-up over the number of workers.
"""
import argparse
import json

import numpy as np

import fenice
from fenice import study

STUDY = "workstation_scaling"
CASES = {"uniform2d_muscl_4096": r"uniform 2-D, MUSCL, $4096^2$", "uniform2d_weno3_2048": r"uniform 2-D, WENO3-Z, $2048^2$",
         "uniform3d_muscl_256": r"uniform 3-D, MUSCL, $256^3$", "amr2d_airfoil_1440": "AMR airfoil, MUSCL",
         "amr2d_airfoil_1440_weno5": "AMR airfoil, WENO5-Z", "amr3d_sphere": "AMR octree sphere"}
MODES = {"ranks": ("#c0392b", "o", "-", "MPI ranks"), "threads": ("#257de0", "s", "-", "OpenMP threads"),
         "hybrid": ("#2a9d55", "^", "none", "ranks $\\times$ threads, at the ranks")}
TICKS = [1, 2, 4, 8, 16, 32, 48]


def seconds(v):
    return float(v[-1] if isinstance(v, (list, tuple)) else v)


def series(case, mode):
    """(workers on the x axis, speed-up, efficiency) of one mode; hybrid runs sit at their number of ranks."""
    runs = case.get(mode, {})
    t1 = case["ranks"]["1"]["wall"] if "1" in case.get("ranks", {}) else None
    if not runs or t1 is None:
        return np.array([]), np.array([]), np.array([])
    keys = sorted(runs, key=lambda k: [int(p) for p in k.split("x")])
    x = np.array([int(k.split("x")[0]) for k in keys], float)
    workers = np.array([np.prod([int(p) for p in k.split("x")]) for k in keys], float)
    sp = np.array([t1 / runs[k]["wall"] for k in keys])
    return x, sp, sp / workers


def grid_axes(plt, data, phys):
    fig, axs = plt.subplots(2, 3, figsize=(study.FULL, 4.3), sharex=True, sharey=True)
    for ax, (name, title) in zip(axs.ravel(), [(n, t) for n, t in CASES.items() if n in data]):
        ax.set_title(title, loc="left")
        ax.set_xscale("log", base=2)
        ax.axvspan(phys, 64, color="0.93", lw=0, zorder=0)
        ax.set_xlim(0.8, 60)
        ax.set_xticks(TICKS, [str(t) for t in TICKS])
        ax.minorticks_off()
    for ax in axs[-1]:
        ax.set_xlabel("ranks or threads")
    return fig, axs


def draw_modes(ax, case, which):
    for mode, (c, m, ls, lab) in MODES.items():
        x, sp, eff = series(case, mode)
        if len(x):
            ax.plot(x, sp if which == "speed-up" else eff, color=c, marker=m, ls=ls, lw=1.1, ms=3.4 if ls != "none" else 3.8,
                    mec="white", mew=0.4, label=lab, zorder=3)


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--extra", nargs="*", default=[], help="more cases, same layout as scaling.json")
    args = ap.parse_args()
    src = study.study_dir(STUDY) / "scaling.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    for extra in args.extra:
        data.update(json.loads(open(extra, encoding="utf-8").read()))
    phys = data.get("phys", 24)
    plt = study.use_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    smt = Patch(color="0.93", label=f"beyond the {phys} physical cores")
    # speed-up and efficiency
    for which, name in (("speed-up", "workstation_speedup.png"), ("efficiency", "workstation_efficiency.png")):
        fig, axs = grid_axes(plt, data, phys)
        for ax, case in zip(axs.ravel(), [n for n in CASES if n in data]):
            draw_modes(ax, data[case], which)
            if which == "speed-up":
                ax.plot([1, 48], [1, 48], color="0.45", ls=":", lw=0.8, zorder=2)
        if which == "speed-up":
            axs[0, 0].set_yscale("log", base=2)
            axs[0, 0].set_yticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
            axs[0, 0].set_ylim(0.85, 40)
            extra = [Line2D([], [], color="0.45", ls=":", lw=0.8, label="ideal")]
        else:
            axs[0, 0].set_ylim(0, 1.08)
            extra = []
        for ax in axs.ravel():
            ax.minorticks_off()
        hs, ls = axs[0, 0].get_legend_handles_labels()
        fig.legend(hs + extra + [smt], ls + [h.get_label() for h in extra] + [smt.get_label()], loc="outside lower center", ncol=3,
                   frameon=False, columnspacing=1.2)
        study.save(fig, STUDY, name, args.docs)

    # time split: one rank for the uniform cases (the only profile they have), the adaptive cases against the ranks
    adaptive = [n for n in CASES if n in data and n.startswith("amr")]
    uniform = [n for n in CASES if n in data and n.startswith("uniform")]
    fig, axs = plt.subplots(2, 2, figsize=(study.FULL, 4.6))
    colours = {}
    palette = ["#c0392b", "#257de0", "#2a9d55", "#8e44ad", "#d35400", "#16a085", "#7f8c8d", "#b8860b", "#191919"]

    def colour(sec):
        if sec not in colours:
            colours[sec] = palette[len(colours) % len(palette)]
        return colours[sec]

    ax = axs[0, 0]
    secs = ["flux", "viscous", "viscous sweep", "update axpy", "boundary", "padded copy"]
    width = 0.8 / len(uniform)
    for k, name in enumerate(uniform):
        r = data[name]["ranks"]["1"]
        prof = {s_: seconds(v) / r["wall"] for s_, v in r.get("profile", {}).items()}
        ys = np.arange(len(secs)) + (k - (len(uniform) - 1) / 2) * width
        ax.barh(ys, [prof.get(s_, 0.0) for s_ in secs], height=width * 0.92, color=["#9ec5f2", "#4f97e4", "#0b3a75"][k % 3],
                label=CASES[name].replace("uniform ", ""))
    ax.set_yticks(np.arange(len(secs)), secs)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_title("(a) uniform cases, one rank", loc="left")
    ax.set_xlabel("fraction of the time loop")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    for ax, name, letter in zip(axs.ravel()[1:], adaptive, "bcd"):
        runs = data[name]["ranks"]
        keys = sorted((k for k in runs if runs[k].get("profile")), key=int)
        x = np.array([int(k) for k in keys])
        frac = {}
        for k in keys:
            for s_, v in runs[k]["profile"].items():
                if s_ != "time step":
                    frac.setdefault(s_, []).append(seconds(v) / runs[k]["wall"])
        top = sorted((s_ for s_ in frac if len(frac[s_]) == len(keys)), key=lambda s_: -max(frac[s_]))[:5]
        for s_ in top:
            ax.plot(x, frac[s_], color=colour(s_), marker="o", ms=3, lw=1.1, label=s_.replace("amr: ", ""))
        ax.set_xscale("log", base=2)
        ax.set_xticks(TICKS, [str(t) for t in TICKS])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel("MPI ranks")
        ax.set_title(f"({letter}) {CASES[name]}", loc="left")
        ax.legend(loc="best", frameon=False, fontsize=7.5, ncol=1, handlelength=1.4)
    fig.text(0.5, 0.0, "fraction of the time loop in each section (sections may nest; largest five)", ha="center", va="top",
             fontsize=8.5)
    study.save(fig, STUDY, "workstation_time_split.png", args.docs)

    # weak scaling
    weak = data.get("weak_uniform2d")
    if weak:
        fig, ax = plt.subplots(figsize=(study.HALF, 2.5))
        for mode in ("ranks", "threads"):
            c, m, ls, lab = MODES[mode]
            keys = sorted(weak[mode], key=int)
            x = np.array([int(k) for k in keys])
            t1 = weak[mode]["1"]["wall"]
            ax.plot(x, [t1 / weak[mode][k]["wall"] for k in keys], color=c, marker=m, lw=1.1, ms=3.4, mec="white", mew=0.4,
                    label=lab)
        ax.axvspan(phys, 64, color="0.93", lw=0, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(TICKS, [str(t) for t in TICKS])
        ax.minorticks_off()
        ax.set_xlim(0.8, 60)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("ranks or threads")
        ax.set_title("$T(1)/T(N)$, fixed cells per worker", loc="left")
        ax.legend(loc="lower left", frameon=False)
        study.save(fig, STUDY, "workstation_weak_scaling.png", args.docs)
    print(f"[DATA] {src}" + "".join(f" + {e}" for e in args.extra))


if __name__ == "__main__":
    main()
