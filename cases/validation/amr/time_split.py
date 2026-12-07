"""Where the time of an adaptive run goes: the measured splits of the performance guide as stacked bars.

    python cases/validation/amr/time_split.py            # results/validation/amr_time_split/
    python cases/validation/amr/time_split.py --docs     # also docs/img/amr_time_split.png

The numbers are wall times measured with FENICE_PROFILE=1 on a Ryzen 7 7800X3D (8 cores, 16 threads), listed in
docs/source/guide/performance.md ("Where the AMR time goes"); nothing is run here. Cases: the 3-D octree sphere (Re 20,
base mesh 5 cells per box edge, 2 levels, 73 k leaves, immersed sphere, remesh every 4 steps) and the 2-D IBM airfoil
(Re 1000, 192 x 96 base mesh, 2 levels, t = 20, 8 threads). Figure: amr_time_split.png.
"""
from fenice import study

STUDY = "amr_time_split"
# categorical colours, in fixed order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

# (row label, [(part, seconds), ...]); the "rest" parts are differences of measured totals
PANELS = [
    ("octree step, 16 threads (1.94 s)",
     [("convective", 0.68), ("viscous", 0.55), ("primitive", 0.33), ("rest", 0.38)]),
    ("octree run, 16 threads (4.6 s)", [("time step", 4.23), ("remesh", 0.34)]),
    ("octree run, 8 MPI ranks (10.9 s)", [("time step", 8.56), ("remesh", 2.35)]),
    ("octree remesh, 8 ranks (2.35 s)", [("fetch of leaves", 1.33), ("indicator, flags", 0.89), ("rest", 0.13)]),
    ("airfoil remesh, 8 threads (3.1 s)",
     [("indicator", 1.15), ("engine", 0.75), ("wave speed", 0.68), ("adaptation", 0.55)]),
]


def main():
    args = study.parser(__doc__.splitlines()[0]).parse_args()
    plt = study.use_style()
    fig, ax = plt.subplots(figsize=(study.FULL, 3.3))
    for row, (label, parts) in enumerate(PANELS):
        tot = sum(v for _, v in parts)
        left = 0.0
        for k, (name, v) in enumerate(parts):
            f = v / tot
            ax.barh(row, f, left=left, height=0.62, color=COLORS[k % len(COLORS)], edgecolor="white", linewidth=1.2)
            if f >= 0.12:
                ax.text(left + f / 2, row, f"{name}\n{v:.2f} s", ha="center", va="center", fontsize=7.5, color="white",
                        linespacing=1.15)
            else:
                ax.text(1.01, row, f"{name}: {v:.2f} s", ha="left", va="center", fontsize=7.5, color=INK2)
            left += f
    ax.set_yticks(range(len(PANELS)), [lab for lab, _ in PANELS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25 %", "50 %", "75 %", "100 %"])
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("share of the measured time", loc="left")
    study.save(fig, STUDY, "amr_time_split.png", docs=args.docs)


if __name__ == "__main__":
    main()
