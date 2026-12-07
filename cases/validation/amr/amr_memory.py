"""Memory and time of the AMR on MPI ranks (the replicated baseline, FENICE_REPLICATED_REMESH=1, and the distributed storage).

    python cases/validation/amr/amr_memory.py                    # results/validation/amr_memory/
    python cases/validation/amr/amr_memory.py --ranks 1 2 4 8    # a subset of the rank counts (1 = serial, one thread)
    python cases/validation/amr/amr_memory.py --only airfoil_720 --steps 20
    python cases/validation/amr/amr_memory.py --reach            # also the halo reach of the meshes (serial, FENICE_HALO_REACH=1)
    python cases/validation/amr/amr_memory.py --docs             # also docs/img/amr_memory.png

Runs "IBM Airfoil AMR" on 720 x 360 and on 1440 x 720 (two levels, the airfoil kept at the finest level and the wake refined)
serially on one thread and on 2 to 16 MPI ranks (one thread per rank), and reads what the solver prints at the end of an AMR
run: the resident memory of every rank (after setup, after the initial adaptation, at the end, and the peak: min / max over
the ranks), the bytes of its tables (mesh, engine, the arrays sized by the uniform mesh of a level), the wall time of the time
loop and its remesh parts. A rank keeps its owned leaves and the halo between remeshes (the whole mesh during one, and always with
FENICE_REPLICATED_REMESH=1: set it in the environment for that baseline). Run it on an idle machine; the runs are cached (--force re-runs them).
Prints a table and writes summary.json (and the figure amr_memory.png).
"""
import json
import os

import fenice
from fenice import study

STUDY, CASE = "amr_memory", "IBM Airfoil AMR"
CASES = {"airfoil_720": ("nx=720", "ny=360"), "airfoil_1440": ("nx=1440", "ny=720")}
RANKS = [1, 2, 4, 8, 16]

MEMORY = fenice.summary.MEMORY


def measure(args, name, ranks):
    """One run (cached as info.json): `ranks` == 1 is the serial run on one thread."""
    tag = f"{name}_s{args.steps}_{'serial' if ranks == 1 else f'mpi{ranks}'}"
    d = study.study_dir(STUDY) / tag
    info = d / "info.json"
    if args.force or not info.exists():
        d.mkdir(parents=True, exist_ok=True)
        print(f"[RUN] {STUDY}/{tag}", flush=True)
        r = fenice.run(CASE, *CASES[name], f"max_steps={args.steps}", "save_interval=1000000000", out_root=d,
                       mpi=ranks if ranks > 1 else 0, threads=1 if ranks == 1 else None)
        info.write_text(json.dumps(fenice.parse_summary(r.stdout, require=("amr", "parts", "memory", "tables")), indent=1))
    return json.loads(info.read_text())


def reach(name, steps):
    """The halo reach the solver prints with FENICE_HALO_REACH=1 (serial run; the reach does not depend on the partition)."""
    d = study.study_dir(STUDY) / f"{name}_reach"
    os.environ["FENICE_HALO_REACH"] = "1"
    try:
        r = fenice.run(CASE, *CASES[name], f"max_steps={steps}", "save_interval=1000000000", out_root=d)
    finally:
        del os.environ["FENICE_HALO_REACH"]
    return [line for line in r.stdout.splitlines() if "halo reach" in line]



LABELS = {"airfoil_720": r"airfoil, $720\times360$ base", "airfoil_1440": r"airfoil, $1440\times720$ base"}


def figure(plt, ranks, runs, steps):
    """runs: {case: {"peak", "end": MB of the largest rank, "step", "remesh": s}, one value per rank count}."""
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(1, 2, figsize=(study.FULL, 2.7))
    colours = ["#257de0", "#f47230", "#2a9d55"]
    for k, (name, r) in enumerate(runs.items()):
        c = colours[k % 3]
        ax[0].plot(ranks, r["peak"], "o-", color=c, lw=1.1, ms=3.4)
        ax[0].plot(ranks, r["end"], "s--", color=c, lw=1.0, ms=3.0)
        ax[1].plot(ranks, r["step"], "o-", color=c, lw=1.1, ms=3.4)
        ax[1].plot(ranks, r["remesh"], "s--", color=c, lw=1.0, ms=3.0)
    for a in ax:
        a.set_xscale("log", base=2)
        a.set_xticks(ranks, [str(n) for n in ranks])
        a.minorticks_off()
        a.set_xlabel("MPI ranks (1: serial)")
        a.set_ylim(0, None)
    ax[0].set_title("(a) memory of the largest rank [MB]:\npeak (solid), at the end (dashed)", loc="left")
    ax[1].set_title(f"(b) wall time of {steps} steps [s]:\ntime stepping (solid), remesh (dashed)", loc="left")
    hs = [Line2D([], [], color=colours[k % 3], lw=2, label=LABELS.get(name, name)) for k, name in enumerate(runs)]
    fig.legend(handles=hs, loc="outside lower center", ncol=len(hs), frameon=False)
    return fig


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--ranks", type=int, nargs="+", default=RANKS, help="rank counts (1: serial, one thread)")
    ap.add_argument("--only", nargs="+", choices=list(CASES), help="only these meshes")
    ap.add_argument("--steps", type=int, default=50, help="time steps per run (default 50)")
    ap.add_argument("--reach", action="store_true", help="also print the halo reach of each mesh")
    args = ap.parse_args()
    names = args.only or list(CASES)
    results = {name: {n: measure(args, name, n) for n in args.ranks} for name in names}

    for name in names:
        res = results[name]
        first = res[args.ranks[0]]
        t = first["tables"]
        print(f"\n{name}: {first['leaves']} leaves at the end, {args.steps} steps; tables of a rank [MB]: mesh {t['mesh']:.0f}, "
              f"engine {t['engine']:.0f}, uniform-mesh arrays {t['uniform']:.0f}, body band {t['band']:.0f}")
        print(f"{'ranks':>6} {'wall':>7} {'remesh':>7} {'gather':>7} {'indic.':>7} {'adapt':>7} {'build':>7} {'part.':>7}"
              f" | {'RSS per rank [MB]: setup':>24} {'init':>13} {'end':>13} {'peak':>13}")
        for n in args.ranks:
            r = res[n]
            p, lo, hi = r["parts"], r["memory_min"], r["memory_max"]
            mem = " ".join(f"{lo[k]:6.0f}-{hi[k]:<6.0f}" for k in MEMORY)
            print(f"{n:>6} {r['wall']:7.2f} {r['remesh']:7.2f} {p['gather']:7.2f} {p['indicator']:7.2f} {p['adapt']:7.2f} "
                  f"{p['build']:7.2f} {p['partition']:7.2f} |          {mem}")
        if args.reach:
            for line in reach(name, min(args.steps, 10)):
                print(line)
    (study.study_dir(STUDY) / "summary.json").write_text(json.dumps(results, indent=1))

    plt = study.use_style()
    runs = {name: {"peak": [results[name][n]["memory_max"]["peak"] for n in args.ranks],
                   "end": [results[name][n]["memory_max"]["end"] for n in args.ranks],
                   "step": [results[name][n]["wall"] - results[name][n]["remesh"] for n in args.ranks],
                   "remesh": [results[name][n]["remesh"] for n in args.ranks]} for name in names}
    fig = figure(plt, args.ranks, runs, args.steps)
    study.save(fig, STUDY, "amr_memory.png", args.docs)


if __name__ == "__main__":
    main()
