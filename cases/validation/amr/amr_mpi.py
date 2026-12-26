"""AMR on threads and MPI ranks: same state as the serial run, time of the time loop and of the remesh.

    python cases/validation/amr/amr_mpi.py             # results/validation/amr_mpi/
    python cases/validation/amr/amr_mpi.py --docs      # also docs/img/amr_mpi.png
    python cases/validation/amr/amr_mpi.py --check     # bitwise equality with serial on 1 to 7 ranks

Runs "IBM Airfoil AMR" on 720 x 360 (two levels, the airfoil kept at the finest level and the wake
refined, so the leaves change during the run) for 50 steps: serial on one thread, OpenMP on 2 to 16
threads and MPI on 2 to 16 ranks (one thread per rank). Checks that every final state is bit for bit
the serial one, and prints the wall time of the time loop and the part of it that is remesh (the
gather of the state, the indicator, the adaptation and the rebuild, which every rank repeats).
Each rank stores its owned leaves and their halo (FENICE_REPLICATED_REMESH=1: the whole mesh). Run it on an idle machine: the times are the point. Figure: amr_mpi.png.

--check runs four cases that adapt during the run (dynamic Sod, the airfoil with the immersed body and the
non-reflecting outlet, a periodic viscous manufactured solution, and one with a time-dependent source)
serially and on 1 to 7 MPI ranks and compares the final states bit for bit, then a run stopped halfway and resumed on another
number of ranks (1->3, 3->5, 4->2, 2->7) against the uninterrupted serial run, the same for the 3-D manufactured solution
(an octree checkpoint: leaf_k and rho w), the same on a static mesh with MUSCL in 2-D and 3-D (the checkpoint's time history at
the level jumps), and a hot start from an octree checkpoint on 1 to 4 ranks. CI runs the shorter --per-push on every platform at every push
and the whole check weekly.
"""
import json
import os

from pathlib import Path

import numpy as np

import fenice
from fenice import study

STUDY, CASE = "amr_mpi", "IBM Airfoil AMR"
STEPS = 50
BASE = ("nx=720", "ny=360", f"max_steps={STEPS}")
THREADS, RANKS = [1, 2, 4, 8, 16], [2, 4, 8, 16]


def measure(args, tag, mpi=0, threads=None):
    """Timing run, cached as JSON. Returns {"wall": time loop [s], "remesh": its remesh part [s], "leaves": at the end}."""
    d = study.study_dir(STUDY) / tag
    info = d / "info.json"
    if args.force or not info.exists():
        d.mkdir(parents=True, exist_ok=True)
        print(f"[RUN] {STUDY}/{tag}", flush=True)
        r = fenice.run(CASE, *BASE, "save_interval=1000000000", out_root=d, mpi=mpi, threads=threads, dump=d / "final.npz")
        got = fenice.parse_summary(r.stdout, require=("amr",))
        info.write_text(json.dumps({"wall": got["wall"], "remesh": got["remesh"], "leaves": got["leaves"]}))
    return d, json.loads(info.read_text())


SPHERE_GHOST = ["nx=24", "ny=12", "nz=6", "Lz=1.0", "ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "bc_zmin=wall", "bc_zmax=wall"]
LES_SPHERE = ["nx=24", "ny=12", "nz=12", "Lz=2.0", "ibm_shape=Sphere", "ibm_cz=1.0", "ibm_radius=0.3", "bc_zmin=wall", "bc_zmax=wall", "use_viscous=true", "use_les=true",
              "les_model=smagorinsky", "ibm_wall_model=equilibrium", "reynolds=20000", "amr_max_level=1", "amr_refine_every=3"]
FOURTH = ["reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3", "flux_quadrature=fourth"]
CHECK_CASES = {   # name: (case, overrides)
    "sod": ("Sod Shock Tube", ["nx=50", "ny=4", "Ly=0.08", "amr_max_level=2", "amr_refine_every=4"]),
    "airfoil": ("IBM Airfoil AMR", ["t_end=0.6"]),
    "sod_init_levels": ("Sod Shock Tube", ["nx=50", "ny=4", "Ly=0.08", "amr_max_level=2", "amr_refine_every=4", "amr_init_levels=1"]),
    # default indicator: all three levels stay in use and the leaves change during the run (with amr_criterion=0.01 the whole
    # domain was refined at the start and the 2 steps of t_end=0.05 never remeshed)
    "mms": ("Manufactured Solution", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "max_steps=16"]),
    "mms_unsteady": ("Manufactured Solution Unsteady Euler",
                     ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "max_steps=8"]),
    # 3-D adaptive meshes (octrees): the Sod tube along x with periodic transverse axes, and the viscous manufactured solution
    "sod3d": ("Sod Shock Tube", ["nx=50", "ny=2", "nz=2", "Ly=0.04", "Lz=0.04", "amr_max_level=2", "amr_refine_every=4",
                                 "bc_ymin=periodic", "bc_ymax=periodic", "bc_zmin=periodic", "bc_zmax=periodic"]),
    "mms3d": ("Manufactured Solution 3D", ["nx=8", "ny=8", "nz=8", "amr_max_level=2", "amr_refine_every=2", "max_steps=8",
                                          "amr_criterion=0.8"]),   # (0.8: two levels in use, level jumps; 0.1 refines every leaf)
    # WENO5-Z (the two outer cells of a wide face in the halo), 2-D with walls and ghost layers, and an octree
    "sod_weno5": ("Sod Shock Tube", ["nx=50", "ny=6", "Ly=0.12", "amr_max_level=2", "amr_refine_every=4", "reconstruction=weno5",
                                     "time_scheme=SSP Runge-Kutta 3", "bc_xmin=wall", "bc_xmax=wall", "boundary_order=2"]),
    "sod3d_weno5": ("Sod Shock Tube", ["nx=50", "ny=3", "nz=3", "Ly=0.06", "Lz=0.06", "amr_max_level=2", "amr_refine_every=4",
                                       "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3", "bc_ymin=periodic", "bc_ymax=periodic",
                                       "bc_zmin=periodic", "bc_zmax=periodic"]),
    # Transverse variation across rank boundaries, including both transverse axes on the octree.
    "fourth": ("Manufactured Solution", [*FOURTH, "nx=24", "ny=24", "amr_max_level=2", "amr_refine_every=2", "max_steps=6"]),
    "fourth3d": ("Manufactured Solution 3D", [*FOURTH, "nx=8", "ny=8", "nz=8", "amr_max_level=2", "amr_criterion=0.8",
                                             "amr_refine_every=2", "max_steps=6"]),
    # MUSCL with SSP-RK2 between walls, second-order boundary faces
    "sod_muscl": ("Sod Shock Tube", ["nx=50", "ny=6", "Ly=0.12", "amr_max_level=2", "amr_refine_every=4", "reconstruction=muscl",
                                     "time_scheme=SSP Runge-Kutta 2", "bc_xmin=wall", "bc_xmax=wall", "boundary_order=2"]),
    # the immersed wall of a sphere on the shares of the ranks (the wall is active: the body band is six finest cells wide)
    "sphere3d_ghost": ("IBM Flow over Cylinder", SPHERE_GHOST + ["amr_max_level=2", "amr_refine_every=3", "max_steps=30"]),
    # LES: the closure across the level jumps of a box refined in the middle, and round a sphere with the wall model
    "les3d": ("LES Compressible HIT", ["nx=12", "ny=12", "nz=12", "amr_max_level=1", "amr_criterion=1e6", "max_steps=8",
                                       "amr_force_box=1.6 4.7 1.6 4.7 1.6 4.7"]),
    "les_sphere3d": ("IBM Flow over Cylinder", LES_SPHERE + ["max_steps=20"]),
    # the k-omega SST model on four levels, beside a no-slip side and an airfoil (the first mesh is refined on the ranks as well)
    "sst_airfoil": ("IBM Airfoil", ["nx=64", "ny=32", "amr_max_level=3", "amr_refine_every=4", "max_steps=12", "use_viscous=true", "turbulence_model=sst",
                                    "mu=1e-5", "bc_ymin=no_slip"]),
    # and on an octree, round a sphere
    "sst_sphere3d": ("IBM Flow over Cylinder", SPHERE_GHOST + ["amr_max_level=2", "amr_refine_every=3", "max_steps=20", "use_viscous=true", "turbulence_model=sst",
                                                               "reynolds=0", "mu=1e-5", "bc_ymin=no_slip", "turbulence_intensity=0.1", "turbulence_viscosity_ratio=100"]),
}


def check(ranks, per_push=False):
    """Serial against 1..N ranks on the check cases (2-D and 3-D): the dumped states must be identical bit for bit.
    per_push: the first row on 1..4 ranks, every other one on ONE count (2, 3, 4 in turn), one resume (1->3, 4->2 in turn) per restart row."""
    ok = True
    for row, (name, (case, sets)) in enumerate(CHECK_CASES.items()):
        sets = ["use_amr=true", *sets]
        out = study.study_dir(STUDY) / "check" / name
        out.mkdir(parents=True, exist_ok=True)
        fenice.run(case, *sets, "save_interval=1000000000", out_root=out / "serial", dump=out / "serial.npz")
        ref = fenice.read_dump(out / "serial.npz")
        line = f"{name:13s} serial ({len(ref['U'])} leaves)"
        for n in [2 + row % 3] if per_push and row else range(1, ranks + 1):
            fenice.run(case, *sets, "save_interval=1000000000", out_root=out / f"np{n}", mpi=n, dump=out / f"np{n}.npz")
            got = fenice.read_dump(out / f"np{n}.npz")
            same = all(np.array_equal(got[k], ref[k]) for k in ("U", "leaf_meta", "turbulence") if k in ref)
            ok = ok and same
            line += f" | np{n} {'==' if same else 'DIFFERS'}"
        print(line, flush=True)
    for row, spec in enumerate((RESTART_2D, RESTART_3D, RESTART_3D_GHOST, RESTART_HISTORY, RESTART_HISTORY_3D, RESTART_REMESH, RESTART_FOURTH, RESTART_LES)):
        pairs = [((1, 3), (4, 2))[row % 2]] if per_push else [p for p in RESTARTS if max(p) <= ranks]
        ok = check_restart(spec, pairs) and ok
    ok = check_hot_start_3d([3] if per_push else range(1, 5)) and ok
    ok = check_forces_3d([4] if per_push else range(1, ranks + 1)) and ok
    print("ALL MATCH (bitwise)" if ok else "MISMATCH")
    return 0 if ok else 1


def check_forces_3d(counts):
    """The [[force]] rows of a 3-D adaptive sphere (immersed wall): the file of every rank count is the serial one, byte for byte, and
    Fx equals the monitor's (the same momentum balance of the solid leaves)."""
    out = study.study_dir(STUDY) / "check" / "forces3d"
    case = out / "case"
    case.mkdir(parents=True, exist_ok=True)
    text = (Path(__file__).resolve().parents[3] / "cases" / "ibm_flow_over_cylinder" / "case.toml").read_text(encoding="utf-8")
    text += "\n[[force]]\nname = \"sphere\"\nreference_length = 0.6\nreference_density = 1.0\nreference_velocity = 1.0\ninterval = 5\n"
    (case / "case.toml").write_text(text, encoding="utf-8", newline="\n")
    sets = ["use_amr=true", *SPHERE_GHOST, "amr_max_level=2", "amr_refine_every=3", "max_steps=30", "monitor_interval=30",
            "save_interval=1000000000"]
    rows = {}
    for n in (0, *counts):   # 0 = serial
        d = out / f"np{n}"
        fenice.run(str(case), *sets, out_root=d, **({"mpi": n} if n else {}))
        rows[n] = next(d.rglob("*_force.csv")).read_text()
    mon = next((out / "np0").rglob("*_monitor.csv")).read_text().strip().splitlines()
    fx_monitor = float(mon[-1].split(",")[5])
    last = rows[0].strip().splitlines()[-1].split(",")
    fx_force = float(last[2])
    same = all(rows[n] == rows[0] for n in rows)
    close = abs(fx_force - fx_monitor) <= 1e-8 * max(1.0, abs(fx_monitor)) and abs(fx_force) > 1e-3
    print(f"forces3d      serial {len(rows[0].splitlines()) - 1} rows | np {', '.join(map(str, counts))} {'==' if same else 'DIFFER'} | "
          f"Fx {fx_force:.6e} vs monitor {fx_monitor:.6e} {'ok' if close else 'DIFFERS'}")
    return same and close


RESTART_LES = ("restart_les", "IBM Flow over Cylinder", ["use_amr=true", *LES_SPHERE])
RESTARTS = [(1, 3), (3, 5), (4, 2), (2, 7)]   # (ranks before, ranks after)


RESTART_2D = ("restart", "Sod Shock Tube", ["use_amr=true", "Lx=2.0", "nx=128", "ny=16", "Ly=0.25", "amr_max_level=3", "amr_refine_every=2"])
# the 3-D manufactured solution: three levels with jumps, rho w != 0, remeshes before and after the stop (every 2 steps)
RESTART_3D = ("restart3d", "Manufactured Solution 3D", ["use_amr=true", "nx=6", "ny=6", "nz=6", "amr_max_level=2", "amr_refine_every=2",
                                                        "amr_criterion=2.0"])


RESTART_3D_GHOST = ("restart3dg", "IBM Flow over Cylinder", ["use_amr=true", *SPHERE_GHOST, "amr_max_level=2", "amr_refine_every=2"])


# the time history at the level jumps (a reconstruction) in the checkpoint: a static mesh, so no remesh forgets it at the stop; the
# jumps of the forced box cross the waves
RESTART_HISTORY = ("restart_hist", "Sod Shock Tube", ["use_amr=true", "nx=64", "ny=8", "Ly=0.125", "amr_max_level=2", "amr_criterion=1e9",
                                                      "amr_force_box=0.3 0.5 -1 1", "reconstruction=muscl"])
RESTART_HISTORY_3D = ("restart_hist3d", "Manufactured Solution 3D", ["use_amr=true", "nx=8", "ny=8", "nz=8", "amr_max_level=1",
                                                                     "amr_criterion=1e9", "amr_force_box=0.3 0.7 0.3 0.7 0.3 0.7",
                                                                     "reconstruction=muscl"])
# a remesh after every step: the history follows the leaves that stay, also to another rank
RESTART_REMESH = ("restart_remesh", "Sod Shock Tube", ["use_amr=true", "nx=64", "ny=8", "Ly=0.125", "amr_max_level=2", "amr_refine_every=1",
                                                       "reconstruction=muscl"])
# A changed partition must preserve the two transverse rings and the time history at the level jump.
RESTART_FOURTH = ("restart_fourth", "Manufactured Solution", ["use_amr=true", *FOURTH, "nx=16", "ny=16", "amr_max_level=1",
                                                              "amr_criterion=1e9", "amr_force_box=0.25 0.75 0.25 0.75", "t_end=1"])


def check_restart(spec, pairs):
    """A run stopped halfway and resumed on another number of ranks must end in the state of the uninterrupted serial run."""
    name, case, sets = spec
    out = study.study_dir(STUDY) / "check" / name
    out.mkdir(parents=True, exist_ok=True)
    fenice.run(case, *sets, "max_steps=24", "save_interval=1000000000", out_root=out / "serial", dump=out / "serial.npz")
    ref = fenice.read_dump(out / "serial.npz")
    ok, line = True, f"{name:13s} serial ({len(ref['U'])} leaves)"
    for a, b in pairs:
        d = out / f"np{a}_{b}"
        fenice.run(case, *sets, "max_steps=12", "save_interval=12", out_root=d, mpi=a)
        fenice.run(case, *sets, "max_steps=12", "save_interval=1000000000", "resume=true", out_root=d, mpi=b, dump=out / f"np{a}_{b}.npz")
        got = fenice.read_dump(out / f"np{a}_{b}.npz")
        same = np.array_equal(got["U"], ref["U"]) and np.array_equal(got["leaf_meta"], ref["leaf_meta"])
        ok = ok and same
        line += f" | {a}->{b} {'==' if same else 'DIFFERS'}"
    print(line, flush=True)
    return ok


def check_hot_start_3d(counts):
    """A hot start from the checkpoint of a 3-D adaptive run (sampled at the leaf centres) is the same on every rank count, bit for bit."""
    name, case, sets = RESTART_3D
    out = study.study_dir(STUDY) / "check" / "hot3d"
    out.mkdir(parents=True, exist_ok=True)
    fenice.run(case, *sets, "max_steps=10", "save_interval=10", out_root=out / "source")
    src = sorted((out / "source").rglob("*_restart.npz"))[0]
    tail = ["max_steps=4", "save_interval=1000000000", "use_hot_start=true", f"hot_start_file={src}"]
    target = [s for s in sets if not s.startswith("amr_max_level")] + ["amr_max_level=1"]
    fenice.run(case, *target, *tail, out_root=out / "serial", dump=out / "serial.npz")
    ref = fenice.read_dump(out / "serial.npz")
    ok, line = True, f"hot3d         serial ({len(ref['U'])} leaves)"
    for n in counts:
        fenice.run(case, *target, *tail, out_root=out / f"np{n}", mpi=n, dump=out / f"np{n}.npz")
        got = fenice.read_dump(out / f"np{n}.npz")
        same = np.array_equal(got["U"], ref["U"]) and np.array_equal(got["leaf_meta"], ref["leaf_meta"])
        ok = ok and same
        line += f" | np{n} {'==' if same else 'DIFFERS'}"
    print(line, flush=True)
    return ok


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="bitwise equality with serial on 1..7 ranks")
    ap.add_argument("--ranks", type=int, default=7, help="with --check: the largest number of ranks (default 7)")
    ap.add_argument("--per-push", action="store_true", help="with --check: the shorter check CI runs on every push (one rank count per row, "
                    "one resume per restart row, up to 4 ranks); --ranks is ignored")
    ap.add_argument("--phys", type=int, default=0, help="physical cores of the machine that ran the timings (default: this one)")
    args = ap.parse_args()
    if args.check:
        os.environ["FENICE_CHECK_HALO"] = "1"   # every rank checks that its share holds what its faces read
        raise SystemExit(check(4 if args.per_push else args.ranks, args.per_push))
    plt = study.use_style()
    d0, serial = measure(args, "serial", threads=1)
    ref = fenice.read_dump(d0 / "final.npz")
    omp, mpi = {}, {}
    for n in THREADS[1:]:
        omp[n] = measure(args, f"omp{n}", threads=n)
    for n in RANKS:
        mpi[n] = measure(args, f"mpi{n}", mpi=n)
    omp[1] = (d0, serial)

    print(f"\n{'run':>10} {'wall [s]':>9} {'speed-up':>9} {'remesh [s]':>11}  state vs serial   ({serial['leaves']} leaves)")
    rows = [("serial", serial, d0)] + [(f"omp {n}", omp[n][1], omp[n][0]) for n in THREADS[1:]] \
        + [(f"mpi {n}", mpi[n][1], mpi[n][0]) for n in RANKS]
    for name, info, d in rows:
        got = fenice.read_dump(d / "final.npz")
        same = np.array_equal(got["U"], ref["U"]) and np.array_equal(got["leaf_meta"], ref["leaf_meta"])
        print(f"{name:>10} {info['wall']:9.2f} {serial['wall'] / info['wall']:9.2f} {info['remesh']:11.2f}  "
              f"{'identical' if same else 'DIFFERENT'}")
        if not same:
            raise SystemExit(f"{name}: the final state differs from the serial run")

    # Speed-up over the serial adaptive run (whole time loop, and the time stepping alone: the remesh is the part that scales
    # least), and what the adaptive run gains over the uniform solver on the same threads (the runs of amr_advantage.py, if there)
    fig, ax = plt.subplots(1, 2, figsize=(study.FULL, 2.52))
    n_all = np.array([1, 2, 4, 8, 16])
    step1 = serial["wall"] - serial["remesh"]
    ax[0].plot(n_all, n_all, ":", color="grey", label="ideal")
    for runs, counts, c, name in ((omp, THREADS, "#2a78d6", "OpenMP threads"), (mpi, [1] + RANKS, "#eb6834", "MPI ranks")):
        info = [serial if n == 1 else runs[n][1] for n in counts]
        ax[0].plot(counts, [step1 / (i["wall"] - i["remesh"]) for i in info], "o-", color=c, lw=1.2, ms=3.5, label=f"{name}: time stepping")
        ax[0].plot(counts, [serial["wall"] / i["wall"] for i in info], "s--", color=c, lw=1.0, ms=3.2, alpha=0.8, label=f"{name}: with the remesh")
    ax[0].set_xscale("log", base=2)
    ax[0].set_yscale("log", base=2)
    ax[0].set_xticks(n_all, [str(n) for n in n_all])
    ax[0].set_yticks(n_all, [str(n) for n in n_all])
    phys = args.phys or max(1, (os.cpu_count() or 2) // 2)   # cores of the timing machine (two hardware threads per core)
    if phys < 16:   # the counts above the physical cores use both hardware threads of a core
        ax[0].axvspan(phys, 16.5, color="grey", alpha=0.08)
        ax[0].text((phys * 16.5) ** 0.5, 1.08, "SMT", fontsize=8, color="grey", ha="center")
    ax[0].set(xlabel=f"threads or ranks ({phys} physical cores)", title="(a) speed-up over the serial adaptive run",
              xlim=(0.9, 16.5), ylim=(0.9, 16.5))
    ax[0].grid(True, which="major", ls="--", alpha=0.4)
    adv = fenice.RESULTS / "validation" / "amr_advantage"
    uni = {n: json.loads((adv / f"uni_t{n}" / "info.json").read_text())["wall"] for n in THREADS if (adv / f"uni_t{n}" / "info.json").exists()}
    if len(uni) == len(THREADS):
        gain = [uni[n] / (serial if n == 1 else omp[n][1])["wall"] for n in THREADS]
        ax[1].plot(THREADS, gain, "o-", color="#2a78d6", lw=1.2, ms=3.5)
        for n, g in zip(THREADS, gain):
            ax[1].annotate(f"{g:.0f}x", (n, g), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#2a78d6")
        ax[1].axhline(1.0, color="grey", ls=":")
        ax[1].text(1.05, 1.6, "uniform solver", fontsize=8, color="grey")
        ax[1].set_xscale("log", base=2)
        ax[1].set_xticks(THREADS, [str(n) for n in THREADS])
        ax[1].set(xlabel="OpenMP threads (both solvers)", ylim=(0, 1.25 * max(gain)),
                  title="(b) uniform over adaptive time")
        ax[1].grid(True, which="major", ls="--", alpha=0.4)
    else:
        ax[1].axis("off")
        ax[1].text(0.5, 0.5, "run amr_advantage.py for the comparison\nwith the uniform solver", ha="center", transform=ax[1].transAxes)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, columnspacing=1.2)
    study.save(fig, STUDY, "amr_mpi.png", args.docs)


if __name__ == "__main__":
    main()
