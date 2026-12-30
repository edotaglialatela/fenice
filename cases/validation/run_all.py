"""Run the validation studies, grouped by what they establish and ordered by cost.

    python cases/validation/run_all.py                    # the quick studies of every group (minutes)
    python cases/validation/run_all.py --tier medium      # the quick and medium ones (up to a tier)
    python cases/validation/run_all.py --all              # also the long ones (MPI runs, hours in total)
    python cases/validation/run_all.py --budget 60        # stop a study at its next checkpoint after 60 minutes
    python cases/validation/run_all.py --all --docs       # and refresh the figures in docs/img/
    python cases/validation/run_all.py verification       # one group
    python cases/validation/run_all.py sod cavity         # these studies only
    python cases/validation/run_all.py --list             # groups, studies, tier and estimated cost

Groups (one folder each):
    verification  does the code solve the equations right? exact solutions, orders of accuracy
    benchmarks    reference solutions or data without a closed form, and grid convergence of them
    amr           the adaptive mesh: accuracy and cost against uniform meshes, MPI ranks
    features      one-off demonstrations of solver features

Each study keeps its runs in results/validation/<study>/ and re-uses them, so a second call
only redraws the figures; pass --force to re-run the simulations. Prints a summary and exits
with 1 if a study failed.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIERS = ("quick", "medium", "long")
PARTIAL = 75   # exit code of a study stopped by its budget (fenice.study.PARTIAL)
# group -> study -> (script relative to this folder and its arguments, tier, estimated core-hours or None)
# tier: "quick" (under 2 min, one core), "medium" (under 30 min, 4 cores), "long" (hours or MPI)
GROUPS = {
    "verification": {
        "riemann_2d": (["verification/riemann_2d.py"], "quick", 0.01),   # A1: 2-D Riemann problems, 100/200 and AMR
        "riemann_2d_full": (["verification/riemann_2d.py", "--full"], "medium", 0.1),   # A1: 2-D Riemann problems with the 400x400 reference
        "kelvin_helmholtz": (["verification/kelvin_helmholtz.py"], "quick", 0.01),   # A5: Kelvin-Helmholtz linear growth rate
        "implosions": (["verification/implosions.py"], "medium", 0.11),   # A7: Noh (exact) and Sedov (scaling), 2-D
        "blast_waves": (["verification/blast_waves.py"], "quick", 0.02),   # A2: Woodward-Colella blast waves, self-convergence
        "blast_waves_weno": (["verification/blast_waves_weno.py"], "medium", 0.07),   # A2: blast waves with WENO5-Z against the MUSCL run
        "sod": (["verification/sod.py"], "quick", None),
        "shock_order": (["verification/shock_order.py"], "quick", None),   # order of accuracy at a shock (Sod, 100 to 1600 cells)
        "isentropic_vortex": (["verification/isentropic_vortex.py"], "quick", None),
        "taylor_green": (["verification/taylor_green.py"], "quick", None),
        "taylor_green_animation": (["verification/taylor_green_animation.py"], "quick", None),
        "poiseuille": (["verification/poiseuille.py"], "quick", None),
        "stress_shocks": (["verification/stress_shocks.py"], "quick", 0.02),   # B0: strong shocks, vacuum, Mach 10-100, odd-even
        "shock_blend": (["verification/shock_blend.py"], "quick", 0.01),   # B2: odd-even cure, Sod accuracy, strong-shock tubes
        "ibm_vortex": (["verification/ibm_vortex.py"], "quick", None),   # curved IBM wall against the exact supersonic vortex, curvature correction
        "ibm_wedge": (["verification/ibm_wedge.py"], "quick", None),   # IBM wall against the exact oblique shock
        "load_bars": (["verification/load_bars.py"], "quick", None),   # error bars of the loads against exact loads
        "cut_wall_order_2d": (["verification/cut_wall_order_2d.py"], "medium", 0.05),   # no-slip cut wall: order in a square cavity (2-D)
        "cut_wall_order": (["verification/cut_wall_order.py"], "medium", 2.5),   # no-slip cut wall: order in a square duct (3-D)
        "cut_wall_order_full": (["verification/cut_wall_order.py", "--full"], "long", None),   # ... and in a pipe (112, 160 cells)
        "mms_time": (["verification/mms_time.py"], "quick", None),   # time order, unsteady manufactured solution (2 minutes)
        "fourier": (["verification/fourier.py"], "quick", None),   # damping and numerical wavenumber of the schemes, checked against closed forms
        "mms": (["verification/mms.py"], "quick", None),   # manufactured solutions, 2-D and 3-D, up to 64^2 / 48^3
        "mms_full": (["verification/mms.py", "--full"], "long", None),   # up to 128^2 / 96^3 (about 20 minutes), as in the docs
        "mms_weno": (["verification/mms_weno.py"], "quick", None),   # periodic manufactured solutions with WENO5-Z, up to 64^2 / 48^3
        "mms_time_weno": (["verification/mms_time_weno.py"], "quick", None),   # time order with WENO5-Z (a few minutes)
        "mms_amr_weno": (["verification/mms_amr_weno.py"], "quick", None),   # interior level jumps, WENO5-Z / MUSCL, 16 to 64
        "mms_time_full": (["verification/mms_time.py", "--full"], "medium", None),   # ... and the time order on the Navier-Stokes solution
        "mms_boundary": (["verification/mms_boundary.py", "--boundary-order", "2"], "medium", None),   # walls, outflow and box per scheme (reported)
        "mms_amr_boundary": (["verification/mms_amr_boundary.py"], "medium", None),   # the same with a refined region meeting the walls
        "flux_quadrature_order": (["verification/flux_quadrature_order.py"], "quick", None),   # midpoint against fourth-order flux quadrature
        "sod_schemes": (["verification/sod_schemes.py"], "medium", None),   # Sod for every scheme against the exact solution and a published table
    },
    "benchmarks": {
        "shu_osher": (["benchmarks/shu_osher.py"], "quick", None),
        "shu_osher_schemes": (["benchmarks/shu_osher_schemes.py"], "quick", None),
        "cavity": (["benchmarks/cavity.py"], "medium", 2.1),   # measured: 32 min on 4 threads (the 128^2 runs to t = 40 dominate)
        "les_pipe": (["benchmarks/les_pipe.py", "--quick"], "quick", None),   # do the closure and the wall model act
        "les_sphere": (["benchmarks/les_sphere.py", "--quick"], "quick", None),   # two short runs, the finer started from the coarser
        "les_channel": (["benchmarks/les_channel.py", "--quick"], "quick", None),
        "taylor_green_3d": (["benchmarks/taylor_green_3d.py", "--grids", "32", "64", "96", "--vorticity-n", "96",
                             "--mpi", "16"], "long", None),   # the page adds 128^3 and the 192^3 run of the card (taylor_green_3d_fields.py)
        "taylor_green_3d_schemes": (["benchmarks/taylor_green_3d_schemes.py"], "long", None),   # MUSCL / WENO5-Z at 32^3 and 64^3, spectra to Nyquist
        "vv20": (["benchmarks/vv20.py"], "long", None),   # validation uncertainty (needs the runs of gci.py)
        "gci": (["benchmarks/gci.py"], "long", None),   # grid convergence index of the cavity, airfoil and 3-D TG results
        "compressible_hit": (["benchmarks/compressible_hit.py", "--dynamic"], "long", None),   # LES against filtered DNS, 128^3: no model, Smagorinsky, DMM-1
        "cylinder_loads": (["benchmarks/ibm_loads.py", "cylinder"], "long", None),
        "cylinder_spectrum": (["benchmarks/cylinder_spectrum.py"], "long", None),   # spectra of the cylinder_loads run
        "cylinder_low_blockage": (["benchmarks/cylinder_low_blockage.py"], "long", None),   # Re 100, 1.7 % blockage, AMR l3 / l4 to t = 60 (l4 on 8 MPI ranks); the runs of cylinder_modal
        "spectra_application": (["benchmarks/spectra_application.py"], "long", None),   # D5: spectra of the Taylor-Green 3-D runs at peak dissipation, serial vs MPI, wake line (needs the runs of taylor_green_3d and cylinder_low_blockage)
        "cylinder_modal": (["benchmarks/cylinder_modal.py"], "long", None),   # POD / DMD of the cylinder_loads snapshots, St from the lift monitors (needs the runs of cylinder_loads and cylinder_low_blockage)
        "airfoil_loads": (["benchmarks/ibm_loads.py", "airfoil"], "long", None),
    },
    "amr": {
        "sod_amr": (["amr/sod_amr.py"], "quick", None),
        "sod_amr_animation": (["amr/sod_amr_animation.py"], "quick", None),
        "airfoil_amr": (["amr/airfoil_amr.py"], "long", None),
        "les_octree": (["amr/les_octree.py"], "quick", None),   # LES through level jumps
        "amr_mpi": (["amr/amr_mpi.py"], "long", None),   # timings: needs an idle machine
        "amr_advantage": (["amr/amr_advantage.py"], "long", None),   # airfoil: adaptive against uniform at the same finest mesh on 1-16 threads; idle machine
        "amr_memory": (["amr/amr_memory.py"], "long", None),   # memory per MPI rank, remesh parts (the distributed-storage baseline)
    },
    "features": {
        "cylinder_sensitivity": (["features/cylinder_sensitivity.py"], "medium", 0.5),   # C1c: 8 base points = 41 runs (smoke test; the indices need --full)
        "cylinder_sensitivity_full": (["features/cylinder_sensitivity.py", "--full"], "long", 5.0),   # 32 base points = 161 runs, measured 18000 s of solver time (about 40 min on 8 workers)
        "sod_sensitivity": (["features/sod_sensitivity.py"], "quick", 0.01),   # C1c: Sobol indices of the Sod L1 error (CFL, resolution, limiter), 320 runs
        "cylinder_mesh_transition": (["features/cylinder_mesh_transition.py"], "long", None),
        "ibm_surface": (["features/ibm_surface.py"], "quick", None),   # bodies from an STL file
        "ibm_free_stream": (["features/ibm_free_stream.py"], "quick", None),   # a body carried by a uniform stream leaves it uniform (uniform / AMR, 2-D / 3-D)
        "ibm_spring": (["features/ibm_spring.py"], "quick", None),   # a cylinder on a spring in a gas at rest against the exact linear response (20 cells per diameter)
        "ibm_gravity": (["features/ibm_gravity.py"], "quick", None),   # a cylinder released in a stratified gas: weight and buoyancy against the exact linear response
        "ibm_spring_full": (["features/ibm_spring.py", "--full"], "medium", None),   # ... and 40 cells per diameter, and the time-step check
        "ibm_gravity3d": (["features/ibm_gravity3d.py"], "medium", None),   # the same with a sphere in 3-D (the rising body is reported, not gated)
        "ibm_flutter": (["features/ibm_flutter.py"], "medium", None),   # pitch and plunge of a sprung airfoil against the inviscid flutter boundary (reported, not gated)
        "ibm_pitch_response": (["features/ibm_pitch_response.py"], "medium", None),   # a sprung airfoil released in the flow: damping and the divergence boundary against the static polar
        "ibm_spin_down": (["features/ibm_spin_down.py"], "medium", None),   # a cylinder released with a spin: the driven rotation against the exact transient
        "ibm_spin_sphere": (["features/ibm_spin_sphere.py"], "medium", None),   # a sphere spun up in a gas at rest: torque against the exact transient at 20 cells per diameter, the three axes
        "ibm_falling_sphere": (["features/ibm_falling_sphere.py"], "medium", None),   # a sphere falling to its terminal speed in a viscous stratified gas, on an octree
    },
}
STUDIES = {name: (group, *spec) for group, studies in GROUPS.items() for name, spec in studies.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", nargs="*", choices=[[]] + list(GROUPS) + list(STUDIES), metavar="STUDY_OR_GROUP",
                    help=f"studies or groups to run (default: all quick ones): {', '.join(GROUPS)}, "
                         f"{', '.join(STUDIES)}")
    ap.add_argument("--all", action="store_true", help="include the long studies (same as --tier long)")
    ap.add_argument("--tier", choices=TIERS, default="quick", help="run the studies up to this tier (default: quick)")
    ap.add_argument("--budget", type=float, default=None, metavar="MIN",
                    help="wall-time budget per study [minutes]: it stops at the next checkpoint, the next call resumes")
    ap.add_argument("--threads", type=int, default=None, metavar="N", help="OpenMP threads of the solver (default 2)")
    ap.add_argument("--list", action="store_true", help="list the groups and studies, and exit")
    ap.add_argument("--docs", action="store_true", help="also copy the figures into docs/img/")
    ap.add_argument("--force", action="store_true", help="re-run the simulations")
    args = ap.parse_args()
    if args.list:
        for group, studies in GROUPS.items():
            print(group)
            for name, (script, tier, est) in studies.items():
                cost = "      ?" if est is None else f"{est:6.2f}h"
                print(f"  {name:26s} {tier:6s} {cost}  {script[0]}")
        return
    names = []
    for w in args.what:
        names += list(GROUPS[w]) if w in GROUPS else [w]
    if not names:
        top = TIERS.index("long" if args.all else args.tier)
        names = [n for n, (_, _, tier, _) in STUDIES.items() if TIERS.index(tier) <= top]
    extra = (["--docs"] if args.docs else []) + (["--force"] if args.force else [])
    if args.budget is not None:
        os.environ["FENICE_STUDY_BUDGET"] = str(args.budget)
    if args.threads is not None:
        os.environ["FENICE_STUDY_THREADS"] = str(args.threads)
    results = []
    for name in names:
        group, (script, *rest), _, _ = STUDIES[name]
        print(f"=== {group}/{name}", flush=True)
        t0 = time.time()
        code = subprocess.run([sys.executable, str(HERE / script), *rest, *extra]).returncode
        results.append((f"{group}/{name}", "OK  " if code == 0 else "PART" if code == PARTIAL else "FAIL",
                        time.time() - t0))
    print("\n=== summary")
    for name, state, dt in results:
        print(f"  {state}  {name:36s} {dt:7.1f} s")
    sys.exit(1 if any(state == "FAIL" for _, state, _ in results) else 0)


if __name__ == "__main__":
    main()
