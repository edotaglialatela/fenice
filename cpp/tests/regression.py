"""Regression check of the C++ solver against stored reference states.

The references in ``cpp/tests/reference/`` are final states for short
configurations covering every Riemann solver, limiter and time scheme, stiffened
gas, gravity, periodic / inlet / outlet BCs, viscous flow, IBM, hot start and AMR
with mixed levels.  The first 16 are states of the original Python solver (the
reference implementation, retired on 2026-10-20), which the C++ solver reproduced
bit for bit (mass-flow cases to ~1e-14).  Later cases (Taylor-Green,
isentropic vortex) were created from the C++ solver after validation against
their exact solutions (see the fenice_tests checks of the same names).

    python cpp/tests/regression.py             # serial C++ vs references
    python cpp/tests/regression.py --mpi 4     # also C++ MPI (4 ranks) vs references
    python cpp/tests/regression.py --only amr
    python cpp/tests/regression.py --create-missing   # write references for NEW cases only
    python cpp/tests/regression.py --update CASE...   # overwrite these references (deliberate, validated change);
                                                     # refuses a dirty git tree (--force), writes a report for the commit message

Only numpy is needed.  Exit code 0 when everything matches.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import fenice

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "reference")
# Solver executable: $FENICE_EXE, else build/release/fenice of the checkout the current folder is in (see fenice.exe)
try:
    EXE = fenice.exe()
except FileNotFoundError as e:
    sys.exit(str(e))
print(f"solver: {EXE}", flush=True)   # which build is checked (a worktree's own, or $FENICE_EXE)

# name: (test case, overrides on top of the case defaults)
MOVES = dict(nx=100, ny=50, ibm_radius=0.2, max_steps=40, t_end=1e6, boundary_order=2, use_mpi=False)
MOVES3 = dict(nx=48, ny=24, nz=12, Lz=1.0, ibm_cz=0.5, bc_zmin="wall", bc_zmax="wall", max_steps=12, t_end=1e6, boundary_order=2, use_mpi=False)
CASES = {
    "unstructured_wedge":  ("Unstructured wedge Mach 2", {}),
    "unstructured_wedge_muscl": ("Unstructured wedge Mach 2", dict(reconstruction="muscl", time_scheme="auto", muscl_limiter="MC",
                                                                   cfl=0.35, boundary_order=2, write_interval_time=0)),
    "unstructured_wedge_muscl_vl": ("Unstructured wedge Mach 2", dict(reconstruction="muscl", time_scheme="auto",
                                                                      muscl_limiter="Van Leer", cfl=0.35, boundary_order=2,
                                                                      write_interval_time=0)),
    "unstructured_wedge_muscl_minmod": ("Unstructured wedge Mach 2", dict(reconstruction="muscl", time_scheme="auto",
                                                                          muscl_limiter="Minmod", cfl=0.35, boundary_order=2,
                                                                          write_interval_time=0)),
    "sod_1st_euler":       ("Sod Shock Tube", dict(nx=100, ny=4, t_end=0.05)),
    "sod_muscl_vl_rk2":    ("Sod Shock Tube", dict(nx=100, ny=4, t_end=0.05, reconstruction="muscl", time_scheme="SSP Runge-Kutta 2")),
    "sod_muscl_mc_rk3_lm": ("Sod Shock Tube", dict(nx=80, ny=4, t_end=0.05, reconstruction="muscl", muscl_limiter="MC",
                                                   time_scheme="SSP Runge-Kutta 3", riemann_solver="HLLC (Low-Mach Thornber)")),
    "sod_stiffened_grav":  ("Sod Shock Tube", dict(nx=60, ny=6, t_end=0.02, eos_type="Stiffened Gas", gamma=4.4,
                                                   p_inf=0.5, use_bodyforce=True, gx=0.3, gy=-1.0)),
    "shu_osher":           ("Shu-Osher Test", dict(nx=200, t_end=0.2)),
    "cavity_rk3_visc":     ("Lid Driven Cavity", dict(nx=20, ny=20, t_end=0.2, reconstruction="muscl")),
    "cavity_periodic_x":   ("Lid Driven Cavity", dict(nx=16, ny=12, t_end=0.1, bc_xmin="Periodic", bc_xmax="Periodic")),
    "poiseuille_euler":    ("Poiseuille Flow", dict(nx=30, ny=10, t_end=1.0)),
    # source terms with the IBM (a streamwise and a cross-stream momentum source act on the fluid; the body stays at rest)
    "cylinder_ibm_source":  ("IBM Flow over Cylinder", dict(nx=80, ny=40, t_end=0.05, use_mpi=False,
                                                           source_mx="0.5*sin(2*pi*x/Lx)", source_my="0.3")),
    "amr_cylinder_source":  ("IBM Flow over Cylinder", dict(nx=80, ny=40, t_end=0.05, use_mpi=False, use_amr=True,
                                                           amr_max_level=1, amr_refine_every=5,
                                                           source_mx="0.5*sin(2*pi*x/Lx)", source_my="0.3")),
    # the immersed (cut-cell) wall: no-slip cylinder, slip Mach 2 cylinder (60 x 60 on a 4 x 4 box: the case is 8 x 8 now), polygon airfoil,
    # and the 3-D sphere (a triangulated surface; radius 0.22: three cells from the z walls, as the viscous wall needs)
    "cylinder_ibm":  ("IBM Flow over Cylinder", dict(nx=80, ny=40, t_end=0.05, use_mpi=False)),
    "supersonic_ibm": ("IBM Supersonic Flow over Cylinder", dict(nx=60, ny=60, Lx=4.0, Ly=4.0, ibm_cx=1.0, ibm_cy=2.0, t_end=0.1, use_mpi=False)),
    "naca0012_ibm":  ("IBM Airfoil", dict(nx=192, ny=96, t_end=0.1, use_mpi=False)),
    "sphere3d_ibm":  ("IBM Flow over Cylinder", dict(nx=48, ny=24, nz=12, Lz=1.0, t_end=0.03, use_mpi=False,
                                                       ibm_shape="Sphere", ibm_cz=0.5, ibm_radius=0.22, bc_zmin="wall", bc_zmax="wall")),
    "hot_start_mapping":   ("Sod Shock Tube", dict(nx=100, ny=8, t_end=0.03, use_hot_start=True,
                                                   hot_start_file="{REF}/hot_source.npz", reconstruction="muscl", time_scheme="Explicit Euler")),
    "amr_sod_1st":         ("Sod Shock Tube", dict(Lx=2.0, nx=128, ny=16, Ly=0.25, t_end=0.2, use_amr=True,
                                                   amr_max_level=3, amr_refine_every=2, amr_init_levels=1,
                                                   time_scheme="SSP Runge-Kutta 2")),
    "amr_sod_muscl_init":  ("Sod Shock Tube", dict(nx=64, ny=16, Ly=0.25, t_end=0.15, use_amr=True,
                                                   amr_max_level=2, amr_refine_every=3, reconstruction="muscl",
                                                   amr_init_levels=2, time_scheme="Explicit Euler")),
    "amr_square_rk2":      ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.4, use_amr=True,
                                                   amr_max_level=3, amr_refine_every=2, amr_init_levels=1,
                                                   time_scheme="SSP Runge-Kutta 2")),
    "amr_square_rk3":      ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.4, use_amr=True,
                                                   amr_max_level=3, amr_refine_every=2, amr_init_levels=1,
                                                   reconstruction="muscl", time_scheme="SSP Runge-Kutta 3")),
    # second-order boundary faces on the adaptive mesh: walls on all four sides, the reflected shock refines against them
    "amr_bo2_walls":       ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.4, use_amr=True, bc_xmin="wall", bc_xmax="wall",
                                                   bc_ymin="wall", bc_ymax="wall", amr_max_level=3, amr_refine_every=2,
                                                   amr_init_levels=1, reconstruction="muscl", boundary_order=2,
                                                   time_scheme="SSP Runge-Kutta 3")),
    # WENO5-Z on the adaptive mesh (six cells where they are leaves of the level, WENO3-Z at the level jumps), open and walled
    "amr_weno5_rk3":       ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.4, use_amr=True,
                                                   amr_max_level=3, amr_refine_every=2, amr_init_levels=1,
                                                   reconstruction="weno5", time_scheme="SSP Runge-Kutta 3")),
    "amr_bo2_weno5":       ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.4, use_amr=True, bc_xmin="wall", bc_xmax="wall",
                                                   bc_ymin="wall", bc_ymax="wall", amr_max_level=3, amr_refine_every=2,
                                                   amr_init_levels=1, reconstruction="weno5", boundary_order=2,
                                                   time_scheme="SSP Runge-Kutta 3")),
    # viscous walls and a moving lid on the adaptive mesh with second-order boundary faces: the lid corner refines
    "amr_cavity_b2":       ("Lid Driven Cavity", dict(nx=16, ny=16, t_end=0.3, use_amr=True, amr_max_level=2, amr_refine_every=3,
                                                   amr_init_levels=1, reconstruction="muscl", boundary_order=2,
                                                   time_scheme="SSP Runge-Kutta 3")),
    # A tiny base mesh: under MPI most ranks own few or no leaves at the coarse levels (empty ranks, small halos)
    "amr_sod_few_roots":   ("Sod Shock Tube", dict(Lx=1.0, nx=32, ny=4, Ly=0.125, t_end=0.15, use_amr=True,
                                                   amr_max_level=3, amr_refine_every=2)),
    # AMR seeded from a uniform hot-start field: every leaf interpolates it at its centre
    "amr_hot_start":       ("Sod Shock Tube", dict(nx=100, ny=8, t_end=0.03, use_hot_start=True,
                                                   hot_start_file="{REF}/hot_source.npz", reconstruction="muscl", use_amr=True,
                                                   amr_max_level=2, amr_refine_every=3, time_scheme="Explicit Euler")),
    # The source of a hot start is the checkpoint of an AMR run (32 x 4 base mesh, 2 levels, 14 steps of the Sod tube): an AMR run
    # with fewer levels samples it at the leaf centres; a uniform run maps its finest-level field onto its own mesh
    "amr_hot_start_from_amr": ("Sod Shock Tube", dict(Lx=1.0, nx=32, ny=4, Ly=0.125, t_end=0.03, use_hot_start=True,
                                                     hot_start_file="{REF}/hot_source_amr.npz", reconstruction="muscl", use_amr=True,
                                                     amr_max_level=1, amr_refine_every=3, time_scheme="Explicit Euler")),
    "hot_start_from_amr":   ("Sod Shock Tube", dict(Lx=1.0, nx=64, ny=8, Ly=0.125, t_end=0.03, use_hot_start=True,
                                                   hot_start_file="{REF}/hot_source_amr.npz", reconstruction="muscl", time_scheme="Explicit Euler")),
    # Manufactured solutions with source terms (generated cases, see fenice.mms); covered by the order study
    # verification/mms.py. The thin variants (`xdecomp`) are cut along x on several ranks.
    "mms_ns_2d":           ("Manufactured Solution", dict(nx=24, ny=24, t_end=0.1)),
    "mms_euler_xdecomp":   ("Manufactured Solution Euler", dict(nx=32, ny=6, t_end=0.1)),
    "mms_ns_3d":           ("Manufactured Solution 3D", dict(nx=12, ny=12, nz=12, t_end=0.05)),
    "mms_walls":           ("Manufactured Solution Walls", dict(nx=24, ny=24, t_end=0.1)),
    "mms_unsteady_rk3":    ("Manufactured Solution Unsteady Euler", dict(nx=16, ny=16, t_end=0.1, time_scheme="SSP Runge-Kutta 3")),
    "mms_unsteady_rk2":    ("Manufactured Solution Unsteady Euler", dict(nx=16, ny=16, t_end=0.1, time_scheme="SSP Runge-Kutta 2")),
    "mms_outflow_xdecomp": ("Manufactured Solution Outflow", dict(nx=32, ny=6, t_end=0.1)),
    # A source written with the domain's variables, on rows whose centres depend on how they are computed: a rank must
    # evaluate it as a part of the whole mesh. The serial state is the one of the same source with the numbers written out.
    "source_domain_vars":  ("Manufactured Solution Euler", dict(nx=26, ny=13, Lx=2.0, t_end=0.1, source_rho="0.1*sin(2*pi*y/Ly)",
                                                                source_mx="0.1*cos(2*pi*x/Lx)*y/Ly", source_my="0.001*(x*nx - y*ny)", source_E="0")),
    # Added 2026-10-20 (C++ references, validated against the exact solutions)
    "taylor_green_visc":   ("Taylor-Green Vortex", dict(nx=32, ny=32, t_end=0.5, mu=0.05)),
    "isentropic_vortex":   ("Isentropic Vortex", dict(nx=40, ny=40, t_end=1.0)),
    # AMR with a body force and a time-dependent energy source in a closed box (walls, MUSCL, second-order boundary faces), SSP-RK2
    # (added 2026-12-09; the same configuration ran with the retired predictor-corrector scheme before; conservation and the stage times of
    # the source on the adaptive mesh are checked by the celladvance unit tests)
    "amr_forced_rk2":      ("Sod Shock Tube", dict(Lx=1.0, Ly=1.0, nx=32, ny=32, t_end=0.3, use_amr=True, bc_xmin="wall", bc_xmax="wall",
                                                   bc_ymin="wall", bc_ymax="wall", amr_max_level=2, amr_refine_every=2,
                                                   amr_init_levels=1, reconstruction="muscl", boundary_order=2, use_bodyforce=True,
                                                   gx=0.0, gy=-0.5, source_E="0.1*sin(3*x + t)", time_scheme="SSP Runge-Kutta 2",
                                                   use_mpi=False)),
    "vortex_thin_xdecomp": ("Isentropic Vortex", dict(nx=64, ny=6, t_end=0.5)),
    # 3-D (added 2026-10-20; C++ references validated by the fenice_tests 3-D checks)
    "tgv3d_16":            ("Taylor-Green Vortex 3D", dict(nx=16, ny=16, nz=16, t_end=0.5, mu=0.01)),
    "tgv3d_xdecomp":       ("Taylor-Green Vortex 3D", dict(nx=16, ny=6, nz=8, t_end=0.3)),
    "cavity3d_noslip_z":   ("Lid Driven Cavity", dict(nx=10, ny=10, nz=6, Lz=1.0, t_end=0.1, bc_zmin="no_slip",
                                                  bc_zmax="no_slip", reconstruction="muscl")),
    "sod3d_walls_z":       ("Sod Shock Tube", dict(nx=40, ny=4, nz=4, Lz=0.1, t_end=0.05, bc_zmin="wall",
                                               bc_zmax="wall", reconstruction="muscl", time_scheme="SSP Runge-Kutta 2")),
    # Non-reflecting outlet (C++ references; NRBC validated by fenice_tests nonreflecting_outlet and the
    # plane-wave / cylindrical-wave / vortex-exit reflection measurements on the Boundaries page)
    "vortex_nrbc":         ("Isentropic Vortex", dict(nx=40, ny=48, t_end=1.0, reconstruction="muscl", bc_xmin="transmissive",
                                                  bc_xmax="nonreflecting")),
    "vortex_nrbc_xdecomp": ("Isentropic Vortex", dict(nx=64, ny=6, t_end=0.5, bc_xmin="nonreflecting",
                                                  bc_xmax="nonreflecting", nrbc_sigma=1.0)),
    "tgv3d_nrbc":          ("Taylor-Green Vortex 3D", dict(nx=16, ny=16, nz=8, t_end=0.3, bc_xmin="transmissive",
                                                       bc_xmax="nonreflecting", bc_zmin="nonreflecting",
                                                       bc_zmax="nonreflecting")),
    # AMR airfoil: body kept at level 2, remeshing, IBM + viscous + NRBC (the level-0 equality with the uniform solver is
    # a unit test; loads checked against a uniform run of the body's resolution)
    "amr_naca0012":        ("IBM Airfoil", dict(nx=192, ny=96, t_end=0.4, use_amr=True,
                                                amr_max_level=2, amr_refine_every=5, use_mpi=False)),
    # Discontinuous compressible benchmarks (studies of cases/validation/verification), small meshes and short times;
    # "riemann2d:K" is configuration K of verification/riemann_2d.py written to a temporary case file
    "blast_waves_100":     ("Woodward-Colella Blast Waves", dict(nx=100, ny=4, t_end=0.02)),
    "kelvin_helmholtz_32": ("Kelvin-Helmholtz", dict(nx=32, ny=36, t_end=4.0)),
    "noh_40":              ("Noh Implosion", dict(nx=40, ny=40, t_end=0.2)),
    "riemann2d_c3_32":     ("riemann2d:3", dict(nx=32, ny=32, reconstruction="muscl", muscl_limiter="MC",
                                               time_scheme="SSP Runge-Kutta 2")),
    "riemann2d_c6_32":     ("riemann2d:6", dict(nx=32, ny=32, reconstruction="muscl", muscl_limiter="MC",
                                               time_scheme="SSP Runge-Kutta 2")),
    # WENO-Z reconstruction (order checked by the entropy-wave study; these pin the implementation): WENO5 in 2-D and 3-D
    # (also on MPI ranks: the halo is three cells deep), with the SSP-RK3 integrator
    "vortex_weno5_rk3":    ("Isentropic Vortex", dict(nx=48, ny=48, t_end=1.0, reconstruction="weno5",
                                                  time_scheme="SSP Runge-Kutta 3", cfl=0.4)),
    "tgv3d_weno5_rk3":     ("Taylor-Green Vortex 3D", dict(nx=16, ny=16, nz=16, t_end=0.5, 
                                                       reconstruction="weno5", time_scheme="SSP Runge-Kutta 3", cfl=0.4)),
    # boundary_order = 2: ghost layers on the physical sides, the faces on the boundary reconstructed (the thin cases
    # are cut along x: the left side belongs to rank 0 alone; the cavity has a moving and no-slip walls)
    "mms_walls_b2":        ("Manufactured Solution Walls", dict(nx=24, ny=24, t_end=0.1, reconstruction="muscl", boundary_order=2)),
    "mms_outflow_xdecomp_b2": ("Manufactured Solution Outflow", dict(nx=32, ny=6, t_end=0.1, reconstruction="muscl", boundary_order=2)),
    "sod3d_walls_z_b2":    ("Sod Shock Tube", dict(nx=40, ny=4, nz=4, Lz=0.1, t_end=0.05, bc_zmin="wall", bc_zmax="wall",
                                                reconstruction="muscl", time_scheme="SSP Runge-Kutta 2", boundary_order=2)),
    "cavity3d_noslip_z_b2": ("Lid Driven Cavity", dict(nx=10, ny=10, nz=6, Lz=1.0, t_end=0.1, bc_zmin="no_slip",
                                                  bc_zmax="no_slip", reconstruction="muscl", boundary_order=2)),
    "cavity_weno5_b2":    ("Lid Driven Cavity", dict(nx=20, ny=20, t_end=0.2, reconstruction="weno5",
                                                 time_scheme="SSP Runge-Kutta 3", boundary_order=2)),
    "cavity3d_weno5_b2":  ("Lid Driven Cavity", dict(nx=12, ny=12, nz=8, Lz=1.0, t_end=0.1, bc_zmin="no_slip", bc_zmax="no_slip",
                                                 reconstruction="weno5", time_scheme="SSP Runge-Kutta 3",
                                                 boundary_order=2)),
    "cavity_xdecomp_b2":   ("Lid Driven Cavity", dict(nx=40, ny=6, t_end=0.1, reconstruction="muscl", boundary_order=2)),
    "cavity3d_xdecomp_b2": ("Lid Driven Cavity", dict(nx=24, ny=6, nz=6, Lz=1.0, t_end=0.1, bc_zmin="no_slip",
                                                 bc_zmax="no_slip", reconstruction="muscl", boundary_order=2)),
    # WENO5-Z on a thin mesh cut along x, walls with ghost layers
    "cavity_xdecomp_weno5_b2": ("Lid Driven Cavity", dict(nx=40, ny=6, t_end=0.1, reconstruction="weno5",
                                                 time_scheme="SSP Runge-Kutta 3", boundary_order=2)),
    # flux_quadrature = fourth (the transverse corrections read faces two cells beyond another rank's): periodic vortex, walls with
    # ghost layers on a square and on a thin mesh, 3-D box with walls
    "vortex_fourth_weno5": ("Isentropic Vortex", dict(nx=48, ny=48, t_end=0.5, reconstruction="weno5", flux_quadrature="fourth",
                                                  time_scheme="SSP Runge-Kutta 3", cfl=0.4)),
    "tgv3d_fourth_weno5":  ("Taylor-Green Vortex 3D", dict(nx=16, ny=16, nz=16, t_end=0.3, reconstruction="weno5", flux_quadrature="fourth",
                                                       time_scheme="SSP Runge-Kutta 3", cfl=0.4)),
    "cavity_fourth_weno5_b2": ("Lid Driven Cavity", dict(nx=24, ny=24, t_end=0.2, reconstruction="weno5", flux_quadrature="fourth",
                                                     time_scheme="SSP Runge-Kutta 3", boundary_order=2)),
    "cavity_xdecomp_fourth_b2": ("Lid Driven Cavity", dict(nx=40, ny=6, t_end=0.1, reconstruction="weno5", flux_quadrature="fourth",
                                                       time_scheme="SSP Runge-Kutta 3", boundary_order=2)),
    "cavity3d_fourth_b2":  ("Lid Driven Cavity", dict(nx=12, ny=12, nz=8, Lz=1.0, t_end=0.1, bc_zmin="no_slip", bc_zmax="no_slip",
                                                  reconstruction="weno5", flux_quadrature="fourth", time_scheme="SSP Runge-Kutta 3",
                                                  boundary_order=2)),
    # 3-D adaptive meshes (octree leaves): the Sod tube along x with periodic transverse axes (three levels,
    # the shocks refined), the viscous manufactured solution with sources (two levels, level jumps), Taylor-Green with a forced box
    # that is off-axis in every direction (refinement varies along z, w != 0), and a sphere with its body band
    "amr3d_sod_muscl":     ("Sod Shock Tube", dict(nx=40, ny=2, nz=2, Ly=0.05, Lz=0.05, t_end=0.05, use_amr=True, amr_max_level=2,
                                                  amr_refine_every=4, reconstruction="muscl", bc_ymin="periodic", bc_ymax="periodic",
                                                  bc_zmin="periodic", bc_zmax="periodic", time_scheme="Explicit Euler")),
    "amr3d_mms":           ("Manufactured Solution 3D", dict(nx=6, ny=6, nz=6, use_amr=True, amr_max_level=2, amr_refine_every=2,
                                                          amr_criterion=2.0, max_steps=8)),
    "amr3d_tgv_box":       ("Taylor-Green Vortex 3D", dict(nx=12, ny=12, nz=12, t_end=1.0, use_amr=True, amr_max_level=2, amr_refine_every=3,
                                                        amr_criterion=5.0, amr_force_box="1.0 2.6 1.6 3.4 2.2 3.9", max_steps=6)),
    "amr3d_sphere":  ("IBM Flow over Cylinder", dict(nx=24, ny=12, nz=6, Lz=1.0, use_mpi=False, ibm_shape="Sphere", ibm_cz=0.5,
                                                           ibm_radius=0.22, bc_zmin="wall", bc_zmax="wall", use_amr=True,
                                                           amr_max_level=1, amr_refine_every=3, max_steps=6)),
    # Uniform meshes: moving, driven and free bodies, the first-order wall fit with viscosity, eddy viscosities, the channel wall model, the
    # positivity fallback, and the fourth-order flux beside a mass-flow inlet and a non-reflecting side (cells wholly inside a moving
    # body hold ghost values)
    "cylinder_moving":     ("IBM Flow over Cylinder", dict(MOVES, ibm_vx=6.0, ibm_vy=1.0)),
    "cylinder_moving_weno5": ("IBM Flow over Cylinder", dict(MOVES, ibm_vx=6.0, ibm_vy=1.0, reconstruction="weno5", time_scheme="SSP Runge-Kutta 3")),
    "cylinder_driven":     ("IBM Flow over Cylinder", dict(MOVES, ibm_mass=0.02, ibm_stiff_x=5, ibm_stiff_y=5, ibm_vx=6.0)),
    "cylinder_first_visc": ("IBM Flow over Cylinder", dict(MOVES, reconstruction="none", boundary_order=1)),
    "cylinder_fallback_weno5": ("IBM Flow over Cylinder", dict(MOVES, ibm_vx=6.0, positivity_fallback=True, reconstruction="weno5",
                                                               time_scheme="SSP Runge-Kutta 3")),
    "sphere3d_moving_wale": ("IBM Flow over Cylinder", dict(MOVES3, ibm_shape="Sphere", ibm_radius=0.2, ibm_vx=8.0, ibm_vy=0.5, ibm_vz=0.2,
                                                            ibm_cx=1.0113, ibm_cy=1.0171, ibm_cz=0.5093, use_les=True, les_model="wale")),
    "surface3d_free":      ("IBM Flow over Cylinder", dict(MOVES3, ibm_shape="Surface", ibm_file="{REF}/brick.stl", ibm_scale=0.6, ibm_density=1.0,
                                                           ibm_vx=8.0, ibm_vy=0.5, ibm_omega=4.0, ibm_omega_x=3.0)),
    "tgv3d_dmm1":          ("Taylor-Green Vortex 3D", dict(nx=16, ny=16, nz=16, max_steps=12, use_viscous=True, use_les=True, les_model="dmm1",
                                                           boundary_order=2)),
    "tgv3d_dmm1_thin":     ("Taylor-Green Vortex 3D", dict(nx=32, ny=3, nz=12, max_steps=6, use_viscous=True, use_les=True, les_model="dmm1",
                                                           boundary_order=2)),   # (on 4 ranks: fewer rows than ranks)
    "channel3d_wall_model": ("LES Turbulent Channel", dict(nx=24, ny=12, nz=12, max_steps=16, boundary_order=2)),
    "poiseuille_massflow_fourth": ("Poiseuille Flow", dict(nx=40, ny=12, max_steps=40, bc_xmin="massflow_inlet", reconstruction="weno5",
                                                           flux_quadrature="fourth", time_scheme="SSP Runge-Kutta 3", boundary_order=2)),
    "vortex_nrbc_fourth":  ("Isentropic Vortex", dict(nx=40, ny=40, max_steps=20, bc_xmin="transmissive", bc_xmax="nonreflecting",
                                                      reconstruction="weno5", flux_quadrature="fourth", time_scheme="SSP Runge-Kutta 3",
                                                      boundary_order=2)),
    # k-omega SST (rho k and rho omega follow the state as two more columns): inlet, outlet and the wall model on two sides
    "channel_sst":        ("Poiseuille Flow", dict(nx=96, ny=48, max_steps=150, reconstruction="muscl", boundary_order=2, u_in=0.5, mu=2e-5, turbulence_model="sst",
                                                   turbulence_intensity=0.1, turbulence_viscosity_ratio=100)),
    # the same model on three moving levels: a shock tube along a no-slip side, which keeps its layer of finest leaves
    "amr_sod_sst":        ("Sod Shock Tube", dict(nx=32, ny=16, Lx=1.0, Ly=0.5, t_end=0.2, reconstruction="muscl", boundary_order=2, use_viscous=True, mu=1e-4, u_in=1.0,
                                                  bc_ymin="no_slip", turbulence_model="sst", turbulence_intensity=0.1, turbulence_viscosity_ratio=20, use_amr=True,
                                                  amr_max_level=2, amr_refine_every=2)),
    # and in 3-D: a sphere on an octree, over a no-slip side
    "amr3d_sphere_sst": ("IBM Flow over Cylinder", dict(nx=24, ny=12, nz=6, Lz=1.0, use_mpi=False, ibm_shape="Sphere", ibm_cz=0.5, ibm_radius=0.22, bc_ymin="no_slip",
                                                        bc_zmin="wall", bc_zmax="wall", use_viscous=True, reynolds=0, mu=1e-5, reconstruction="muscl", boundary_order=2,
                                                        turbulence_model="sst", turbulence_intensity=0.05, turbulence_viscosity_ratio=20, use_amr=True, amr_max_level=1,
                                                        amr_refine_every=3, max_steps=20)),
}
# Cases also run under MPI (the leaves of each level distributed in Morton order); they cover square and thin meshes,
# viscous / IBM / MUSCL / periodic halos and the average of the mass-flow inlet.
MPI_CASES = ["unstructured_wedge", "unstructured_wedge_muscl", "unstructured_wedge_muscl_vl", "sod_muscl_vl_rk2", "shu_osher", "cavity_rk3_visc", "cavity_periodic_x", "poiseuille_euler",
             "cylinder_ibm_source", "amr_cylinder_source", "taylor_green_visc", "isentropic_vortex", "vortex_thin_xdecomp",
             "tgv3d_16", "tgv3d_xdecomp", "cavity3d_noslip_z", "sod3d_walls_z",
             "vortex_nrbc", "vortex_nrbc_xdecomp", "tgv3d_nrbc",
             "cylinder_ibm", "supersonic_ibm", "naca0012_ibm", "sphere3d_ibm",
             "amr_sod_1st", "amr_sod_muscl_init", "amr_square_rk2", "amr_square_rk3", "amr_bo2_walls", "amr_weno5_rk3", "amr_bo2_weno5", "amr_cavity_b2", "amr_naca0012", "amr_sod_few_roots", "amr_hot_start", "amr_hot_start_from_amr", "hot_start_from_amr", "mms_ns_2d", "mms_euler_xdecomp", "mms_ns_3d", "mms_walls", "mms_outflow_xdecomp", "mms_unsteady_rk3", "mms_unsteady_rk2", "source_domain_vars",
             "blast_waves_100", "kelvin_helmholtz_32", "noh_40", "riemann2d_c3_32", "riemann2d_c6_32",
             "vortex_weno5_rk3", "tgv3d_weno5_rk3", "cavity_weno5_b2", "cavity3d_weno5_b2", "cavity_xdecomp_weno5_b2", "vortex_fourth_weno5", "tgv3d_fourth_weno5", "cavity_fourth_weno5_b2", "cavity_xdecomp_fourth_b2", "cavity3d_fourth_b2", "mms_walls_b2", "mms_outflow_xdecomp_b2", "sod3d_walls_z_b2", "cavity3d_noslip_z_b2", "cavity_xdecomp_b2", "cavity3d_xdecomp_b2",
             "amr3d_sod_muscl", "amr3d_mms", "amr3d_tgv_box", "amr3d_sphere", "amr_forced_rk2",
             "cylinder_moving_weno5", "cylinder_driven", "cylinder_fallback_weno5", "sphere3d_moving_wale", "surface3d_free", "tgv3d_dmm1", "tgv3d_dmm1_thin", "channel3d_wall_model", "channel_sst", "amr_sod_sst", "amr3d_sphere_sst"]


def riemann_case_file(k, tmp):
    """Write configuration k of the 2-D Riemann study to a case file under tmp and return its folder."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "cases", "validation", "verification"))
    import riemann_2d
    folder = os.path.join(tmp, f"riemann2d_{k}")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "case.toml"), "w", newline="\n") as f:
        f.write(riemann_2d.config_case(k))
    return folder


def run_cpp(name, tmp, n_mpi=0):
    tc, ov = CASES[name]
    dump = os.path.join(tmp, f"{name}_{n_mpi}.npz")
    if tc.startswith("riemann2d:"):
        tc = riemann_case_file(int(tc.split(":")[1]), tmp)
    cmd = [EXE, "--case", tc, "--no-logo",
           "--set", "save_interval=1000000000", "--set", f"output_root={os.path.join(tmp, 'out')}",
           "--set", f"dump_state={dump}"]
    # the references were made with first-order boundary faces, which was the default then: a case that does not ask for
    # boundary_order keeps it at 1 (the default is 2 now, and 1 with a first-order scheme)
    if "boundary_order" not in ov:
        cmd += ["--set", "boundary_order=1"]
    for k, v in ov.items():
        cmd += ["--set", f"{k}={str(v).replace('{REF}', REF)}"]
    if n_mpi:
        cmd = ["mpiexec", "-n", str(n_mpi)] + cmd + ["--set", "use_mpi=true", "--set", f"n_cpus={n_mpi}", "--mpi-child"]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{name}: fenice failed ({res.returncode})\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
    d = np.load(dump)
    U = np.hstack([d["U"], d["turbulence"]]) if "turbulence" in d else d["U"]
    return U, (d["leaf_meta"] if "leaf_meta" in d else None), int(d["step"]), time.perf_counter() - t0


def compare(name, U, meta, steps, tol):
    ref = np.load(os.path.join(REF, f"{name}.npz"))
    ok = steps == int(ref["step"]) and U.shape == ref["U"].shape
    if "leaf_meta" in ref:
        ok = ok and meta is not None and meta.shape == ref["leaf_meta"].shape and np.allclose(meta, ref["leaf_meta"])
    diff = float("inf")
    if U.shape == ref["U"].shape:
        scale = np.maximum(np.max(np.abs(ref["U"]), axis=0), 1e-30)
        diff = float(np.max(np.abs(U - ref["U"]) / scale))
    return ok and diff < tol, diff, int(ref["step"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="substring filter on case names")
    ap.add_argument("--mpi", type=int, default=0, help="also run the MPI cases on N ranks")
    ap.add_argument("--tol", type=float, default=1e-8, help="max relative difference (default 1e-8)")
    ap.add_argument("--create-missing", action="store_true",
                    help="write references for cases that have none (never overwrites existing ones)")
    ap.add_argument("--update", nargs="+", metavar="CASE", choices=list(CASES),
                    help="overwrite the references of these cases with the current results, printing how far they "
                         "moved; only after a deliberate change of the numerics that was validated physically")
    ap.add_argument("--force", action="store_true", help="let --update run on a dirty working tree")
    args = ap.parse_args()
    if not os.path.isfile(EXE):
        sys.exit(f"Solver not built: {EXE}\nRun .\\cpp\\build.ps1 first.")

    tmp = tempfile.mkdtemp(prefix="fv_regression_")
    if args.create_missing:
        for name in CASES:
            path = os.path.join(REF, f"{name}.npz")
            if os.path.exists(path):
                continue
            U, meta, steps, _ = run_cpp(name, tmp)
            np.savez(path, U=U, step=steps, **({} if meta is None else {"leaf_meta": meta}))
            print(f"created reference {name} ({steps} steps, {U.shape[0]} cells)")
    if args.update:
        # The old references must be recoverable from git: refuse to overwrite on a dirty tree.
        st = subprocess.run(["git", "status", "--porcelain"], cwd=HERE, capture_output=True, text=True)
        if st.returncode != 0:
            sys.exit("--update needs a git checkout (the old references must be recoverable)")
        if st.stdout.strip() and not args.force:
            sys.exit("--update refused: the working tree has uncommitted changes (commit them first, "
                     "or --force):\n" + st.stdout)
        report = []
        for name in args.update:
            U, meta, steps, _ = run_cpp(name, tmp)
            _, diff, old_steps = compare(name, U, meta, steps, args.tol)
            np.savez(os.path.join(REF, f"{name}.npz"), U=U, step=steps, **({} if meta is None else {"leaf_meta": meta}))
            line = f"{name}: {old_steps} -> {steps} steps, max rel change {diff:.2e}"
            report.append(line)
            print("updated reference " + line)
        # Paste this into the commit message: it is the recorded reason and size of each change.
        path = os.path.join(tmp, "reference_update_report.txt")
        with open(path, "w", newline="\n") as f:
            f.write("\n".join(report) + "\n")
        print(f"report for the commit message: {path}")
    runs = [(n, 0) for n in CASES if args.only in n]
    if args.mpi:
        runs += [(n, args.mpi) for n in MPI_CASES if args.only in n]
    failures = 0
    print(f"{'case':22s} {'ranks':>5s} {'steps ref/c++':>14s} {'max rel diff':>13s} {'wall [s]':>9s}  result")
    for name, n in runs:
        U, meta, steps, wall = run_cpp(name, tmp, n)
        ok, diff, ref_steps = compare(name, U, meta, steps, args.tol)
        failures += 0 if ok else 1
        print(f"{name:22s} {n or 1:5d} {ref_steps:7d}/{steps:<6d} {diff:13.3e} {wall:9.2f}  {'OK' if ok else 'MISMATCH'}")
    print(f"\n{'ALL MATCH' if not failures else f'{failures} MISMATCH(ES)'}  (tolerance {args.tol:g})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
