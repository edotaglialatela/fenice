"""The immersed (cut-cell) wall: MPI against serial, bit for bit.

    python cases/validation/features/ibm_wall.py --check [--ranks N]   # serial against 2 to N MPI ranks (default 7)
    python cases/validation/features/ibm_wall.py --check --per-push [--part K/3]   # the short form CI runs on every push
    python cases/validation/features/ibm_wall.py --negative-control   # a resume from a changed body pose must differ (the resume check can fail)
    python cases/validation/features/ibm_wall.py --loads     # cylinder Re = 40: monitor loads against a control volume (hours)

Runs short immersed-body cases serially and on 2 to 7 MPI ranks and compares the final states bit for bit, and the loads the
monitor writes (Cd, Cl) to roundoff: fixed bodies (a viscous and an inviscid cylinder, a cylinder touching a grid line, a channel
thin enough that a rank holds a few rows, or cut along x, the Mach 2 cylinder, the NACA 0012 airfoil), bodies on a prescribed path and
bodies driven by the flow, and in 3-D spheres and bodies extruded along z, on uniform meshes and on the quadtree and
octree. Every rank fetches what the wall reads from the other ranks and runs the wall in the serial order, so the states
must not depend on the rank count. Moving bodies are also stopped halfway and resumed, on another number of ranks too. CI runs it on
every platform.

--loads: the steady cylinder at Re = 40 (Mach 0.27 to shorten the runs; channel 4 x 2, 10 % blockage) at 20 cells per diameter
(to t = 40) and 40 (hot-started from it, 15 more time units). The monitor's loads (the wall's pressure and shear summed over the
cut cells) are compared with an independent control-volume momentum balance of the final field on three boxes (face values and
central-difference stresses from the cell averages), after checking that Cd has settled. Then the unsteady case: the NACA 0012
airfoil at Re = 1000 (360 x 180) at step 1250 (t = 3.2, vortex shedding), against the same balance with the momentum change of
the fluid cells in the box (central difference of the states at steps 1249 and 1251).
"""
from pathlib import Path

import numpy as np

import fenice
from fenice import study
from ibm_surface import cube, write_stl

STUDY = "ibm_wall"
BLOCK_FILE = study.study_dir(STUDY) / "block.stl"   # a tilted block, its file's origin off its centre (written by check)
BRICK_FILE = study.study_dir(STUDY) / "brick.stl"   # the same with three different sides
BRICK = ["ibm_shape=Surface", f"ibm_file={BRICK_FILE}", "ibm_cz=0.5"]
BLOCK = ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cz=0.5"]
CHECK_CASES = {   # name: (case, overrides)
    # WENO5-Z next to the wall (the halo is three cells deep; the faces beside the wall take the four-cell stencil)
    "cylinder_weno5": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=30", "reconstruction=weno5",
                                                  "time_scheme=SSP Runge-Kutta 3"]),
    # WENO5-Z with the body on a thin mesh (ny = 10: the ranks meet along x, one interface cuts the body)
    "cylinder_weno5_x": ("IBM Flow over Cylinder", ["nx=100", "ny=10", "ibm_radius=0.35", "max_steps=30", "reconstruction=weno5",
                                                    "time_scheme=SSP Runge-Kutta 3"]),
    # a slip airfoil (the curved-wall ghost values the stencils read inside the body; slivers at the trailing edge)
    "airfoil_slip": ("IBM Airfoil", ["use_viscous=false", "reynolds=0", "nx=192", "ny=96", "max_steps=20"]),
    # prescribed motion (uniform mesh): a thin mesh, a slip cylinder, a rotation that holds; the body crosses 1 to 3 cells
    "moving_thin_strips": ("IBM Flow over Cylinder", ["Lx=1.5", "Ly=0.5", "nx=150", "ny=50", "ibm_cx=0.5", "ibm_cy=0.25", "max_steps=30",
                                                      "ibm_vx=2.0", "ibm_vy=0.3"]),
    "moving_slip_cylinder": ("IBM Flow over Cylinder", ["use_viscous=false", "nx=200", "ny=100", "max_steps=30", "ibm_vx=2.0", "ibm_vy=-0.5"]),
    # a rotation that stops (ibm_omega_until) inside the run: the angle is held and the wall velocity of the rotation goes to zero
    # the k-omega SST model past a moving body: rho k and rho omega move with the wall
    "moving_airfoil_sst": ("IBM Airfoil", ["turbulence_model=sst", "reynolds=0", "mu=1e-5", "nx=192", "ny=96", "max_steps=20", "ibm_vx=1.0", "ibm_omega=-2.0"]),
    "moving_airfoil_hold": ("IBM Airfoil", ["nx=192", "ny=96", "max_steps=20", "ibm_vx=1.0", "ibm_omega=-2.0", "ibm_omega_from=0.01", "ibm_omega_until=0.05"]),
    # a body driven by the flow (uniform mesh): the wall's loads of the first stage of each step, summed in the serial order on every rank,
    # advance the same body on every rank (the ranks meet along y, and along x in the last case); the body moves one to four cells
    # gravity: the ghost values follow the hydrostatic gradient (weight on the body, driven by the flow)
    "dynamic_gravity_cylinder": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=80", "use_bodyforce=true", "gx=0.0", "gy=-3.0", "ibm_mass=0.02",
                                                            "ibm_stiff_y=5", "ibm_damp_y=0.05"]),
    "dynamic_thin_strips": ("IBM Flow over Cylinder", ["Lx=1.5", "Ly=0.5", "nx=150", "ny=50", "ibm_cx=0.5", "ibm_cy=0.25", "max_steps=80",
                                                       "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_vy=0.3"]),
    "dynamic_slip_cylinder": ("IBM Flow over Cylinder", ["use_viscous=false", "nx=200", "ny=100", "max_steps=80", "ibm_mass=0.02",
                                                         "ibm_stiff_y=5", "ibm_vx=0.5"]),
    "dynamic_xstrips": ("IBM Flow over Cylinder", ["use_viscous=false", "Lx=1.5", "Ly=0.08", "nx=150", "ny=8", "ibm_cx=0.5", "ibm_cy=0.04", "ibm_radius=0.025",
                                                   "max_steps=80", "ibm_mass=0.002", "ibm_stiff_x=5", "ibm_vx=0.5"]),
    # a rotation driven by the flow (ibm_inertia): the torque of the first stage about the pivot, summed in the same order as the forces; a cylinder that
    # also translates (free translation and rotation about its centre), and an airfoil pinned at its quarter chord that pitches on a torsional spring
    "dynamic_spin_cylinder": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=80", "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_vx=0.5", "ibm_inertia=0.002",
                                                         "ibm_omega=5", "ibm_stiff_theta=1", "ibm_damp_theta=0.01"]),
    # pitch and plunge: the translation freed too, the centre of mass behind and above the pivot (the coupled accelerations)
    "dynamic_pitch_airfoil_xstrips": ("IBM Airfoil", ["use_viscous=false", "reynolds=0", "Lx=1.5", "Ly=0.08", "nx=150", "ny=8", "ibm_cx=0.5", "ibm_cy=0.04", "ibm_shape=NACA 0040", "ibm_chord=0.07", "max_steps=60",
                                                      "ibm_inertia=0.00005", "ibm_omega=3", "ibm_stiff_theta=0.01"]),
    "dynamic_plunge_airfoil_xstrips": ("IBM Airfoil", ["use_viscous=false", "reynolds=0", "Lx=1.5", "Ly=0.08", "nx=150", "ny=8", "ibm_cx=0.5", "ibm_cy=0.04", "ibm_shape=NACA 0040", "ibm_chord=0.07",
                                                       "max_steps=60", "ibm_inertia=0.00005", "ibm_omega=3", "ibm_stiff_theta=0.01", "ibm_mass=0.02", "ibm_stiff_y=0.5",
                                                       "ibm_stiff_x=5", "ibm_vy=0.2", "ibm_cm_x=0.01", "ibm_cm_y=0.002"]),
    # a sphere in 3-D (uniform mesh): prescribed, and driven by the flow, on a mesh of ordinary shape and on a thin one cut along x
    "les_equilibrium": ("IBM Flow over Cylinder", ["use_viscous=true", "use_les=true", "ibm_wall_model=equilibrium", "ibm_shape=Sphere",
                                                  "ibm_cz=0.5", "ibm_radius=0.22", "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall",
                                                  "bc_zmax=wall", "max_steps=12", "ibm_vx=1.0"]),
    "les_sphere3d": ("IBM Flow over Cylinder", ["use_viscous=true", "use_les=true", "ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.22",
                                                "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=12", "ibm_vx=1.0"]),
    "moving_sphere3d": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.22", "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall",
                                                   "bc_zmax=wall", "max_steps=30", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.2"]),
    # a sphere that also spins about all three axes (the wall carries omega x r; the spin stops at ibm_omega_until, the translation goes on)
    "spin_sphere3d": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.22", "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall",
                                                 "bc_zmax=wall", "max_steps=30", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.2", "ibm_omega=2.0", "ibm_omega_x=1.5",
                                                 "ibm_omega_y=-1.0", "ibm_omega_until=0.02"]),
    "dynamic_sphere3d": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.22", "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall",
                                                    "bc_zmax=wall", "max_steps=60", "ibm_mass=0.1", "ibm_stiff_x=5", "ibm_stiff_z=3", "ibm_vx=0.5", "ibm_vz=0.2"]),
    # a sphere whose spin is driven by the flow too (isotropic inertia about its centre, the three moments in the ordered sum; the torque of a sphere in a gas at rest spins it down)
    "dynamic_spin_sphere3d": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.22", "nx=48", "ny=24", "nz=12", "Lz=1.0", "bc_zmin=wall",
                                                         "bc_zmax=wall", "max_steps=60", "ibm_mass=0.1", "ibm_stiff_x=5", "ibm_vx=0.5", "ibm_vz=0.2", "ibm_inertia=0.01",
                                                         "ibm_omega=3", "ibm_omega_x=-2", "ibm_omega_y=1.5", "ibm_damp_theta=0.001"]),
    "dynamic_sphere3d_xstrips": ("IBM Flow over Cylinder", ["use_viscous=false", "ibm_shape=Sphere", "Lx=1.5", "Ly=0.4", "Lz=0.4", "nx=60", "ny=8", "nz=8", "ibm_cx=0.6", "ibm_cy=0.2",
                                                            "ibm_cz=0.2", "ibm_radius=0.12", "bc_zmin=wall", "bc_zmax=wall", "max_steps=60", "ibm_mass=0.01",
                                                            "ibm_stiff_x=5", "ibm_stiff_z=3", "ibm_vx=0.5", "ibm_vz=0.2"]),
    # the cut-cell wall: every rank runs the wall's operations on the whole wall from the states of the cells within three of
    # it (fetched) and writes its own cells; the loads are the whole wall's on every rank (equal bits). The pole cases put a linked sliver and
    # small-cell neighbourhoods across the interface of two ranks; the airfoil has trailing-edge slivers; the last one is cut along x.
    "cut_cylinder": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=30"]),
    "cut_cylinder_first": ("IBM Flow over Cylinder", ["use_viscous=false", "reconstruction=none", "nx=200", "ny=100", "max_steps=30"]),
    "cut_pole": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "ibm_cy=0.9005", "max_steps=30"]),
    "cut_pole_slip": ("IBM Flow over Cylinder", ["use_viscous=false", "nx=200", "ny=100", "ibm_cy=0.9005", "max_steps=30"]),
    "cut_thin_strips": ("IBM Flow over Cylinder", ["Lx=1.5", "Ly=0.5", "nx=150", "ny=50", "ibm_cx=0.5", "ibm_cy=0.25", "max_steps=30"]),
    "cut_supersonic": ("IBM Supersonic Flow over Cylinder", ["nx=100", "ny=100", "max_steps=30"]),
    "cut_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "max_steps=20"]),
    "cut_xstrips": ("IBM Flow over Cylinder", ["use_viscous=false", "Lx=1.5", "Ly=0.08", "nx=150", "ny=8", "ibm_cx=0.5",
                                               "ibm_cy=0.04", "ibm_radius=0.025", "max_steps=30"]),
    # the cut-cell wall in 3-D (bodies extruded along z): slip and no-slip, a sliver at a rank interface, the
    # airfoil, a thin mesh cut along x
    "cut3_cylinder": ("IBM Flow over Cylinder", ["use_viscous=false", "nx=100", "ny=50", "nz=6", "Lz=2.0", "max_steps=30"]),
    "cut3_cylinder_visc": ("IBM Flow over Cylinder", ["nx=100", "ny=50", "nz=6", "Lz=2.0", "max_steps=30"]),
    "cut3_pole": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "nz=4", "Lz=0.08", "ibm_cy=0.9005", "max_steps=20"]),
    "cut3_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "nz=4", "Lz=0.5", "max_steps=20"]),
    "cut3_xstrips": ("IBM Flow over Cylinder", ["use_viscous=false", "Lx=1.5", "Ly=0.08", "nx=150", "ny=8", "nz=4", "Lz=0.04",
                                                "ibm_cx=0.5", "ibm_cy=0.04", "ibm_radius=0.025", "max_steps=30"]),
    # the cut-cell wall round a sphere (a triangulated surface clipped to the cells), no-slip and slip
    "cut3_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=64", "ny=32", "nz=16",
                                               "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=15"]),
    # half a body on the plane of symmetry (a z side of type wall), uniform and octree: the wall reads mirror images of its own cells
    "cut3_symmetry_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0", "ibm_radius=0.3", "nx=64", "ny=32", "nz=16", "Lz=0.5",
                                                        "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_symmetry_surface_sst": ("IBM Flow over Cylinder", ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cz=0.5", "turbulence_model=sst", "reynolds=0", "mu=1e-4",
                                                             "nx=64", "ny=32", "nz=16", "Lz=0.5", "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_amr_symmetry_surface": ("IBM Flow over Cylinder", [*BLOCK[:2], "ibm_cz=0", "nx=32", "ny=16", "nz=8", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true",
                                                             "amr_max_level=1", "amr_refine_every=4", "max_steps=12"]),
    # a body that stands on the road (a y side of type wall), and one cut by both planes, uniform and octree
    "cut3_road_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cy=0", "ibm_cz=0.5", "ibm_radius=0.3", "nx=64", "ny=16", "nz=32", "Ly=0.5", "Lz=1.0",
                                                    "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_road_corner_sst": ("IBM Flow over Cylinder", ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cy=0", "ibm_cz=0", "turbulence_model=sst", "reynolds=0", "mu=1e-4",
                                                        "nx=64", "ny=16", "nz=16", "Ly=0.5", "Lz=0.5", "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_amr_road_surface": ("IBM Flow over Cylinder", ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cy=0", "ibm_cz=0", "nx=32", "ny=8", "nz=8", "Ly=1.0", "Lz=1.0", "bc_zmin=wall",
                                                         "bc_zmax=wall", "use_amr=true", "amr_max_level=1", "amr_refine_every=4", "max_steps=12"]),
    # the same on a road that moves with the stream (moving_wall)
    "cut3_moving_road_corner": ("IBM Flow over Cylinder", ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cy=0", "ibm_cz=0", "reynolds=0", "mu=1e-2", "v_in=0", "bc_ymin=moving_wall",
                                                           "nx=64", "ny=16", "nz=16", "Ly=0.5", "Lz=0.5", "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_amr_moving_road_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cy=0", "ibm_cz=0.5", "ibm_radius=0.3", "reynolds=0", "mu=1e-2", "v_in=0", "bc_ymin=moving_wall",
                                                               "nx=32", "ny=8", "nz=8", "Ly=1.0", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=1",
                                                               "amr_refine_every=4", "max_steps=12"]),
    # the k-omega SST model over a road, whose leaves have any level: the wall law of the road, and a body close to it
    "cut3_sst_moving_road": ("IBM Flow over Cylinder", ["ibm_shape=Surface", f"ibm_file={BLOCK_FILE}", "ibm_cy=0.48", "ibm_cz=0", "turbulence_model=sst", "reynolds=0", "mu=1e-4", "v_in=0",
                                                        "bc_ymin=moving_wall", "nx=64", "ny=32", "nz=16", "Ly=1.0", "Lz=0.5", "bc_zmin=wall", "bc_zmax=wall", "max_steps=20"]),
    "cut3_amr_sst_moving_road": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cy=0.4", "ibm_cz=0.5", "ibm_radius=0.25", "turbulence_model=sst", "reynolds=0", "mu=1e-4", "v_in=0",
                                                            "bc_ymin=moving_wall", "nx=32", "ny=16", "nz=16", "Ly=1.0", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true",
                                                            "amr_max_level=1", "amr_refine_every=4", "max_steps=12"]),
    "cut3_sphere_slip": ("IBM Supersonic Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=2.0", "ibm_radius=0.8", "nx=48", "ny=72",
                                                               "nz=16", "Lz=4.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=15"]),
    # the cut-cell wall on the adaptive mesh (2-D, the finest level): every rank runs the whole wall from the states of its zone, gathered from
    # their owners, and writes its own leaves and the faces it computes; remeshes every 4 steps; no-slip, slip, a pole cylinder (slivers), the airfoil
    "cut_amr_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=24"]),
    "cut_amr_slip": ("IBM Flow over Cylinder", ["use_viscous=false", "use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50",
                                                "max_steps=24"]),
    "cut_amr_pole": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "ibm_cy=0.9005",
                                                "max_steps=24"]),
    "cut_amr_airfoil": ("IBM Airfoil AMR", ["max_steps=12"]),
    # ... and on the octree (3-D): a sphere, slip and no-slip, and a cylinder extruded along periodic z
    "cut3_amr_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=32", "ny=16", "nz=8", "Lz=1.0",
                                                   "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=4", "max_steps=16"]),
    "cut3_amr_sphere_slip": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=32", "ny=16", "nz=8",
                                                        "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_viscous=false", "use_amr=true", "amr_max_level=2",
                                                        "amr_refine_every=4", "max_steps=16"]),
    "cut3_amr_extruded": ("IBM Flow over Cylinder", ["nx=50", "ny=25", "nz=2", "Lz=0.16", "bc_zmin=periodic", "bc_zmax=periodic",
                                                     "use_amr=true", "amr_max_level=2", "amr_refine_every=4", "max_steps=16"]),
    # the cut-cell wall of a moving body (2-D, uniform mesh): every rank moves the whole wall and remaps the states it holds from the cells the
    # move reads, fetched; prescribed (translation, a turning airfoil) and driven by the flow (spring, pitch, pitch and plunge)
    "cut_moving_cylinder": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=30", "ibm_vx=2.0", "ibm_vy=0.7"]),
    "cut_moving_cylinder_slip": ("IBM Flow over Cylinder", ["use_viscous=false", "nx=200", "ny=100", "max_steps=30", "ibm_vx=2.0",
                                                            "ibm_vy=0.7"]),
    "cut_moving_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "max_steps=20", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_omega=2.0"]),
    "cut_dynamic_cylinder": ("IBM Flow over Cylinder", ["nx=200", "ny=100", "max_steps=80", "ibm_mass=0.02", "ibm_stiff_x=5",
                                                        "ibm_stiff_y=5", "ibm_damp_x=0.05", "ibm_vx=0.5"]),
    "cut_dynamic_pitch_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "max_steps=80", "ibm_inertia=0.01", "ibm_omega=3",
                                                  "ibm_stiff_theta=2", "ibm_damp_theta=0.01"]),
    "cut_dynamic_plunge_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "max_steps=80", "ibm_inertia=0.5", "ibm_omega=1",
                                                   "ibm_stiff_theta=2", "ibm_damp_theta=0.01", "ibm_mass=2", "ibm_stiff_y=5", "ibm_stiff_x=50",
                                                   "ibm_vy=0.5", "ibm_cm_x=0.15", "ibm_cm_y=0.02"]),
    # the cut-cell wall of a moving body on the 2-D adaptive mesh: every rank moves the whole wall after each finest substep from the states
    # its owners gather; the band follows the body (readiness trigger); prescribed and driven by the flow
    "cut_amr_moving_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=10", "nx=50", "ny=25", "max_steps=80",
                                                           "ibm_vx=0.5", "ibm_vy=0.2"]),
    "cut_amr_dynamic_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=10", "nx=50", "ny=25", "max_steps=80",
                                                            "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_stiff_y=5", "ibm_damp_x=0.05", "ibm_vx=0.5"]),
    # ... with WENO5-Z: a face takes the six-cell stencil only when its outer cells are fluid, so the moving body changes which faces do
    "cut_amr_moving_cylinder_weno5": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=10", "nx=50", "ny=25",
                                                                 "max_steps=80", "ibm_vx=0.5", "ibm_vy=0.2", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3"]),
    "cut_amr_dynamic_cylinder_weno5": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=10", "nx=50", "ny=25",
                                                                  "max_steps=80", "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_stiff_y=5",
                                                                  "ibm_damp_x=0.05", "ibm_vx=0.5", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3"]),
    # ... and of a moving sphere on the octree (short: the sphere's geometry is built again after every finest substep, on every rank)
    "cut3_amr_moving_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=32", "ny=16",
                                                          "nz=8", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=10",
                                                          "max_steps=12", "ibm_vx=2.0", "ibm_vy=0.5", "ibm_vz=0.2", "ibm_omega=0.7"]),
    "cut3_amr_moving_sphere_weno5": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=32",
                                                                "ny=16", "nz=8", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true",
                                                                "amr_max_level=2", "amr_refine_every=10", "max_steps=12", "ibm_vx=2.0", "ibm_vy=0.5", "ibm_vz=0.2",
                                                                "ibm_omega=0.7", "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3"]),
    # the cut-cell wall of a moving sphere (3-D uniform mesh): translating and spinning about a tilted axis, no-slip and slip; driven by the flow
    "cut3_moving_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=64", "ny=32", "nz=16",
                                                      "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=15", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.1",
                                                      "ibm_omega=2.0", "ibm_omega_x=1.5", "ibm_omega_y=-1.0"]),
    "cut3_moving_sphere_slip": ("IBM Flow over Cylinder", ["use_viscous=false", "ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3",
                                                           "nx=64", "ny=32", "nz=16", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=15",
                                                           "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.1", "ibm_omega=2.0", "ibm_omega_x=1.5", "ibm_omega_y=-1.0"]),
    # the cut-cell wall of a body given as triangles (a block about a point that is not its centre) that moves and turns about a tilted axis:
    # no-slip with a rotation that stops inside the run, slip on a thin mesh cut along x, and on the octree
    "cut3_moving_surface": ("IBM Flow over Cylinder", [*BLOCK, "ibm_scale=0.75", "nx=64", "ny=32", "nz=16", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=16",
                                                       "ibm_vx=2.0", "ibm_vy=0.3", "ibm_vz=0.1", "ibm_omega=4.0", "ibm_omega_x=3.0", "ibm_omega_y=-2.0",
                                                       "ibm_omega_until=0.03"]),
    "cut3_moving_surface_xstrips": ("IBM Flow over Cylinder", [*BLOCK, "ibm_scale=0.18", "use_viscous=false", "Lx=1.6", "Ly=0.2", "Lz=0.4", "nx=64", "ny=8", "nz=16",
                                                               "ibm_cx=0.6", "ibm_cy=0.1", "ibm_cz=0.2", "bc_zmin=wall", "bc_zmax=wall", "max_steps=16",
                                                               "reconstruction=weno5", "time_scheme=SSP Runge-Kutta 3", "ibm_vx=2.0", "ibm_vy=0.3", "ibm_vz=0.1", "ibm_omega=8.0", "ibm_omega_x=6.0", "ibm_omega_y=-4.0"]),
    # the same block carried by the flow (its translation; the springs and the start give it a path along all three axes)
    "cut3_dynamic_surface": ("IBM Flow over Cylinder", [*BLOCK, "ibm_scale=0.7", "nx=64", "ny=32", "nz=16", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=16",
                                                        "ibm_mass=0.05", "ibm_stiff_x=5", "ibm_vx=2.0", "ibm_vy=0.4", "ibm_vz=0.3"]),
    # a body of three different sides free to move and turn (ibm_density): no axis of its spin or its shape is an axis of the mesh
    "cut3_free_surface": ("IBM Flow over Cylinder", [*BRICK, "ibm_scale=0.7", "nx=64", "ny=32", "nz=16", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=16",
                                                     "ibm_density=1.0", "ibm_vx=2.0", "ibm_vy=0.4", "ibm_vz=0.3", "ibm_omega=6.0", "ibm_omega_x=4.0",
                                                     "ibm_omega_y=-3.0", "ibm_damp_theta=1e-4"]),
    "cut3_amr_free_surface": ("IBM Flow over Cylinder", [*BRICK, "nx=32", "ny=16", "nz=8", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true",
                                                         "amr_max_level=2", "amr_refine_every=4", "max_steps=12", "ibm_density=1.0", "ibm_vx=2.0", "ibm_vy=0.5",
                                                         "ibm_vz=0.2", "ibm_omega=4.0", "ibm_omega_x=3.0", "ibm_omega_y=-2.0"]),
    "cut3_amr_moving_surface": ("IBM Flow over Cylinder", [*BLOCK, "nx=32", "ny=16", "nz=8", "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "use_amr=true",
                                                           "amr_max_level=2", "amr_refine_every=4", "max_steps=12", "ibm_vx=2.0", "ibm_vy=0.5", "ibm_vz=0.2",
                                                           "ibm_omega=4.0", "ibm_omega_x=3.0", "ibm_omega_y=-2.0"]),
    "cut3_dynamic_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=64", "ny=32", "nz=16",
                                                       "Lz=1.0", "bc_zmin=wall", "bc_zmax=wall", "max_steps=30", "ibm_mass=0.1", "ibm_stiff_x=5",
                                                       "ibm_vx=0.5", "ibm_vz=0.1", "ibm_inertia=0.01", "ibm_omega=3", "ibm_omega_x=-2", "ibm_omega_y=1.5",
                                                       "ibm_damp_theta=0.001"]),
    # ... and of a body extruded along z (uniform 3-D mesh and octree): every layer the 2-D wall, moved in x and y and turned about z; prescribed
    # (a translating cylinder, a turning airfoil) and driven by the flow (spring; pitch and plunge with the centre of mass off the pivot)
    "cut3_moving_cylinder": ("IBM Flow over Cylinder", ["nx=100", "ny=50", "nz=4", "Lz=1.0", "max_steps=20", "ibm_vx=2.0",
                                                        "ibm_vy=0.7"]),
    "cut3_moving_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "nz=4", "Lz=0.5", "max_steps=15", "ibm_vx=1.0", "ibm_vy=0.3",
                                            "ibm_omega=2.0"]),
    "cut3_dynamic_cylinder": ("IBM Flow over Cylinder", ["nx=100", "ny=50", "nz=4", "Lz=0.16", "bc_zmin=periodic",
                                                         "bc_zmax=periodic", "max_steps=40", "ibm_mass=0.0032", "ibm_stiff_x=0.8", "ibm_stiff_y=0.8",
                                                         "ibm_damp_x=0.008", "ibm_vx=0.5"]),
    "cut3_dynamic_plunge_airfoil": ("IBM Airfoil", ["nx=192", "ny=96", "nz=2", "Lz=0.125", "bc_zmin=periodic", "bc_zmax=periodic",
                                                    "max_steps=40", "ibm_inertia=0.0625", "ibm_omega=1", "ibm_stiff_theta=0.25",
                                                    "ibm_damp_theta=0.00125", "ibm_mass=0.25", "ibm_stiff_y=0.625", "ibm_stiff_x=6.25", "ibm_vy=0.5",
                                                    "ibm_cm_x=0.15", "ibm_cm_y=0.02"]),
    "cut3_amr_moving_cylinder": ("IBM Flow over Cylinder", ["nx=50", "ny=25", "nz=2", "Lz=0.16", "bc_zmin=periodic",
                                                            "bc_zmax=periodic", "use_amr=true", "amr_max_level=2", "amr_refine_every=10", "max_steps=24", "ibm_vx=0.5",
                                                            "ibm_vy=0.2"]),
    "cut3_amr_moving_airfoil": ("IBM Airfoil AMR", ["nx=96", "ny=48", "nz=2", "Lz=0.25", "bc_zmin=periodic", "bc_zmax=periodic",
                                                    "max_steps=12", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_omega=2.0"]),
    "cut3_amr_dynamic_cylinder": ("IBM Flow over Cylinder", ["nx=50", "ny=25", "nz=2", "Lz=0.16", "bc_zmin=periodic",
                                                             "bc_zmax=periodic", "use_amr=true", "amr_max_level=2", "amr_refine_every=10", "max_steps=24", "ibm_mass=0.0032",
                                                             "ibm_stiff_x=0.8", "ibm_stiff_y=0.8", "ibm_damp_x=0.008", "ibm_vx=0.5"]),
    # AMR: the cut-cell wall on the finest level, the ghost values of the solid leaves and their image leaves in the MPI halo
    # AMR with a prescribed motion: the wall follows the body after every finest substep (swept volumes, leaf classification, band, shares)
    "amr_moving_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=16",
                                                       "ibm_vx=2.0", "ibm_vy=0.7"]),
    "amr_moving_slow_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=16",
                                                            "ibm_vx=0.5", "ibm_vy=0.2"]),   # a quarter finest cell takes several steps: the geometry lags the pose
    "amr_moving_slip_cylinder": ("IBM Flow over Cylinder", ["use_viscous=false", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                            "nx=100", "ny=50", "max_steps=16", "ibm_vx=2.0", "ibm_vy=-0.5"]),
    "amr_moving_airfoil": ("IBM Airfoil AMR", ["max_steps=12", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_omega=2.0"]),
    "amr_moving_airfoil_hold": ("IBM Airfoil AMR", ["max_steps=12", "ibm_vx=1.0", "ibm_omega=-2.0", "ibm_omega_from=0.005", "ibm_omega_until=0.02"]),
    # AMR with a body driven by the flow: the wall's loads of the first stage of every finest substep, summed over the whole wall in the
    # serial order whatever the partition; the wall follows the body after every finest substep
    "amr_dynamic_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=40",
                                                        "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_stiff_y=5", "ibm_damp_x=0.05", "ibm_vx=0.5"]),
    "amr_dynamic_gravity_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=40",
                                                                "use_bodyforce=true", "gx=0.0", "gy=-3.0", "ibm_mass=0.02", "ibm_stiff_y=5", "ibm_damp_y=0.05"]),
    "amr_dynamic_slip_cylinder": ("IBM Flow over Cylinder", ["use_viscous=false", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                             "nx=100", "ny=50", "max_steps=40", "ibm_mass=0.02", "ibm_stiff_y=5", "ibm_vx=0.5"]),
    # AMR, rotation driven by the flow: the wall's moment about the pivot is part of the same serial sum; the wall turns with the body after every finest substep
    "amr_dynamic_spin_cylinder": ("IBM Flow over Cylinder", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=100", "ny=50", "max_steps=40",
                                                             "ibm_mass=0.02", "ibm_stiff_x=5", "ibm_vx=0.5", "ibm_inertia=0.002", "ibm_omega=5",
                                                             "ibm_stiff_theta=1", "ibm_damp_theta=0.01"]),
    # (np 2, 4 and 6 cut the body band: a leaf the airfoil has just left, whose fill reads leaves on the other side of the cut, must be held by the share)
    "amr_dynamic_pitch_airfoil": ("IBM Airfoil", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=96", "ny=48", "max_steps=40", "ibm_inertia=0.01",
                                                  "ibm_omega=3", "ibm_stiff_theta=2", "ibm_damp_theta=0.01"]),
    "amr_dynamic_plunge_airfoil_sst": ("IBM Airfoil", ["turbulence_model=sst", "reynolds=0", "mu=1e-5", "use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=96", "ny=48", "max_steps=16",
                                                      "ibm_inertia=0.5", "ibm_omega=1", "ibm_stiff_theta=2", "ibm_damp_theta=0.01", "ibm_mass=2", "ibm_stiff_y=5", "ibm_stiff_x=50",
                                                      "ibm_vy=0.5", "ibm_cm_x=0.15", "ibm_cm_y=0.02"]),
    "amr_dynamic_plunge_airfoil": ("IBM Airfoil", ["use_amr=true", "amr_max_level=2", "amr_refine_every=4", "nx=96", "ny=48", "max_steps=40", "ibm_inertia=0.5",
                                                  "ibm_omega=1", "ibm_stiff_theta=2", "ibm_damp_theta=0.01", "ibm_mass=2", "ibm_stiff_y=5", "ibm_stiff_x=50",
                                                  "ibm_vy=0.5", "ibm_cm_x=0.15", "ibm_cm_y=0.02"]),
    # a sphere on an octree: the wall follows the body after every finest substep (swept volumes, leaf classification, ghost table, band), prescribed and driven by the flow
    "amr3d_moving_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=24", "ny=12", "nz=6", "Lz=1.0",
                                                       "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                       "max_steps=24", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.2"]),
    "amr3d_dynamic_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=24", "ny=12", "nz=6", "Lz=1.0",
                                                        "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                        "max_steps=30", "ibm_mass=0.1", "ibm_stiff_x=5", "ibm_stiff_z=3", "ibm_vx=0.5", "ibm_vz=0.2"]),
    "amr3d_dynamic_spin_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=24", "ny=12", "nz=6", "Lz=1.0",
                                                             "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                             "max_steps=30", "ibm_mass=0.1", "ibm_stiff_x=5", "ibm_vx=0.5", "ibm_vz=0.2", "ibm_inertia=0.01",
                                                             "ibm_omega=3", "ibm_omega_x=-2", "ibm_omega_y=1.5", "ibm_damp_theta=0.001"]),
    "amr3d_spin_sphere": ("IBM Flow over Cylinder", ["ibm_shape=Sphere", "ibm_cz=0.5", "ibm_radius=0.3", "nx=24", "ny=12", "nz=6", "Lz=1.0",
                                                     "bc_zmin=wall", "bc_zmax=wall", "use_amr=true", "amr_max_level=2", "amr_refine_every=4",
                                                     "max_steps=24", "ibm_vx=1.0", "ibm_vy=0.3", "ibm_vz=0.2", "ibm_omega=2.0", "ibm_omega_x=1.5",
                                                     "ibm_omega_y=-1.0", "ibm_omega_until=0.015"]),
}


def loads(run):
    d = fenice.read_monitor(study.case_output(run))
    return np.array([d["Cd"][-1], d["Cl"][-1], d["Cm"][-1]])


QUIET_CASE = """[case]
name = "Quiet Moving Cylinder"
description = "a cylinder started in a gas at rest (inviscid)"
[mesh]
Lx = 2.4
Ly = 2.4
nx = 240
ny = 240
[physics]
use_viscous = false
use_bodyforce = false
[boundaries]
bc_xmin = "transmissive"
bc_xmax = "transmissive"
bc_ymin = "transmissive"
bc_ymax = "transmissive"
u_in = 0.0
rho_in = 1.0
p_out = 1.0
[numerics]
riemann_solver = "HLLC"
reconstruction = "muscl"
muscl_limiter = "Van Leer"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.5
[run]
t_end = 0.6
save_interval = 100000
monitor_interval = 1
[parallel]
use_mpi = false
[ibm]
use_ibm = true
ibm_shape = "Cylinder"
ibm_radius = 0.1
ibm_cx = 1.2
ibm_cy = 1.2
ibm_vx = 0.05
[initial]
state = { rho = 1.0, u = 0.0, v = 0.0, p = 1.0 }
"""


def amr_motion_check():
    """A cylinder started in a gas at rest: the adaptive mesh (60^2 base, two levels, the body rebuilt every quarter finest cell) against the
    uniform mesh of the finest resolution (240^2). Band: the 0.1 s mean of the force Fx(t) differs by less than 5 % of its peak (the raw force differs by up to 8 %: it jumps when a cell changes side)."""
    out = study.study_dir(STUDY) / "check" / "quiet"
    out.mkdir(parents=True, exist_ok=True)
    (out / "case.toml").write_text(QUIET_CASE)
    fenice.run(str(out), out_root=out / "uniform")
    fenice.run(str(out), "nx=60", "ny=60", "use_amr=true", "amr_max_level=2", "amr_refine_every=4", out_root=out / "amr")
    u, a = (fenice.read_monitor(study.case_output(out / k)) for k in ("uniform", "amr"))
    t = np.linspace(0.0, 0.6, 601)   # the raw force jumps when a cell changes side (a few per cent of the peak): compare 0.1 s means
    kernel = np.ones(100) / 100.0
    fu, fa = (np.convolve(np.interp(t, s["t"], s["Fx"]), kernel, "valid") for s in (u, a))
    worst = np.max(np.abs(fa - fu)) / np.max(np.abs(np.interp(t, u["t"], u["Fx"])))
    print(f"moving cylinder in a gas at rest: AMR against uniform, largest difference of the 0.1 s mean of Fx {100 * worst:.2f} % of the peak", flush=True)
    return worst < 0.05

QUIET_CASE_3D = """[case]
name = "Quiet Moving Sphere"
description = "a sphere started in a gas at rest (inviscid)"
[mesh]
Lx = 1.2
Ly = 1.2
Lz = 1.2
nx = 96
ny = 96
nz = 96
[physics]
use_viscous = false
use_bodyforce = false
[boundaries]
bc_xmin = "transmissive"
bc_xmax = "transmissive"
bc_ymin = "transmissive"
bc_ymax = "transmissive"
bc_zmin = "transmissive"
bc_zmax = "transmissive"
u_in = 0.0
rho_in = 1.0
p_out = 1.0
[numerics]
riemann_solver = "HLLC"
reconstruction = "muscl"
muscl_limiter = "Van Leer"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.5
[run]
t_end = 0.3
save_interval = 100000
monitor_interval = 1
[parallel]
use_mpi = true
[ibm]
use_ibm = true
ibm_shape = "Sphere"
ibm_radius = 0.1
ibm_cx = 0.6
ibm_cy = 0.6
ibm_cz = 0.6
ibm_vx = 0.05
ibm_vy = 0.03
ibm_vz = 0.02
[initial]
state = { rho = 1.0, u = 0.0, v = 0.0, p = 1.0 }
"""


def amr3d_motion_check():
    """A sphere started in a gas at rest: the octree (24^3 base, two levels, the body rebuilt every quarter finest cell) against the uniform mesh of the
    finest resolution (96^3). Band: the 40-step mean of the force differs by less than 5 % of its peak (measured 2.0 % of Fx, 1.8 % of Fy)."""
    out = study.study_dir(STUDY) / "check" / "quiet3d"
    out.mkdir(parents=True, exist_ok=True)
    (out / "case.toml").write_text(QUIET_CASE_3D)
    fenice.run(str(out), out_root=out / "uniform")
    fenice.run(str(out), "nx=24", "ny=24", "nz=24", "use_amr=true", "amr_max_level=2", "amr_refine_every=4", out_root=out / "amr")
    u, a = (fenice.read_monitor(study.case_output(out / k)) for k in ("uniform", "amr"))
    t = np.linspace(0.0, 0.28, 281)
    kernel = np.ones(40) / 40.0
    worst = 0.0
    for key in ("Fx", "Fy"):
        fu, fa = (np.convolve(np.interp(t, s["t"], s[key]), kernel, "valid") for s in (u, a))
        worst = max(worst, np.max(np.abs(fa - fu)) / np.max(np.abs(np.interp(t, u["t"], u[key]))))
    print(f"moving sphere in a gas at rest: octree against uniform, largest difference of the 40-step mean of Fx, Fy {100 * worst:.2f} % of the peak", flush=True)
    return worst < 0.05


RESUME_CASES = ("cut3_free_surface", "cut3_amr_free_surface", "cut3_moving_airfoil", "cut3_amr_dynamic_cylinder", "cut_moving_cylinder", "cut_moving_airfoil", "moving_airfoil_hold", "amr_moving_airfoil_hold", "cut_dynamic_cylinder", "amr_moving_cylinder", "amr_moving_slow_cylinder", "amr_moving_airfoil", "amr_dynamic_cylinder", "dynamic_spin_cylinder", "cut_dynamic_pitch_airfoil", "cut_dynamic_plunge_airfoil", "amr_dynamic_plunge_airfoil", "amr_dynamic_plunge_airfoil_sst", "amr_dynamic_spin_cylinder", "amr_dynamic_pitch_airfoil", "dynamic_sphere3d", "dynamic_spin_sphere3d", "amr3d_dynamic_sphere", "amr3d_dynamic_spin_sphere", "amr3d_moving_sphere", "spin_sphere3d", "amr3d_spin_sphere", "cut_amr_cylinder", "cut_amr_pole", "cut3_amr_sphere", "cut3_amr_extruded", "cut_amr_moving_cylinder", "cut_amr_dynamic_cylinder", "cut_amr_moving_cylinder_weno5", "cut_amr_dynamic_cylinder_weno5", "cut3_moving_sphere", "cut3_dynamic_sphere", "cut3_moving_surface", "cut3_dynamic_surface", "cut3_amr_moving_surface")
RESUME_PAIRS = ((None, None), (None, 3), (3, None), (2, 4))   # ranks of the first half and of the resumed half (None: serial)


def same_state(a, b):
    """Two final states bit for bit: the flow, and k and omega where a turbulence model ran."""
    return np.array_equal(a["U"], b["U"]) and ("turbulence" in a) == ("turbulence" in b) and ("turbulence" not in b or np.array_equal(a["turbulence"], b["turbulence"]))


# --per-push (CI on every push; the whole --check runs weekly): every row against ONE rank count, the counts 2, 3, 4 in turn down the table
# (a row named in PER_PUSH_RANKS takes the count its comment asks for); one row per family is also stopped halfway and resumed, from a
# checkpoint written serially and read by 3 ranks and from one written by 2 ranks and read by 4. The states are compared bit for bit, so a
# defect shows as soon as the code it sits in has run: the rows whose time is their steps (PER_PUSH_SETS) stop after the events they are
# there for (a remesh that changes leaves on both sides of the stop, cells covered and uncovered by the body, the end of a rotation).
# --part K/3 runs a third of the rows (all three rank counts in each); CI runs the whole table on Linux x64 and one part on each of the
# other platforms. The comparisons of the adaptive and the uniform mesh (bands, not bits) are weekly only.
PER_PUSH_RANKS = {"amr_dynamic_pitch_airfoil": 4, "cylinder_weno5_x": 4, "cut3_moving_surface_xstrips": 4}   # np 2, 4 and 6 cut its body band; cut along x
PER_PUSH_RESUME_PAIRS = ((None, 3), (2, 4))
PER_PUSH_SETS = {
    "amr_dynamic_plunge_airfoil": ["max_steps=16"],
    "amr3d_moving_sphere": ["max_steps=10"],
    "amr3d_spin_sphere": ["max_steps=10"],
    "amr3d_dynamic_sphere": ["max_steps=10"],
    "amr3d_dynamic_spin_sphere": ["max_steps=12"],
    "cut3_amr_moving_sphere": ["max_steps=6", "amr_refine_every=4"],
    "cut3_amr_moving_sphere_weno5": ["max_steps=6", "amr_refine_every=4"],
    "cut3_amr_moving_airfoil": ["max_steps=6"],
    "cut3_amr_dynamic_cylinder": ["max_steps=12", "amr_refine_every=4", "ibm_vx=2.0"],
    "cut_amr_dynamic_cylinder_weno5": ["max_steps=24", "amr_refine_every=4"],
    "cut3_moving_sphere": ["max_steps=10", "ibm_vx=4.0"],
    "cut3_moving_sphere_slip": ["max_steps=10", "ibm_vx=4.0"],
    "cut3_dynamic_sphere": ["max_steps=16", "ibm_vx=4.0"],
    "cut3_moving_airfoil": ["max_steps=8"],
    "cut3_amr_moving_surface": ["max_steps=6"],
    "cut3_amr_free_surface": ["max_steps=6"],
}
PER_PUSH_RESUME_CASES = (
    "cut_moving_cylinder",              # 2-D uniform, prescribed translation
    "moving_airfoil_hold",              # 2-D uniform, a rotation that stops inside the run
    "dynamic_spin_cylinder",            # 2-D uniform, driven translation and rotation
    "cut_dynamic_plunge_airfoil",       # 2-D uniform, driven pitch and plunge, centre of mass off the pivot
    "cut_amr_pole",                     # quadtree, fixed body, slivers at a rank interface
    "amr_moving_slow_cylinder",         # quadtree, prescribed: the geometry lags the pose
    "amr_moving_airfoil_hold",          # quadtree, a rotation that stops
    "amr_dynamic_spin_cylinder",        # quadtree, driven translation and rotation
    "amr_dynamic_plunge_airfoil",       # quadtree, driven pitch and plunge
    "amr_dynamic_plunge_airfoil_sst",   # the same with the k-omega SST model
    "cut_amr_dynamic_cylinder_weno5",   # quadtree, driven, WENO5-Z
    "spin_sphere3d",                    # 3-D uniform, prescribed spin about three axes that stops
    "cut3_dynamic_sphere",              # 3-D uniform, driven translation and spin
    "cut3_moving_surface",              # 3-D uniform, a body given as triangles, a turn about a tilted axis that stops
    "cut3_dynamic_surface",             # 3-D uniform, a body given as triangles, driven translation
    "cut3_free_surface",                # 3-D uniform, a body given as triangles free to move and turn
    "cut3_amr_free_surface",            # octree, the same
    "cut3_moving_airfoil",              # 3-D uniform, extruded body, prescribed turn
    "cut3_amr_extruded",                # octree, fixed extruded body
    "cut3_amr_dynamic_cylinder",        # octree, driven extruded body
    "amr3d_dynamic_spin_sphere",        # octree, driven sphere, translation and spin
)


def key_of(override):
    return override.split("=", 1)[0]


def steps_of(sets):
    return next(int(s.split("=")[1]) for s in sets if key_of(s) == "max_steps")


def per_push_case(name):
    """The case of a row and its overrides with those of PER_PUSH_SETS on top."""
    case, sets = CHECK_CASES[name]
    over = PER_PUSH_SETS.get(name, [])
    return case, [s for s in sets if key_of(s) not in {key_of(o) for o in over}] + over


def resume_pair(case, sets, half, a, b, out, ref):
    """Half the run on a ranks (None: serial), the other half on b: True if the final state is ref bit for bit."""
    d = out / f"{a}_{b}"
    fenice.run(case, *sets, f"max_steps={half}", f"save_interval={half}", "monitor_interval=10", out_root=d, mpi=a)
    fenice.run(case, *sets, f"max_steps={half}", "save_interval=1000000000", "monitor_interval=10", "resume=true", out_root=d, mpi=b,
               dump=out / f"{a}_{b}.npz")
    return same_state(fenice.read_dump(out / f"{a}_{b}.npz"), ref)


def resume_check():
    """A moving body (prescribed, or driven by the flow; uniform and adaptive mesh) stopped halfway and resumed, also on another number of ranks,
    ends in the state of the uninterrupted serial run: the checkpoint holds the pose the geometry was built at and the state of the body."""
    ok = True
    for name in RESUME_CASES:
        case, sets = CHECK_CASES[name]
        sets = [s for s in sets if not s.startswith("max_steps")]
        half = 24 if name.startswith("amr") else 40
        out = study.study_dir(STUDY) / "check" / f"resume_{name}"
        out.mkdir(parents=True, exist_ok=True)
        fenice.run(case, *sets, f"max_steps={2 * half}", "save_interval=1000000000", "monitor_interval=10", out_root=out / "whole", dump=out / "whole.npz")
        ref = fenice.read_dump(out / "whole.npz")
        line = f"resume {name:22s}"
        for a, b in RESUME_PAIRS:
            same = resume_pair(case, sets, half, a, b, out, ref)
            ok = ok and same
            line += f" | {a or 'serial'}->{b or 'serial'} {'==' if same else 'DIFFERS'}"
        print(line, flush=True)
    return ok


def perturb_body_pose(folder, index, delta):
    """Add delta to entry `index` of the `body_pose` array of the checkpoint under folder (0: x of the geometry, 5: velocity u of the body)."""
    import io
    import zipfile
    (path,) = list(Path(folder).rglob("*_restart.npz"))
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as dst:
        for n in src.namelist():
            data = src.read(n)
            if n == "body_pose.npy":
                arr = np.lib.format.read_array(io.BytesIO(data))
                arr[index] += delta
                buf = io.BytesIO()
                np.lib.format.write_array(buf, arr)
                data = buf.getvalue()
            dst.writestr(n, data)
    tmp.replace(path)


# case: (entry of body_pose, change). A resume that reads a wrong pose must not end where the whole run does.
NEGATIVE_CONTROL_CASES = {"cut3_free_surface": (25, 1e-5), "cut3_moving_surface": (15, 1e-3), "cut3_dynamic_sphere": (17, 1e-3), "cut3_amr_dynamic_cylinder": (5, 1e-4), "cut_amr_dynamic_cylinder_weno5": (5, 1e-4),
                          "dynamic_spin_cylinder": (5, 1e-4), "amr_dynamic_spin_cylinder": (5, 1e-4),
                          "amr_moving_slow_cylinder": (0, 0.002), "cut_dynamic_cylinder": (5, 1e-4), "amr_dynamic_cylinder": (5, 1e-4),
                          "cut_dynamic_pitch_airfoil": (11, 1e-3), "cut_dynamic_plunge_airfoil": (11, 1e-3), "amr_dynamic_plunge_airfoil": (11, 1e-3), "amr_dynamic_pitch_airfoil": (11, 1e-3),
                          "dynamic_spin_sphere3d": (17, 1e-3), "amr3d_dynamic_spin_sphere": (17, 1e-3)}


def resume_negative_control(per_push=False):
    """The resume check must be able to fail: the same serial resume with one entry of the checkpoint's `body_pose` changed (the geometry pose of a
    slow prescribed motion, the velocity of a body driven by the flow) must end in another state than the uninterrupted run.
    per_push: the resumes of --per-push, at their lengths."""
    ok = True
    for name, (index, delta) in NEGATIVE_CONTROL_CASES.items():
        if per_push and name not in PER_PUSH_RESUME_CASES:
            continue
        case, sets = per_push_case(name) if per_push else CHECK_CASES[name]
        half = steps_of(sets) // 2 if per_push else 24 if name.startswith("amr") else 40
        sets = [s for s in sets if key_of(s) != "max_steps"]
        out = study.study_dir(STUDY) / "check" / f"resume_{name}"
        out.mkdir(parents=True, exist_ok=True)
        fenice.run(case, *sets, f"max_steps={2 * half}", "save_interval=1000000000", "monitor_interval=10", out_root=out / "whole", dump=out / "whole.npz")
        d = out / "perturbed"
        fenice.run(case, *sets, f"max_steps={half}", f"save_interval={half}", "monitor_interval=10", out_root=d)
        perturb_body_pose(d, index, delta)
        fenice.run(case, *sets, f"max_steps={half}", "save_interval=1000000000", "monitor_interval=10", "resume=true", out_root=d, dump=out / "perturbed.npz")
        differs = not np.array_equal(fenice.read_dump(out / "perturbed.npz")["U"], fenice.read_dump(out / "whole.npz")["U"])
        ok = ok and differs
        print(f"negative control {name:26s} body_pose[{index}] += {delta:g}: {'DIFFERS (the check can fail)' if differs else 'IDENTICAL (the check cannot tell)'}", flush=True)
    return ok


def check(ranks, only=None, per_push=False, part=None):
    """Serial against 2..N ranks: identical final states, loads equal to roundoff (only: the cases whose name starts with it;
    per_push: one rank count per row and the shorter runs of PER_PUSH_SETS; part (k, n): rows k, k + n, ... in groups of three)."""
    write_stl(BLOCK_FILE, cube(0.42) + np.array([0.04, -0.03, 0.02]))
    write_stl(BRICK_FILE, cube(0.42, (1.0, 0.6, 0.8)) + np.array([0.04, -0.03, 0.02]))
    if only and not only.startswith(("resume", "amr_moving", "amr3d_moving")) and not any(name.startswith(only) for name in CHECK_CASES):
        raise SystemExit(f"--only {only}: no case has a name that starts with it")
    ok = True
    for row, (name, (case, sets)) in enumerate(CHECK_CASES.items()):
        if only and not name.startswith(only) or only == "resume":
            continue
        if part and (row // 3) % part[1] != part[0] - 1:
            continue
        if per_push:
            case, sets = per_push_case(name)
        own = sets
        sets = [*sets, "save_interval=1000000000", "monitor_interval=10"]
        out = study.study_dir(STUDY) / "check" / name
        out.mkdir(parents=True, exist_ok=True)
        fenice.run(case, *sets, out_root=out / "serial", dump=out / "serial.npz")
        ref, ref_loads = fenice.read_dump(out / "serial.npz"), loads(out / "serial")
        line = f"{name:12s} serial (Cd {ref_loads[0]:.6f})"
        counts = [PER_PUSH_RANKS.get(name, 2 + row % 3)] if per_push else range(2, ranks + 1)
        for n in counts:
            fenice.run(case, *sets, out_root=out / f"np{n}", mpi=n, dump=out / f"np{n}.npz")
            same = same_state(fenice.read_dump(out / f"np{n}.npz"), ref)
            close = np.allclose(loads(out / f"np{n}"), ref_loads, rtol=1e-10, atol=1e-12)
            ok = ok and same and close
            line += f" | np{n} {'==' if same else 'DIFFERS'}{'' if close else ' (loads differ)'}"
        if per_push and name in PER_PUSH_RESUME_CASES:
            steps = steps_of(own)
            assert steps % 2 == 0, f"{name}: a resumed row needs an even number of steps"
            for a, b in PER_PUSH_RESUME_PAIRS:
                same = resume_pair(case, [s for s in own if key_of(s) != "max_steps"], steps // 2, a, b, out, ref)
                ok = ok and same
                line += f" | {a or 'serial'}->{b} {'==' if same else 'DIFFERS'}"
        print(line, flush=True)
    if not per_push and (not only or only.startswith("amr_moving")):
        ok = amr_motion_check() and ok
    if not per_push and (not only or only.startswith("amr3d_moving")):
        ok = amr3d_motion_check() and ok
    if not per_push and (not only or only == "resume"):
        ok = resume_check() and ok
    print("ALL MATCH (bitwise)" if ok else "MISMATCH")
    return 0 if ok else 1


LOAD_RUNS = {   # cells per diameter: (mesh, extra settings, hot start from)
    20: (["nx=400", "ny=200", "t_end=40"], None),
    40: (["nx=800", "ny=400", "t_end=15"], 20),
}
RE40 = {"mu": 5e-3, "p": 9.8, "D": 0.2, "cx": 1.0, "cy": 1.0, "Lx": 4.0, "Ly": 2.0}


def re40_case():
    """The cylinder case at Re = 40, Mach 0.27 (a case folder in the study directory: the run starts from p_out)."""
    src = (fenice.ROOT / "cases" / "ibm_flow_over_cylinder" / "case.toml").read_text()
    for a, b in [("mu = 2e-3", f"mu = {RE40['mu']}"), ("p_out = 100.0", f"p_out = {RE40['p']}"),
                 ('name = "IBM Flow over Cylinder"', 'name = "Cylinder Re40"')]:
        assert a in src, a
        src = src.replace(a, b)
    d = study.study_dir(STUDY) / "re40_case"
    d.mkdir(exist_ok=True)
    (d / "case.toml").write_text(src)
    return d


def control_volume(U, nx, ny, half):
    """(Cd, Cl) of the cylinder from the steady momentum balance on the box of half-width `half` diameters around it."""
    c = RE40
    D = c["D"]
    box = (c["cx"] - half * D, c["cx"] + half * D, c["cy"] - half * D, c["cy"] + half * D)
    fx, fy = box_force(U, nx, ny, c["Lx"], c["Ly"], c["mu"], box)
    return fx / (0.5 * D), fy / (0.5 * D)


def box_force(U, nx, ny, Lx, Ly, mu, box, dmdt=None):
    """Force on what the box (x0, x1, y0, y1) holds: F = - sum over its faces of (rho u u.n + p n - tau.n) dS (face values = mean of
    the two cells, stresses by central differences) - d/dt of the momentum inside (dmdt: per cell, (n, 2), optional)."""
    dx, dy = Lx / nx, Ly / ny
    rho, u, v, p = (a.reshape(ny, nx) for a in fenice.primitive(U))
    ux, uy = np.gradient(u, dx, dy, axis=(1, 0))
    vx, vy = np.gradient(v, dx, dy, axis=(1, 0))
    div = ux + vy
    Pxx = rho * u * u + p - mu * (2 * ux - 2 / 3 * div)
    Pyy = rho * v * v + p - mu * (2 * vy - 2 / 3 * div)
    Pxy = rho * u * v - mu * (uy + vx)
    i0, i1, j0, j1 = round(box[0] / dx), round(box[1] / dx), round(box[2] / dy), round(box[3] / dy)
    xs = lambda P, i: (0.5 * (P[j0:j1, i - 1] + P[j0:j1, i])).sum() * dy   # x-face between cells i-1 and i
    ys = lambda P, j: (0.5 * (P[j - 1, i0:i1] + P[j, i0:i1])).sum() * dx
    fx = -(xs(Pxx, i1) - xs(Pxx, i0) + ys(Pxy, j1) - ys(Pxy, j0))
    fy = -(xs(Pxy, i1) - xs(Pxy, i0) + ys(Pyy, j1) - ys(Pyy, j0))
    if dmdt is not None:
        fx -= dmdt[:, 0].reshape(ny, nx)[j0:j1, i0:i1].sum() * dx * dy
        fy -= dmdt[:, 1].reshape(ny, nx)[j0:j1, i0:i1].sum() * dx * dy
    return fx, fy


def airfoil_unsteady(args):
    """The airfoil (Re = 1000, chord 1, quarter chord at (3, 3)) at step 1250: monitor loads against the unsteady box balance."""
    nx, ny, step = 360, 180, 1250
    sets = [f"nx={nx}", f"ny={ny}", "save_interval=1000000000"]
    runs = {k: study.run_cached(STUDY, f"airfoil_{k}", "IBM Airfoil", *sets, f"max_steps={k}", f"monitor_interval={step}",
                                mpi=args.mpi, force=args.force) for k in (step - 1, step, step + 1)}
    # the solid cells (held at rest at the reference state by the first step): their states are imposed, not part of the balance
    mask_run = study.run_cached(STUDY, "airfoil_mask", "IBM Airfoil", f"nx={nx}", f"ny={ny}", "max_steps=1",
                                "save_interval=1000000000", force=args.force)
    fluid = fenice.read_dump(Path(mask_run) / "final.npz")["U"][:, 1] != 0.0
    a, b, c = (fenice.read_dump(Path(runs[k]) / "final.npz") for k in (step - 1, step, step + 1))
    dmdt = (c["U"][:, 1:3] - a["U"][:, 1:3]) / (float(c["t"]) - float(a["t"])) * fluid[:, None]
    d = fenice.read_monitor(study.case_output(runs[step]))
    cv = [box_force(b["U"], nx, ny, 12.0, 6.0, 1e-3, box, dmdt) for box in
          ((2.3, 4.3, 2.4, 3.6), (2.0, 4.8, 2.2, 3.8), (1.7, 5.3, 2.0, 4.0))]
    print(f"airfoil Re = 1000, t = {float(b['t']):.2f}: monitor Cd {d['Cd'][-1]:.4f} Cl {d['Cl'][-1]:.4f}; control volume "
          + " / ".join(f"Cd {fx / 0.5:.4f} Cl {fy / 0.5:.4f}" for fx, fy in cv) + " (three boxes)")


def loads_study(args):
    case = re40_case()
    for cpd, (sets, src) in LOAD_RUNS.items():
        sets = [*sets, "monitor_interval=200", "save_interval=1000000000"]
        if src:
            restart = next((study.study_dir(STUDY) / f"re40_{src}").glob("*/*_restart.npz"))
            sets += ["use_hot_start=true", f"hot_start_file={restart}"]
        run = study.run_cached(STUDY, f"re40_{cpd}", str(case), *sets, mpi=args.mpi, force=args.force)
        d = fenice.read_monitor(study.case_output(run))
        late = d["t"] >= d["t"][-1] - 5.0
        drift = (d["Cd"][late].max() - d["Cd"][late].min()) / d["Cd"][-1]
        nx = int(next(x for x in sets if x.startswith("nx=")).split("=")[1])
        U = fenice.read_dump(Path(run) / "final.npz")["U"]
        cv = [control_volume(U, nx, nx // 2, h) for h in (1.5, 2.5, 3.5)]
        print(f"{cpd} cells per diameter, t = {d['t'][-1]:.1f}: monitor Cd {d['Cd'][-1]:.4f} Cl {d['Cl'][-1]:+.1e} "
              f"(Cd varies by {drift:.1e} over the last 5 time units); control volume Cd "
              + " / ".join(f"{a:.4f}" for a, _ in cv) + " (boxes of 3, 5, 7 diameters)")
    airfoil_unsteady(args)
    return 0


def main():
    ap = study.parser(__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="MPI (2..N ranks) against serial, bit for bit")
    ap.add_argument("--ranks", type=int, default=7, help="with --check: the largest number of ranks (default 7)")
    ap.add_argument("--only", help="with --check: only the cases whose name starts with this")
    ap.add_argument("--per-push", action="store_true", help="with --check: the shorter check CI runs on every push (one rank count per row, "
                    "one resume per family, shorter runs, no adaptive-vs-uniform bands); --ranks is ignored")
    ap.add_argument("--part", metavar="K/N", help="with --check: part K of N of the rows")
    ap.add_argument("--negative-control", action="store_true", help="a resume without the body pose in the checkpoint must differ from the whole run")
    ap.add_argument("--loads", action="store_true", help="cylinder Re = 40: monitor loads against a control volume")
    args = ap.parse_args()
    if args.negative_control:
        raise SystemExit(0 if resume_negative_control(args.per_push) else 1)
    if not (args.check or args.loads):
        ap.error("choose --check, --loads or --negative-control")
    part = tuple(map(int, args.part.split("/"))) if args.part else None
    if part and not 1 <= part[0] <= part[1]:
        ap.error("--part K/N needs 1 <= K <= N")
    raise SystemExit(check(args.ranks, args.only, args.per_push, part) if args.check else loads_study(args))


if __name__ == "__main__":
    main()
