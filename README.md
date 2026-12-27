# Fenice

[![CI](https://github.com/edotaglialatela/fenice/actions/workflows/ci.yml/badge.svg)](https://github.com/edotaglialatela/fenice/actions/workflows/ci.yml)

**Fenice** (Italian for *phoenix*) is a compressible finite-volume solver for the Euler
and Navier-Stokes equations on Cartesian grids and on unstructured mesh files, in 2-D and 3-D. It is written
in C++17 with OpenMP threading and MPI domain decomposition, and comes with a PyQt6 workbench,
validation scripts and full documentation.

<p align="center">
  <img src="docs/img/airfoil_pitch_vorticity.gif" width="92%"
       alt="Vorticity of a NACA 0012 at Re = 1000 pitched nose-up from 0 to 15 degrees: the leading-edge vortex and the vortex street">
</p>
<p align="center">
  <img src="docs/img/taylor_green_3d_q.webp" height="280"
       alt="Q-criterion isosurfaces of the 3-D Taylor-Green vortex breaking down into turbulence">
  &nbsp;
  <img src="docs/img/supersonic_cylinder_schlieren.gif" height="280"
       alt="Numerical schlieren of Mach 2 flow over a cylinder, showing the bow shock">
</p>
<p align="center">
  <em>Top: a NACA 0012 at Re = 1000 pitched nose-up from 0 to 15° by the moving immersed boundary, on an adaptive mesh with three
  refinement levels (vorticity: the leading-edge vortex, then the vortex street at 15°). Bottom left: the 3-D Taylor-Green vortex
  breaking down (isosurfaces of the Q-criterion). Bottom right: Mach 2 flow over a cylinder forming its
  bow shock (numerical schlieren, 1600 × 2400 cells over an 8 × 12 box, so that the bow shock leaves the domain without reflecting;
  immersed boundary method).</em>
</p>

## Features

- **Numerics:** HLLC and Low-Mach HLLC (Thornber) Riemann solvers; first order, 2nd-order MUSCL
  (Minmod, Van Leer, MC, Koren, Superbee) or WENO5-Z reconstruction (optionally with a fourth-order face flux, on uniform and adaptive meshes,
  without immersed bodies), with `boundary_order = 2` for second-order walls and outflows;
  Explicit Euler, SSP-RK2 (the default with MUSCL) and SSP-RK3.
- **Physics:** ideal and stiffened-gas equations of state, Navier-Stokes viscous and heat fluxes, body forces, source terms, and an
  immersed boundary method (cylinder, sphere, or an airfoil from the NACA 4-digit formulas or a coordinate file, or any closed polygon, a concave one included; a sharp cut-cell
  wall that conserves mass and energy to roundoff) with lift / drag / moment monitoring. Slip and no-slip walls, moving walls, velocity and mass-flow
  inlets, pressure outlets, transmissive and periodic boundaries.
- **Compressible LES** runs on 3-D ideal-gas meshes. Smagorinsky supports adaptive meshes and immersed bodies with resolved shear or an adiabatic equilibrium wall model. The dynamic mixed model is experimental, for research on subgrid models: uniform, triply periodic boxes without bodies. The periodic cases cover
  Taylor-Green transition and decaying homogeneous isotropic turbulence.
- **Moving bodies:** the immersed wall can translate and rotate on a prescribed schedule (a rotation that rests, turns and holds) or be driven
  by the flow (mass, spring, damper, gravity), on uniform and adaptive meshes and in MPI runs: cylinders and airfoils in 2-D, spheres in 3-D
  (translation and spin). MPI runs reproduce the serial run bit for bit.
- **Adaptive meshes in 2-D and 3-D:** cell-based AMR, a quadtree in 2-D and an octree in 3-D (`use_amr`, one engine for both), with
  subcycling, conservative flux replacement, 2:1 balance, immersed bodies (also moving ones), bitwise restart and distributed MPI runs. On a 3-D sphere
  the octree takes 0.1-0.2 of the time of a uniform run at the same finest resolution, with the drag within 1 %.
- **Uniform meshes:** 2-D (`nz = 1`) or 3-D (`nz > 1`) Cartesian grids.
- **Unstructured meshes:** a `.msh` file (MSH 4.1, linear elements: triangles and quadrangles; tetrahedra, hexahedra, prisms and
  pyramids) with a boundary condition per named group, for Euler and laminar Navier-Stokes, first order or MUSCL, on any number
  of threads and MPI ranks.
- **Parallelism:** OpenMP everywhere, plus MPI (the cells distributed over the ranks along a
  Morton curve). Results match the serial run bit for bit for any number of threads or ranks.
- **Graphical interface:** a PyQt6 workbench where Geometry, Solver, Monitor, Postprocessing and Analysis Tools modules connect on a
  canvas. One Geometry can feed several Solvers. The workbench provides live monitors, result viewing, general-purpose field,
  signal, modal and sensitivity analysis, and saveable session state; new cases appear automatically from the solver.
- **I/O:** VTK output for ParaView, `.npz` checkpoints with restart, and hot start that maps a solution onto a different resolution.
- **Verification:** unit tests, 76 stored reference states, manufactured-solution and exact-solution studies, grid-convergence indices
  and benchmark comparisons (see Testing).

## Build

The solver is built with CMake. OpenMP and MPI are optional: if either is missing, CMake
prints a warning and builds without it (single-threaded, or serial only).

### Windows

Requirements: Visual Studio 2022 or newer with the *Desktop development with C++*
workload (it provides MSVC, CMake and Ninja). For MPI, also install the MS-MPI runtime and
SDK: `winget install Microsoft.msmpi Microsoft.msmpisdk`.

```powershell
.\cpp\build.ps1 -Test        # Release build + unit tests -> build\release\fenice.exe
.\cpp\build.ps1 -NoMpi       # OpenMP only
.\cpp\package.ps1            # one zip with the solver and the workbench, for a PC without a compiler, Python or MPI
```

### Linux

Requirements (Debian / Ubuntu shown): a C++17 compiler, CMake ≥ 3.25, Ninja and, for MPI,
Open MPI or MPICH.

```bash
sudo apt install build-essential cmake ninja-build libopenmpi-dev openmpi-bin
cmake --preset release
cmake --build --preset release
./build/release/fenice_tests     # unit tests
```

### macOS

Apple's clang has no built-in OpenMP; CMake picks up Homebrew's `libomp` automatically:

```bash
xcode-select --install
brew install cmake ninja libomp open-mpi
cmake --preset release
cmake --build --preset release
./build/release/fenice_tests     # unit tests
```

Add `-DFV_USE_MPI=OFF` or `-DFV_USE_OPENMP=OFF` to the configure line to leave either out.
Every build goes to `build/release/` (or `build/debug/` with the `debug` preset).

The Python tools (GUI, validation, docs, regression) share a small package in `python/`;
`python prerequisites.py` installs it together with their dependencies.

### IDEs (CLion, VS Code, Visual Studio)

The repository root is a CMake project with two presets (`CMakePresets.json`), the same on
every OS: `release` (into `build/release/`) and `debug` (into `build/debug/`). `build.ps1`
uses `release`. On Windows run the presets from a Visual Studio developer prompt, or pick the
Visual Studio toolchain in the IDE. In CLion the presets appear as CMake profiles.

## Run

Every run is a test case plus optional parameter overrides (`--set key=value`, or a `--config` file):

```bash
build/release/fenice --list-cases                       # fenice.exe on Windows
build/release/fenice --case "Sod Shock Tube"
build/release/fenice --case "Taylor-Green Vortex 3D" --set monitor_interval=10 --threads 8
build/release/fenice --case "IBM Airfoil Pitch" --threads 8   # the pitching airfoil of the top figure
mpiexec -n 8 build/release/fenice --case "IBM Supersonic Flow over Cylinder"
```

Output goes to `results/<case>/`: `.vtr` snapshots plus a `.pvd` time series (open it in ParaView), a restart checkpoint and a
run record (the resolved run as a case, with the solver's commit). Ctrl+C stops a run cleanly and saves it; a run that diverges, or
ends with a density or pressure that is not positive, exits with an error. The options, MPI launching and the output files are on the *Getting started* page of the documentation.

## GUI

<p align="center">
  <img src="docs/img/gui_workbench.png" width="95%" alt="Fenice's workbench during a run of the adaptive airfoil case: the linked modules with the solver's progress, and the monitor's plots">
</p>

The PyQt6 **workbench** is a graph workspace. Add modules from the palette and connect matching ports: one Geometry can feed several
Solver runs, and a Solver can connect to monitoring, result viewing and analysis. The Geometry node sets the domain, the mesh, the immersed
body and its motion (prescribed, or driven by the flow through a mass, springs and dampers). Case names and defaults come from the solver
itself, so new cases appear automatically. Build the solver, then:

```bash
python prerequisites.py      # one-time: PyQt6, numpy, matplotlib, sympy, scipy, markdown2, pillow
python gui/workbench.py      # the workbench; python gui/run.py is the original single-window setup dialog
```

Pick a case on the empty canvas and press **Build workflow** for a complete, linked workflow; *F5* runs it and *Ctrl+K* finds any action,
case or setting. Use **Save** and **Open...** to keep the graph, node positions, setup, monitor layout, result folders and analysis
selections in a `.fenice.json` file. Opening it rebuilds the workbench with solver processes idle; it does not resume an in-progress run.

The separate **Analysis Tools** module is general-purpose, not tied to the cylinder example. It includes field statistics and line
profiles, monitor statistics and spectra, snapshot POD / DMD and monitor time-delay DMD, plus Sobol sensitivity indices and
input-response plots. The modules, analysis controls and worked examples are described on the
[*GUI* page of the documentation](https://edotaglialatela.github.io/fenice/guide/gui.html).

## Test cases

Every test case is a folder under [`cases/`](cases/) holding one `case.toml`. That file
sets the mesh, physics, numerics, boundary conditions, run control and initial
conditions, so adding a case needs no C++ and no recompilation. The shipped cases:

| Case | Validates |
|---|---|
| Sod Shock Tube | Riemann solvers, limiters, MPI, AMR |
| Poiseuille Flow | Viscous fluxes, inlet / outlet BCs |
| Lid Driven Cavity | 2-D Navier-Stokes at Re = 400 vs Ghia et al. (1982) |
| IBM Flow over Cylinder | IBM, vortex shedding at Re = 100, hot start |
| IBM Cylinder Low Blockage AMR | Re = 100 in a 1.7 % blockage box with AMR: St = 0.166 |
| IBM Sphere | 3-D sphere in a channel, Re = 100, octree AMR with the cut-cell wall |
| IBM Airfoil | NACA 4-digit or any coordinate file, Re = 1000, lift / drag / moment |
| IBM Airfoil AMR | the same airfoil on an adaptive mesh |
| IBM Blast Waves on the Logo | five blast waves diffracting round a custom polygon (the "V:" logo of the Università degli Studi della Campania "Luigi Vanvitelli"), inviscid, WENO5-Z, animation in the docs |
| IBM Airfoil Pitch | NACA 0012 at Re = 1000 pitched nose-up from 0 to 15° (moving wall, AMR): after the hold the loads agree with the static airfoil's (0.2 %) |
| Shu-Osher Test | Shock / entropy-wave interaction |
| IBM Supersonic Flow over Cylinder | IBM at Mach 2, bow shock (also with the cylinder moving up and down on a spring) |
| Woodward-Colella Blast Waves | interacting strong shocks |
| Noh Implosion | implosion and Sedov-Taylor blast |
| Kelvin-Helmholtz | shear-layer instability |
| Taylor-Green Vortex | Viscous decay vs the exact solution |
| Isentropic Vortex | 2nd-order accuracy on smooth advection |
| Taylor-Green Vortex 3D | 3-D transition to turbulence at Re = 1600 |
| LES Taylor-Green Vortex 3D | Smagorinsky LES through transition and decay |
| LES Compressible HIT | LES of decaying compressible turbulence against filtered DNS |
| LES Turbulent Channel | LES with a wall model of a turbulent channel against DNS |
| Unstructured wedge Mach 2 | Oblique shock angle on a mesh file |
| Unstructured cylinder Mach 3 | Bow shock ahead of a cylinder on a mesh file |
| Converging-Diverging Nozzle | A nozzle on a file mesh against the quasi-1-D solution and the method of characteristics |
| Manufactured Solution (and its Euler, 3D, Walls, Outflow, Unsteady, Unsteady Euler and Box variants) | Code verification by manufactured solutions: source terms, observed orders |

<p align="center">
  <img src="docs/img/taylor_green_3d_vorticity_weno5.svg" width="90%"
       alt="Vorticity magnitude of the 3-D Taylor-Green vortex at four times (WENO5-Z, 192^3)">
</p>

Adaptive mesh refinement is judged by the time to a given error, not by the cost per step. On the
airfoil, AMR on a 192×96 base mesh with two levels reaches the loads of the 768×384 uniform mesh (8 % of its
cells) in 13.6 s against 200 s on the workstation, and it beats the uniform 384×192 mesh in both time and error
(one run each, an impulsive start rather than a steady flow; see the
[airfoil page](docs/source/cases/airfoil.md)).

On the pitching airfoil the refined region turns with the body and trails the leading-edge vortex: 2 % of the cells of the
uniform mesh at the finest resolution (leaves coloured by refinement level, the lines are the leaf edges).

<p align="center">
  <img src="docs/img/airfoil_pitch_mesh.gif" width="60%"
       alt="The leaves of the adaptive mesh around the pitching NACA 0012, coloured by refinement level">
</p>

### Adding a test case

Copy an existing case, edit it, run it:

```bash
./build/release/fenice --new-case "Shock Hot Spot" --from "Sod Shock Tube"   # -> cases/shock_hot_spot/case.toml
./build/release/fenice --case "Shock Hot Spot" --check-case   # flags keys without effect and likely mistakes
./build/release/fenice --case "Shock Hot Spot"
```

`--list-templates` names the starter templates (`--from template:channel`).

Initial conditions are a background state plus geometric regions (box, half-space, sphere, cylinder), and any value can be an
expression of `x`, `y`, `z` and the run parameters. Mistakes are caught when the file loads, with the line and a suggestion. The format
and a worked example are on the *Writing a test case* page of the documentation.

## Testing

```bash
build/release/fenice_tests                   # unit tests (fenice_tests.exe on Windows)
python cpp/tests/regression.py --mpi 4   # compare against the stored reference states
```

`cpp/tests/reference/` holds the final states of 76 reference configurations; every change to the code must reproduce them (serial and on MPI
ranks). The Python tools run the solver of the checkout they are started from (`FENICE_EXE` overrides it); `regression.py` prints which one.

> **Tested platforms:** Windows 11 (MSVC 19.50, MS-MPI 10.1), Ubuntu 26.04 (GCC 15.2,
> Open MPI 5.0) and macOS 27 on Apple M4 (Apple clang 21.0, Homebrew libomp, Open MPI
> 5.0.9). On all three, every unit test passes and the regression suite reproduces the
> reference states bit for bit, serial and on 4 MPI ranks. GitHub Actions repeats this on
> every push on Linux x64 and ARM64, macOS and Windows (`.github/workflows/ci.yml`), together with
> the MPI-equals-serial checks of AMR and the immersed wall on 2-4 ranks (short runs, each case on one
> rank count); the full runs on every rank count up to 7 run weekly (`.github/workflows/benchmarks.yml`).

The physical validation is one script per study in `cases/validation/`, grouped by what it
establishes: `verification/` (exact solutions, orders of accuracy), `benchmarks/` (literature
and reference data), `amr/` and `features/`. `python cases/validation/run_all.py` runs the quick
ones and writes the figures to `results/validation/`.

## Documentation

The documentation is online at **<https://edotaglialatela.github.io/fenice/>**, rebuilt on
every push to `main`. It covers the governing equations, every module, all parameters, and
a validation page per test case. To build it locally from `docs/source/`:
`python docs/build.py --open` (writes `docs/site/`).

## License

[MIT](LICENSE) © 2026 Felice Edoardo Taglialatela

Exception: the four reference tables `cases/validation/benchmarks/les_channel_dns_*.csv`, derived from the Johns Hopkins channel DNS in its BLASTNet copy, are
CC BY-NC-SA 4.0 with attribution ([notice](cases/validation/benchmarks/les_channel_dns_LICENSE.md)).
