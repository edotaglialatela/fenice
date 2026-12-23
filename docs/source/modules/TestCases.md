---
title: All test cases
nav: All test cases
section: Test cases
order: 0
---

> **In short.** The registry of the cases shipped in `cases/`: which benchmark validates what, and where its page is.

Every test case is a case file, `cases/<folder>/case.toml`, read at start-up (see
[Writing a test case]({{root}}guide/writing-cases.html)). `test_registry()` loads all of
them, sorted by their `[case] order`. `get_test_case()` finds a case by name, by folder
name, or by path. The benchmarks shipped with Fenice are such files. Their
defaults override the baseline defaults, and anything set in a config file or with `--set`
overrides those (see [Parameters]({{root}}guide/parameters.html)).

| Case (`--case`) | Validates | Page |
|---|---|---|
| `Sod Shock Tube` | Riemann solvers, limiters, MPI, AMR | [Sod]({{root}}cases/sod.html) |
| `Poiseuille Flow` | Viscous fluxes, inlet / outlet BCs | [Poiseuille]({{root}}cases/poiseuille.html) |
| `Lid Driven Cavity` | 2-D Navier-Stokes at Re = 400 (Ghia 1982) | [Cavity]({{root}}cases/cavity.html) |
| `IBM Flow over Cylinder` | IBM, vortex shedding at Re = 100, hot start | [Cylinder, subsonic]({{root}}cases/cylinder.html) |
| `IBM Cylinder Low Blockage AMR` | Re = 100 in a box with 1.7 % blockage: AMR, Strouhal number | [Cylinder, subsonic]({{root}}cases/cylinder.html#re-100-in-a-large-box-amr) |
| `Shu-Osher Test` | Shock / entropy-wave interaction, MUSCL accuracy | [Shu-Osher]({{root}}cases/shu-osher.html) |
| `IBM Supersonic Flow over Cylinder` | IBM wall at Mach 2, bow shock | [Cylinder, supersonic]({{root}}cases/cylinder-supersonic.html) |
| `Woodward-Colella Blast Waves` | Strong shocks between walls, conservation, self-convergence | [Blast waves]({{root}}cases/blast-waves.html) |
| `Noh Implosion` | Cold radial inflow, exact shock, wall heating | [Noh and Sedov]({{root}}cases/implosions.html) |
| `Kelvin-Helmholtz` | Smooth shear layer, linear growth rate | [Kelvin-Helmholtz]({{root}}cases/kelvin-helmholtz.html) |
| `Taylor-Green Vortex` | Viscous decay vs exact solution, periodic BCs | [Taylor-Green]({{root}}cases/taylor-green.html) |
| `Isentropic Vortex` | 2nd-order accuracy on smooth advection, periodic BCs | [Isentropic vortex]({{root}}cases/isentropic-vortex.html) |
| `IBM Sphere` | 3-D sphere in a channel, Re = 100, octree AMR | [Sphere]({{root}}cases/sphere.html) |
| `IBM Blast Waves on the Logo` | five blast waves round a custom polygon (the logo of the Università degli Studi della Campania "Luigi Vanvitelli"), inviscid, WENO5-Z | [University logo]({{root}}cases/ibm-blast-logo.html) |
| `Taylor-Green Vortex 3D` | 3-D solver: vortex stretching, transition, dissipation peak (Re = 1600) | [Taylor-Green 3-D]({{root}}cases/taylor-green-3d.html) |
| `LES Taylor-Green Vortex 3D` | Subgrid dissipation during transition at Re = 1600 | [Compressible LES]({{root}}modules/Physics.html#compressible-les) |
| `LES Compressible HIT` | Decay in a periodic cube at initial turbulent Mach 0.6 | [Compressible HIT]({{root}}cases/compressible-hit.html) |
| `IBM Airfoil`, `IBM Airfoil AMR` | NACA 0012 at 10° incidence, Re = 1000: IBM, non-reflecting outlet, lift and drag | [Airfoil]({{root}}cases/airfoil.html) |
| `Manufactured Solution`, `... Euler`, `... 3D`, `... Walls`, `... Outflow`, `... Unsteady Euler`, `... Box` | Code verification: source terms, observed orders of accuracy, wall and outflow boundary conditions (generated cases) | [Manufactured solutions]({{root}}cases/manufactured-solution.html) |

The registry also holds the six `Example ...` cases, made to be run and copied rather than to validate something: they have their own page, [Examples]({{root}}guide/examples.html).

The 2-D cases also run on a 3-D mesh (`--set nz=...`). Their initial field is then
extruded unchanged along z. With periodic (default) front/back sides, every z-layer
reproduces the 2-D solution, which `fenice_tests` checks.

`fenice --list-cases` prints the registry, and
`fenice --case NAME --print-case-defaults` prints a case's own parameters. `get_test_case("template:NAME")` loads a starter template
(`template_names()` lists them); templates are not in the registry. The tables on
the case pages are generated from that output.

A few analytic initial fields stay in C++ as **profiles** (`find_profile`), which a case
file selects with `[initial] profile = "NAME"`: `taylor_green`, `isentropic_vortex`,
`taylor_green_3d` and `compressible_hit`. Everything else (uniform states, regions, analytic expressions) is
written in the case file.

**Adding a case.** Copy an existing one or a starter template (`cases/templates/`, `--from template:NAME`),
`fenice --new-case NAME --from CASE`, then edit `cases/<name>/case.toml` and check it with `--check-case`. No C++ or rebuild is needed, and the case appears in `--list-cases`
and in the GUI. A new initial field that cannot be written as regions and expressions can
be added as a profile in `cpp/src/TestCases.cpp`.

---

*Declarations: [`fv/TestCases.hpp`]({{root}}api/TestCases.html).*
