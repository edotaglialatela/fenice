---
title: Airfoil - IBM section from a coordinate file or the NACA formulas
nav: Airfoil (IBM, Re = 1000)
section: Test cases
order: 45
group: Bodies in the flow
thumb: img/airfoil_loads.png
summary: A NACA 0012 at Re = 1000 traced by the immersed wall, on a uniform or adaptive mesh.
---

> **Run it** (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)):
>
> * `build\release\fenice.exe --case "IBM Airfoil"`
> * `build\release\fenice.exe --case "IBM Airfoil AMR"`

Low-Reynolds-number flow past an airfoil, with the section traced by the
[immersed boundary]({{root}}ibm/wall.html). The default is a
NACA 0012 at 10° incidence, $\mathrm{Re} = \rho\,u_{\rm in}\,c/\mu = 1000$ and Ma = 0.2, in
a $12c \times 6c$ box with the quarter chord at $(3c, 3c)$: a velocity inlet on the left, the
[non-reflecting outlet]({{root}}modules/Boundaries.html#non-reflecting-outlet) on the right,
slip walls three chords above and below.

```powershell
build\release\fenice.exe --case "IBM Airfoil"                       # uses MPI (16 ranks) by default
build\release\fenice.exe --case "IBM Airfoil" --set "ibm_shape=NACA 4412" --set ibm_aoa=5
python cases\validation\benchmarks\ibm_loads.py airfoil                        # loads figure + mean coefficients
```

## Three-dimensional LES comparison

The separate `LES NACA 0012` case uses a closed trailing edge, $5^\circ$ incidence,
$Re_c=100000$ and a periodic span $L_z/c=0.1$. The reference is
[Ferrer et al. (2020), section 3 and table 1](https://doi.org/10.1007/978-3-030-39647-3_38).
Their compressible, fourth-degree implicit LES gives mean $C_L=0.575$ and
$C_D=0.025$ after three-dimensional flow develops. Fenice uses explicit
Smagorinsky transport and the [immersed wall]({{root}}modules/Physics.html#equilibrium-wall-model).
Mach 0.2, rectangular domain, slip sides and the initial perturbation are
choices for this comparison. The initial cross-stream velocity has a single
periodic mode upstream of the leading edge. There is no sustained trip.

From the checkout with the local Python package on the import path:

```powershell
$env:PYTHONPATH="$PWD/python"
python cases/validation/benchmarks/les_naca0012.py
python cases/validation/benchmarks/les_naca0012.py --full --budget 60
```

Each command compares equilibrium shear with the molecular no-slip fit
(`ibm_wall_model = "resolved"`). The setting names the treatment only.
Resolving the viscous sublayer requires a separate grid study.

| Setting | Domain in chords | Grid | Time interval for means, $t U_\infty/c$ |
| --- | --- | --- | --- |
| Pilot | 5 × 3 × 0.1 | 120 × 72 × 3 | 3 to 6 |
| `--full` | 8 × 6 × 0.1 | 640 × 480 × 8 | 15 to 30 |

The time budget is in minutes and checked at chunk boundaries. Repeat the
command to continue from checkpoints. The larger run writes about 197 MB
per snapshot every 2000 steps. Allow roughly 20 GB for both runs at the initial
time step, more if the time step falls.
Under `results/validation/les_naca0012/`, the comparison plot and JSON file
give time-weighted force coefficients, errors against the reference and the
two half-window means. The `--full` files have the prefix `full_`.
Coefficients use the free-stream dynamic pressure times $cL_z$.
Each run writes `diagnostics.csv` with the wall fallback count, matching
$y^+$ and velocity variation across the span. For the latter, subtract
the spanwise mean velocity at each point, then take the RMS magnitude over
the wake from 0.8 to 1.8 chords downstream of the quarter chord and within
0.35 chords of its height. An outer-boundary density departure above 8%
in any saved frame stops the comparison as a check for contamination.

The pilot has fewer than three cells across the maximum thickness and
only three spanwise layers. It checks the setup and is not a physical result.
Before drawing physical conclusions check mesh and domain sensitivity,
sustained three-dimensional motion and stationarity of the force histories.

## Loads

With IBM on, every `monitor_interval` steps the monitor records $F_x$, $F_y$ and the
coefficients $C_d$, $C_l$ and $C_m$ (about the quarter chord, nose-up positive), on the chord
and $q = \tfrac12\rho_{\rm in}u_{\rm in}^2$. They are computed inside the solver from the
momentum flux into the body, so they include pressure and friction; see
[Loads on the body]({{root}}ibm/wall.html#loads-on-the-body).

## Default parameters

{{defaults:IBM Airfoil}}

## Results

<figure>
<img src="{{root}}img/airfoil_loads.png" style="width:100%">
<figcaption>NACA 0012 at 10°, Re = 1000, 720 × 360 cells. Top: vorticity at t = 20, with the
shear layers rolling up into a vortex street. Bottom: lift, drag and moment coefficients;
over t ≥ 10 (shaded) C<sub>l</sub> = 0.38 (between 0.26 and 0.51), C<sub>d</sub> = 0.17 and
C<sub>m</sub> ≈ 0 about the quarter chord, as thin-airfoil theory predicts. The dominant lift
frequency is f c/U ≈ 1.21.</figcaption>
</figure>

## Adaptive mesh refinement

The case `IBM Airfoil AMR` is the same flow on a 192×96 base mesh with
[AMR]({{root}}modules/AMR.html): two refinement levels, the airfoil kept at the
finest level (the resolution of a 768×384 mesh, chord = 64 cells) and the wake followed by the
indicator: the default `amr_indicator = "density+velocity"` tests the speed as well as the
density, because at Ma = 0.2 the density hardly varies in the wake (the density alone would
leave it coarse).

```powershell
build\release\fenice.exe --case "IBM Airfoil AMR"        # OpenMP threads; writes Cl, Cd, Cm like the uniform case
python cases\validation\amr\airfoil_amr.py --docs                  # AMR against uniform 192x96 and 768x384
```

**The large airfoil.** The scaling and memory tables of the [AMR]({{root}}modules/AMR.html) and [performance]({{root}}guide/performance.html) pages use the same case on a
720×360 or 1440×720 base mesh (two levels: a finest mesh of 2880×1440 or 5760×2880, 1.06 M leaves for the larger one), 50 steps, no output. Mesh and length are ordinary overrides:

```powershell
build\release\fenice.exe --case "IBM Airfoil AMR" --set nx=1440 --set ny=720 --set max_steps=50 --set save_interval=1000000000 --threads 16
mpiexec -n 16 build\release\fenice.exe --case "IBM Airfoil AMR" --set nx=1440 --set ny=720 --set max_steps=50 --set save_interval=1000000000
$env:FENICE_PROFILE = "1"                                           # also prints the amr: and fetch: sections of the remesh
python cases\validation\amr\amr_memory.py --only airfoil_1440 --ranks 1 2 4 8 16   # memory and time per rank (the table of the AMR page)
```

Add `--set reconstruction=weno5 --set "time_scheme=SSP Runge-Kutta 3"` for the WENO5-Z runs. More ranks than physical cores gain little (see the performance guide).

<figure style="margin:1em 0;">
<img src="{{root}}img/airfoil_amr.svg" style="width:100%">
<figcaption>NACA 0012 at 10°, Re = 1000, up to $t = 6$ (<code>cases/validation/amr/airfoil_amr.py</code>).
(a) Vorticity with the outlines of the refined regions of the AMR run (dashed: level 1, solid: level 2), which follow the airfoil and the wake. Bottom: drag and lift of the AMR run and of
uniform 192×96, 384×192 and 768×384 meshes. Bottom right: work and precision, the wall time of each run (on the workstation) against its
rms load error with respect to the 768×384 run (circles $C_l$, squares $C_d$).</figcaption>
</figure>

| run | cells | wall time | rms error of $C_d$ | rms error of $C_l$ |
|---|---:|---:|---:|---:|
| uniform 192×96 | 18 432 | 0.7 s | 0.043 | 0.29 |
| uniform 384×192 | 73 728 | 3.5 s | 0.026 | 0.20 |
| uniform 768×384 | 294 912 | 16.3 s | (reference) | (reference) |
| AMR, 192×96 + 2 levels | 23 304 | 8.7 s | 0.010 | 0.048 |

The errors are rms differences of $C_d(t)$ and $C_l(t)$ from the 768×384 run over
$1 \le t \le 6$ (this is the impulsive start of the flow, not a statistically steady state).
The comparison that matters is the time to a given error. AMR reaches the loads of the fine mesh (8 % of its cells)
in 8.7 s against 16.3 s, and its lift error is four times smaller than that of the uniform 384×192 run, which takes 3.5 s
(lift error 0.048 against 0.20). The cheap uniform 192×96 run takes 0.7 s, but its lift error
is about 6× larger: "AMR is slower than the coarse mesh" compares two runs of different accuracy. The wall times
are one run each on the workstation with the solver's default thread count; for the same finest mesh on 1 to 16 threads see the
[AMR]({{root}}modules/AMR.html#against-the-uniform-solver-on-the-same-finest-mesh) page.

Caveats. The window is an impulsive start, not a statistically steady flow, so these figures are not a converged
work-precision study. With more cores the advantage shrinks slightly because AMR parallelises worse than the uniform
solver (see [AMR]({{root}}modules/AMR.html)), but the cell reduction is much larger than that efficiency gap.

## Using your own airfoil

1. Copy the case: `fenice --new-case "My Airfoil" --from "IBM Airfoil"`.
2. Put the coordinate file in its folder, `cases/my_airfoil/`, for example a `.dat` from
   the [UIUC airfoil database](https://m-selig.ae.illinois.edu/ads/coord_database.html).
   Both of its formats are read: Selig (one loop from the trailing edge over the upper
   surface and back along the lower) and Lednicer (point counts, then the upper and lower
   surfaces from the leading edge).
3. In `cases/my_airfoil/case.toml` set `ibm_shape = "Airfoil"` and `ibm_file = "my_airfoil.dat"`,
   and adjust `ibm_chord`, `ibm_aoa` (degrees, nose up) and the quarter-chord position
   `ibm_cx`, `ibm_cy`.

The coordinates are normalised to unit chord, so the file's scale does not matter.
`reynolds` sets the viscosity from the chord, so changing the chord or the airfoil keeps
the Reynolds number. NACA 4-digit sections need no file: `ibm_shape = "NACA 2412"`.

The airfoil case is a two-dimensional laminar calculation. The [LES closure]({{root}}modules/Physics.html#compressible-les)
requires a uniform three-dimensional mesh and the Smagorinsky model for immersed bodies. At high Reynolds numbers,
this case cannot resolve or model turbulent boundary layers. The thin trailing edge is only a few
cells thick, so it needs a fine grid: the default resolves the chord with 60
cells.
