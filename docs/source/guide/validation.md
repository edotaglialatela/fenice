---
title: Validation
nav: Validation
section: Verification
order: 20
---

Whether the solver is *right*, as opposed to unchanged: the studies in `cases/validation/`. How the code is tested for regressions (unit
tests, reference states, CI) is on the [Testing]({{root}}guide/testing.html) page.

## Running the studies

The vocabulary follows Roache (2009). *Verification* asks whether the equations are solved
correctly: exact solutions, order of accuracy, and the grid convergence of a result. *Validation*
asks whether the right equations are solved: comparison with reference data. The studies are
grouped the same way, one folder per group, so that the folder says what a study can establish.

Each script is one study: it runs the solver into `results/validation/<study>/`, compares
the result with an analytical or reference solution, prints the errors and saves its figures
there. Runs that already finished are reused, so a second call only redraws the figures
(`--force` re-runs them). Every script takes `--docs`, which also copies the figures into
`docs/img/`: the figures on the [test-case pages]({{root}}modules/TestCases.html) are made
this way. The numerics shared by the studies (error norms, observed order, convergence fits)
and the helpers that run and cache the solver are in the `fenice` Python package
(`python/fenice/`).

```powershell
# the quick studies of every group (minutes)
python cases\validation\run_all.py
# every study, refresh docs/img (long MPI runs)
python cases\validation\run_all.py --all --docs
# one group
python cases\validation\run_all.py verification
# groups, studies, quick or long
python cases\validation\run_all.py --list
# one study, re-running its simulations
python cases\validation\verification\sod.py --force
```

**`verification/`: is the code right?** An exact solution exists, so the error and the order of
accuracy are measured, not estimated.

<details markdown="1">
<summary>The verification scripts and what each compares</summary>

| Script | Compares |
|---|---|
| `sod.py` | Sod vs the exact Riemann solution; 1st vs 2nd order; four limiters |
| `sod_schemes.py` | Sod on 100 / 200 / 400 cells for first order, four limiters, WENO5-Z and adaptive runs against the exact solution and a published table ([page]({{root}}cases/sod.html)) |
| `shock_order.py` | order of accuracy at a shock: Sod's problem on 100 to 1600 cells, $L_1$, $L_2$, $L_\infty$, shock position |
| `isentropic_vortex.py` | isentropic-vortex convergence and limiter comparison |
| `fourier.py` | Fourier analysis of the schemes: damping and numerical wavenumber of first order, the five limiters, WENO5-Z and the fourth-order quadrature, each with the spatial operator alone and with SSP-RK2 / SSP-RK3; checked against closed forms ([Schemes]({{root}}modules/Schemes.html#spectral-response)) |
| `flux_quadrature_order.py` | order of the flux quadrature: the vortex with exact cell-averaged data, `midpoint` against `fourth` (bands set after the first run; `--check`) ([Schemes]({{root}}modules/Schemes.html)) |
| `taylor_green.py` | Taylor-Green kinetic-energy decay and grid convergence |
| `taylor_green_animation.py` | animation of the Taylor-Green vorticity surface decaying, against the exact solution |
| `poiseuille.py` | Poiseuille parabola, grid convergence; serial vs 4 MPI ranks |
| `mms_time.py` | time accuracy: unsteady manufactured solution, Euler / SSP-RK2 / SSP-RK3 against a small-step reference; `--full` adds the Navier-Stokes solution ([page]({{root}}cases/manufactured-solution.html)) |
| `mms.py` | manufactured solutions (Euler, Navier-Stokes, ideal and stiffened gas, 2-D and 3-D, periodic and with walls, inlets and outlets): source transcription, truncation error, observed orders ([page]({{root}}cases/manufactured-solution.html)) |
| `blast_waves.py` | Woodward-Colella blast waves: conservation, positivity, self-convergence against a 3200-cell run ([page]({{root}}cases/blast-waves.html)) |
| `implosions.py` | Noh implosion against its exact solution, Sedov blast scaling laws ([page]({{root}}cases/implosions.html)) |
| `kelvin_helmholtz.py` | linear growth rate of a smooth shear layer against the analytic value ([page]({{root}}cases/kelvin-helmholtz.html)) |
| `riemann_2d.py` | four 2-D Riemann configurations: positivity, symmetry, self-convergence, AMR against uniform ([page]({{root}}cases/riemann-2d.html)) |
| `stress_shocks.py` | strong-shock robustness: pressure ratio 1000, vacuum, Mach 10-100, Mach 10 cylinder, odd-even test, also with `flux_quadrature = fourth` ([page]({{root}}guide/studies.html)) |
| `mms_weno.py` | the periodic manufactured solutions (Euler 2-D, Navier-Stokes 2-D / 3-D) with WENO5-Z: observed orders, bands fixed beforehand ([page]({{root}}cases/manufactured-solution.html)) |
| `mms_time_weno.py` | time order of the unsteady manufactured solution with WENO5-Z (SSP-RK3); the default-epsilon WENO5-Z row is reported, not banded ([page]({{root}}cases/manufactured-solution.html)) |
| `mms_amr_weno.py` | periodic manufactured solutions on an adaptive mesh with a static refined square (interior level jumps and corners), WENO5-Z and MUSCL; `--full` adds the grid 128 ([page]({{root}}cases/manufactured-solution.html)) |
| `mms_boundary.py` | order of the manufactured solutions with walls / outflow (Euler and Navier-Stokes) per reconstruction, with `--boundary-order 1` or 2; the tables are committed next to it ([page]({{root}}cases/manufactured-solution.html)) |
| `mms_amr_boundary.py` | the same solutions on an adaptive mesh with a static refined region (`amr_force_box`) whose seams meet the walls, boundary orders 1 and 2 ([page]({{root}}cases/manufactured-solution.html)); the table is committed next to it |
| `load_bars.py` | how often the error bar of a load holds the exact load: random double-wedge sections in supersonic flow ([below](#error-bars-on-the-loads-of-a-run-feniceloads)) |
| `ibm_wedge.py` | Mach 2 flow along a 10 degree wedge against the exact oblique shock (order 3.6), and the curvature variant on a flat wall ([page]({{root}}modules/Physics.html)) |
| `ibm_vortex.py` | supersonic vortex around a cylinder against its exact solution: the RMS and the mean pressure error beside the curved wall (limits at the finest of three meshes, set after the results were seen; the observed orders are reported), plus the cold-start Mach 2 cylinder bow shock ([page]({{root}}modules/Physics.html)) |
| `cut_wall_order_2d.py` | no-slip cut wall in 2-D: order of a steady flow in a square cavity held by source terms, against its exact solution (aligned with the grid at cut-cell fluid fractions 0.2, 0.45 and 0.8, and turned 30 degrees) ([page]({{root}}ibm/wall.html)) |
| `cut_wall_order.py` | no-slip cut wall: order of the steady laminar flow along z in a square duct against its exact profile (aligned with the grid at cut-cell fluid fractions 0.2, 0.45 and 0.8, and turned 30 degrees), and with `--full` in a pipe ([page]({{root}}ibm/wall.html)) |

</details>

**`benchmarks/`: is the answer right?** The reference is a literature table, a much finer
solution or a physical quantity without a closed form, so the comparison carries the
uncertainty of the reference too.

<details markdown="1">
<summary>The benchmark scripts and what each compares</summary>

| Script | Compares |
|---|---|
| `shu_osher.py` | Shu-Osher density, MC vs Minmod, convergence against a 6400-cell reference |
| `shu_osher_schemes.py` | Shu-Osher with MUSCL-MC and WENO5-Z, two references (the page's figures) |
| `cavity.py` | cavity centrelines and vortex vs Ghia (1982), 32²-128², both orders |
| `compressible_hit.py` | MUSCL with Superbee and SSP-RK2 (or, with `--scheme weno5_rk3`, WENO5-Z and SSP-RK3) at $128^3$, without LES, with Smagorinsky and (`--dynamic`) with DMM-1, against filtered $512^3$ DNS for kinetic energy, enstrophy, temperature variance and dilatation; `--models` and `--per-turnover` choose the runs and the snapshot cadence |
| `hit_reference.py` | the same statistics against a fine run from the same initial field (every grid starts from the cell average of one analytic field), box-filtered to the coarse grid: a reference of the same realization, with no digitized curve |
| `hit_spectra.py` | shell spectra of the compressible HIT runs: solenoidal and dilatational energy and the temperature variance against wavenumber, per scheme and model |
| `hit_filters.py` | a priori stress checks on the saved HIT fields: the DMM-1 stress against the exact filtered stress for a box and a spherical-cutoff reference filter, and (`--baselines`) against the similarity term alone and the Smagorinsky models, by the centred correlation of each stress component |
| `les_channel.py` | [Periodic equilibrium-wall channel]({{root}}turbulence/les.html#periodic-channel) at nominal friction Reynolds number 1000. Use `--quick` for the startup momentum check and `--ny N` for another number of wall-normal cells. |
| `les_channel_dns.py` | The same channel started from a box-filtered snapshot of channel DNS at $Re_\tau=1000$ (Graham et al., 2016, doi:10.1080/14685248.2015.1088656) and scored against the DNS averaged over the LES cells: mean profile, resolved fluctuations, subgrid stresses, one-dimensional spectra and an a priori test of the wall law. `prepare` filters the raw snapshot once, `run` needs the filtered field, `score` needs only the run. The reference statistics are the CSV files `les_channel_dns_*.csv` next to the script; they are licensed CC BY-NC-SA 4.0 with attribution, not MIT (see `les_channel_dns_LICENSE.md`). |
| `taylor_green_3d.py` | 3-D Taylor-Green energy, dissipation, vorticity |
| `taylor_green_3d_fields.py` | 3-D Taylor-Green at 192³ with WENO5-Z on the graphics card: vorticity images and the animation of the vortices |
| `taylor_green_3d_schemes.py` | 3-D Taylor-Green with MUSCL and WENO5-Z at 32³, 64³ and 192³: dissipation, spectra to the Nyquist wavenumber and their decay |
| `vv20.py` | validation uncertainty (V&V 20): $E = S - D$ and $U_{val}$ of the cavity extrema against Ghia and the 3-D Taylor-Green peak against the DNS |
| `gci.py` | observed order, Grid Convergence Index and Richardson extrapolation of the cavity, airfoil and 3-D Taylor-Green results |
| `ibm_loads.py cylinder` / `airfoil` | IBM loads from the monitor, Strouhal number |
| `les_pipe.py` | turbulent flow in an immersed pipe with the equilibrium wall model: `--quick` checks that the closure and the wall model act, the long run compares the bulk velocity with the friction law of smooth pipes; `--octree` runs it with the core one level coarser |
| `les_sphere.py` | LES past a sphere read from an STL file on the octree at Re = 3700 (`--re 10000`): `--quick` checks the runs and the start of the finer from the coarser, the long run compares the drag and the Strouhal number with direct simulations |
| `ibm_surface.py` | bodies read from an STL file, uniform and octree: a sphere from a file against the built-in one (drag within 0.5 %, slip 1 %), the same two spheres moving and spinning (0.5 %, slip 1 %) and carried off by the flow (path within 0.5 %), the same two free to turn as well (`ibm_density`), the energy balance of a free brick in a closed box, a cube, fixed and turning, and 1 thread, 4 threads and 3 ranks bit for bit |
| `ibm_sphere.py` | 3-D sphere in a channel (Re = 20, Mach 0.3) at 10 and 20 cells per diameter: the change of the drag between the meshes (self-convergence, no exact 3-D reference) |

</details>

**`amr/`: does the adaptive mesh keep the answer and save the cost?**

| Script | Compares |
|---|---|
| `sod_amr.py` | AMR vs uniform meshes at the two finest levels (cells and L1 error) |
| `sod_amr_animation.py` | animation of the AMR leaves following the waves of the Sod tube |
| `airfoil_amr.py` | AMR airfoil against uniform 192×96 and 768×384 meshes (cells, time, rms error of Cd and Cl) |
| `amr_advantage.py` | AMR airfoil against a uniform run on the same finest mesh, 1 to 16 threads: time and memory |
| `les_octree.py` | decaying isotropic turbulence (Smagorinsky) on an octree refined in the middle of the periodic cube, between the uniform runs on its coarse and its fine cells: kinetic energy, conservation, and how far from the jump the finer scales are missing |
| `amr_mpi.py` | AMR airfoil on OpenMP threads and MPI ranks: states identical to serial, time and remesh share; `--check`: the adaptive cases (2-D and 3-D) on 1 to 7 ranks, a stop and resume on another rank count (2-D and 3-D), and a 3-D hot start on 1 to 4 ranks, bit for bit |

**`features/`: demonstrations of solver features.**

| Script | Shows |
|---|---|
| `cylinder_mesh_transition.py` | cylinder loads across a 400×200 → 800×400 hot start (animation) |
| `ibm_free_stream.py` | a cylinder, a sphere or a tilted block from an STL file carried by a uniform stream leaves it uniform to roundoff: the wall and solid states of a moving body (slip and no-slip, uniform and adaptive mesh, 2-D and 3-D), with a body at rest as the negative control; it cannot see a wrongly moved cell (`ibm_wall.py --check` covers those) |
| `ibm_wall.py --check` | the immersed wall, serial against 2 to 7 MPI ranks bit for bit (`--per-push` on every push: each case against one of 2, 3, 4 ranks, one resume per family, shorter runs; every case on 2 to 7 ranks weekly): 2-D cylinder, thin strips, Mach 2, airfoil, AMR, fixed, prescribed and driven bodies, and in 3-D a no-slip sphere, a slip sphere and bodies extruded along z; resumes on another rank count |

### Order of accuracy at a shock (`verification/shock_order.py`)

The manufactured solutions are smooth, so they say nothing about the limiters and the Riemann solvers where the
solution is not: at a discontinuity the formal order of the scheme is not what the error does (Roache 2009, sec. 3.7).
The $L_1$ error of a shock converges at order 1 whatever the scheme, that of a contact at $p/(p+1)$ (about $1/2$
for a first-order scheme and $2/3$ for a second-order one, because it smears over $h^{1/(p+1)}$ cells), $L_2$ at
about half the $L_1$ rate, and $L_\infty$ not at all. The study runs Sod's problem as a quasi-1-D tube
(4 cells across) on 100, 200, 400, 800 and 1600 cells to $t = 0.2$ with Godunov and with MUSCL Van Leer + SSP-RK2,
and measures the error against the exact Riemann solution on the cell centres. The bands below were fixed before the
first run.

<figure>
<img src="{{root}}img/shock_order.svg">
<figcaption>Error against the exact Sod solution; the dotted lines are slopes 1 and 1/2 (0 for $L_\infty$).</figcaption>
</figure>

<details markdown="1">
<summary>Errors and orders of every scheme and norm</summary>

| scheme | quantity | 100 | 200 | 400 | 800 | 1600 | order (finest pair) | band | |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| Godunov | rho L1 | 1.79e-02 | 1.13e-02 | 7.15e-03 | 4.51e-03 | 2.83e-03 | 0.67 (fit 0.67) | [0.50, 1.10] | OK |
| Godunov | u L1 | 3.10e-02 | 1.76e-02 | 1.00e-02 | 5.68e-03 | 3.00e-03 | 0.92 (fit 0.84) | [0.60, 1.20] | OK |
| Godunov | p L1 | 1.54e-02 | 9.26e-03 | 5.51e-03 | 3.24e-03 | 1.86e-03 | 0.80 (fit 0.76) | [0.60, 1.20] | OK |
| Godunov | rho L2 | 2.74e-02 | 1.98e-02 | 1.47e-02 | 1.13e-02 | 8.75e-03 | 0.37 (fit 0.41) | [0.25, 0.75] | OK |
| Godunov | rho Linf | 9.19e-02 | 8.43e-02 | 8.35e-02 | 8.23e-02 | 8.47e-02 | -0.04 (fit 0.03) | <= 0.30 | OK |
| MUSCL | rho L1 | 5.65e-03 | 2.99e-03 | 1.66e-03 | 9.38e-04 | 5.03e-04 | 0.90 (fit 0.87) | [0.60, 1.10] | OK |
| MUSCL | u L1 | 1.12e-02 | 5.68e-03 | 2.95e-03 | 1.60e-03 | 6.27e-04 | 1.35 (fit 1.01) | [0.60, 1.20] | OUTSIDE (documented) |
| MUSCL | p L1 | 4.21e-03 | 2.11e-03 | 1.07e-03 | 5.52e-04 | 2.55e-04 | 1.12 (fit 1.00) | [0.60, 1.20] | OK |
| MUSCL | rho L2 | 1.34e-02 | 9.34e-03 | 7.21e-03 | 5.77e-03 | 4.01e-03 | 0.52 (fit 0.42) | [0.25, 0.75] | OK |
| MUSCL | rho Linf | 8.15e-02 | 6.66e-02 | 7.44e-02 | 8.22e-02 | 7.40e-02 | 0.15 (fit -0.00) | <= 0.30 | OK |

</details>

* **$L_1$:** density converges at 0.66 (Godunov) and 0.8 to 0.9 (MUSCL), pressure and velocity, which have no
  contact error, at about 0.75 to 1. MUSCL's error is below Godunov's on every grid and for every variable.
* **One entry outside its band, band not moved:** the $L_1$ velocity error of MUSCL on the finest pair of grids
  (1.35, band up to 1.2). The three coarser pairs give 0.89 to 0.98 and the fit over all grids 1.02, so the last point
  lies below the trend of the others rather than the scheme converging faster than the discontinuity allows.
* **$L_2$ and $L_\infty$:** $L_2$ of the density falls at 0.4 to 0.5, about half the $L_1$ order, as expected;
  $L_\infty$ does not converge (order within $\pm 0.3$ of zero; the error at the contact and the shock stays
  about 0.08 in density).
* **Shock position:** the position where the density crosses the mean of its two states is first-order accurate:
  the error is 0.5 cells for Godunov and 0.3 for MUSCL on every grid, so it is below one cell as required.
* **Post-shock plateau:** the mean density over $0.74 \le x \le 0.82$ reaches the exact 0.26557 (to 5 digits on
  the three finest grids), but the sequence is not monotone, so there is no GCI: a quantity next to discontinuities
  does not give the monotone convergence the index assumes, and none is claimed.

### Error bars on the loads of a run (`fenice.loads`)

```powershell
python -m fenice.loads results\<case>              # a finished run with an immersed body and a monitor file
python -m fenice.loads results\<case> --from 20    # average from t = 20 (default: the last half of the run)
```

The run is the finest of three meshes. The same case runs again with half and a quarter of the cells along each axis (an adaptive run divides its
base mesh and keeps its levels), and $C_d$, $C_l$ and $C_m$ are averaged over the same time window on every mesh. The bar is the fine-grid index
described in the next section, with the observed order capped at one, the order at which the loads of the cut-cell wall converge, and $F_s = 3$ always. The
result is kept in `load_bars/load_bars.json` in the run's folder, and finished meshes are reused. The index needs
values that converge. Where they do not, the bar is a **rough estimate**, three times the larger of the last change and half the change before it, and the
text says why:

* the values go up and down as the mesh is refined, or their changes do not shrink;
* the changes shrink faster than order 2.5: the last one is small by chance.

A load that has not settled gets **no number**: the averages over the two halves of the window differ by more than half the bar on one of the meshes. A
body with fewer than 8 cells along it or 4 across its thickness on the coarsest mesh is refused before anything runs.

How often the bars are right is measured on double-wedge sections in supersonic flow, whose loads are known exactly (`verification/load_bars.py --full`:
48 random sections, three reconstructions, 96, 48 and 24 cells per chord, 144 loads):

| | loads | bar holds the exact value | on the second 24 sections | farthest exact value | median width |
|---|---|---|---|---|---|
| regular bar | 41 | 36 (88 %) | 16 of 19 | 2.8 bars | 34 % of the load |
| rough estimate | 99 | 94 (95 %) | 51 of 51 | 1.9 bars | 36 % of the load |
| no number (not settled) | 4 | | | | |

The order and the factor of the regular bar were chosen on the first 24 sections only. So a bar is a measured estimate, not a guarantee, and a rough estimate is not a worse value: it says that the three meshes show no order of convergence. This
measurement is for inviscid supersonic flow past sharp sections. In viscous flow the evidence is one case, the Re = 40 cylinder of the
[cut-cell wall page]({{root}}ibm/wall.html): 1.881 +- 0.044 at 32 cells per diameter, against a control-volume value of 1.88. It covers the mesh and the time step that follows it, not the size of the domain, the boundary conditions or the physical model.

### Grid convergence of the benchmarks (`benchmarks/gci.py`)

A benchmark without an exact solution gets an error band from a systematic grid refinement,
following Roache (2009, chapter 5). For three solutions $f_1, f_2, f_3$ (fine to coarse) on grids of
size $h_1 < h_2 < h_3$ the script computes

* the **apparent order** $p$ from $\varepsilon_{23}/(r_{23}^p - 1) = r_{12}^p\,\varepsilon_{12}/(r_{12}^p - 1)$, with
  $\varepsilon_{ij} = f_j - f_i$ (a closed form for a constant ratio, a damped iteration otherwise);
* the **fine-grid GCI**, $F_s\,|\varepsilon_{12}/f_1|/(r_{12}^p - 1)$, and the Richardson-extrapolated value
  $f_1 + (f_1 - f_2)/(r_{12}^p - 1)$;
* the **asymptotic-range check** $\mathrm{GCI}_{23}/(r_{12}^p\,\mathrm{GCI}_{12})$, which is 1 in the asymptotic range.

The factor of safety is $F_s = 1.25$ when the three grids give an apparent order within 25 % of the formal
one and 3 otherwise; an order above the formal one is replaced by the formal one. A triplet whose
differences do not shrink monotonically, or whose apparent order is not positive, gets no GCI: such grids are not
in the asymptotic range, and a number would be misleading. The refinement ratio is the same in every direction, the
loads are averaged over the same time window on every grid, and the time step shrinks with the mesh at a fixed CFL, so
the study measures the combined space-time convergence.

<figure>
<img src="{{root}}img/gci.svg">
<figcaption>Value against grid size for each functional of the finest triplet: the solver, the
Richardson-extrapolated value, the GCI band on the finest grid and the reference where there is one.
The star is the AMR airfoil run at its effective grid size (indicative only: changing thresholds is not a
systematic refinement).</figcaption>
</figure>

<details markdown="1">
<summary>Grid convergence of every study and quantity</summary>

| study | quantity | grids (coarse to fine) | $p_{obs}$ | $F_s$ | fine-grid GCI | extrapolated | asymptotic ratio | reference |
|---|---|---|---:|---:|---:|---:|---:|---|
| cavity, MUSCL | $\psi_{\min}$ | -0.1072, -0.1125, -0.1137 | 2.12 | 1.25 | 0.442 % | -0.1141 | 1.09 | Ghia (1982) -0.1139; fine - ref = +2.41e-04, inside the GCI band |
| cavity, MUSCL | $u_{\min}$ on $x = 0.5$ | -0.3032, -0.3235, -0.3278 | 2.26 | 1.25 | 0.539 % | -0.3292 | 1.20 | Ghia (1982) -0.3273; fine - ref = -5.23e-04, inside the GCI band |
| cavity, MUSCL | $v_{\max}$ on $y = 0.5$ | 0.2771, 0.2981, 0.3026 | 2.20 | 1.25 | 0.629 % | 0.3041 | 1.15 | Ghia (1982) 0.302; fine - ref = +5.96e-04, inside the GCI band |
| cavity, MUSCL | $v_{\min}$ on $y = 0.5$ | -0.4131, -0.4452, -0.4523 | 2.18 | 1.25 | 0.651 % | -0.4546 | 1.14 | Ghia (1982) -0.4499; fine - ref = -2.35e-03, inside the GCI band |
| cavity, 1st order | $\psi_{\min}$ | -0.08475, -0.09796, -0.1056 | 0.79 | 1.25 | 12.5 % | -0.1161 | 1.00 | Ghia (1982) -0.1139; fine - ref = +8.30e-03, inside the GCI band |
| cavity, 1st order | $u_{\min}$ on $x = 0.5$ | -0.1982, -0.254, -0.2885 | 0.69 | 3 | 58.3 % | -0.3446 | 1.00 | Ghia (1982) -0.3273; fine - ref = +3.87e-02, inside the GCI band |
| cavity, 1st order | $v_{\max}$ on $y = 0.5$ | 0.1934, 0.2426, 0.2716 | 0.76 | 1.25 | 19.2 % | 0.3133 | 1.00 | Ghia (1982) 0.302; fine - ref = -3.04e-02, inside the GCI band |
| cavity, 1st order | $v_{\min}$ on $y = 0.5$ | -0.3193, -0.3829, -0.4177 | 0.87 | 1.25 | 12.6 % | -0.4597 | 1.00 | Ghia (1982) -0.4499; fine - ref = +3.22e-02, inside the GCI band |
| IBM airfoil, Re = 1000 | $\overline{C_d}$, $2 \leq t \leq 6$ | 0.1636, 0.177, 0.1832 | 1.13 | 3 | 8.4 % | 0.1883 | 1.00 | observed order 1.13 far from the formal 2: Fs = 3 |
| IBM airfoil, Re = 1000 (coarser triplet) | $\overline{C_d}$, $2 \leq t \leq 6$ | 0.1485, 0.1636, 0.177 | 0.16 | 3 | 189 % | 0.2886 | 1.00 | observed order 0.16 far from the formal 2: Fs = 3 |
| IBM airfoil, Re = 1000 | $\overline{C_l}$, $2 \leq t \leq 6$ | 0.5253, 0.3765, 0.513 | - | 3 | - | - | - | not monotone: no observed order, no GCI (more or finer grids are needed) |
| IBM airfoil, Re = 1000 (coarser triplet) | $\overline{C_l}$, $2 \leq t \leq 6$ | 0.1685, 0.5253, 0.3765 | - | 3 | - | - | - | not monotone: no observed order, no GCI (more or finer grids are needed) |
| 3-D Taylor-Green, Re = 1600 | $E_k(20)/E_k(0)$ | 0.1883, 0.1803, 0.1752 | 2.37 | 1.25 | 2.9 % | 0.1712 | 1.13 | observed order 2.37 > formal 2: the formal order is used |
| 3-D Taylor-Green, Re = 1600 (coarser triplet) | $E_k(20)/E_k(0)$ | 0.2064, 0.1883, 0.1803 | 1.33 | 3 | 28.6 % | 0.1631 | 1.00 | observed order 1.33 far from the formal 2: Fs = 3 |
| 3-D Taylor-Green, Re = 1600 (coarser triplet) | $E_k(20)/E_k(0)$ | 0.2312, 0.2064, 0.1883 | -0.40 | 3 | - | - | - | apparent order -0.40 <= 0: the solutions do not converge on these grids, no GCI |
| 3-D Taylor-Green, Re = 1600 | peak $\varepsilon$ | 0.01248, 0.01221, 0.01207 | 3.05 | 3 | 2.75 % | 0.01196 | 1.42 | DNS 512$^3$ 0.0127; fine - ref = -6.29e-04, outside the GCI band |
| 3-D Taylor-Green, Re = 1600 (coarser triplet) | peak $\varepsilon$ | 0.01132, 0.01248, 0.01221 | - | 3 | - | - | - | not monotone: no observed order, no GCI (more or finer grids are needed) |
| 3-D Taylor-Green, Re = 1600 (coarser triplet) | peak $\varepsilon$ | 0.01102, 0.01132, 0.01248 | -3.70 | 3 | - | - | - | apparent order -3.70 <= 0: the solutions do not converge on these grids, no GCI |

</details>

What the table says:

* **Cavity, second order.** The apparent orders (2.1 to 2.3) are close to the formal 2, so $F_s = 1.25$ and the
  fine-grid GCI is 0.4 to 0.7 %. All four of Ghia's values lie inside the band of the 128² solution, so the
  remaining difference to the benchmark is covered by the numerical uncertainty (Ghia's tables are samples of
  the extrema, so the centreline values are compared with the extremum of a local parabola through the solver's
  profile). The asymptotic ratio of 1.1 to 1.2 says the 32²-64²-128² triplet is close to, not exactly in, the
  asymptotic range.
* **Cavity, first order.** The apparent orders are 0.7 to 0.9 and the bands 12 to 58 %: the first-order scheme
  needs far finer grids, which is why the second-order scheme is the default.
* **IBM airfoil.** Four grids, 192×96 to 1536×768; each quantity has two
  triplets. The mean drag (0.1485, 0.1636, 0.1770, 0.1832) is monotone: observed order 1.13 on the three finest grids, $F_s = 3$, GCI 8.4 %
  around the extrapolated 0.188; on the three coarsest the order is 0.16, so the range is not asymptotic and the number is
  indicative. The mean lift (0.168, 0.525, 0.377, 0.513) is not monotone. These are means over $2 \leq t \leq 6$ of an
  impulsive start, not of a statistically steady flow; whether that window is what limits the lift was not tested. The AMR run
  lies between the two finest uniform meshes.
* **3-D Taylor-Green, MUSCL.** The energy at $t = 20$ converges on 96³, 128³ and 192³: apparent order 2.4, GCI 2.9 %, extrapolated 0.171 (WENO5-Z at 192³ gives 0.170).
  On the coarser triplets it does not, or with an order far from 2.
  The peak dissipation is formally convergent on the finest triplet too, with a GCI of 2.7 % around 0.0120, but the band is not to be trusted: the two coarser triplets do not converge,
  the order of 3.05 is above the formal one, and WENO5-Z on the same 192³ cells gives 0.0126, outside it.

### Validation uncertainty (`benchmarks/vv20.py`)

Verification says how large the numerical error is; validation asks whether the model is right. Following ASME V&V 20 as
presented by Roache (2009, chapter 11), the comparison error $E = S - D$ of the simulation value $S$ and the
data value $D$ is the sum of the modelling error and of the errors of the numerics, the inputs and the data, so the
modelling error lies in the interval $E \pm U_{val}$ with

$$U_{val} = \sqrt{U_{num}^2 + U_{input}^2 + U_D^2},$$

each term a 95 % uncertainty ($U_{num}$ is the fine-grid GCI of the table above times $|S|$; a standard data
uncertainty is expanded with $k = 2$, and a range of values is a rectangular distribution of half-width $A$, whose
standard uncertainty is $A/\sqrt3$). If $|E| \le U_{val}$ the modelling error is not larger than the noise level set
by these uncertainties, so tuning the model would not be justified; if $|E| \gg U_{val}$ the modelling error is about $E$
and the model is to blame. Here "$\gg$" is $|E| \ge 3\,U_{val}$ (our choice, the book gives none), and in between the
result is *indeterminate*. A quantity without a valid GCI has no $U_{num}$: it is **not assessable**, and no other
estimate is substituted.

<figure>
<img src="{{root}}img/vv20.svg">
<figcaption>Comparison error as a percentage of the reference value, with the interval $\pm U_{val}$, for the
benchmarks that have a reference value.</figcaption>
</figure>

| quantity | $S$ | $D$ | $E = S - D$ | $U_{num}$ | $U_{val}$ | $|E|/U_{val}$ | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| cavity, MUSCL: $\psi_{\min}$ | -0.1137 | -0.1139 | +2.41e-04 | 5.03e-04 | 5.03e-04 | 0.48 | within the noise level |
| cavity, MUSCL: $u_{\min}$ on $x = 0.5$ | -0.3278 | -0.3273 | -5.23e-04 | 1.77e-03 | 1.77e-03 | 0.30 | within the noise level |
| cavity, MUSCL: $v_{\max}$ on $y = 0.5$ | 0.3026 | 0.302 | +5.96e-04 | 1.90e-03 | 1.90e-03 | 0.31 | within the noise level |
| cavity, MUSCL: $v_{\min}$ on $y = 0.5$ | -0.4523 | -0.4499 | -2.35e-03 | 2.95e-03 | 2.95e-03 | 0.80 | within the noise level |
| 3-D Taylor-Green, Re = 1600: peak $\varepsilon$ | 0.01207 | 0.0127 | -6.29e-04 | 3.32e-04 | 3.32e-04 | 1.89 | indeterminate |

* **Cavity against Ghia.** For all four extrema $|E| < U_{val}$ ($|E|/U_{val}$ between 0.2 and 0.65): the remaining
  difference to the benchmark is smaller than the numerical uncertainty of the 128² solution, so the cavity
  gives no ground to doubt the model (incompressible-limit compressible Navier-Stokes) and a finer grid, not a
  model change, is what would sharpen the comparison.
* **3-D Taylor-Green peak dissipation against the DNS.** Indeterminate: MUSCL at 192³ is 5 % below the DNS value, 1.9 times an uncertainty that is itself doubtful (see
  the GCI table). The model is not the cause: WENO5-Z solves the same equations on the same cells and ends 1 % below, so most of the difference is numerical.
* **Assumptions that make $U_{val}$ a lower bound.** $U_{input} = 0$: the inputs (Reynolds number, lid speed,
  domain) are taken as exact, the strong-model assumption. $U_D = 0$: Ghia's tables and the DNS value come without an
  uncertainty, and a benchmark computed by another code is a gray area for validation (Roache, sec. 10.10).
  A data uncertainty would raise $U_{val}$ and push more comparisons to "within the noise level".
* **Not done.** The confined cylinder against the literature values is left out: the literature values are for an unbounded domain (the 10 % blockage is a
  modelling difference, not a numerical one). The low-blockage cylinder has a GCI of its own (three resolutions, see the cylinder page).

### Fault injection (`verification/fault_injection.py`)

<details markdown="1">
<summary>How the checks themselves were checked</summary>

A check that always passes proves nothing, so the checks themselves are tested: twelve known defects are put into the
sources one at a time, the solver is rebuilt, and six checks are run on it (the regression references serial and on
4 ranks, the MMS convergence bands, the unit tests, the adaptive comparison on several ranks with restarts, the immersed
wall on several ranks). The first three compare against a tolerance, the last three compare bits between code paths. The
predictions of which check catches which defect are written in the script before the first faulty build; the table
below is the observed result (`--list` prints the predictions, `--dry-run` checks that the patches apply). The
script edits the sources and rebuilds `build/release`, so it refuses to start on uncommitted changes in `cpp/`; run it
in a disposable checkout. A full run takes about two hours (nine minutes per defect).

</details>

<details markdown="1">
<summary>Which check catches which defect</summary>

| defect | size | regression (serial / 4 ranks) | MMS bands | unit tests | adaptive on ranks | immersed wall on ranks |
|---|---|---|---|---|---|---|
| F01 HLLC star flux rearranged | 1e-16 | caught | passes | caught | caught | caught |
| F02 Van Leer limiter x (1 + 1e-10) | 1e-10 | caught | passes | caught | caught | caught |
| F03 viscous cross-derivative one-sided (vector kernel) | O(h) | caught | caught | caught | caught | caught |
| F04 wrong state in the last halo cell of every message | interface cells | 4 ranks only | passes | caught | caught | caught |
| F05 coarse leaf's neighbours dropped from the halo list | rank interfaces | passes | passes | passes | passes | passes (equivalent mutant) |
| F06 restart: stored speed bound x (1 + 1e-10) | 1e-10 | passes | passes | passes | caught | passes |
| F07 SSP-RK2 second stage at the old time | O(dt) | caught | passes | caught | passes | passes |
| F08 `/fp:precise` -> `/fp:fast` | 1e-16 | caught | passes | caught | caught | caught |
| F09 Prandtl number 0.1 % high | 1e-3 | caught | **passes** | passes | passes | passes |
| F10 flux-register weight 2e-7 too large | 2e-7 | caught | passes | caught | passes | passes |
| F11 no-slip ghost velocity sign | O(1) | caught | **passes** | caught | passes | passes |
| F12 halo list: neighbours of the face cells not marked | viscous reads at rank interfaces | 4 ranks only | passes | caught | caught | caught |

</details>

* **Every defect is caught by at least one check, except one that cannot matter.** The tolerance checks (regression, MMS
  bands) alone miss F06; the unit tests and the adaptive comparison catch it. F04 and F12 are seen by the 4-rank
  regression, the unit tests that emulate ranks and the comparisons on ranks, never by a serial run, as they must be.
* **Round-off-sized defects reach the tolerance checks through the adaptive cases.** The refinement flags of the
  shocked adaptive references flip under a 1e-16 change, the meshes differ, and the final states differ by O(1):
  those references are in effect bitwise references.
* **The MMS bands see only one of these defects**, the one-sided cross derivative (F03), an O(h) error in every viscous face of a kind. None
  of the others moved an observed order out of its band, not even the sign of the no-slip ghost (F11; the MMS cases with walls use other
  conditions). A band check certifies the order of the error, not the absence of every defect.
* **The same error as F03 in the scalar twin of the kernel is caught by the unit tests only.** A run on a processor with vector kernels takes the scalar
  code for a few faces at most, so the regression and the bands pass; the comparison of the two twins bit for bit does not.
* **F07 was first missed by the regression references**, none of which had a time-dependent source under SSP-RK2; the case
  `mms_unsteady_rk2` was added and the defect is caught now.
* **F05 is an equivalent mutant**: the dropped branch adds nothing to the set of cells a face reads. The neighbour marks of
  the two face cells already mark the same leaves (the interpolated virtual cell of a coarser neighbour marks its coarse
  leaf). An assertion that the branch never adds a cell, run over the unit tests, the 4-rank regression and the 1-7 rank
  adaptive and ghost-wall comparisons, never fired. The branch is kept as documentation of what the second-order coarse
  side reads.
* **The halo check is not blind (F12).** The read check in `localize` and the unit test of it derive their expectation from
  the same function they check, so a read dropped from that function could go unnoticed; F12 drops the neighbours of both
  face cells and is caught by the unit tests and the adaptive comparison, whose results then differ from the serial ones.
* **Of the 72 predictions, 21 did not hold** (the table in `results/validation/fault_injection/table.md` marks each one):
  the round-off defects were caught by more checks than predicted, F03 by all of them (the vector kernel and the scalar
  code then differ, and which cells take which depends on the ranks) and F11 by one fewer.

### Mutation study (`verification/mutation_study.py`)

The twelve defects above were chosen by us. This script draws the defects at random: single-line mutants (an arithmetic operator swapped,
a comparison moved across its boundary, `&&` <-> `||`) of eleven numerical sources, fixed seed, the first 60 that compile, each run through
the same six checks. It edits the sources: run it in a git worktree (`--list` shows the drawn mutants without building, `--report` prints the
statistics from `results.json`, `--resume` continues an interrupted run). About 3 hours.

Hypotheses written before the run: (1) the bitwise checks kill more than the tolerance-based ones; (2) the convergence bands kill the
fewest; (3) the survivors are mostly equivalent mutants.

| check | killed (of 60) |
|---|---:|
| regression, serial | 29 |
| regression, 4 ranks | 39 |
| MMS convergence bands | 10 |
| unit tests | 42 |
| AMR 1-7 ranks + restart | 7 |
| immersed wall 1-7 ranks | 12 |
| any | 52 (87 %) |

* **(1) marginal.** Bitwise checks (unit, AMR, wall) kill 43, tolerance checks (regression, MMS) 39; 13 mutants only fall to a bitwise
  check, 9 only to a tolerance one.
* **(2) not as stated.** The MMS bands kill 10, more than the AMR comparison (7); the AMR and wall checks only exercise the adaptive and
  immersed-boundary code. Unit tests (42) and the 4-rank regression (39) kill the most.
* **(3) not supported.** The 8 survivors: `M016` changes only the memory estimate that is printed (no result depends on it); five are gaps:
  `M008` (overlap test of the `amr_force_box` hook), `M029` (equality of two communication plans, made more lenient; the tests only assert
  it is true), `M046` (remapping of the ghost-read pairs after a remesh), `M048` (kinetic-energy match of a moving-wall ghost, second-order
  boundary), `M055` (wrap flag of the dilation of the refinement box on a non-periodic axis); `M009` (`d < 0` -> `d <= 0`, halo bookkeeping of
  leaf 0) and `M042` (boundary faces of a uniform sweep taking the stencil path) are undecided, possibly equivalent, not proved.

**Gaps closed.** One unit test per gap, each checked by rebuilding with the survivor and seeing the test fail:
`forced_box_refines_the_leaves_it_overlaps_and_only_those_regions` (`M008`), `cellparallel_same_lists_tells_a_different_plan_from_the_same_one`
(`M029`), the ghost-read pairs of every localized share in `cellparallel_localized_run_equals_serial_bitwise_and_keeps_only_its_halo`, which
now also runs an immersed body (`M046`: no spec of that test had a body before),
`moving_wall_ghost_has_the_pressure_of_the_interior_at_second_order` (`M048`: the mutated term is the one of the third velocity component, which is
exactly zero in 2-D, so only a state with `w` different from zero reaches it) and `dilate_cells_equals_a_brute_force_dilation` (`M055`).

* The bitwise comparisons could not see `M029`, `M046` and `M048`: both sides call the same function, so a wrong function is wrong in both.
* `M009` and `M042` stay undecided.
* Only the five new tests were run on the three remaining survivors (`M009`, `M016`, `M042`): none is caught, so the
tally with the new tests is 57 of 60 (95 %); the other 52 results are those of the run above.

The table of every mutant is `results/validation/mutation_study/table.md`. A check that times out leaves its solver process running; the
script kills the solver processes of the worktree after each mutant (a leftover one locked the executable and every later build failed).

### References

* Roache, P. J. (2009). *Fundamentals of Verification and Validation*. Hermosa Publishers,
  Socorro, New Mexico. ISBN 978-0-913478-12-7.
* ASME (2009). *Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*,
  ASME V&V 20-2009. American Society of Mechanical Engineers.
