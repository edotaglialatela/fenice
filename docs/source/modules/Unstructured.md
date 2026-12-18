---
title: Unstructured meshes
nav: Unstructured meshes
section: Methods
order: 75
---

The mesh reader accepts MSH 4.1 ASCII files containing linear triangles and convex quadrangles in a plane of constant z. Each exterior edge needs a line element on a curve with one named physical group. Include the fluid surfaces in physical groups when exporting so their cells are saved.

The reader maps sparse node tags to dense indices and orders cells along a Morton curve through their centroids. Each shared edge has one normal pointing out of its owner. The neighbouring cell uses the opposite sign. Each cell visits its edges in perimeter order.

## Running a case

Set `mesh_file` in the mesh section. Relative paths start at the case file's directory. Map each boundary name exactly once. For example, a mesh with two physical boundary groups can use

```toml
[mesh]
mesh_file = "channel.msh"

[[patch]]
name = "ends"
bc = "transmissive"

[[patch]]
name = "sides"
bc = "wall"
```

The supported conditions are `wall`, `no_slip`, `moving_wall`, `vel_inlet`, `outlet` and `transmissive`. The usual inlet velocities and outlet pressure apply to all patches of the corresponding type. Define the initial state with expressions and optional regions. They are evaluated at cell centroids. Set `Lx` and `Ly` explicitly when expressions use those lengths.

Use a single process with any thread count, 2-D Euler or laminar Navier-Stokes and midpoint quadrature. File meshes exclude adaptive refinement, immersed bodies, the body-force switch, built-in initial profiles, interpolated hot starts and sampling outputs.

Each face rotates the two momentum vectors into normal and tangential components, evaluates the x flux and rotates its momentum components back. Each cell gathers the stored fluxes in perimeter order. The CFL length is four times cell area divided by perimeter. For Euler, the time step uses the largest ratio of local face wave speed to cell length across all cells.

## Second-order reconstruction

Set `reconstruction = "muscl"` under `[numerics]` for linear reconstruction. The default `none` is first order. With MUSCL, `time_scheme = "auto"` selects SSP-RK2. The supplied wedge and cylinder explicitly request Euler, so override both settings to run the second-order wedge study.

```powershell
build/release/fenice.exe --case unstructured_wedge --set reconstruction=muscl --set time_scheme=auto --set cfl=0.35 --set write_interval_time=0
```

Each cell fits a gradient to primitive differences across its faces by least squares with inverse squared centre distances. The Barth-Jespersen limiter scales each component's gradient so that every face midpoint stays within the range of the cell and its face neighbours, including boundary ghosts. The Cartesian `muscl_limiter` option has no effect on a file mesh. With `boundary_order = 2` the boundary condition acts on the reconstructed interior trace. With `boundary_order = 1` it acts on the cell state.

Run `python cases/validation/unstructured/reconstruction.py --only vortex` with the test executables built. On meshes with node displacements up to 12% of the spacing, the density error in the area-weighted L1 norm falls by factors of 4.27 on quadrangles and 4.02 on triangles from 80 to 160 subdivisions per side. These are short translations to t = 1 in a square of side 14 with transmissive boundaries.

## Laminar Navier-Stokes

Set `use_viscous = true` in `[physics]` with constant dynamic viscosity `mu` and Prandtl number `pr`. File meshes support `[source]` expressions evaluated at cell centroids. A steady source is sampled once. A source containing time is evaluated at the time of each integration stage.

The viscous flux uses unlimited least-squares gradients of velocity and temperature $T=p/\rho$. For a scalar $q$, let $\mathbf d$ point from the owner centroid to the neighbour centroid and let $\bar{\mathbf g}$ be the arithmetic mean of their gradients. The interior face uses

$$
\mathbf g_f = \bar{\mathbf g} +
\frac{q_R-q_L-\bar{\mathbf g}\cdot\mathbf d}{\mathbf d\cdot\mathbf d}\,\mathbf d .
$$

This enforces the measured difference along the line of centres even when that line is oblique to the face. The normal component of the temperature gradient gives the heat flux. The viscous energy flux includes the work of the traction at the mean velocity.

Walls are adiabatic. A no-slip wall uses the prescribed wall velocity and the perpendicular distance from the cell centre. A slip wall carries only normal stress. Transmissive and pressure-outlet faces extrapolate velocity along the normal while retaining the tangential derivatives that produce cross-stream shear.

The time step uses a combined rate per cell. For cell area $V$ and face lengths $A_f$, the viscous contribution is $D\sum_f A_f/(V d_{n,f})$, where $D$ is the effective momentum or thermal diffusivity and $d_{n,f}$ is the normal centre spacing. Boundary spacing is twice the centre-to-face distance. On rectangles this gives $2D(1/\Delta x^2+1/\Delta y^2)$. Add the convective rate before taking the maximum over cells.

### Viscous verification

Run `python cases/validation/unstructured/viscous.py --check` to generate and check the three cases. Use `--docs` to regenerate the figure. All three use MUSCL, SSP-RK2 and CFL 0.30.

<img src="{{root}}img/unstructured_viscous.svg" alt="Triangle error against second-order decay, parabolic channel velocity and flat-plate profile against Blasius" style="width:100%">

* **Manufactured solution.** The viscous box has slip and no-slip walls. Splitting each square into two triangles gives 512, 2048 and 8192 cells. At time 0.05 the sum of the four conserved L1 errors is 0.006712, 0.001711 and 0.000515. The two observed orders are 1.97 and 1.73.
* **Poiseuille flow.** A constant streamwise momentum source of 0.0024 drives a unit-height channel from rest with viscosity 0.02 and transmissive ends. At time 30, the RMS difference from $u=0.06y(1-y)$ is 0.117% of the peak. The mean speed differs from 0.01 by 0.071%.
* **Flat plate.** The Mach 0.2 stream passes over a slip section from $x=-0.5$ to the leading edge at zero, then a no-slip plate. At time 15 and $x=1.00625$ the RMS velocity difference from [Blasius](https://ntrs.nasa.gov/api/citations/20010069266/downloads/20010069266.pdf#page=87) through similarity coordinate 6 is 2.82% of the free-stream speed. The local skin-friction coefficient is 0.010145, 8.37% above $0.664/\sqrt{Re_x}$.

## Output

Each snapshot stores shared points, cell connectivity and fields in a `.vtu` file. In `fenice.read_vtu(path)`, cell i uses indices from `connectivity` starting at the previous offset (zero for the first cell) and ending just before `offsets[i]`. Index `points` with that slice. The `types` array uses 5 for triangles and 9 for quadrangles.

A restart stores the five conserved components, time, step and mesh identity. Resume requires the same coordinates and indexed connectivity.

## Shock validation

Run the supplied meshes with `fenice --case unstructured_wedge` and `fenice --case unstructured_cylinder`. Both use explicit Euler at CFL 0.45 with unit upstream density and sound speed, and a specific heat ratio of 1.4. The shock location is the first crossing of the midpoint of the theoretical pressure jump, interpolated from upstream between cell samples.

### Mach 2 wedge

The 96 by 80 mesh follows a horizontal approach and a 10 degree compression corner at x = 0.25. The inlet imposes velocity, the lower boundary is a slip wall and the remaining sides are transmissive. The weak oblique shock solution gives 39.314 degrees. A line fitted to the shock from 0.4 to 1.0 downstream of the corner gives **39.414 degrees** at t = 3. The error is 0.100 degrees against a one degree limit. The angle changed by 0.000081 degrees since t = 2, below the 0.1 degree drift limit.

### Mach 3 cylinder

The mesh covers the upstream quadrant of a unit cylinder out to radius four. The inner arc and the symmetry plane are slip walls. The outer arc and the exit plane are transmissive. The sample follows the first angular row next to the symmetry plane. The [Billig cylinder correlation, equation 4](https://ntrs.nasa.gov/api/citations/20000034102/downloads/20000034102.pdf#page=23) gives $\Delta/R = 0.386\exp(4.67/M^2) = 0.64854$.

The 96 by 64 mesh gives 0.68668 radii at t = 6, 5.88% above the correlation. The change since t = 5 is 0.01531 radii, below the 0.02 limit. **The shock is still moving at this point.**

<img src="{{root}}img/unstructured_shocks.svg" alt="Wedge shock samples against theory and cylinder pressure across the shock at time six" style="width:100%">

At t = 24 the original mesh gives 0.72648 radii, **12.02% high and outside the 10% band**. Refining both directions threefold gives 0.70767 radii, 9.12% high. Both change by less than 0.000012 radii over the last unit of time. Use the refined run for the late stand-off comparison.

<img src="{{root}}img/unstructured_standoff.svg" alt="The coarse solution rises above the correlation band while the refined solution settles inside it" style="width:100%">

Run `python cases/validation/unstructured/shocks.py --check` for the two short checks. Add `--extended` for both histories and the refined late-time check. Use `--docs` to generate both figures. The mesh generators are `fenice.msh.wedge` and `fenice.msh.cylinder`.
