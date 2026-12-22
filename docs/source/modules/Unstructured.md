---
title: Unstructured meshes
nav: Unstructured meshes
section: Methods
order: 75
---

The mesh reader accepts MSH 4.1 ASCII files of linear elements. A planar mesh holds triangles and convex quadrangles in a plane of constant z. A volume mesh holds tetrahedra, hexahedra, prisms and pyramids, and the file's elements decide which of the two it is. Each exterior edge needs a line element, and each exterior face of a volume a surface element, on an entity with one named physical group. Include the fluid surfaces or volumes in physical groups when exporting so their cells are saved.

The reader maps sparse node tags to dense indices and orders cells along a Morton curve through their centroids. Each shared face has one normal pointing out of its owner. The neighbouring cell uses the opposite sign. A cell of a planar mesh visits its edges in perimeter order, a volume cell its faces in the order of its element type. A face of a volume cell is fanned into triangles about the mean of its corners. Its area vector is the sum over the triangles, and the cell volume and centroid come from the tetrahedra between those triangles and a point inside the cell. A face that is not flat keeps one area vector and one centroid.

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

The supported conditions are `wall`, `no_slip`, `moving_wall`, `vel_inlet`, `total_inlet`, `outlet` and `transmissive`. The usual inlet velocities and density and the outlet pressure apply to all patches of the corresponding type; the inlet velocity has no z component. For an inviscid ideal gas with $1 < \gamma < 3$, `total_inlet` specifies positive reservoir pressure `p0_in` and temperature `T0_in` shared by all such patches. The velocity points along the inward face normal. With outward normal velocity $u_n$, sound speed $a$ and $k=(\gamma-1)/2$, the outgoing invariant $u_n+a/k$ comes from the interior trace. The face state satisfies $a^2+k u_n^2=\gamma T_0$ and $p=p_0(a^2/(\gamma T_0))^{\gamma/(\gamma-1)}$. The speed is bounded between rest and sonic inflow. This condition excludes reverse flow. The flux uses this face state directly.

Define the initial state with expressions and optional regions. They are evaluated at cell centroids, in three dimensions on a volume mesh, so a sphere or a box region there needs three coordinates. Set `Lx`, `Ly` and `Lz` explicitly when expressions use those lengths.

File meshes run Euler or laminar Navier-Stokes with midpoint quadrature, on any number of threads and MPI ranks. They exclude LES, adaptive refinement, immersed bodies, the body-force switch, `nz > 1` (the dimension is the mesh's), built-in initial profiles, interpolated hot starts and sampling outputs.

Each face rotates the momentum vector into normal and tangential components, evaluates the x flux and rotates the momentum back. Each cell gathers the stored fluxes in its face order. The CFL length is $h = 4 V / \sum_f A_f$, with area and edge lengths in 2-D and volume and face areas in 3-D. On a square this gives the side length. On a rectangular box it gives $2/(1/\Delta x + 1/\Delta y + 1/\Delta z)$, the Cartesian 3-D time-step length. For Euler the solver takes the maximum over cells of the largest local face wave speed divided by $h$.

## Second-order reconstruction

Set `reconstruction = "muscl"` under `[numerics]` for linear reconstruction. The default `none` is first order. With MUSCL, `time_scheme = "auto"` selects SSP-RK2. The supplied wedge and cylinder explicitly request Euler, so override both settings to run the second-order wedge study.

```powershell
build/release/fenice.exe --case unstructured_wedge --set reconstruction=muscl --set time_scheme=auto --set cfl=0.35 --set write_interval_time=0
```

Each cell fits a gradient to primitive differences across its faces by least squares with inverse squared centre distances. The limiter scales each component's gradient by one coefficient: the smallest over the cell's faces of a function of r, the largest change to a face neighbour (boundary ghosts included) on the side of the face divided by the unlimited change from the centre to the face midpoint. `muscl_limiter` picks the function. `MC`, the default (`auto`) on a file mesh, takes min(1, r), which keeps every face midpoint within the range of the cell and its neighbours (Barth-Jespersen). `Minmod` takes min(1, r/2). `Van Leer` takes r(4 - r)/4 below r = 2 and 1 above. On a uniform one-dimensional stencil, where the least-squares gradient is the central difference, the three give the Cartesian slopes of the same names. `Koren` and `Superbee` have no such form and are refused on a file mesh. At slip, no-slip and moving walls the least-squares fit reflects the cell centre across the wall plane. This keeps the ghost displacement normal to the wall even when the perpendicular from the cell centre misses the face centroid. With `boundary_order = 2` the boundary condition acts on the reconstructed interior trace. With `boundary_order = 1` it acts on the cell state.

Choose the limiter by the flow and the cells. Minmod and Van Leer clip a smooth profile wherever a face's neighbours lie closer than twice the face distance, which tetrahedra often do; MC clips only beyond the neighbours' range.

| Limiter | Use it for | Stationary Mach 2 normal shock in a channel | Isentropic vortex, L1 density error at 160 per side, jittered triangles | Density bump on tetrahedra, order from 16 to 32 per side |
|---|---|---|---|---|
| `MC` (default) | smooth or unsteady flow, and every tetrahedral mesh | a 1e-10 transverse disturbance grows at the shock and saturates near 4 % of the inflow speed | 2.99e-5, order 2.01 | 1.56 |
| `Van Leer` | 2-D meshes with shocks run to a steady state | it grows about three times slower and saturates near 1.5 % | 3.51e-5, order 1.98 | 1.38 |
| `Minmod` | 2-D flows that must hold a normal shock still, such as a nozzle or an inlet | it decays | 1.23e-4, order 1.34 | 1.07 |

The shock column comes from `cases/validation/unstructured/shock_isolation.py` (64 x 16 quadrangles, SSP-RK2, `shock_blend = 0.1`), the vortex column from `reconstruction.py --only vortex` and the tetrahedra from `volume.py` with the limiter set. In the [converging-diverging nozzle]({{root}}cases/cd-nozzle.html) on triangles split from quadrangles, with diagonals running across the shock, the shock position has a standard deviation of 0.042 with MC (the nozzle is 6 long), below 1e-5 with Van Leer and Minmod. On the Mach 2 wedge the three limiters give the shock angle within 0.02 degrees of the exact one, with 10-90 % widths of 3.5 (Minmod), 2.6 (Van Leer) and 2.3 (MC) cells.

With `shock_blend = "auto"` the relative pressure jump threshold is 0.1 for MUSCL and 0.2 for first order. Above the threshold, the flux blends toward HLL. At twice the threshold it uses HLL fully. A lower threshold adds dissipation earlier, which can reduce shock oscillations near the nose of a blunt body and broaden some shocks. Set `shock_blend = 0.2` to use the Cartesian threshold or `shock_blend = 0` to disable blending.

The solver computes limited gradients per cell, then reconstructs the left and right states in small batches of faces. It rotates the states into the face frame, evaluates the fluxes together and rotates the momentum flux back. Each cell gathers the stored fluxes in a fixed order. For bitwise comparisons, `FENICE_NO_FUSED=1` stores both reconstructed states for every face in a separate pass and `FENICE_NO_SIMD=1` selects scalar fluxes.

Run `python cases/validation/unstructured/reconstruction.py --only vortex` with the test executables built. On meshes with node displacements up to 12% of the spacing, the density error in the area-weighted L1 norm with the default limiter falls by factors of 4.27 on quadrangles and 4.02 on triangles from 80 to 160 subdivisions per side. These are short translations to t = 1 in a square of side 14 with transmissive boundaries.

## Volume meshes

`fenice.msh.box` writes boxes of each of the four cell types, with optional node displacements and rotation. A volume case names its six sides:

```python
from fenice.msh import box
box("box.msh", 32, 32, 32, cells="tet", jitter=0.15)   # patches left, right, bottom, top, back, front
```

Run `python cpp/tests/unstructured.py` for the checks. They cover a uniform stream on all four cell types, conservation between walls, a rotated mesh, restarts, thread counts and a box of hexahedra against the Cartesian 3-D solver, which agrees to roundoff at the same time step. Rotating mesh and state together gives the rotated result to roundoff for first order and for the viscous terms. The limiter of MUSCL acts on each velocity component by itself, so with it only rotations that permute the axes are exact.

Run `python cases/validation/unstructured/volume.py` for the convergence study on displaced nodes (15% of the spacing). The error is the volume-weighted L1 norm of the conserved variables at the cell centroids.

| Solution | Cells | Subdivisions per side | Observed orders |
|---|---|---|---|
| Gaussian density bump, translated | hexahedra | 16, 32, 64 | 2.03, 1.89 |
| Gaussian density bump, translated | tetrahedra | 8, 16, 32 | 1.61, 1.56 |
| Manufactured Navier-Stokes between walls | hexahedra | 8, 16, 32 | 2.05, 1.75 |
| Manufactured Navier-Stokes between walls | tetrahedra | 8, 16, 32 | 1.63, 1.53 |

The viscous solution on tetrahedra is below second order, and its observed order falls as the mesh is refined, on these displaced meshes. Displaced nodes leave the faces of a hexahedron not flat. Such a face is still treated with one area vector and one centroid, and the order on those meshes falls with refinement too. Hexahedra with flat faces stay close to second order.

## Parallel runs

With `use_mpi` every rank reads the whole mesh and keeps a contiguous block of the Morton order, two layers of neighbouring cells and the faces of its block and of the first layer. With `viscous_gradient = "quadratic"` it also keeps the faces of the second layer and a third layer of cell states. It computes the gradients of the first layer itself, so one exchange of cell states per stage is enough. Geometry and face order are those of the whole mesh: a run on any number of ranks gives the same bits as a serial one, in the fields, the snapshots and the checkpoints, and a checkpoint resumes on another number of ranks. Rank 0 gathers the field and writes the files. Each rank's memory still holds the mesh topology of the whole domain while it is read, and rank 0 keeps it.

## Laminar Navier-Stokes

Set `use_viscous = true` in `[physics]` with constant dynamic viscosity `mu` and Prandtl number `pr`. File meshes support `[source]` expressions evaluated at cell centroids. A steady source is sampled once. A source containing time is evaluated at the time of each integration stage.

The default `viscous_gradient = "linear"` uses unlimited least-squares gradients of velocity and temperature $T=p/\rho$. For a scalar $q$, let $\mathbf d$ point from the owner centroid to the neighbour centroid and let $\bar{\mathbf g}$ be the arithmetic mean of their gradients. The interior face uses

$$
\mathbf g_f = \bar{\mathbf g} +
\frac{q_R-q_L-\bar{\mathbf g}\cdot\mathbf d}{\mathbf d\cdot\mathbf d}\,\mathbf d .
$$

This enforces the measured difference along the line of centres even when that line is oblique to the face. The normal component of the temperature gradient gives the heat flux. The viscous energy flux includes the work of the traction at the mean velocity.

To fit curvature on the interior faces of a viscous file mesh, set

```toml
[numerics]
viscous_gradient = "quadratic"
```

This option works with either `reconstruction = "none"` or `"muscl"`. It leaves convection, limiting and the wall treatment unchanged. The fit uses differences to the distinct real cells one or two faces away, with inverse squared distance weights. The solver computes the weights once per mesh. At each stage it recovers the gradient and Hessian of each velocity component and of $T$.

The centre-line correction above gives the gradient at the midpoint of the two cell centres. To evaluate it at the face centroid, add the mean Hessian times the displacement from that midpoint to the face centroid. This correction vanishes when the two points coincide.

Both cells need a usable fit. The solver reverts to the linear face formula if either stencil lacks five independent differences in 2-D or nine in 3-D, or if the scaled fit is poorly conditioned. The condition check bounds the product of the Frobenius norms of the triangular factor and its inverse by 100. In 2-D the solver also rejects stretched cells with $P^2/(16 A)>3$, where $P$ is perimeter and $A$ is area. Boundary faces always use linear gradients. The quadratic option needs more storage per cell. Check convergence on the intended mesh, especially on thin layers or grids with many pyramids where fallback can be frequent.

Walls are adiabatic. A no-slip wall uses the prescribed wall velocity and the perpendicular distance from the cell centre. On a volume mesh the gradient of the velocity along a wall or an outlet is taken over both tangential directions. A slip wall carries only normal stress. Transmissive and pressure-outlet faces extrapolate velocity along the normal while retaining the tangential derivatives that produce cross-stream shear.

The time step uses a combined rate per cell. For cell area $V$ and face lengths $A_f$, the viscous contribution is $D\sum_f A_f/(V d_{n,f})$, where $D$ is the effective momentum or thermal diffusivity and $d_{n,f}$ is the normal centre spacing. Boundary spacing is twice the perpendicular distance to the face plane. On rectangles this gives $2D(1/\Delta x^2+1/\Delta y^2)$. Add the convective rate before taking the maximum over cells.

### Viscous verification

Run `python cases/validation/unstructured/viscous.py --check` to generate and check the three cases. Use `--docs` to regenerate the figure. All three use MUSCL, SSP-RK2 and CFL 0.30.

<img src="{{root}}img/unstructured_viscous.svg" alt="Triangle error against second-order decay, parabolic channel velocity and flat-plate profile against Blasius" style="width:100%">

* **Manufactured solution.** The viscous box has slip and no-slip walls. Splitting each square into two triangles gives 512, 2048 and 8192 cells. At time 0.05 the sum of the four conserved L1 errors is 0.005984, 0.001411 and 0.000361. The two observed orders are 2.08 and 1.97.
* **Poiseuille flow.** A constant streamwise momentum source of 0.0024 drives a unit-height channel from rest with viscosity 0.02 and transmissive ends. At time 30, the RMS difference from $u=0.06y(1-y)$ is 0.117% of the peak. The mean speed differs from 0.01 by 0.071%.
* **Flat plate.** The Mach 0.2 stream passes over a slip section from $x=-0.5$ to the leading edge at zero, then a no-slip plate. At time 15 and $x=1.00625$ the RMS velocity difference from [Blasius](https://ntrs.nasa.gov/api/citations/20010069266/downloads/20010069266.pdf#page=87) through similarity coordinate 6 is 2.82% of the free-stream speed. The local skin-friction coefficient is 0.010145, 8.37% above $0.664/\sqrt{Re_x}$.

## Output

The writing rank encodes the fixed mesh once per run and reuses it for each snapshot. Each snapshot stores shared points, cell connectivity and fields in a `.vtu` file. In `fenice.read_vtu(path)`, cell i uses indices from `connectivity` starting at the previous offset (zero for the first cell) and ending just before `offsets[i]`. Index `points` with that slice. The `types` array uses 5 for triangles, 9 for quadrangles, 10 for tetrahedra, 12 for hexahedra, 13 for prisms and 14 for pyramids.

A restart stores the five conserved components, time, step and mesh identity. Resume requires the same coordinates and indexed connectivity, and works on any number of ranks.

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
