---
title: Parameters
nav: Parameters
section: User guide
order: 30
header: Params.hpp
---

> **In short.** Every setting of a run is a `key = value` pair, listed here by topic with its default. To change one for a single run use
> `--set key=value`; to keep the change, put it in the case file. `fenice --case NAME --print-config` shows the value every key
> has for a case.

Every run is described by the same set of `key = value` parameters. They can
come from a test case's file (`cases/<case>/case.toml`, see
[Writing a test case]({{root}}guide/writing-cases.html)), the GUI, a `--config` file or
`--set` overrides (see [Getting started]({{root}}guide/getting-started.html)). Booleans accept
`true/false`, `1/0`, `yes/no` and `on/off`. Choice values accept either the GUI label or the
short alias shown in brackets.

## Units

The solver has no units of its own: any consistent set works. The brackets below give the SI unit of each value; a run in SI takes
metres, m/s, kg/m³, Pa, Pa s and seconds. Two things to know:

* **Temperature** is $T = p/\rho$, that is $R T$ in J/kg: multiply kelvin by the gas constant (287.05 J/(kg K) for air).
* **Many cases use unit values** (density, speed and size near 1), which gives the same coefficients at the same Reynolds and Mach numbers.
  To run such a case in SI change every value: the inlet, the start state, the end time, and the reference values of a `[[force]]` block.

`fenice.air` gives the values of real air (the workbench fills them in with
[Air in SI units]({{root}}guide/gui.html#air-in-si-units)):

```python
from fenice import air
T, p = air.standard_atmosphere(1000.0)                          # K and Pa at 1000 m
f = air.flow(speed=30.0, temperature=T, pressure=p, length=0.1)
f["mach"], f["reynolds"]                                        # 0.089, 1.9e5
f["params"]                                                     # rho_in, p_out, u_in, mu, gamma, pr, ...
```

`--check-case` warns when a run starts from a density or pressure more than ten times away from the inlet's.
`cases/validation/check_units.py` checks that a cylinder in air has the same drag and lift in SI and with unit values.

## Problem and mesh

| Key | Default | Meaning |
|---|---|---|
| `test_case` | `Sod Shock Tube` | Initial field and case-specific BCs (see [Test cases]({{root}}modules/TestCases.html)) |
| `Lx`, `Ly` | `1.0`, `1.0` | Domain size [m] |
| `mesh_file` | empty | MSH 4.1 ASCII path relative to the case file. Give each named boundary a `[[patch]]` table with `name` and `bc`, or set `patch.<name>` in `--set` or a `--config` file. See [Unstructured meshes](../modules/Unstructured.html). |
| `nx`, `ny` | `100`, `100` | Cells in x and y. Indices are 32-bit: a mesh with more than 2^31 - 1 faces (about 700 million cells in 3-D, a billion in 2-D) is refused at setup |
| `nz` | `1` | Cells in z; `1` is a 2-D run, `> 1` a 3-D run (2-D cases are extruded along z) |
| `Lz` | `1.0` | Domain depth [m] (3-D only) |

## Thermodynamics

| Key | Default | Meaning |
|---|---|---|
| `eos_type` | `Ideal Gas` | `Ideal Gas` or `Stiffened Gas` |
| `gamma` | `1.4` | Heat capacity ratio |
| `p_inf` | `0.0` | Stiffened-gas pressure constant [Pa] (ignored for an ideal gas) |

## Physics

| Key | Default | Meaning |
|---|---|---|
| `use_viscous` | `false` | Navier-Stokes viscous and heat fluxes. File meshes support laminar flow with constant `mu` and `pr` and adiabatic walls. |
| `use_les` | `false` | [Compressible LES]({{root}}turbulence/les.html) on a 3-D ideal-gas mesh, uniform or adaptive. Requires `use_viscous`. Immersed bodies and `use_amr` require `smagorinsky` or `wale`. |
| `use_channel_wall_model` | `false` | Equilibrium shear on both stationary `no_slip` y walls, from the velocity of the third cell. Requires periodic x and z, `ny` >= 6, positive viscosity and LES without IBM or AMR. |
| `ibm_wall_model` | `resolved` | Immersed wall shear from the no-slip fit or [`equilibrium`]({{root}}turbulence/les.html#equilibrium-wall-model) with an adiabatic compressibility correction and a target sample 2.5 projected grid spacings into the fluid. The latter requires `use_ibm`, LES and positive molecular viscosity (direct or from `reynolds`). |
| `les_model` | `smagorinsky` | Fixed `smagorinsky`, [`wale`]({{root}}turbulence/les.html#wale-model) (no eddy viscosity in plain shear, for resolved laminar layers) or the dynamic mixed `dmm1`, which is [experimental]({{root}}turbulence/les.html#dynamic-mixed-model). `dmm1` requires a uniform mesh, periodic boundaries on all axes and no immersed bodies. |
| `turbulence_model` | `none` | `sst`: the [k-omega SST model]({{root}}turbulence/sst.html) with a wall model at `no_slip` sides, at a body and at a road (a y side of type `moving_wall` with `v_in = 0`), for steady and unsteady mean flows. Requires `use_viscous`, a positive `mu`, and an ideal gas, on a uniform or adaptive mesh in 2-D or 3-D. A body may move, as prescribed or driven by the flow, in 2-D only; in 3-D it is fixed, and a section extruded along z cannot end on a `no_slip` side. |
| `turbulence_intensity` | `0.00052` | Turbulence intensity of the free stream, a fraction of the speed of (`u_in`, `v_in`): $k = \frac32 (Tu\,U)^2$ at the inlets and at the start (`turbulence_model = sst`) |
| `turbulence_viscosity_ratio` | `0.009` | Eddy viscosity over `mu` in the free stream: it sets $\omega$ at the inlets and at the start (`turbulence_model = sst`) |
| `mu` | `1e-3` | Dynamic viscosity [Pa s] |
| `reynolds` | `0` | If > 0, sets `mu` = `rho_in` `u_in` L / `reynolds`, with L the IBM chord (airfoil) or diameter (cylinder, sphere); 0 keeps `mu` |
| `pr` | `0.72` | Prandtl number |
| `use_bodyforce` | `false` | Constant body force |
| `gx`, `gy` | `0.0`, `-9.81` | Body-force acceleration [m/s²] |
| `gz` | `0.0` | Body-force acceleration along z [m/s²] (3-D only) |

## Source terms

The case file section `[source]`. The equations solved become $\partial U/\partial t + \nabla\cdot(F - F_v) = S$,
with $U = [\rho, \rho u, \rho v, \rho E, \rho w]$. Each key is a number or an expression of `x`, `y`, `z` (cell
centre), `pi`, `e`, the time `t` and the numeric run parameters, added to the residual of every stage. Without `t` it is
evaluated once (steady); with `t` it is evaluated at the time of each stage of the time scheme, in absolute simulation
time. They exist for code verification by the method of manufactured solutions, see
[Manufactured solutions]({{root}}cases/manufactured-solution.html); the cases of that page set them. They also run with the
immersed boundary, uniform or adaptive, serial or on MPI ranks: like the body force they are added in every cell, and the solid
cells are reset to rest after the step, so the source acts on the fluid only.

| Key | Default | Meaning |
|---|---|---|
| `source_rho` | `0` | Mass source $S_\rho$ [kg/m³/s] |
| `source_mx`, `source_my` | `0`, `0` | Momentum sources $S_{\rho u}$, $S_{\rho v}$ |
| `source_mz` | `0` | Momentum source $S_{\rho w}$ (3-D) |
| `source_E` | `0` | Total-energy source $S_{\rho E}$ |

## Boundary conditions

| Key | Default | Meaning |
|---|---|---|
| `bc_xmin`, `bc_xmax`, `bc_ymin`, `bc_ymax` | `wall` | One of `wall` (*Inviscid Wall (Slip)*), `no_slip` (*Viscous Wall (No-Slip)*), `moving_wall`, `vel_inlet` (*Velocity Inlet*), `massflow_inlet` (*Mass Flow Inlet*), `outlet` (*Pressure Outlet*), `transmissive`, `nonreflecting` (*Non-Reflecting Outlet*), `periodic` (periodic on both sides of an axis or neither). In 3-D a `wall` or `moving_wall` side along y may be the road [a body stands on]({{root}}ibm/wall.html#a-body-that-stands-on-the-road) |
| `bc_zmin`, `bc_zmax` | `periodic` | 3-D only: the $z = 0$ and $z = L_z$ sides, same choices. A `wall` side may be the plane of symmetry of [half a body]({{root}}ibm/wall.html#half-a-symmetric-body) |
| `u_in` | `0.0` | Inlet velocity / moving-wall x-velocity [m/s]; may be an expression of `t` |
| `v_in` | `0.0` | y-velocity of a velocity inlet, a moving wall and the free stream [m/s]; may be an expression of `t` |
| `p0_in` | `1.0` | Reservoir stagnation pressure for `total_inlet` file-mesh patches, in the same units as static pressure |
| `T0_in` | `1.0` | Reservoir stagnation temperature for `total_inlet`, in the solver convention $T=p/\rho$ (use $R T_0$ for dimensional data) |
| `rho_in` | `1.0` | Density of the gas entering through a velocity or mass-flow inlet [kg/m³]; also the IBM reference density; may be an expression of `t` |
| `p_out` | `1.0` | Outlet pressure [Pa]; also the IBM reference pressure and the far-field pressure of `nonreflecting`; may be an expression of `t` |
| `u_in_table`, `v_in_table` | *(empty)* | Optional CSV path with `t,value` columns for the inlet / wall velocity component; linearly interpolated, holding the first and last values outside the table range |
| `rho_in_table`, `p_out_table` | *(empty)* | Optional CSV path with `t,value` columns for inlet density or outlet pressure; linearly interpolated, holding end values outside the table range |
| `nrbc_sigma` | `0.28` | `nonreflecting`: relaxation of the pressure towards `p_out` ($\sigma$; 0: none) |
| `nrbc_beta` | `-1` | `nonreflecting`: the transverse terms count with the weight 1 - `nrbc_beta`, in [0, 1] (1: none, 0: full); negative: the Mach number averaged over the side |

Each test case sets its boundary conditions in its case file, and `--config` and `--set`
override them. See the [BC formulas]({{root}}modules/Boundaries.html).

## Numerical schemes

| Key | Default | Meaning |
|---|---|---|
| `riemann_solver` | `HLLC` | `HLLC`, `HLLC (Low-Mach Thornber)` [`lowmach`] |
| `muscl_limiter` | `auto` | `auto`, `Van Leer`, `MC`, `Koren`, `Minmod`, `Superbee` (case-insensitive); used with `reconstruction = muscl`. `auto` is Van Leer on a Cartesian mesh and MC on a file mesh. File meshes take `MC`, `Van Leer` or `Minmod`; Minmod holds a steady normal shock still on 2-D meshes, MC is the only one that stays second order on tetrahedra (see [Unstructured meshes]({{root}}modules/Unstructured.html)) |
| `reconstruction` | `none` | With `mesh_file`, choose `none` or `muscl` (least squares, limited by `muscl_limiter`). Cartesian options include `none` (first order: the cell states, Godunov), `muscl` (limited, 2nd order, limiter `muscl_limiter`), or `weno5` (WENO5-Z, 5th order; with midpoint quadrature a face takes the four-cell WENO3-Z stencil where its six cells are unavailable). `weno3` is a retired value (an error naming `weno5`). WENO5-Z needs `time_scheme` `SSP Runge-Kutta 3` (SSP Runge-Kutta 2 is rejected) and runs with AMR and on MPI ranks. With AMR it needs at least three base cells along a periodic axis. See [Schemes]({{root}}modules/Schemes.html) |
| `viscous_gradient` | `linear` | File-mesh viscous gradients. Choose `linear` for face neighbours or `quadratic` for a two-ring fit with local linear fallback. The latter requires `mesh_file` and `use_viscous = true`. See [Laminar Navier-Stokes]({{root}}modules/Unstructured.html#laminar-navier-stokes). |
| `flux_quadrature` | `midpoint` | Flux of a face: `midpoint` (the Riemann flux of the face-averaged states, second order in the flux balance in 2-D and 3-D whatever the reconstruction) or `fourth` (the states are the WENO face averages of the CONSERVED variables, reduced to face-centre values by the transverse second difference, `U - (1/24) d2_t U`, the Riemann solver runs on them and the flux is corrected back to a face average, `F + (1/24) d2_t F`: fourth order in space with `weno5`, one Riemann solve per face, conservative). Requires `reconstruction = weno5` and supports uniform and adaptive meshes with OpenMP and MPI. At level jumps the correction uses virtual averages and short upwind quadratics where admissible, with a fallback to the primitive reconstruction. Immersed bodies are unsupported. MPI runs also exclude mass-flow inlets and non-reflecting outlets. A face keeps the flux of the averaged states where the correction cannot be made (a side without ghost layers, a transverse neighbour that does not exist, the shock sensor of the Riemann solver firing, a non-positive density or pressure of a point value); a six-cell reconstruction whose density or pressure is not positive, or lies more than the width of its stencil's range outside that range, takes the two neighbouring cell states. The viscous terms, the source terms and the body force stay second order; initial data given at cell centres carry an `O(h^2)` error (the order shows with cell-averaged data, e.g. a restart file). See [Schemes]({{root}}modules/Schemes.html) |
| `use_muscl` | (none) | Retired key, still read for old case files: `true` means `reconstruction = muscl` (or the reconstruction given with it), `false` means `none`; `false` with `weno5` is an error. The solver prints a note. |
| `weno_epsilon` | `1e-6` | WENO smoothness-indicator regularisation, relative to the data of the stencil: $\varepsilon = \texttt{weno\_epsilon}\cdot\overline{c^2}$. Larger values weigh the stencils closer to the linear ones (more accurate at smooth extrema, less non-oscillatory) |
| `positivity_fallback` | `false` | **Experimental.** `weno5` on the uniform mesh and on the adaptive mesh, in 2-D and 3-D, with OpenMP threads and MPI ranks: after each time stage the new state is scanned, and if a cell has a density or a pressure of 0 or less, the stage is repeated with first-order faces (the two cell values as the states) on every face of those cells, and scanned again, until no new cell turns up (at most 8 passes; the run summary prints the number of passes). It costs one scan of the field per stage, and nothing else while no cell leaves the admissible set; with `false` the code of the stage is not touched. On the adaptive mesh the repair acts per level and stage on the owned leaves; a coarse leaf that loses positivity next to a finer level keeps the flux its coarse-fine faces got from the fine stage (those faces enter it through the flux register). With an immersed body a band cell's side of a face next to a flagged cell and a flagged cut cell's wall state are its cell value, a sliver and its master are flagged together, and the cells of the body are not scanned. Rejected with `flux_quadrature = fourth` and the other reconstructions. It does not guarantee a positive state: a cell that still has no density or pressure at `t_end` makes the run fail. It repairs the update, not the states of the faces: the cells that lose positivity (the vacuum two jets open round a cylinder at Mach 90) have positive face states when they do |
| `boundary_order` | `2` | `2`: the faces on a physical boundary are reconstructed through ghost layers (the boundary condition's own extension), second order (`muscl`, `weno5`; with AMR too: a leaf on a physical side takes its ghost layers from its own state and from the leaf or virtual cell behind it); on a viscous boundary face the cross derivatives are second order too, and the moving-wall ghost keeps the interior internal energy. `1`: the faces on a physical boundary keep the first-order ghost state (the behaviour of the references of the regression suite, which set it). With a first-order scheme (`reconstruction = none`) there is no reconstruction to extend and the order is 1 whatever was asked. See [manufactured solutions]({{root}}cases/manufactured-solution.html) |
| `time_scheme` | `auto` | `auto` (`SSP Runge-Kutta 2` with `reconstruction = muscl`, `Explicit Euler` otherwise), `Explicit Euler` [`euler`], `SSP Runge-Kutta 2` [`ssprk2`], `SSP Runge-Kutta 3` [`ssprk3`]. AMR runs accept all three. `MUSCL-Hancock` [`hancock`] is a retired value: an error that names `SSP Runge-Kutta 2`, the second-order default with MUSCL. |
| `cfl` | `0.5` | CFL number |
| `shock_blend` | `auto` | Uses 0.1 for MUSCL on a file mesh and 0.2 otherwise. A numeric value overrides the threshold. A face whose pressure jump `abs(pR - pL) / min(pL, pR)` exceeds this blends its HLLC flux toward HLL (fully at twice the value). The sensor reads the face's own two states, so there is no extra stencil. 0 switches it off |

## Run control and output

| Key | Default | Meaning |
|---|---|---|
| `t_end` | `0.005` | End time [s] |
| `save_interval` | `1` | Snapshot + checkpoint every N steps |
| `write_interval_time` | `0` | If > 0, clip steps to snapshots at exact multiples of this time interval [s] (0: off); each such snapshot also writes a checkpoint |
| `dt_max` | `0` | Maximum physical time step [s] (0: off), applied in addition to the CFL limit and exact-time output clipping |
| `resume` | `false` | Continue from `<case>_restart.npz` (also with AMR: the leaves are restored exactly) |
| `output_root` | `<repo>/results` | Parent of the per-case output folder |
| `max_steps` | `0` | Stop after N steps (≤ 0: run to `t_end`) |
| `dump_state` | *(empty)* | Write the final state to this `.npz` (regression tests) |
| `monitor_interval` | `0` | Append the mass, kinetic and total energy (domain averages; on the adaptive mesh times the volume of a base cell, see [Monitor]({{root}}modules/IO.html#monitor-monitor_interval)), and with IBM the body loads (Fx, Fy, Cd, Cl, Cm), to `<case>_monitor.csv` every N steps (0: off) |
| `vtk_format` | `binary` | VTK data arrays: `binary` (inline base64 Float32: about half the size, faster to write) or `ascii` (plain text). Both are valid XML; `fenice.read_vtr` (Python package) reads either |

## Parallelism

| Key | Default | Meaning |
|---|---|---|
| `use_mpi` | `false` | Run under MPI (re-launch with `mpiexec`) |
| `n_cpus` | `2` | Number of MPI ranks |
| `device` | `cpu` | `gpu`: the time steps run on the [graphics card]({{root}}guide/performance.html#graphics-card) (a build with `FV_GPU`, one process, uniform and refined meshes, bodies at rest); a setting it does not cover is an error |
| `gpu_precision` | `mixed` | `mixed`: the fluxes in single precision, the state and its update in double; `double`: everything in double, with the bits of the CPU |

The OpenMP thread count is set with `--threads` or `OMP_NUM_THREADS`.

## Immersed boundary

| Key | Default | Meaning |
|---|---|---|
| `use_ibm` | `false` | Enable the immersed obstacle |
| `ibm_shape` | `Cylinder` | `Cylinder` or `Sphere` (identical in 2-D; in 3-D a ball, or a cylinder through the whole depth), `NACA dddd` (4-digit section, e.g. `NACA 2412`) `Airfoil` (from `ibm_file`) or `Surface` (3-D only: the closed triangulated surface of `ibm_file`); case-insensitive. Airfoils are extruded along z in 3-D |
| `ibm_radius` | `0.1` | Radius [m] (cylinder, sphere) |
| `ibm_cx`, `ibm_cy` | `0.5`, `0.5` | Centre [m]; for an airfoil, the quarter-chord point; for a surface, where the origin of its file goes |
| `ibm_file` | (empty) | `Airfoil`: Selig or Lednicer coordinate file (UIUC format), or any closed polygon that does not cross itself, one `x y` per line (scaled to the width `ibm_chord`, see [the wall]({{root}}ibm/wall.html)); a relative path is looked up next to the case's `case.toml`, then in the current folder. `Surface`: an STL file, binary or text |
| `ibm_chord` | `1.0` | Airfoil chord [m] (the file is normalised to unit chord first). `Surface`: the reference length of the Reynolds number and of the moment coefficient; it does not scale the body |
| `ibm_aoa` | `0.0` | Airfoil angle of attack [deg], positive nose up for a flow along +x; rotation about the quarter chord (a surface: about the z axis through its file's origin) |
| `ibm_scale` | `1.0` | `Surface`: metres per unit of the file (`0.001` for a file in millimetres) |
| `ibm_area` | `0.0` | `Surface`: reference area of the force and moment coefficients [m^2]; `0` takes `ibm_chord` squared |
| `ibm_cz` | `0.5` | Sphere centre z, or the z of a surface's file origin [m] (3-D only) |
| `ibm_vx`, `ibm_vy`, `ibm_vz` | `0.0`, `0.0`, `0.0` | Prescribed translation velocity of the body [m/s], constant, from its placement at t = 0. Any nonzero value (or `ibm_omega`) makes the body move: uniform or adaptive mesh (serial or MPI, the same bits for any rank count), 2-D, or a sphere in 3-D, uniform or octree (translation, `ibm_vz`, and spin, `ibm_omega`, `ibm_omega_x`, `ibm_omega_y`), a surface from an STL file (the same: it turns about its file's origin), or a body extruded along z (translation in x and y, rotation about z: `ibm_vz`, `ibm_omega_x`, `ibm_omega_y` must be 0); a resumed run continues bit for bit, also on another rank count (the checkpoint keeps the pose the geometry was last built at and, for a body driven by the flow, its position, velocity and last acceleration). The pose is fixed during a step and the wall carries the velocity of the rigid motion; the wall is built again at the end of every step (on an adaptive mesh, of every finest substep), and a body may not travel more than half a cell (half a finest cell) in a step |
| `ibm_omega` | `0.0` | Prescribed angular velocity of the body [rad/s], counter-clockwise, about (`ibm_cx`, `ibm_cy`) (the quarter chord of an airfoil); a circle only translates (with `ibm_inertia` > 0 it is the initial angular velocity of a rotation driven by the flow). For a sphere in 3-D it is the component about the z axis through its centre (the sphere does not change, the wall carries the velocity $\boldsymbol\omega\times\mathbf r$); for a `Surface`, about the z axis through its file's origin |
| `ibm_omega_x`, `ibm_omega_y` | `0.0`, `0.0` | The other two components of the prescribed angular velocity of a sphere or a `Surface` in 3-D [rad/s], about the axes through its centre (the origin of the surface's file): with `ibm_omega` they give the axis and the speed of the turn; `ibm_omega_from` / `ibm_omega_until` window all three. For a body whose rotation the flow drives (a sphere with `ibm_inertia`, a `Surface` with `ibm_density`): the initial spin |
| `ibm_omega_from`, `ibm_omega_until` | `0.0`, `0.0` | Times between which the prescribed rotation `ibm_omega` runs; outside them the angle is held (a pitch-up to a fixed incidence: `ibm_omega = -w` from `t0` to `t0 + T` gives a nose-up change of `w T` rad, nose-up being clockwise). `ibm_omega_until = 0.0`: the rotation never stops. Need `ibm_omega` |
| `ibm_mass` | `0.0` | Mass of the body [kg per unit depth in 2-D, kg in 3-D; a body extruded along z: the mass of the depth `Lz`, its loads being totals over `Lz`, and likewise its inertia, springs and dampers]. Above zero the body is driven by the flow instead of following a prescribed motion: its translation is free, `ibm_vx`, `ibm_vy`, `ibm_vz` are then its initial velocity, and each step the wall's loads of the first stage (the force on the body, summed in a fixed global order, the same bits for any rank count or thread count; with AMR those of every finest substep) advance it with a second-order explicit update (Adams-Bashforth for the velocity, trapezoid for the position). A body driven by the flow runs with a Runge-Kutta or Euler time scheme, no `positivity_fallback`, no `ibm_omega`. A body that travels more than half a cell in a step stops the run; the loose coupling is tested down to a body 0.3 times as heavy as the fluid it displaces |
| `ibm_inertia` | `0.0` | Moment of inertia of a body whose rotation is driven by the flow [kg m^2 per unit depth in 2-D], about (`ibm_cx`, `ibm_cy`); > 0 frees the rotation of a polygon or a cylinder (2-D, or extruded along z: about z) or of a sphere (3-D, a scalar inertia about its centre, `ibm_omega`, `ibm_omega_x`, `ibm_omega_y` the initial spin). The body is pinned at its placement (`ibm_mass` = 0) or also free to translate (a cylinder or a sphere about its centre; any 2-D body with `ibm_cm_x`, `ibm_cm_y`) |
| `ibm_density` | `0.0` | `Surface`: density of the body [kg/m^3]. Above zero the body is free to move and to turn about every axis: its mass, its centre of mass and its inertia come from the shape (the run prints them), and it turns about the centre of mass; `ibm_vx`, `ibm_vy`, `ibm_vz` and `ibm_omega_x`, `ibm_omega_y`, `ibm_omega` are its initial velocity and spin. In place of `ibm_mass` (which frees the translation only), see [moving bodies]({{root}}ibm/moving-bodies.html) |
| `ibm_cm_x`, `ibm_cm_y` | (unset) | 2-D (or a body extruded along z), a body whose translation and rotation are both driven (`ibm_mass` > 0 and `ibm_inertia` > 0): the centre of mass relative to the pivot [m], in the body frame (an airfoil: x along the chord toward the trailing edge, y normal to it, turned with `ibm_aoa`; otherwise the mesh axes at the placement). Set both. A polygon that translates and turns needs them (`0 0`: centre of mass at the pivot). `ibm_vx` / `ibm_vy`, `ibm_stiff_*` and `ibm_damp_*` act on the pivot. `ibm_inertia` stays the inertia about the pivot and must exceed `ibm_mass` times the squared offset |
| `ibm_stiff_theta`, `ibm_damp_theta` | `0.0`, `0.0` | Torsional spring [N m/rad per unit depth] pulling the angle back to zero and torsional damper [N m s/rad]: the moments `-k theta` and `-c omega` on a rotation driven by the flow (need `ibm_inertia`) |
| `ibm_stiff_x`, `ibm_stiff_y`, `ibm_stiff_z` | `0.0`, `0.0`, `0.0` | Spring stiffness of a body driven by the flow [N/m per unit depth in 2-D]: the force `-k x` pulls it back to its placement along each axis (needs `ibm_mass`) |
| `ibm_damp_x`, `ibm_damp_y`, `ibm_damp_z` | `0.0`, `0.0`, `0.0` | Damping coefficient of a body driven by the flow [N s/m per unit depth in 2-D]: the force `-c v` along each axis (needs `ibm_mass`). With `use_bodyforce` the weight `m g` acts on the body (the buoyancy comes from the pressure the wall sees; checked against the exact linear response of a cylinder released in a stratified gas: `ibm_gravity.py`; a sphere in 3-D: `ibm_gravity3d.py`; the ghost values inside the body follow the hydrostatic gradient of the gas, see the wall page) |
| `ibm_method` | (none) | Retired key, still read for old case files: the cut-cell wall is the only wall. `auto` is accepted and does nothing; any other value is an error. |
| `ibm_curvature` | (none) | Retired key, still read for old case files: the ghost values a slip wall's stencils read inside a 2-D body always follow the wall's curvature. `true` is accepted and does nothing; `false` is an error. |
| `ibm_wall` | (none) | Retired key, still read for old case files: the cut-cell wall is the only wall (see [the wall]({{root}}ibm/wall.html)). `cut` is accepted and does nothing; any other value (`ghost`) is an error. |

## Solution mapping (hot start)

| Key | Default | Meaning |
|---|---|---|
| `use_hot_start` | `false` | Initialise by mapping a checkpoint onto this mesh |
| `hot_start_file` | *(empty)* | Source `.npz` checkpoint: of a uniform run (2-D or 3-D) or of an AMR run (a 2-D quadtree for a 2-D run, a 3-D octree for a 3-D run; any number of levels; its leaves are read as the finest-level field) |
| `hot_start_src_nx`, `hot_start_src_ny` | `0` | Source grid size for legacy files without metadata |

## Adaptive mesh refinement

| Key | Default | Meaning |
|---|---|---|
| `use_amr` | `false` | Adaptive mesh refinement on leaf cells, in 2-D (quadtree) and 3-D (octree, `nz > 1`). Periodic and mass-flow boundaries, IBM, viscous terms, body force, source terms and MPI are supported. `nx`, `ny` (and `nz`) are the level-0 mesh (any size). With `use_ibm` the body is kept at the finest level |
| `amr_max_level` | `2` | Refinement levels above the base mesh |
| `amr_indicator` | `density+velocity` | Variables whose variation across faces drives the refinement: `density`, `velocity` (the speed), `pressure`, or several joined by `+`. Use the speed for vortical, nearly incompressible flow such as a wake, where the density hardly varies |
| `amr_criterion` | `0.1` | Relative variation of a variable across a face that flags both cells |
| `amr_refine_threshold` | `0.15` | Refine a leaf when its smoothed indicator reaches this |
| `amr_derefine_threshold` | `0.1` | Join four siblings when the indicator of their parent cell is below this (must not exceed the refine threshold) |
| `amr_diffusion` | `2` | Smoothing iterations of the indicator: the refined band extends about this many cells beyond the flagged ones |
| `amr_refine_every` | `3` | Remesh every N coarse steps; keep N at most 3 / (2^M CFL v/S) for a feature of speed v ([choosing the interval](../modules/AMR.html#error-indicator)) |
| `amr_init_levels` | `0` | Uniform pre-refinement levels at t = 0 |
| `amr_force_box` | (empty) | `x0 x1 y0 y1` (3-D: also `z0 z1`; four values span every z): the leaves that overlap this box stay at `amr_max_level` whatever the indicator says, a static refined region, for example round a body and its wake in an LES. Empty: none |
| `amr_refine_ibm` | (none) | Retired key, still read for old case files: with `use_ibm` the body is always kept at the finest level (leaves touching the body and the band the wall reads, six finest cells round the solid and cut cells in 2-D and seven in 3-D, are refined to `amr_max_level` from t = 0 and never joined; the deep interior is not refined). `true` is accepted and does nothing; `false` is an error. |

{{api}}
