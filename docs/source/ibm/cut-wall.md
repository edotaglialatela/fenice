---
title: The cut-cell wall
nav: The cut-cell wall
section: Immersed boundary
order: 15
---

> **In short.** `ibm_wall = cut` replaces the [ghost-cell wall](wall.html) by a conservative one. The cells the surface crosses keep their fluid part:
> a fluid fraction, the wetted fraction of each face and the wall segment inside them, all from one clip of the cell by the body. The wall carries the
> pressure and, with `use_viscous`, the shear of a no-slip adiabatic wall, and nothing else, so mass and energy are conserved to roundoff (a moving
> wall changes the energy by exactly the work it does). A static body in 2-D, or in 3-D a body extruded along z or a sphere, on a uniform or an
> adaptive mesh; a body on a prescribed path or driven by the flow (2-D, or in 3-D a sphere or a body extruded along z) on a uniform or an
> adaptive mesh; serial, OpenMP or MPI. The
> ghost-cell wall stays the default.

## Geometry

The body polygon (a circle is its regular 256-gon, an airfoil its section) is clipped against every cell square it crosses (`CutCell.hpp`). Per cell $c$ this gives
the fluid fraction $\alpha_c = |c\cap\Omega_f|/|c|$, the centroid $\mathbf x_c$ of the fluid part and its second moments; per face $f$ the wetted fraction $\beta_f$ and
the midpoint of the wetted part. The wall vector of a cut cell is defined by closure,

$$\mathbf L_c = -\sum_{f\in\partial c}\beta_f\,A_f\,\mathbf n_f ,$$

the length of the wall times its normal out of the fluid, so that every cut cell closes to one rounding and a uniform gas at rest has a zero residual. The wall
midpoint is the length-weighted midpoint of the clipped body edges. A polygon edge that lies on a grid line belongs to the fluid side.

* **Small cells** ($\alpha < 1/2$) take the full time step through a weighted state redistribution (below).
* **Slivers** ($\alpha < 0.05$: a thin film of fluid under a wall that runs nearly along a grid line) are linked to the neighbour across their most wetted face
  that is not small. The pair is one control volume: one state, one residual (the volume-weighted mean of the two, in which the shared face cancels) and one
  fit, while the sliver keeps its own faces and its true wall segment.

## Fluxes

The regular flux pass runs on the whole mesh, with the band's face states in place of the reconstructed ones and the fluxes of the faces round the wall kept (in 2-D on a uniform mesh the one-pass residual takes them; MUSCL-Hancock, the fourth-order flux, the positivity repairs, 3-D and the adaptive mesh store every face flux in two passes, with the same bits); the residual of every cut cell is then rebuilt from its wetted faces
and its wall:

$$\alpha_c V\,\mathbf R_c = -\sum_{f\in\partial c}\beta_f A_f\,\mathbf F_f - \bigl[0,\ p_w\mathbf L_c,\ 0\bigr]^\top + \bigl[0,\ \boldsymbol\tau_w\mathbf L_c,\ 0\bigr]^\top .$$

**Reconstruction next to the wall.** The cut cells and their neighbours are reconstructed from where their averages sit, the fluid centroids, by least squares over
the fluid cells of the $3\times3$ block, with the wall in the fit: on a slip wall zero normal velocity at each wall midpoint and the normal momentum balance
$\partial_n p = \rho\,\kappa\,u_t^2$; on a no-slip wall zero velocity. The slopes are limited (Barth-Jespersen) and the face states taken at the wetted midpoints.
The ghost cells such a stencil may read inside the body follow the curved-wall rule of `ibm_curvature` on a slip wall (in 2-D; in 3-D the plain ghost rule).

**Wall pressure.** With $\mathbf W_w$ the state extrapolated from the centroid to the wall midpoint and $p^*$ the star pressure of the reflective Riemann problem along
the wall normal,

$$p_w = p(\mathbf W_w) + \varphi\,\bigl(p^* - p(\mathbf W_w)\bigr),$$

where $\varphi$ is the shock-face weight of `shock_blend` applied to the largest relative pressure jump across the cell's wetted faces and across the wall
itself: the star pressure where a shock reaches the wall, the reconstructed pressure in smooth flow (the acoustic term of $p^*$ turns the small normal velocity
of a smooth flow at the wall into entropy). `shock_blend = 0` uses the star pressure everywhere.

**MUSCL-Hancock.** With `time_scheme = MUSCL-Hancock` every point state of a cell next to the wall (its wetted face midpoints and its wall midpoint) is advanced by half a step with the cell's own rate, the primitive form of the Euler equations at its centroid from its limited gradients, $\mathbf W_t = -(\mathbf u\cdot\nabla)\mathbf W - \bigl(\rho\,\nabla\cdot\mathbf u,\ \nabla p/\rho,\ \rho c^2\,\nabla\cdot\mathbf u\bigr)$, plus half a step of its body force and sources; a state that would lose positive density or pressure keeps its limited value. The other cells take the regular predictor, and the faces on the domain's sides keep its states. The wall pressure and the wall's transpiration are then those of the middle of the step. On the supersonic vortex the wall's pressure error with MUSCL-Hancock is 0.9 times that of SSP-RK2 at 160 cells per radius, observed order 2.0.

**Positivity fallback.** With `positivity_fallback = true` a stage that leaves a fluid cell with no density or pressure is repeated with first-order faces round it, as on the other walls. A band cell's side of a face next to a flagged cell is its cell value, and a flagged cut cell's wall state is its own state; a sliver and its master are flagged together, since they are one control volume. The scan skips the cells of the body, whose states the wall never reads. With every cell flagged the residual is that of the first-order scheme bit for bit. Two jets pulling apart at Mach 90 round a cylinder open a near vacuum at the wall: at CFL 0.6 with WENO3-Z the smallest pressure of the fluid ends at $-8\times10^{-4}$ without the key and stays positive with it.

**Viscous fluxes (`use_viscous`).** The velocity next to a no-slip wall is fitted by a quadratic that keeps every cell's average (the neighbours' averages, with their
second moments, as equations; zero velocity at the wall midpoints of the block), with $\mathbf u = 0$ imposed exactly at the midpoint of the control volume's own wall;
density and pressure keep zero normal gradients (adiabatic wall). On a face between two such cells the viscous flux is taken at the wetted midpoint, with the
mean of the two fits' gradients corrected along the line between the two centroids; on a face shared with an ordinary cell it is the flux of the regular viscous
sweep, bit for bit, so both cells receive the same flux. The wall shear $\boldsymbol\tau_w$ is the stress of the fit at the wall midpoint; a static adiabatic wall
does no work and conducts no heat, so the energy is untouched.

**Small cells.** Every Runge-Kutta stage's forward-Euler part $\hat{\mathbf U} = \mathbf U + \Delta t\,\mathbf R$ is redistributed before the stage's combination
(weighted state redistribution after Berger and Giuliani). A small cell's neighbourhood is itself and the neighbours toward the fluid along its wall normal (the
nearer direction first, then the other and the diagonal, a $2\times2$ block; the $3\times3$ block where those do not reach half a cell). The cell keeps a weight
$\alpha_i$ in its own neighbourhood, the others enter with $\beta_i = \min\bigl(1,\ (V_t - V_i)/\sum_r V_r/N_r\bigr)$, $V_t$ half a cell and $N_r$ the number of
neighbourhoods cell $r$ belongs to. Each neighbourhood gets its weighted average and a limited least-squares slope about its weighted centroid, and every cell is
set to $\alpha$ times its own neighbourhood's linear state plus $\beta/N$ times each other one's, at its own centroid. The update is conservative to roundoff, keeps
uniform and linear states, and lets the small cells take the time step of a whole cell.

## Time step and loads

The time step is that of the regular cells, except that a cut cell between half and a whole cell (not redistributed) counts its convective and viscous speeds with
$1/\alpha$. The force and moment on the body are the sums of the wall terms, $\mathbf F_f = \sum_c (p_w\mathbf L_c - \boldsymbol\tau_w\mathbf L_c)$, the monitor's
loads; on the Re = 40 cylinder they agree with a control-volume momentum balance of the field to $10^{-3}$.

## What is supported

A static body (a cylinder or polygon in 2-D or extruded along z, or a sphere) and a moving body (a cylinder or polygon in 2-D or extruded along z,
moving in x and y and turning about z; a sphere in 3-D;
prescribed or driven by the flow, as on [Moving bodies](moving-bodies.html)), on a uniform mesh or on the adaptive mesh (quadtree or octree);
serial, OpenMP or MPI, Euler, SSP Runge-Kutta or MUSCL-Hancock, any reconstruction, `flux_quadrature = midpoint`; with `use_viscous` the body must stay three
cells away from the x and y sides (a sphere from every side). `positivity_fallback` works with a static or prescribed body. Not available (the run stops with a message): `ibm_curvature`
itself (the curved-wall ghost values are always on), and an octree whose finest level would have more than $2^{31}$ cells.

On a 2-D mesh the wall's geometry and tables cover a window of the mesh round the body: the body's box of cells and eight cells more on every
side (the wall reads at most three cells beyond a cut cell). Every position in it is formed from the mesh's origin, so the window gives the
numbers of the whole mesh bit for bit, and the cells outside it are whole fluid cells.

Under MPI every rank holds the wall's tables and fetches the states of the cells within three cells of a cut cell (each residual
and each stage) and the residuals of the linked slivers' partners on other strips. It then runs the band fits, wall pressures and shear,
redistribution and links of the whole wall in the serial order, and writes only its own cells and faces. On a 3-D mesh the ranks share the
wall out instead: each fits only the band cells its own cells and faces read and balances only its own cut cells, and the wall pressure,
transpiration and traction of every cut cell are gathered and summed in the serial order. The states and the loads are those of the serial run
bit for bit, for any number of ranks (`features/ibm_ghost.py --check`).

In 3-D every layer of an extruded body repeats the 2-D cut cells (the z faces of a cut cell are wetted like its fluid fraction) and the
operations are those of the 2-D wall with the $3\times3\times3$ block: the band fit over the 26 neighbours with the wall rows of the block's
cut cells, the quadratic no-slip velocity fit with nine unknowns, the neighbourhoods of the small cells along the wall normal. Beyond a z side
of the domain a stencil sees the periodic image of a cell, or its mirror image (on a wall with the z velocity reversed), as the solver's own
ghost layers do; offsets are kept as whole cells plus the offset inside a cell, and the two images of an offset across a layer are added
together first, so that in a flow that does not vary along z every layer does the same arithmetic: with periodic z the layers stay equal bit
for bit and w stays exactly zero. The faces of the band on a z side take the fits' states too (with periodic z also the twin face across the
seam). The viscous sweep leaves out the faces between two band cells and the closed faces; the wall computes them from its fits.

A sphere is a closed triangulated surface (a subdivided icosahedron, edges at most a quarter of a cell, the vertices on the sphere) clipped
exactly to the cells. One rule decides every side test: a point on a grid plane counts as lying above it. The body is sliced by every grid plane
(the slice chained along the surface's edges) for the faces' wetted parts, each triangle is clipped to the cell boxes for the wall, and the
fluid fraction, centroid and second moments follow from the divergence theorem over the two; a body face lying on a grid plane is the wall of
the fluid cell beside it. The pressure balance of the band fit uses the sphere's own curvature, $1/r$ in every tangential direction.

## Moving and flow-driven bodies

The pose is fixed during a step, as for the [ghost-cell wall](moving-bodies.html). At the end of every step the wall is built again at the new pose,
together with the solid cells and the ghost values its stencils read; a body may travel at most half a cell in a step (the run stops otherwise).
A circle or a sphere spinning about its centre keeps its geometry: its spin moves the wall along itself and only changes the wall's velocity.

**During the step** the wall has the rigid velocity $\mathbf u_w$ of the body. The fits next to it work on the velocity relative to the rigid motion,
which is zero at a no-slip wall and has a zero normal part at a slip wall (for a circle or sphere the spin's normal part is taken out), and the
rigid motion's gradient is added back; the wall pressure's Riemann problem takes the normal velocity relative to the wall. As the wall is frozen
while the gas moves with it, it also carries the flux of its own state at its normal velocity (transpiration),

$$\alpha_c V\,\mathbf R_c \mathrel{-}= \mathbf U_w\,(\mathbf u_w\cdot\mathbf L_c) + \bigl[0,\ p_w\mathbf L_c,\ p_w\,\mathbf u_w\cdot\mathbf L_c\bigr]^\top,$$

so that a uniform state moving with the body has a zero residual in every cell. The pressure and the shear do the work $p_w\,\mathbf u_w\cdot\mathbf L_c$
and $\boldsymbol\tau_w\mathbf L_c\cdot\mathbf u_w$ on the gas.

**At the end of the step** the states are carried from the old geometry to the new one, conservatively:

* the convected part of the transpiration, $\Delta t\sum_s w_s\,\mathbf U_w(\mathbf u_w\cdot\mathbf L_c)$ with the time scheme's stage weights, is given
  back to the cell it left;
* the apertures of the faces of the cut cells averaged over the step, $\bar\beta_f = \int_0^1\beta_f(s)\,ds$ along the body's motion, enter as a
  volume per face, $\phi_f = -\Delta t\,(\bar\beta_f-\beta_f^{n})A_f\,\mathbf u_w\cdot\mathbf n_f$, passed between the face's two cells with the state
  of the cell that gives it, so a cell's volume changes by the swept volume of the wall. For a translating polygon the wetted length of a face is
  linear in $s$ between the instants where a vertex crosses the face's line or an edge passes an end of the face: the average is exact there and
  a uniform state moving with the body stays uniform to roundoff. A turning polygon and a sphere are averaged by the trapezoid rule on eight
  sub-intervals of the step (a sphere's face area varies smoothly; the volume a cell is not given is about 1/60 of what the two poses alone
  leave). The average over the two poses alone would miss the volume swept while a grid node enters or leaves the body, an error per step of
  order $(|\mathbf u_w|\Delta t/h)^2$ that does not shrink with the mesh at a fixed CFL number;
* every cell keeps its amount $\alpha V\mathbf U$ over its new volume; a cell the body covers gives its amount to its neighbour across its most
  wetted face; a cell the body uncovers takes a share of a neighbour's amount (the two take the state of their pooled amount over their pooled
  volume);
* the linked slivers' control volumes take one state and the small cells are redistributed.

Each of these moves amounts between cells, so mass and momentum are kept to roundoff and the energy changes by exactly the work of the wall. A body
driven by the flow takes the wall's force and moment of the first stage of the step (with MUSCL-Hancock those of its one residual, of the states predicted to the middle of the step, which the body law takes as such: see [Moving bodies](moving-bodies.html)). In 2-D the move works on the body's window, four cells
wider than a static body's and kept until the body's own window leaves it (a new window gives the same numbers); the solid cells and the ghost
cells change only where the body was or is. Under MPI every rank moves the whole wall on a view of the mesh
into which the cells the move reads are fetched from their owners, and stores its own cells: the states are those of the serial run bit for bit
for any number of ranks, and a checkpoint resumes bit for bit on another number of ranks.

A body extruded along z moves every layer as the 2-D wall moves its section: the x and y faces take the 2-D averaged apertures of the layer
and the rigid velocity at the face's wetted midpoint, and the z faces exchange nothing (the body has no z velocity). Every layer has the 2-D
wall's fluid fractions bit for bit, and the body law is the 2-D one (x, y and the angle about z). Its loads are totals over the depth $L_z$,
so its mass, inertia, springs and dampers are those of the whole depth: the 2-D values per unit depth times $L_z$.

## On the adaptive mesh

On the 2-D adaptive mesh the wall lives at the finest level. Its geometry is built once, on a window of the finest level round the body (the
body's box of cells and eight cells more on every side); every position in it is formed from the whole level's origin, so the window gives
the numbers of the whole level bit for bit. The wall's operations are those above, on that window, shared with the uniform mesh (`CutWall.hpp`).

The body band of the remesh keeps every cell within six finest cells of a solid or cut cell at the finest level: the wall reads up to three
cells from a cut cell, and the faces of its band cells read three more. The wall's cells are therefore leaves of one size, none of its faces is a
coarse-fine face, and the subcycling and its flux registers never meet it. The solid leaves of the finest level are the cells with no fluid
(a cut cell whose centre lies in the body is fluid); the coarser levels keep the centre test.

After each flux pass of the finest level, the faces of the band cells are computed again from the fits: the reconstruction's states, each band
cell's side replaced by its fit's value at the wetted midpoint, then the Riemann problems. The band leaves take their residuals from the wall,
and a sliver takes its control volume's. After every stage of the finest level the small cells are redistributed. A run starts only when the
wall is set up, and stops if a remesh ever undoes it. At level 0 the adaptive mesh gives the uniform wall's residual to roundoff; its body
forcing rounds the state through the primitive variables.

Under MPI every rank gathers the states of the wall's cells from their owners and runs the whole wall in the serial order, writing its own
leaves and the faces it computes. The sliver links and the redistribution gather what they read in the same way. The states and the loads are
those of the serial run bit for bit, for any number of ranks, and a checkpoint resumes bit for bit on another number of ranks
(`features/ibm_ghost.py --check`).

On the octree the 3-D wall works the same way, on a window of the finest level: the sphere's box of cells and eight cells more, or for a body
extruded along z the 2-D window of a layer through every layer (the window spans the whole of z whenever it reaches a z side, so the wall's z
images and the periodic seam are the level's). Its band is seven finest cells round the surface: a cell the wall reads lies up to three cells
(diagonally $3\sqrt3$ cells) from a cut cell, whose centre is within $\sqrt3/2$ of a cell from the surface. The faces of the band on a z side
of the domain take the fits' states too: across a periodic seam the twin face, on a z wall the boundary face with the side's ghost of the fit's
state. At level 0 the octree gives the uniform 3-D wall's residual to roundoff, and in a flow that does not vary along z an extruded body keeps
its layers equal and $w = 0$ bit for bit across the remeshes. Under MPI the ranks gather the zone's states as in 2-D but share the wall out:
each fits only the band cells its own leaves and faces read and balances only the cut cells it owns; the wall pressure, transpiration and
traction of every cut cell are then gathered and summed in the serial order. The redistribution runs on the whole zone on every rank. The
states and the loads are those of the serial run bit for bit for any number of ranks, and a checkpoint resumes bit for bit on another number
of ranks.

**A moving body on the adaptive mesh** (2-D bodies, and a sphere on the octree). The finest level takes $2^M$ substeps in a coarse step; the wall
follows the body after every one of them, with the move of the uniform mesh above on the substep's length and stage weights. Its window is the
body's and four finest cells more on every side, kept until the body's own window leaves it (the geometry does not depend on its window, so a
new window gives the same numbers). The body band is four finest cells wider than a static body's; it is remeshed round the body at the start
of a coarse step when the cells the wall and its ghost values read, widened by one finest cell, are not all finest leaves. That test depends
only on the pose and the leaves, so a resumed run remeshes at the same steps. The solid leaves and the ghost values are those of the
window's cells with no fluid. A body driven by the flow advances its law after every finest substep, over that substep, from the wall's loads of
the substep's first stage (with MUSCL-Hancock, of its one residual) (the coupling of the uniform mesh at the finest step), and the wall moves to the law's pose. Under MPI every rank moves
the whole wall from the states the move reads, gathered from their owners, and writes the copies it holds. The states are the serial run's
bit for bit for any number of ranks, and a checkpoint resumes bit for bit on another number of ranks. At level 0 a move gives the uniform
mesh's states to roundoff.

<details markdown="1">
<summary>Evidence for the cut-cell wall</summary>

| check | cut-cell wall | ghost-cell wall |
|---|---|---|
| closed $2\times2$ box, slip walls, cylinder, $t = 4$ (the box of the [ghost-wall properties](wall.html)) | mass $1.5\times10^{-13}$, energy $1.8\times10^{-12}$ at $320^2$ (roundoff, as without a body); a gas at rest stays exactly at rest | mass +0.36 % at $320^2$, first order in $h$ |
| the same box, viscous ($\mu = 2\times10^{-3}$), no-slip walls | mass and energy at the roundoff of the box without a body | — |
| Mach 2 wedge, exact oblique shock (`verification/ibm_wedge.py`), pressure error 2.5-5 cells above the face at 50, 100, 200, 400 cells per unit | 6.2e-4, 1.3e-4, 5.2e-5, 2.7e-5 (orders 1.3, 0.95: the nose's entropy spike, below) | 2.3e-2, 7.7e-4, 6.3e-5, 9.8e-6 |
| Mach 0.2 inviscid cylinder, entropy error at the wall at 20, 40 cells per diameter | 2.0e-3, 8.9e-4 | 2.5e-3, 1.3e-3 (with `ibm_curvature` 1.8e-3, 7.6e-4) |
| Mach 2 and Mach 10 cylinders of `verification/stress_shocks.py`, four schemes | every run finishes with $\rho, p > 0$ | Mach 10 with WENO5-Z diverges |
| Re = 40 cylinder, Mach 0.27, 10 % blockage (the case of `features/ibm_ghost.py --loads`), $C_d$ at 20, 40 cells per diameter | 1.937, 1.908 | 1.896, 1.884 |
| the same cylinder extruded along z (cubic cells, periodic z), $C_d$ at 20 cells per diameter | 1.935 (the 2-D cut wall 1.938) | — |
| sphere, Re = 20, Mach 0.3, in a channel (`features/ibm_sphere.py`), $C_d$ at 10, 20, 40 cells per diameter ($t = 30$, the last whole step) | 3.566, 3.610, 3.589 (a control-volume balance of the field 3.60-3.63 at 10 and 20) | 3.460, 3.514, 3.541 (3.51-3.53); first order, extrapolated 3.568 |
| adaptive mesh: the closed box (base $40^2$, finest $160^2$ and $320^2$, remeshes), slip, and viscous with no-slip walls | mass and energy at the roundoff of the same box without a body | — |
| adaptive mesh: Mach 0.2 inviscid cylinder, entropy error at the wall at 20, 40 finest cells per diameter | 2.0e-3, 9.0e-4 (the uniform mesh 2.0e-3, 8.9e-4) | — |
| adaptive mesh: Re = 40 cylinder, two levels, $C_d$ at 20, 40 finest cells per diameter | 1.946, 1.921 (+0.5 %, +0.7 % against the uniform mesh) | 1.910, 1.896 (+0.8 %, +0.7 %) |
| adaptive mesh: Mach 2 and Mach 10 cylinders, four schemes | every run finishes with $\rho, p > 0$ | — |
| octree: sphere in a closed box (base $16^3$, finest $32^3$ and $64^3$, remeshes), slip walls | mass and energy at the roundoff of the same box without a body | — |
| octree: the Re = 20 sphere (base $30\times15\times15$), $C_d$ at 10, 20 finest cells per diameter | 3.565, 3.616 (the uniform mesh at the same time 3.567, 3.620) | — |
| octree: the Re = 40 cylinder extruded along periodic z, two levels, $C_d$ at 20 finest cells per diameter | 1.951 (the 2-D uniform mesh 1.937, the 2-D adaptive mesh 1.946) | — |
| octree: Mach 2 sphere, MUSCL and WENO3-Z | every run finishes with $\rho, p > 0$ | — |
| moving: a cylinder and the gas moving together (Mach 0.3, periodic), the largest error of the state after two diameters at 20, 40 cells per diameter | slip $5\times10^{-12}$, $9\times10^{-9}$; no-slip $6\times10^{-12}$, $1.4\times10^{-11}$ (roundoff) | — |
| moving: the same with a sphere (one diameter, $32^3$ and $64^3$) | slip $3.0\times10^{-6}$, $3.4\times10^{-6}$; no-slip $4.3\times10^{-7}$, $1.9\times10^{-7}$ | — |
| moving: a cylinder (2-D) or sphere moving in a closed box | mass at the roundoff of the box without a body; the energy changes by the work of the wall to $10^{-12}$ | — |
| moving: Re = 40 cylinder (20 cells per diameter) and Re = 20 sphere (10 per diameter) moving through a gas at rest, against the same body at rest in the stream (periodic along the motion) | moving / at rest: $C_d$ 1.833 / 1.800 (+1.9 %) and 2.801 / 2.788 (+0.46 %); the step-to-step noise of $C_d$ about half the ghost wall's | moving: 1.847 and 2.786 |
| moving: Mach 2 cylinder and sphere started through a gas at rest | every run finishes with $\rho, p > 0$ | — |
| moving, extruded along z (two layers of cubic cells, periodic z) against the 2-D run: spring cylinder (10 per diameter), translating and turning airfoil, pitch and plunge airfoil; uniform and octree | every layer the 2-D fluid fractions bit for bit, no z momentum; body histories within 0.9 % of the largest displacement (octree 0.8 %), airfoil $C_d$, $C_l$ within 2.4 %; octree closed box: energy = work of the wall to $3\times10^{-14}$ | — |
| driven: a cylinder on a spring (`features/ibm_spring.py`) against the exact linear response of its impulsive start, frequency at mass ratios 10, 1, 0.3 (20 per diameter) | +0.04, +0.20, +0.32 % (+0.02, +0.11, +0.17 % at 40 per diameter); rms error of the trajectory 0.2, 1.1, 1.5 % of the amplitude (0.1, 0.8, 1.1 %) | −0.18, −0.81, −1.08 % (−0.06, −0.32, −0.50 %); 0.9, 5.1, 7.6 % (0.7, 1.2, 2.6 %) |
| driven: a cylinder released in a stratified gas (`features/ibm_gravity.py`), displacement of the sinking and the rising body at $t$ = 0.6, 0.9, 1.2 against the exact linear response | within 0.33 %, 0.56 % | within 0.63 %, 3.1 % |
| driven: a heavy cylinder (mass ratio 1000) in harmonic motion on a spring, the added mass from the in-phase wall force against the exact 1.0535 $\rho\pi R^2$ at 10, 20, 40, 80 per diameter | −1.39, −0.89, −0.47, −0.21 % (first order) | +1.22, +1.51, +0.51 % (10 to 40 per diameter) |
| driven: a cylinder released with a spin in a viscous gas (`features/ibm_spin_down.py`) | within 0.008 of $\omega_0$ from $t = 0.1$, 0.024 from $t = 0.01$ | — |
| adaptive mesh, moving: a cylinder or sphere moving in a closed box (2 levels) | 2-D: mass at the roundoff of the box without a body, energy = work of the wall to $2\times10^{-13}$; octree: mass $3\times10^{-14}$, energy = work to $10^{-12}$ | — |
| adaptive mesh, moving: a cylinder and the gas moving together (as above, base $40^2$ and $80^2$) | no-slip $5\times10^{-12}$, $1.3\times10^{-11}$; slip $2\times10^{-9}$, $1.2\times10^{-11}$ (roundoff) | — |
| adaptive mesh, moving: Re = 40 cylinder through a gas at rest, 2 levels | $C_d$ 1.8334 (the uniform mesh 1.8331) | — |
| adaptive mesh, moving: Mach 2 cylinder, MUSCL and WENO3-Z | every run finishes with $\rho, p > 0$ | — |
| adaptive mesh, driven: spring at mass ratios 10, 1, 0.3; a cylinder released in a stratified gas; spin-down | against the exact linear responses: frequency +0.04, +0.22, +0.34 %, amplitude +0.05, −0.06, +0.06 %, within 0.10, 0.53, 0.86 % of the amplitude of the uniform mesh's trajectory; displacement of the sinking and the rising body within 0.38 %, 0.45 %; spin-down within 0.005, 0.005, 0.008 of $\omega_0$ from $t = 0.1$ (heavy, neutral, light disk) | — |

On the Re = 40 cylinder the cut-cell drag converges at first order in $h$, as conservative cut-cell walls do on this flow; extrapolated, the two walls agree to
0.5 % (1.881 and 1.872). The steady state of the redistribution depends slightly on the time step: the shortened last step of a run moves $C_d$ by 0.5-0.7 %.
On the sphere the cut-cell drag is 3.1, 2.7 and 1.4 % above the ghost wall's at 10, 20 and 40 cells per diameter. The ghost wall's drag converges at
first order to 3.568; the cut wall's rises from 10 to 20 and falls from 20 to 40 cells per diameter (not yet in the range of a steady order), and at 40 it is
0.6 % above the ghost wall's extrapolated value.
On the adaptive mesh the drag of both walls moves by the same 0.5-0.8 % against the uniform mesh of the finest spacing: the coarser far field,
not the wall. On the octree the sphere's drag is within 0.1 % of the uniform mesh's.
On the Mach 2 wedge the cut wall makes an entropy spike in the first eight or so cells from the sharp nose, where the attached shock forms
(about 1 % in $\ln(p/\rho^\gamma)$ next to the wall, the same strength on every mesh). The flow along the inclined face crosses grid lines and spreads
it over more cells as the mesh is refined, so the error a fixed number of cells above the face falls only at order 1 or so; at a fixed distance
(0.05 to 0.10 from the face) it converges at second order (5.6e-6 at 400 cells per unit). With the face on a grid line the spike stays in the
first row and the error converges at order 2.5. The ghost wall makes no such spike on the inclined face. The shock blend of the wall pressure at
the nose makes 20-40 % of the spike; the slopes, their limiter and the redistribution of the small cells at the nose do not change it. Open.
For a moving body the trajectory and the drag are at least as close as the ghost wall's. The added mass of the cut wall is 0.9 % low at 20 cells per
diameter and converges at first order, the order of its drag; against the exact linear response of a cylinder in a gas (the added mass
$\rho\pi R^2 K_1(x)/(xK_0(x)+K_1(x))$, $x = sR/c$, builds up over the acoustic time, so a constant added mass is no reference for a body started
impulsively or released) the spring and gravity trajectories are within 1.5 % of the amplitude and 0.6 %. The radiation damping fitted on the heavy
cylinder settles about 15 % below the exact one (0.080 against 0.093 $\rho\pi R^2\omega$ at 40 and 80 per diameter): open. With a slip sphere moving
with the gas the error of the state ($3\times10^{-6}$ after one diameter) does not fall from $32^3$ to $64^3$: it is the error of the eight-interval
average of the apertures. A face's open fraction has a kink in time each time a vertex of the triangulated surface crosses the face's plane, several
per face and step, so a sampled average converges only as the square of the interval (16 intervals would give about $8\times10^{-7}$, 32 give
$2\times10^{-7}$ at 57 % more run time); eight are kept.
On the adaptive mesh a body driven by the flow gives the uniform mesh's trajectories. One more item remains open there: a moving
sphere rebuilds its triangulated geometry and the wall's fits after every finest substep, on every rank: the threads of a rank share that
work, but more ranks do not shorten it, and such a run takes a few times a static sphere's.

</details>

---

*Declarations: `fv/CutCell.hpp` (the geometry), `fv/CutWall.hpp` (the 2-D and 3-D wall's operations, uniform and adaptive mesh),
[`fv/Simulation.hpp`]({{root}}api/Simulation.html) (the uniform mesh's passes), `fv/CellFlux.hpp` (the adaptive mesh's).*
