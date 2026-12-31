---
title: The immersed-boundary wall
nav: The wall
section: Immersed boundary
order: 10
---

> **In short.** A body is placed on the Cartesian mesh without meshing it (`use_ibm`). Every cell the surface crosses is cut exactly: it keeps
> its fluid part, the open part of each of its faces and the piece of wall inside it. The wall pushes on the gas with its pressure (and, with
> `use_viscous`, its shear) and lets nothing through, so mass and energy are conserved to roundoff, and the force on the body is exactly what the
> gas loses. Cells too small for the time step share their update with their neighbours. The same wall runs in 2-D and 3-D, on uniform and
> adaptive meshes, for fixed bodies and for bodies that move ([Moving bodies](moving-bodies.html)), serial, OpenMP or MPI.

<img src="{{root}}img/ibm_cut_overview.svg">

*A cylinder on the mesh. White cells are untouched: the regular scheme runs there. The cells the wall crosses keep their own fluid volume
(teal), or, when less than half of the cell is fluid, share their update with their neighbours (orange). A thin film of fluid under the wall
(a sliver, red) is merged with a neighbour into one control volume. The body's cells carry no gas; those within reach of a stencil hold
ghost values (light grey).*

## The problem

Let $\Omega$ be the computational box, $\Omega_b \subset \Omega$ the body, $\Gamma = \partial\Omega_b$ its surface with the unit normal $\mathbf n$ pointing
**into the fluid**, and $\Omega_f = \Omega\setminus\overline{\Omega_b}$. In $\Omega_f$ the solver integrates the compressible Navier-Stokes equations (the Euler equations
for `use_viscous = false`)

$$\partial_t \mathbf U + \nabla\!\cdot\!\mathbf F(\mathbf U) = \nabla\!\cdot\!\mathbf F_v(\mathbf U,\nabla\mathbf U) + \mathbf S, \qquad
\mathbf U = \bigl[\rho,\ \rho\mathbf u,\ \rho E\bigr]^\top,$$

with the fluxes of the [Physics]({{root}}modules/Physics.html) page and $\mathbf S$ the body force and source terms. On $\Gamma$ the wall conditions are

$$\begin{aligned}
\text{no-slip, adiabatic } (\texttt{use\_viscous}):\quad & \mathbf u = \mathbf u_w,\quad \partial_n T = 0, \\
\text{slip (inviscid)}:\quad & (\mathbf u-\mathbf u_w)\cdot\mathbf n = 0,
\end{aligned}$$

where $\mathbf u_w(\mathbf x,t)$ is the velocity of the wall: zero for a fixed body, the rigid-body velocity of a moving one. The loads the fluid exerts on the body are

$$\mathbf F_f = -\oint_\Gamma \bigl(p\,\mathbf n - \boldsymbol\tau\,\mathbf n\bigr)\,\mathrm dS, \qquad
M_z = -\oint_\Gamma (\mathbf x-\mathbf x_{\rm ref})\times\bigl(p\,\mathbf n - \boldsymbol\tau\,\mathbf n\bigr)\,\mathrm dS .$$

## Bodies

* **Circle / sphere.** In 2-D `Cylinder` and `Sphere` are the same circle, whose polygon is regular: 256 sides, doubled until none is longer than a finest cell. In 3-D, `Sphere` is a ball centred at
  (`ibm_cx`, `ibm_cy`, `ibm_cz`), and `Cylinder` is a circular cylinder running through the whole depth along z.
* **Airfoil.** A closed polygon (`Geometry.hpp`): a `NACA dddd` section from the 4-digit formulas (closed trailing edge, 200 cosine-spaced points per surface), or
  `Airfoil` read from `ibm_file` in the Selig or Lednicer format of the UIUC database. The section is normalised to unit chord, scaled to `ibm_chord`, rotated by
  `ibm_aoa` (nose up) about its quarter chord and placed with the quarter chord at (`ibm_cx`, `ibm_cy`). In 3-D it is extruded along z.
  The file need not be an airfoil: any closed polygon that does not cross itself is a body, a concave one included (the V of the
  [university-logo case]({{root}}cases/ibm-blast-logo.html)). A case reads one polygon, one loop; a body of several pieces is joined by zero-width slits that cancel in the
  area and in the inside test, as the V and its two dots are there.
* **Surface.** In 3-D, `ibm_shape = "Surface"` reads any closed triangulated surface from an STL file (`Surface.hpp`): scaled by `ibm_scale`, turned nose up by `ibm_aoa`
  about the z axis through the file's origin, and moved so that this origin sits at (`ibm_cx`, `ibm_cy`, `ibm_cz`). It may be concave, hollow or in several separate parts.
  The run stops, naming the place, if the surface has a hole, an edge shared by more than two triangles or neighbours of opposite orientation, or if it leaves the domain
  (one y side and one z side may cut it: [half a body](#half-a-symmetric-body)); a part that is inside out is turned. Crossings of the surface with itself are not searched for. The body may [move and turn]({{root}}ibm/moving-bodies.html) in any direction, and it must stay three cells away from
  every other side of the domain with `use_viscous`. Triangles larger than a cell are clipped exactly; a curved wall needs edges no longer than about a cell, or the flow sees its facets.
  A part thinner than about two cells is not resolved.

A sharp trailing edge is only a few cells thick, so airfoil lift converges slowly with the grid; resolve the chord with at least ~60 cells.

## The wall at a glance

Each residual evaluation does five things on top of the regular scheme:

1. **Geometry** (once for a fixed body; after every step for a moving one). Every cell the surface crosses is clipped by the body: its fluid fraction $\alpha$,
   the open fraction $\beta$ of each face, and its wall vector $\mathbf L_c$.
2. **States next to the wall.** The cut cells and their neighbours are reconstructed from where their averages really sit, with the wall condition in the fit.
3. **Fluxes.** Each cut cell sums the fluxes through the open parts of its faces and the pressure (and shear) of its piece of wall.
4. **Small cells.** What a stage changes in the cells with less than half their volume is shared with their neighbours, so the whole mesh keeps the time step of a whole cell.
5. **Loads.** The force and moment on the body are the sums of the wall terms of step 3.

The body's own cells take no part in the balance. Those that a reconstruction stencil can reach hold ghost values (below), so the regular scheme can run
on the whole mesh unchanged.

## A cut cell

<img src="{{root}}img/ibm_cut_cell.svg">

*One cut cell. Its fluid part has the volume $\alpha_c V$; each face is open over the fraction $\beta_f$ of its area (thick); the wall inside it has the
length and outward normal of $\mathbf L_c$. Nothing but pressure and shear crosses the wall.*

The body polygon is clipped against every cell square it crosses (`CutCell.hpp`). Per cell $c$ this gives the fluid fraction $\alpha_c = |c\cap\Omega_f|/|c|$,
the centroid $\mathbf x_c$ of the fluid part and its second moments; per face $f$ the wetted fraction $\beta_f$ and the midpoint of the wetted part. The wall
vector is defined by closure,

$$\mathbf L_c = -\sum_{f\in\partial c}\beta_f\,A_f\,\mathbf n_f ,$$

the length of the wall times its normal out of the fluid, so every cut cell closes to one rounding and a gas at rest has a zero residual. The wall
midpoint $\mathbf x_w$ is the length-weighted midpoint of the clipped body edges. A polygon edge that lies on a grid line belongs to the fluid side. A vertex
closer to a grid line than the roundings of a coordinate (64 of them) lies on it, so a body that touches a line does not cross it, at any scale and place.

* **Small cells** ($\alpha < 1/2$) take the full time step through a weighted redistribution of their change (below); with viscosity their own-cell momentum terms are implicit.
* **Slivers** ($\alpha < 0.05$: a thin film of fluid under a wall that runs nearly along a grid line) are linked to the neighbour across their most wetted face
  that is not small. The pair is one control volume: one state, one residual (the volume-weighted mean of the two, in which the shared face cancels) and one
  fit, while the sliver keeps its own faces and its true wall segment.

{{widget:cutCell}}

## Fluxes and the wall terms

The regular flux pass runs on the whole mesh, with the face states round the wall replaced by the wall's own (next section). The residual of every cut cell is
then rebuilt from its wetted faces and its wall:

$$\alpha_c V\,\mathbf R_c = -\sum_{f\in\partial c}\beta_f A_f\,\mathbf F_f - \bigl[0,\ p_w\mathbf L_c,\ 0\bigr]^\top + \bigl[0,\ \boldsymbol\tau_w\mathbf L_c,\ 0\bigr]^\top .$$

The mass and energy rows have no wall term: a fixed wall lets no gas through and does no work. The cells round the
wall go face by face, on uniform and adaptive meshes alike; the cells away from it are swept in [blocks]({{root}}modules/AMR.html#blocks-of-regular-leaves), with the same bits.

**Reconstruction next to the wall.** The cut cells and their neighbours are reconstructed from where their averages sit, the fluid centroids, by least squares over
the fluid cells of the $3\times3$ block ($3\times3\times3$ in 3-D), with the wall in the fit: on a slip wall zero normal velocity at each wall midpoint and the normal
momentum balance $\partial_n p = \rho\,\kappa\,u_t^2$ ($\kappa$ the wall's curvature); on a no-slip wall zero velocity. The slopes are limited (Barth-Jespersen) and the
face states taken at the wetted midpoints.

**Wall pressure.** With $\mathbf W_w$ the state extrapolated from the centroid to the wall midpoint and $p^*$ the star pressure of the reflective Riemann problem along
the wall normal,

$$p_w = p(\mathbf W_w) + \varphi\,\bigl(p^* - p(\mathbf W_w)\bigr),$$

where $\varphi$ is the shock-face weight of `shock_blend` applied to the largest relative pressure jump across the cell's wetted faces and across the wall
itself: the star pressure where a shock reaches the wall, the reconstructed pressure in smooth flow (the acoustic term of $p^*$ would turn the small normal velocity
of a smooth flow at the wall into entropy). `shock_blend = 0` uses the star pressure everywhere. Where the gas leaves the wall fast (the expansion round a sharp
corner) the HLLC star pressure, linear in $u_n$, can fall below zero, and the wall then pulls on the gas. This is kept: it holds the cells by the wall away from
vacuum, where a wall pressure kept at zero or above stalls the time step in a flow that tears away from a body. At the base corners of the Mach 2 wedge
(`verification/ibm_wedge.py`) 1.5 % (50 cells per unit) and 0.8 % (100) of the wall pressures are negative; zero in their place would raise the drag by 1.2 % and 0.6 %.

**Viscous fluxes (`use_viscous`).** The velocity next to a no-slip wall is fitted by a quadratic that keeps every cell's average (the neighbours' averages, with their
second moments, as equations; zero velocity at the wall midpoints of the block), with $\mathbf u = 0$ imposed exactly at the midpoint of the control volume's own wall;
density and pressure keep zero normal gradients (adiabatic wall). On a face between two such cells the viscous flux is taken at the wetted midpoint, with the
mean of the two fits' gradients corrected along the line between the two centroids; on a face shared with an ordinary cell it is the flux of the regular viscous
sweep, bit for bit, so both cells receive the same flux. With the default `ibm_wall_model = "resolved"`, the wall shear $\boldsymbol\tau_w$ is the stress of the fit at the wall midpoint. In 3-D Smagorinsky LES the [equilibrium wall model]({{root}}turbulence/les.html#equilibrium-wall-model) can replace its tangential component. With the 2-D [k-omega SST model]({{root}}turbulence/sst.html) that wall model always gives the shear, and the flow slides
along the wall in the fits: $\mathbf u\cdot\mathbf n = 0$ there, as on a slip wall.

**Positivity fallback.** With `positivity_fallback = true` a stage that leaves a fluid cell with no density or pressure is repeated with first-order faces round it, as
elsewhere in the mesh. A band cell's side of a face next to a flagged cell is its cell value, and a flagged cut cell's wall state is its own state; a sliver and its master
are flagged together. With every cell flagged the residual is that of the first-order scheme bit for bit. Two jets pulling apart at Mach 90 round a cylinder open a near
vacuum at the wall: at CFL 0.6 with WENO5-Z ($60^2$ cells, $t = 0.002$) stages leave cells without pressure, and with the key they are repeated over
the run (30 repair passes), the band cells of the wall taking first-order states.

## Small cells

<img src="{{root}}img/ibm_cut_redistribution.svg">

*A small cell borrows the volume it lacks from its neighbours toward the fluid. Its change in a stage is averaged over that neighbourhood and given back with a limited slope,
so the gas it holds is kept exactly and the time step stays that of a whole cell.*

Every Runge-Kutta stage's change $\mathbf D = \Delta t\,\mathbf R$, which takes the state $\mathbf U$ the stage begins with to $\hat{\mathbf U} = \mathbf U + \mathbf D$, is
redistributed before the stage's combination, with the neighbourhoods and weights of the weighted state redistribution of Berger and Giuliani. A small cell's neighbourhood is itself and the neighbours toward the fluid along its wall normal (the
nearer direction first, then the other and the diagonal, a $2\times2$ block; the $3\times3$ block where those do not reach half a cell). The cell keeps a weight
$\alpha_i$ in its own neighbourhood, the others enter with $\beta_i = \min\bigl(1,\ (V_t - V_i)/\sum_r V_r/N_r\bigr)$, $V_t$ half a cell and $N_r$ the number of
neighbourhoods cell $r$ belongs to. Each neighbourhood gets the weighted average of the change and a limited least-squares slope about its weighted centroid. The slope is fitted over the neighbourhoods of the
$3\times3$ block, and over five cells in a direction in which that block reaches less than 0.8 cells from the centroid: across a wall it would otherwise rest on
one row of cells, and a slope through one row gives the small cell its own value back, however far off. Every cell's change is
$\alpha$ times its own neighbourhood's linear one plus $\beta/N$ times each other one's, at its own centroid. The update is conservative to roundoff and lets the
small cells take the time step of a whole cell.

**Why the change and not the state.** Where a flow is steady there is no change, and nothing is mixed. Redistributing the states $\hat{\mathbf U}$ themselves would average
neighbouring cells again in every stage, also in a steady flow: a diffusion next to the wall that grows as the time step gets shorter, large enough to move the
separation of a turbulent flow (Evidence, below).

**Nearly empty cells.** Sharing the change puts no bound on density and pressure. Where it would leave a cell of a neighbourhood with half the density or the pressure
($p + p_\infty$ for a stiffened gas) of the neighbourhood's average or less, that neighbourhood exchanges its states $\hat{\mathbf U}$ in the same way instead of their change. The components of a
slope are limited one by one, and in a fast gas the pressure is a small difference of large energies, so the slopes of the states are then scaled, all components by one factor,
until density and pressure at every member's position stay above half of the average's. The choice is made once per stage. In the subsonic flows tried it never falls on the states, in supersonic
ones mostly while an impulsive start lasts. It makes strong expansions run, but it is not a proof of positive states: neighbourhoods overlap, and in jets that leave a body in near vacuum a
run may still need `positivity_fallback` or end with an error. There the loads of a coarse mesh (12 cells per diameter) also carry single steps of up to 2 % of the peak load, which fade as the mesh is refined.

On a no-slip wall the slope's limit (no value at a member's position leaves the range of
the neighbouring values) also counts the wall's own momentum in that range, the density of the neighbourhood (of its change) times the rigid velocity at the wall point (zero for a
fixed body): a profile that falls to zero at a no-slip wall keeps its slope there instead of being cut to first order.

**A moving wall.** After every step the cells the wall has covered or uncovered are remapped, and the small cells of the new pose exchange their states once. That exchange averages neighbouring cells
once per move, so shorter time steps still add some diffusion beside a moving wall.

**Viscous terms of a small cell.** On a no-slip wall the shear acts on the momentum of a cell of fluid fraction $f$ with a rate that grows as $1/f^2$ (the volume
and the distance to the wall both shrink with $f$), and the redistribution holds that stiffness only in part: with the viscous terms explicit, a small cell grows
perturbations at the full time step when $f$ is below about a quarter. So the own-cell part of the small cells' momentum is taken implicitly. For each small cell
with its own fit, $d$ is the derivative of its momentum residual with respect to its own momentum, per unit density: the wall shear and every viscous face, the
faces between band cells from the fits and those to ordinary cells from the regular viscous flux. It depends on the geometry and the viscosity only, so the wall finds it once
by unit responses of its own fit and viscous pass (a moving body again at each pose), and it is clamped to $d \le 0$. Each stage divides the cell's complete momentum residual
(sources and links included) by $1 - \Delta t\,d/\rho$ before the forward-Euler update that the redistribution then takes. Density and energy stay explicit, so mass and
energy stay conserved to roundoff and a moving wall's energy change is still its work. A zero residual stays zero, so the implicit part does not move a steady state. An
equilibrium wall model keeps its small cells explicit, and inviscid runs have no such term.

**Time step.** It is that of the regular cells, except that a cut cell between half and a whole cell (not redistributed) counts its convective and viscous speeds
with $1/\alpha$. Beside a moving wall such a cell counts its speed relative to the wall when that is the larger one: a wall may run through gas that is nearly at
rest on the mesh.

**Strong jets in 2-D: a CFL number of 0.5 or less.** A redistributed small cell shares a volume of half a cell, not of a whole one. Gas that leaves the wall at speed $v$
(relative to the wall, sound speed $c$) can empty that volume within one stage when $\Delta t\,(v + c)/h$ exceeds about $1/2$, with a fixed or a moving wall. The time step does
not count this, and it matters only where the gas tears away from the body fast and cold, as in the jets above. There set `cfl` to 0.5 or less, also with `positivity_fallback`:
at 0.5, with WENO5-Z and `positivity_fallback`, a cylinder and a sphere in such jets (speed about 80) ran to the end at every wall speed tried, 0 to 30.

## Loads on the body

<img src="{{root}}img/ibm_cut_loads.svg" class="w-85">

*The force on the body is the sum of the wall terms of the cut cells: what the wall takes from the gas in the residual, cell by cell.*

The force and moment are the sums of the wall terms of the last residual,

$$\mathbf F_f = \sum_{c\ \rm cut}\bigl(p_w\,\mathbf L_c - \boldsymbol\tau_w\mathbf L_c\bigr), \qquad
M_z = \sum_{c\ \rm cut}(\mathbf x_w-\mathbf x_{\rm ref})\times\bigl(p_w\,\mathbf L_c - \boldsymbol\tau_w\mathbf L_c\bigr),$$

with $\mathbf x_{\rm ref}$ = (`ibm_cx`, `ibm_cy`), carried with the body if it moves. Since the same terms leave the gas, the loads are exactly the momentum the
fluid loses through the wall; on the Re = 40 cylinder they agree with a control-volume momentum balance of the field to 0.1 %. With `monitor_interval` the monitor
gets $F_x$, $F_y$ and $C_d = F_x/(q A)$, $C_l = F_y/(q A)$, $C_m = -M_z/(q A L)$ (nose-up positive), with $q = \tfrac12\rho_{\rm in}u_{\rm in}^2$, $L$ the chord or
diameter and $A = L$ per unit depth in 2-D ($L L_z$ in 3-D, $\pi r^2$ for a sphere). Under MPI every rank holds the whole sum, added in the serial order.

## Ghost values inside the body

<img src="{{root}}img/ibm_ghost_geometry.svg">

*The state a stencil reads inside the body: the image point mirrors the solid cell across the true wall, and the line from the ghost value to the image passes through
the wall velocity on the surface.*

The regular scheme's stencils reach up to two cells into the body. The solid cells within that reach (cells with no fluid at all; a cut cell whose centre lies in
the body is fluid) hold **ghost values** built from the flow outside, so that what a stencil reads there is a smooth continuation of the gas. For a solid cell at
$\mathbf x_g$ the solver finds

$$\mathbf x_w = \operatorname*{arg\,min}_{\mathbf x\in\Gamma}|\mathbf x-\mathbf x_g|,\qquad d_g = |\mathbf x_g-\mathbf x_w|,\qquad
\mathbf x_i = \mathbf x_w + d_i\,\mathbf n,\qquad d_i \ge \max(1.5\,h,\ d_g+h),$$

the closest point of the surface, the distance to it, and the **image point** pushed at least 1.5 cells into the fluid (farther in half-cell steps, up to 4 cells, if
the cells around it are not all fluid). The image state is interpolated from the fluid cells around it, bilinearly in 2-D and trilinearly in 3-D (an extruded body:
in its own layer). With $\varsigma = d_g/d_i$ and $\mathbf r_i = \mathbf u_i-\mathbf u_w$,

$$\rho_g=\rho_i,\qquad
\mathbf u_g=\begin{cases}\mathbf u_w-\varsigma\,\mathbf r_i & \text{no-slip}\\[2pt]
\mathbf u_w+\mathbf r_i-(1+\varsigma)\,(\mathbf r_i\!\cdot\!\mathbf n)\,\mathbf n & \text{slip}\end{cases}$$

and the pressure $p_g = p_i$, with two corrections. Under gravity (`use_bodyforce`) it follows the hydrostatic gradient, $p_g = p_i-\rho_i\,(d_g+d_i)\,\mathbf g\!\cdot\!\mathbf n$.
On a 2-D slip wall of a fixed body it follows the normal momentum balance, $p_g = p_i - \rho\,\kappa\,u_t^2\,(d_i + d_g)$ (limited to a factor 0.5 to 2, the density at
constant entropy along the normal, weighted by $\max(0, 1 - |u_n|/(0.2\,|u_t|))$ so that a bow shock is not pinned to the wall). A solid cell with no image point that has
fluid around it (a slot one or two cells wide) copies the nearest fluid cell at the wall velocity; the solver prints how many there are. The deeper solid cells are held at
the reference state (`rho_in`, `p_out`) moving with the body. The ghost values are filled inside every residual (`apply_forcing`) and the deep cells reset once per step
(`apply_solid_reset`).

## Moving bodies

<img src="{{root}}img/ibm_cut_motion.svg">

*Between two steps the wall moves by at most half a cell. Every face hands on the volume its open part sweeps, with the gas of the cell that gives it; a cell the
body covers passes its gas to a neighbour, a cell it uncovers takes a share of one. Mass and momentum are kept to roundoff and the energy changes by exactly the
work of the wall.*

The pose is fixed during a step ([Moving bodies](moving-bodies.html) has the motion and the coupling). At the end of every step the wall is built again at the new pose,
together with the solid cells and their ghost values; a body may travel at most half a cell in a step (the run stops otherwise). A circle or a sphere spinning about its
centre keeps its geometry: its spin moves the wall along itself and only changes the wall's velocity.

**During the step** the wall has the rigid velocity $\mathbf u_w$ of the body. The fits next to it work on the velocity relative to the rigid motion,
which is zero at a no-slip wall and has a zero normal part at a slip wall (for a circle or sphere the spin's normal part is taken out), and the
rigid motion's gradient is added back; the wall pressure's Riemann problem takes the normal velocity relative to the wall. As the wall is frozen
while the gas moves with it, it also carries the cut cell's own state $\mathbf U_c$ at its normal velocity (transpiration),

$$\alpha_c V\,\mathbf R_c \mathrel{-}= \mathbf U_c\,(\mathbf u_w\cdot\mathbf L_c) + \bigl[0,\ p_w\mathbf L_c,\ p_w\,\mathbf u_w\cdot\mathbf L_c\bigr]^\top,$$

so that a uniform state moving with the body has a zero residual in every cell. The convected state is the cell's own and not a state rebuilt at the wall:
taking a fraction of a cell's state out leaves its velocity and $p/\rho$ as they are, while taking out gas of another velocity can use up all the internal
energy of a fast, cold gas. The pressure and the shear do the work $p_w\,\mathbf u_w\cdot\mathbf L_c$
and $\boldsymbol\tau_w\mathbf L_c\cdot\mathbf u_w$ on the gas.

**At the end of the step** the states are carried from the old geometry to the new one, conservatively:

* the convected part of the transpiration, $\Delta t\sum_s w_s\,\mathbf U_c^{(s)}(\mathbf u_w\cdot\mathbf L_c)$ with the time scheme's stage weights, is given
  back to the cell it left;
* the apertures of the faces of the cut cells averaged over the step, $\bar\beta_f = \int_0^1\beta_f(s)\,ds$ along the body's motion, enter as a
  volume per face, $\phi_f = -\Delta t\,(\bar\beta_f-\beta_f^{n})A_f\,\mathbf u_w\cdot\mathbf n_f$, passed between the face's two cells with the state
  of the cell that gives it, so a cell's volume changes by the swept volume of the wall. For a translating polygon the wetted length of a face is
  linear in $s$ between the instants where a vertex crosses the face's line or an edge passes an end of the face, so its value in the middle of each interval
  gives the exact average. For a translating triangulated surface (the sphere, or a surface from a file) the open area of a face is quadratic in $s$ between the instants where a vertex crosses the face's plane, a corner of the
  body's slice crosses a side of the face or a side of the slice passes a corner of the face, and two Gauss points on each interval are exact. No point
  lies at such an instant, where the aperture jumps if a side of the body parallel to the face crosses it.
  A uniform state moving with the body then stays uniform to roundoff (the free-stream study: $10^{-13}$ or less with slip and no-slip walls, in 2-D and 3-D,
  uniform and adaptive). A crossed cell that keeps less than $10^{-12}$ of its volume, or less than 64 roundings of a coordinate over the cell size, is made solid: below that the place of the wall in the cell is noise.
  The second limit is the larger one from about 70 cells per direction on ($1.5\times10^{-11}$ at 1024 cells). A face that the geometry closes for that reason takes
  the body's own aperture at that end. A turning polygon or surface is averaged by the trapezoid rule on eight sub-intervals of the step, and the wall's velocity is taken at the centroid of the face's open part. The average over the two poses alone would miss the volume swept while a grid node enters or leaves the body, an error
  per step of order $(|\mathbf u_w|\Delta t/h)^2$ that does not shrink with the mesh at a fixed CFL number;
* every cell keeps its amount $\alpha V\mathbf U$ over its new volume; a cell the body covers gives its amount to its neighbour across its most
  wetted face; a cell the body uncovers takes a share of a neighbour's amount (the two take the state of their pooled amount over their pooled volume);
* the linked slivers' control volumes take one state and the small cells are redistributed.

Each of these moves amounts between cells, so mass and momentum are kept to roundoff and the energy changes by exactly the work of the wall. A body
driven by the flow takes the wall's force and moment of the first stage of the step. In 2-D the move works on the body's window, four cells wider than a fixed body's and kept until the body's own window leaves it
(a new window gives the same numbers); the solid cells and their ghost values change only where the body was or is.

## In 3-D

<img src="{{root}}img/ibm_cut_sphere.svg" class="w-90">

*A sphere is a closed triangulated surface, clipped exactly to the cells; each grid plane slices it into the chain that bounds the open part of the faces lying in that plane.*

**A body extruded along z** repeats the 2-D cut cells in every layer (the z faces of a cut cell are wetted like its fluid fraction), and the operations are those
of the 2-D wall with the $3\times3\times3$ block: the band fit over the 26 neighbours with the wall rows of the block's cut cells, the quadratic no-slip velocity fit
with nine unknowns, the neighbourhoods of the small cells along the wall normal. Beyond a z side of the domain a stencil sees the periodic image of a cell, or its
mirror image (on a wall with the z velocity reversed), as the solver's own ghost layers do; offsets are kept as whole cells plus the offset inside a cell, and the two
images of an offset across a layer are added together first, so that in a flow that does not vary along z every layer does the same arithmetic: with periodic z the
layers stay equal bit for bit and $w$ stays exactly zero. A moving extruded body moves every layer as the 2-D wall moves its section (x, y and a turn about z; the
body law is the 2-D one), and its loads, mass, inertia, springs and dampers are totals over the depth $L_z$.

**A sphere** is a subdivided icosahedron (edges at most a quarter of a cell, the vertices on the sphere) clipped exactly to the cells. One rule decides every side
test: a point on a grid plane counts as lying above it. The body is sliced by every grid plane (the slice chained along the surface's edges) for the faces' wetted
parts, each triangle is clipped to the cell boxes for the wall, and the fluid fraction, centroid and second moments follow from the divergence theorem over the two;
a body face lying on a grid plane is the wall of the fluid cell beside it. The pressure balance of the band fit uses the sphere's own curvature, $1/r$ in every
tangential direction. A sphere may translate in any direction and spin about all three axes; a surface from a file may translate in any direction and turn about any axis through its
file's origin, its triangles carried from the placed body to each pose.

## On the adaptive mesh

The wall lives at the finest level, on a window of it round the body (the body's box of cells and eight cells more on every side; an extruded body's 2-D window
through every layer, spanning the whole of z whenever it reaches a z side). Every position in the window is formed from the whole level's origin, so the window gives
the numbers of the whole level bit for bit. The wall's operations are those above, shared with the uniform mesh (`CutWall.hpp`).

The body band of the remesh keeps every cell within six finest cells of the body's outermost cells (solid and cut ones) at the finest level in 2-D (seven round the surface on the octree): the
wall reads up to three cells from a cut cell, and the faces of its band cells read three more. The wall's cells are therefore leaves of one size, none of its faces is
a coarse-fine face, and the subcycling and its flux registers never meet it. The solid leaves of the finest level are the cells with no fluid; the coarser levels keep
the centre test. After each flux pass of the finest level the faces of the band cells are computed again from the fits, the band leaves take their residuals from the
wall, and after every stage of the finest level the small cells are redistributed. A run starts only when the wall is set up, and stops if a remesh ever undoes it.
A uniform mesh is the case of a single level. An adaptive run whose mesh never refines gives its residual to roundoff only, because the adaptive body forcing
rounds the state through the primitive variables.

A moving body follows the finest level's $2^M$ substeps of a coarse step: the wall moves after every one of them, with the move of a uniform mesh on the substep's
length and stage weights. Its window is the body's and four finest cells more, and its band four finest cells wider than a fixed body's; it is remeshed round the body
at the start of a coarse step when the cells the wall and its ghost values read, widened by one finest cell, are not all finest leaves. That test depends only on the
pose and the leaves, so a resumed run remeshes at the same steps. A body driven by the flow advances its law after every finest substep, from the wall's loads of the
substep's first stage.

## Under MPI

The ranks share the wall out: each fits only
the band cells its own cells and faces read and balances only its own cut cells, and the wall pressure, transpiration and traction of every cut cell are gathered and
summed in the serial order. A rank also redistributes only the small-cell neighbourhoods its own cells take part in (and those their gradients
read), and receives only the states of the wall's zone that its share reads, from the ranks that own them. A moving
wall is moved by every rank on a view of the mesh into which the cells the move reads are fetched. The ghost values' image points are fetched from the ranks that own
them. The states and the loads are those of the serial run bit for bit for any number of ranks, and a checkpoint resumes bit for bit on another number of ranks
(`features/ibm_wall.py --check`).

## Half a symmetric body

A flow that is its own mirror image about a plane z = constant needs only one half of the domain: put the plane on a z side, with `bc_zmin` (or `bc_zmax`) `= "wall"`, the
slip wall. A sphere or a surface at rest may reach that side or be cut by it; the domain does the cutting. A y side works the same way, and one y side and one z side may be
used together: a quarter of a body with two planes of symmetry, or half a car [on the road](#a-body-that-stands-on-the-road).

* **Surface.** Place the file so that its plane of symmetry lies on the side. It may hold the whole body, one half open at the plane, or one half closed there by a flat cap: the
  solver keeps the part inside the domain and completes it with its mirror image, so the cap goes and the wall runs on across the plane without a false edge. Points
  closer to the plane than a millionth of the body's size count as lying on it; a cap that ends farther short of the plane is a wall of its own, with a slit of air behind it. One side per direction: a body that crosses both z sides, or both y sides, is an error.
* **Sphere.** With `use_viscous` its centre lies on the side (`ibm_cy`, `ibm_cz`).
* **Body force.** None across the plane (gravity along y with a plane normal to y): the flow would not be its own mirror image. A surface cut there is refused, and a sphere with `use_viscous`; an inviscid sphere runs, without the images across that side.

The wall treats the plane as the inside of a whole body: the fits of the cells beside it read the mirror images of the cells (the velocity across the plane reversed), the viscous stress on the
plane is that between a cell and its own image, the neighbourhoods of the small cells reach across it, and so do the points where a wall model reads the flow. A residual of
the half is that of the whole body to roundoff (unit tests `symmetry_*`), and so are the loads: those of the monitor are of the part inside the domain. For the whole body:

| The body is cut by | Fx | Fy |
|---|---|---|
| a z side: half a body | double it | double it |
| a y side and a z side: half a car on the road | double it | double it |
| a y side: a whole car on the road | as it is | as it is |
| a y side that stands for the body's own second half | double it | zero: the two halves cancel |
| a y side and a z side: a quarter of a body | four times | zero |

Cd and Cl of a surface follow without a factor where `ibm_area` is the area of the part inside the domain; those of a sphere are divided by the whole $\pi r^2$. In a viscous run the two part by some $10^{-5}$ of the drag: the implicit viscous terms of a
small cell on the plane hold its image too, and on a side of the domain the viscous flux takes the derivatives along the side from the velocities, between two cells from the conserved
variables, which is the same only where the density is uniform. On adaptive meshes the level jumps and new leaves
read the mirror image beyond the plane too (see [AMR]({{root}}modules/AMR.html)).

### A body that stands on the road

A slip wall under a body is a road without friction, and to the flow it is a plane of symmetry: the body and its image below the road. Put the road on the lower y side, `bc_ymin = "wall"`, and place the
file so that the tyres reach it. A flat contact patch on the road goes, like a cap, and the wall of the tyre runs on into its image; a body just above the road needs nothing special.

**A road that moves with the stream.** Seen from a car the road comes towards it at the speed of the air. `bc_ymin = "moving_wall"` with `use_viscous` is that road: it moves along x at the inlet's speed `u_in`
(also a tabulated one) and holds the gas beside it at its own velocity. No boundary layer grows on it ahead of the car, and it drags the air under the floor along. `v_in` must be 0 at all times. The body itself, its wheels too, is at rest.

* The fits of the cells beside the road see its ghost cells, the velocity reversed about that of the road, and the body's image wall there moves at twice the road's speed; the stress on the road follows from the same
  fit. A linear shear between the road and a plate above it is exact, also where the gap is thinner than a cell. The pressure, the wetted volumes and the neighbourhoods of the small cells keep the plain mirror image,
  so the small cells exchange no momentum with the road.
* No mass and no heat crosses the road, and the gas gains exactly the work of the road's force on it. The loads of the monitor are those of the body alone.
* At the edge of a contact patch the tyre at rest meets the moving road, where the shear stress of a viscous gas has no finite value: every halving of the cells adds about the same friction there, in
  proportion to the viscosity, so the drag of a tyre at a low Reynolds number does not settle on finer meshes.
* Without a turbulence model the friction on the road is resolved: a run needs cells inside the shear layers for it to count. Without `use_viscous` a road exerts no friction: use `wall`.
* With `turbulence_model = sst` the friction is the [wall law's]({{root}}turbulence/sst.html#a-moving-road), on the part of the road the body leaves open. The gas slides along the road, so the fits
  see it as a plane of symmetry, and where the sample of the body's wall law lies below the road, the law reads the gas there with its velocity reversed about that of the road.
* With the SST model every cut cell reads its wall law in a fluid cell about $2.5$ cells out along its normal. A wheel needs a flat contact patch: in the wedge between the road and a round wheel that
  touches it there is no such cell, and the run stops.

A `no_slip` side is no road: with `use_viscous` the body stays three cells away from it.

There is no gas under the contact patch, so the wetted surface is open there. **The loads of a body cut by a y side are those of the pressure above `p_out`**: gas at rest at `p_out` gives none, and
Fy is the lift the flow makes (the whole pressure would add `p_out` times the area of the patch, downwards on the wheel). For a closed surface the two are the same. Half a car on the road
(cut by a z side too) gives half of the drag and half of the lift.

A plane of symmetry forbids what crosses it: vortex shedding from side to side, a cross wind, a yawed or rolling body. The body is at rest.

## What is supported

A fixed body (a cylinder or polygon in 2-D or extruded along z, or a sphere) and a moving one (a cylinder or polygon in 2-D or extruded along z, moving in x and y and
turning about z; a sphere in 3-D; prescribed or driven by the flow; a surface from an STL file, fixed, on a prescribed path or free to move and turn), on a uniform mesh or on the adaptive mesh (quadtree or octree); serial, OpenMP or MPI; Euler,
SSP Runge-Kutta; any reconstruction (`weno5` on a uniform mesh uses the four-cell WENO3-Z stencil on every face that has a solid cell among its six);
`flux_quadrature = midpoint`. With `use_viscous` the body must stay three cells away from the x and y sides (a sphere or a surface from every side, but for a plane of symmetry of [half a body](#half-a-symmetric-body) at rest and for [its road](#a-body-that-stands-on-the-road)). `positivity_fallback` works with
a fixed or prescribed body. Not available (the run stops with a message): `flux_quadrature = fourth`, and an octree whose finest level would have more than $2^{31}$ cells.

The keys `ibm_method`, `ibm_wall` and `ibm_curvature` are retired: `ibm_method = auto`, `ibm_wall = cut` and `ibm_curvature = true` are still read (they describe
the only wall), any other value stops the run with a message.

<details markdown="1">
<summary>Evidence</summary>

| check | result |
|---|---|
| closed $2\times2$ box, slip walls, cylinder of radius 0.15, inviscid, Mach 0.17 at the start, $t = 4$ | mass $1.5\times10^{-13}$, energy $1.8\times10^{-12}$ at $320^2$ (roundoff, as without a body); a gas at rest stays exactly at rest |
| the same box, viscous ($\mu = 2\times10^{-3}$), no-slip walls | mass and energy at the roundoff of the box without a body |
| Mach 2 wedge, exact oblique shock (`verification/ibm_wedge.py`), pressure error 2.5-5 cells above the face at 50, 100, 200, 400 cells per unit | 5.7e-4, 1.2e-4, 4.9e-5, 2.6e-5 (orders 2.2, 1.3, 0.9: the nose's entropy spike, below); at a fixed distance 0.05-0.10 from the face second order (5.7e-6 at 400) |
| supersonic vortex round a cylinder, exact, slip wall (`verification/ibm_vortex.py`), pressure error 2.5-5 cells from the wall at 40, 80, 160 cells per radius | RMS 3.1e-3, 2.3e-3, 1.3e-3; signed mean 1.1e-3, 5.0e-4, 2.3e-4 (observed orders between the two finest 0.9 and 1.1: the wall is first order beside a curved surface) |
| Mach 0.2 inviscid cylinder, entropy error at the wall at 20, 40 cells per diameter | 2.0e-3, 8.9e-4 |
| Mach 2 and Mach 10 cylinders of `verification/stress_shocks.py`, four schemes | every run finishes with $\rho, p > 0$ |
| square duct with no-slip walls, flow along periodic z (`verification/cut_wall_order.py`), RMS error of the velocity at 40, 52, 64 cells with the cut cells at fluid fraction 0.2, 0.45, 0.8 | 1.4e-3, 9.4e-4, 6.2e-4; 1.4e-3, 9.1e-4, 6.2e-4; 1.8e-3, 1.1e-3, 7.7e-4 (fitted orders 1.8, 1.8, 1.8; at 0.2 the error is the same to four digits at CFL 0.5 and 0.25); turned 30 degrees 3.4e-3, 2.2e-4, 1.5e-3 (not a steady fall) |
| square cavity with no-slip walls in 2-D (`verification/cut_wall_order_2d.py`), RMS velocity error at 40, 52, 64 cells with the cut cells at fluid fraction 0.2, 0.45, 0.8 | 3.6e-3, 2.3e-3, 1.5e-3; 3.0e-3, 1.8e-3, 1.2e-3; 3.2e-3, 1.7e-3, 1.1e-3 (fitted orders 1.9, 2.0, 2.2); turned 30 degrees 6.0e-3, 1.3e-3, 2.7e-3 (not a steady fall) |
| Re = 40 cylinder, Mach 0.27, 10 % blockage (the case of `features/ibm_wall.py --loads`), $C_d$ at 20, 40 cells per diameter | 1.883, 1.883 (no order is read); the control-volume balance of the field 1.882-1.883, 1.883 |
| the same cylinder extruded along z (cubic cells, periodic z), $C_d$ at 20 cells per diameter | 1.935 (the 2-D wall 1.938) |
| sphere, Re = 20, Mach 0.3, in a channel (`features/ibm_sphere.py`), $C_d$ at 10, 20 cells per diameter (mean over $t = 25$-30, settled to 0.5 %) | 3.458, 3.510; two meshes, so no observed order |
| separated turbulent flow (SST, 2-D): a body 0.288 m thick at 68 m/s whose sides slope inwards by 30 degrees at the rear, finest cells 6.25 mm, mean over $t$ = 0.10-0.15 s: CFL 0.4 against 0.2 | the drag moves by 0.4 % (0.2475, 0.2465), the separation (0.019 m behind the corner) and the reversed part of the slope (89 %) do not; with the states redistributed in place of their change the drag moves by 9.8 % and the separation by 16 mm. Not converged in the mesh: at 3.1 mm the drag is 0.188 and 78 % of the slope is reversed |
| adaptive mesh: the closed box (base $40^2$, finest $160^2$ and $320^2$, remeshes), slip, and viscous with no-slip walls | mass and energy at the roundoff of the same box without a body |
| adaptive mesh: Mach 0.2 inviscid cylinder, entropy error at the wall at 20, 40 finest cells per diameter | 2.0e-3, 9.0e-4 (the uniform mesh 2.0e-3, 8.9e-4) |
| adaptive mesh: Re = 40 cylinder, two levels, $C_d$ at 20, 40 finest cells per diameter | 1.885, 1.884 (means over $t = 25$-30 from a cold start; +0.2 %, +0.4 % against the uniform mesh over the same time) |
| adaptive mesh: Mach 2 and Mach 10 cylinders, four schemes | every run finishes with $\rho, p > 0$ |
| octree: sphere in a closed box (base $16^3$, finest $32^3$ and $64^3$, remeshes), slip walls | mass and energy at the roundoff of the same box without a body |
| octree: the Re = 20 sphere (base $30\times15\times15$), $C_d$ at 10, 20 finest cells per diameter | 3.462, 3.517; at 40 cells per diameter (base $60\times30\times30$, two levels) 3.519 (the uniform mesh 3.458, 3.510) |
| octree: the Re = 40 cylinder extruded along periodic z, two levels, $C_d$ at 20 finest cells per diameter | 1.951 (the 2-D uniform mesh 1.937, the 2-D adaptive mesh 1.946) |
| octree: Mach 2 sphere, MUSCL and WENO5-Z | every run finishes with $\rho, p > 0$ |
| moving: a cylinder and the gas moving together (Mach 0.3, periodic), the largest error of the state after two diameters at 20, 40 cells per diameter | slip $5\times10^{-12}$, $9\times10^{-9}$; no-slip $6\times10^{-12}$, $1.4\times10^{-11}$ (roundoff) |
| moving: a sphere, and a tilted block from an STL file, and the gas moving together (`ibm_free_stream.py`: $32^3$ over $2^3$, 0.6 diameters; uniform and octree) | slip $1.4\times10^{-13}$, no-slip $1.0\times10^{-13}$ at most (roundoff) |
| moving: a sphere from an STL file against the built-in one, moving and spinning; then both carried off by the flow (`ibm_surface.py`, uniform and octree) | force: largest difference $3\times10^{-4}$ (no-slip) and $5\times10^{-4}$ (slip) of the largest force; path: $5\times10^{-10}$ and $1.3\times10^{-7}$ of its length |
| free: a sphere from an STL file with a density against the built-in one with its mass and inertia, thrown with a spin (uniform and octree) | path within $3.4\times10^{-4}$ of its length, angular velocity within $1.7\times10^{-4}$ of the largest, while the gas takes 77 % of the spin |
| free: a brick from an STL file thrown with a spin in a closed box: its loss of kinetic energy against the energy the gas gets | 4.2 % apart at $\Delta t=0.002$, 2.3 % at 0.001, 1.2 % at 0.0005 (uniform; the explicit coupling is first order in it) |
| moving: a turning cube from an STL file in a closed box (uniform and octree, 250 steps) | mass $2\times10^{-14}$ and 0; energy = work of the wall to $3\times10^{-13}$ of the total |
| moving: a cylinder (2-D) or sphere moving in a closed box | mass at the roundoff of the box without a body; the energy changes by the work of the wall to $10^{-12}$ |
| moving: Re = 40 cylinder (20 cells per diameter) and Re = 20 sphere (10 per diameter) moving through a gas at rest, against the same body at rest in the stream (periodic along the motion) | moving / at rest: $C_d$ 1.833 / 1.800 (+1.9 %) and 2.801 / 2.788 (+0.46 %) |
| moving: Mach 2 cylinder and sphere started through a gas at rest | every run finishes with $\rho, p > 0$ |
| moving, extruded along z (two layers of cubic cells, periodic z) against the 2-D run: spring cylinder (10 per diameter), translating and turning airfoil, pitch and plunge airfoil; uniform and octree | every layer the 2-D fluid fractions bit for bit, no z momentum; body histories within 0.9 % of the largest displacement (octree 0.8 %), airfoil $C_d$, $C_l$ within 2.4 %; octree closed box: energy = work of the wall to $3\times10^{-14}$ |
| driven: a cylinder on a spring (`features/ibm_spring.py`) against the exact linear response of its impulsive start, frequency at mass ratios 10, 1, 0.3 (20 per diameter) | +0.04, +0.20, +0.30 % (+0.02, +0.11, +0.17 % at 40 per diameter); rms error of the trajectory 0.2, 1.1, 1.4 % of the amplitude (0.1, 0.8, 1.1 %) |
| driven: a cylinder released in a stratified gas (`features/ibm_gravity.py`), displacement of the sinking and the rising body at $t$ = 0.6, 0.9, 1.2 against the exact linear response | within 0.40 %, 0.70 % |
| driven: a heavy cylinder (mass ratio 1000) in harmonic motion on a spring, the added mass from the in-phase wall force against the exact 1.0535 $\rho\pi R^2$ at 10, 20, 40, 80 per diameter | −1.39, −0.89, −0.47, −0.21 % (first order) |
| driven: a cylinder released with a spin in a viscous gas (`features/ibm_spin_down.py`) | within 0.008 of $\omega_0$ from $t = 0.1$, 0.030 from $t = 0.01$ |
| adaptive mesh, moving: a cylinder or sphere moving in a closed box (2 levels) | 2-D: mass at the roundoff of the box without a body, energy = work of the wall to $2\times10^{-13}$; octree: mass $3\times10^{-14}$, energy = work to $10^{-12}$ |
| adaptive mesh, moving: a cylinder and the gas moving together (as above, base $40^2$ and $80^2$) | no-slip $5\times10^{-12}$, $1.3\times10^{-11}$; slip $2\times10^{-9}$, $1.2\times10^{-11}$ (roundoff) |
| adaptive mesh, moving: Re = 40 cylinder through a gas at rest, 2 levels | $C_d$ 1.8334 (the uniform mesh 1.8331) |
| adaptive mesh, moving: Mach 2 cylinder, MUSCL and WENO5-Z | every run finishes with $\rho, p > 0$ |
| adaptive mesh, driven: spring at mass ratios 10, 1, 0.3; a cylinder released in a stratified gas; spin-down | against the exact linear responses: frequency +0.05, +0.23, +0.35 %, amplitude +0.06, 0.00, +0.25 %, within 0.06, 0.36, 0.62 % of the amplitude of the uniform mesh's trajectory; displacement of the sinking and the rising body within 0.38 %, 0.45 %; spin-down within 0.005, 0.005, 0.008 of $\omega_0$ from $t = 0.1$ (heavy, neutral, light disk) |

On the Re = 40 cylinder the shortened last step of a run leaves $C_d$ where it was. On the adaptive mesh its drag is 0.2-0.4 % above that of the uniform mesh of the finest spacing. On the octree the sphere's drag is within 0.2 % of the uniform mesh's.

**Open.** On the Mach 2 wedge the wall makes an entropy spike in the first eight or so cells from the sharp nose, where the attached shock forms (about 1 % in
$\ln(p/\rho^\gamma)$ next to the wall, the same strength on every mesh). The flow along the inclined face crosses grid lines and spreads it over more cells as the mesh
is refined, so the error a fixed number of cells above the face falls only at order 1 or so; with the face on a grid line the spike stays in the first row and the error
converges at order 2.5. The shock blend of the wall pressure at the nose makes 20-40 % of the spike; the slopes, their limiter and the redistribution of the small cells
at the nose do not change it. The radiation damping fitted on the heavy cylinder settles about 15 % below the exact one (0.080 against 0.093 $\rho\pi R^2\omega$ at 40
and 80 per diameter). With `positivity_fallback`, a moving body in jets like those above (speed about 80) can still end single
steps with a few cells without pressure at wall speeds of 10 and more (the run goes on and ends normally), and can fail at a high CFL number: a
cylinder at wall speeds of 10 and 30, either way along the $x$ axis, did at 0.9. None of the WENO5-Z runs tried with it failed at CFL 0.8 or less, on uniform and adaptive meshes. A moving sphere on the adaptive mesh rebuilds its triangulated geometry
and the wall's fits after every finest substep on every rank: the threads of a rank share that work, but more ranks do not shorten it, and such a run takes a few times
a fixed sphere's.

</details>

---

*Declarations: `fv/CutCell.hpp` (the geometry), `fv/CutWall.hpp` (the 2-D and 3-D wall's operations, uniform and adaptive mesh),
[`fv/Physics.hpp`]({{root}}api/Physics.html) (bodies and their ghost values), [`fv/Simulation.hpp`]({{root}}api/Simulation.html) (the uniform mesh's passes),
`fv/CellFlux.hpp` (the adaptive mesh's).*
