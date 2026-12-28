---
title: Adaptive mesh refinement - leaf cells on a quadtree or an octree
nav: Adaptive refinement (AMR)
section: Methods
order: 60
---

> **In short.** With `use_amr = true` the mesh refines itself where the flow changes quickly (shocks, shear layers, the
> neighbourhood of a body) and coarsens elsewhere, so a run costs a fraction of a uniform mesh with the same finest cells. The base
> mesh is `nx x ny (x nz)`; `amr_max_level` sets how many times a cell may be split, and the `amr_*` keys tune the indicator. Results are bit-identical on any number of MPI
> ranks. The [cost](#cost-and-scaling) section shows what to expect.

The adaptive mesh is a set of **leaf cells** in $d$ dimensions. A leaf is a cell of the level-0 mesh (the `nx × ny × nz` grid of the
case, any sizes) split $\ell$ times by two along each of the $d$ axes, so its size is $h_\ell = h_0/2^\ell$. There are no patches: a
single cell is refined or joined at a time. Leaves are stored in flat arrays sorted by level and Morton (Z-order) key within the
level, so cells that are close in space are close in memory and in the MPI partition.

The dimension is a run-time value of the engine, not a second implementation: `nz > 1` gives an **octree** ($d = 3$), `nz = 1` a
**quadtree** ($d = 2$), the particular case. Everything on this page is written for a leaf with $2d$ sides and holds for both; the drawings
are 2-D because they are easier to draw.

```text
Level 0   ┌───────┬───────┬───────┐
          │       │ ┌─┬─┐ │       │
          │       │ ├─┼─┤ │       │      2:1 balance: leaves that touch
          ├───────┼─┴─┴─┴─┼───────┤      (also at a corner) differ by
          │       │       │       │      at most one level
          └───────┴───────┴───────┘
```

## What adaptivity buys

A feature that is thin in one direction (a shock, a boundary layer, a wake, the surface of a body) needs the fine mesh only
where it is: the fraction of a uniform fine mesh that an adaptive mesh needs falls with the number of levels, and falls faster in 3-D, where
a uniform mesh pays for a third direction too. A leaf carries overhead that a cell of a uniform mesh does not (face lists, virtual cells, flux registers, the remesh) and the adaptive step
parallelises less well, so the comparison that means anything is at **the same finest resolution**, which [Cost and scaling](#cost-and-scaling) measures:

| same finest mesh, 16 OpenMP threads | uniform cells | adaptive leaves | adaptive time loop / uniform |
|---|---:|---:|---:|
| 2-D airfoil, Re 1000, 2 levels | 4.1 M | 268 k (6.5 %) | 0.07 (**14× faster**) |
| 3-D sphere, Re 20, 2 levels | 432 k | 76 k (18 %) | 0.29-0.33 (**3.0-3.5× faster**) |

The same solution costs a fraction of the uniform time, on one thread and on 16, and the fraction shrinks as the levels deepen. The sections below
describe the engine; the last one measures it.

## Leaves, levels and balance

| | general $d$ | quadtree ($d = 2$) | octree ($d = 3$) |
|---|---|---|---|
| children of a refined leaf | $2^d$ (joined again only as a complete set of siblings) | 4 | 8 |
| Morton key | $d$ interleaved bit streams of $(i, j, k)$ | $(i, j)$ | $(i, j, k)$ |
| sides of a leaf | $2d$ | 4 | 6 (periodic in $z$ by default) |
| 2:1 balance | across sides, edges and corners: $3^d - 1$ neighbours | 8 | 26 |
| fine faces on a coarse-fine face | $2^{d-1}$ | 2 | 4 |
| mean over a split cell (virtual cell, indicator) | of $2^d$ children | 4 | 8 |
| time-step length | as on a uniform mesh | $\min(\Delta x, \Delta y)$ | $2 / (1/\Delta x + 1/\Delta y + 1/\Delta z)$ |
| state per leaf | | $\rho, \rho u, \rho v, \rho E$ | five variables, with $\rho w$ |

The face fluxes, the virtual cells, the jump closure, the subcycling with flux registers and the indicator are the same expressions in every
dimension. A run on a uniform mesh (`use_amr = false`) goes through the same engine, with all leaves at level 0 and nothing to refine, and every
run is bit-identical for any number of OpenMP threads and of MPI ranks.

The immersed body is classified **per leaf** (there is no uniform mask over the finest level, which would be as large as the uniform
mesh): a leaf is solid if its centre is inside the body, and the body band is kept at the finest level wherever a finest cell lies within
the margin of the surface (`near_body_surface`). The wall works on the finest-level leaves in 2-D and 3-D,
also on the shares of an MPI run (bitwise equal to serial).

A body with a prescribed motion (ibm_vx, ibm_vy, ibm_omega, 2-D) is built again each time it has moved a quarter of a finest cell: the engine's leaf classification and finest-level ghost table follow the new pose, the body band is made again, and a remesh builds the engine (on several ranks the shares) whether or not a leaf changes, so the refined band moves with the body. Between the scheduled remeshes the update looks only at the body: its leaves are classified by the centre test of the geometry and its ghost table is built from the solid cells of its bounding box (no array over a level), the band is a box around those cells, and no indicator is evaluated (leaves are refined near the body, none is joined). The pose is fixed during a step, the ghost leaves carry the wall velocity and the deep solid leaves ride with the body; the leaves the body leaves take the state of the wall layer from an image point in settled fluid (as on the uniform mesh). A body may not travel more than one finest cell in a step. A checkpoint keeps the pose the geometry was last built at, and a resumed run builds the body there again (the same bits as the uninterrupted run, on any rank count). Serial and MPI runs agree bit for bit.

A body driven by the flow (`ibm_mass > 0`) moves the same way. With subcycling there is no single first stage, so each step starts with one residual of the whole mesh (the partitioned engine's level loop on several ranks); the momentum residual of the solid leaves times their area is the load, the contributions of every rank are exchanged and summed in (level, i, j) order, so the trajectory does not depend on the partition. The wall velocity of the ghost table is refreshed every step, the geometry when the body has moved a quarter of a finest cell.

`reconstruction = weno5` runs on the adaptive mesh in 2-D and 3-D, also on MPI ranks.
With `flux_quadrature = midpoint`, a face whose six cells along its normal are fluid leaves
of its level (replicated or mirrored at a physical side, wrapped on a periodic axis) takes the WENO5-Z stencil; every other face (a coarse-fine face,
a face within two cells of a level jump or of the immersed body) keeps the four-cell stencil with the WENO3-Z formula.
A periodic axis needs at least three base cells. The open item is the remesh cost on MPI.

On a smooth solution the seam, not the reconstruction, limits the adaptive error (see the [manufactured solutions]({{root}}cases/manufactured-solution.html)).

## Faces and the residual

The solver works on a **face list** (`CellFluxEngine`), except for regular blocks of leaves, which are swept row by row
(below). Every face is one of

* an **interior** face between two leaves of the same level,
* a **coarse-fine** face between a leaf and the finer leaves on its other side (one face
  per fine leaf),
* a **boundary** face on the edge of the domain.

A face computes its flux once (HLLC in any of its variants, MUSCL reconstruction from the
same limiters everywhere, the viscous flux, the immersed-body and boundary
treatment) and adds it, with opposite signs, to the two cells it separates. Conservation
therefore follows from the data layout, not from a correction. The MUSCL stencil of a face
takes the cell on each side and one more beyond it. Where a stencil point falls on a
different level it is a **virtual cell**: the mean of the finer leaves under it, or an
interpolation of the coarser leaf. Refinement is therefore switched on without a second
implementation of the physics. Periodic axes are supported at level 0 and at every level
(the stencil wraps), the other boundary conditions use the same ghost states at every level.

<img src="{{root}}img/amr_coarse_fine.svg" class="w-80">

*A coarse-fine face in 2-D: the coarse leaf meets two fine leaves, so the face is two faces, each computed once by the owner of its fine leaf. The fine side accumulates the flux in a register, and the coarse leaf uses that accumulated flux instead of its own.*

### Blocks of regular leaves

Away from the level jumps and an immersed body a level of the mesh is a uniform mesh. The leaves are sorted along a Morton curve, so an
aligned block of 8, 16, 32 or 64 leaves a side (in 3-D 8, 16 or 32) is one run of the list. Such a **tile** is copied into a small row-major block
with two (WENO5-Z: three) more cells on each side, the tile sweep of a uniform mesh ([Performance]({{root}}guide/performance.html)) computes its convective terms and the viscous sweep its
viscous terms, and the residual is copied back (`CellTiles.cpp`). No face of the tile is stored, and the vector kernels run along whole rows.

A leaf is regular when every cell its fluxes read is a leaf of its own level or lies beyond a side of the domain, when neither it nor a leaf beside it belongs to the band of the
cut-cell wall, whose fluxes the wall replaces, and with WENO5-Z when none of those cells is solid. A tile may hold other leaves, less than a third of it
(and less than half of any 16-leaf-wide part of it): the sweep passes over them, and what it finds for them is dropped. So a tile reaches up to a wall, and only the leaves along the wall are left over. On a rank a tile holds only leaves the rank
owns. The tiles are found again after a remesh, and when the band of a moving body comes next to one. A level where tiles would hold less than a tenth of the leaves has none.

The irregular leaves stay on the face list. A face between a regular leaf of a tile and such a leaf is computed by both, from the same expressions in the same order, so
both leaves see the same bits: the scheme stays conservative, and neither the tiles nor their number show in the results
(`cellflux_tiles_equal_the_face_list_bit_for_bit`, `cellcut_tiles_keep_clear_of_a_moving_wall`, `cellparallel_with_tiles_equals_serial_bitwise`).
A stage repeated by the positivity fallback uses the face list alone; `FENICE_NO_FUSED=1` does so for every run.

Beyond a side of the domain the cells of a tile are ghost layers, made from the leaves inside as the boundary faces make theirs: the states of the boundary condition for
the convective sweep, the diffusive ghost states for the viscous one. The viscous fluxes of the faces on the side are computed by the face list first and handed to the sweep
(`cellflux_tiles_along_sides_equal_the_face_list_bit_for_bit`). The leaves beside a side stay on the face list in four cases: a non-reflecting side (with the low-Mach correction the two rows beside it), a reconstruction with
`boundary_order = 1`, whose boundary faces are first order, the fourth-order flux, for the leaves within three cells of a side, and the SST model, whose tiles
read no ghost layer: they keep clear of every side that is not periodic. The sweep of a tile also carries the model's $k$ and $\omega$
(`sst_blocks_without_inner_faces_equal_the_face_list_bit_for_bit`).

The mesh finds the blocks itself (`CellMesh::BlockRule`, `CellBlocks.cpp`), before it
makes any face, and makes no face between two regular leaves of a block: the stencils, fluxes and lists numbered by face hold only the faces that are left. The blocks do not depend on the number of
threads; for the sweep a large one is cut into smaller tiles where the threads need it. After a remesh the blocks are found again, and the faces are made anew also where a leaf has become a regular leaf of a block or is no longer one
(`cellmesh_blocks_drop_only_the_faces_between_their_leaves`, `cellflux_blocks_without_inner_faces_equal_the_face_list_bit_for_bit`).
A run with the fourth-order flux or with the positivity fallback keeps all faces: its tiles are found by the engine.

On several ranks each rank finds blocks among the leaves it owns when its share of the mesh is made, and no other rank needs to know them. The leaves a rank receives from the others are the same as with all faces:
where an inner leaf of a block reads past the leaves of the blocks there is a face left, and that face reads the same leaves
(`cellparallel_with_blocks_equals_serial_bitwise`, `cellparallel3d_with_blocks_equals_serial_bitwise`). `FENICE_REPLICATED_REMESH=1` keeps the whole mesh and all faces on every rank.

With a body the engine tells the mesh which leaves the wall needs (`CellFluxEngine::mark_wall`): the band of the wall, whose faces it reads and writes, and with WENO5-Z the solid leaves.
Round a moving body the blocks keep four finest cells further away, so they stay as they are while the body travels that far. A body can cross a refined region without a leaf being refined or joined,
so before every step the solver checks that the wall, with the one finest cell it may travel, stays clear of the blocks. If not, the blocks are found again and the faces made anew over the same leaves
(`CellAdaptor::follow_body`; on several ranks `CellParallel::follow_body`, where all ranks build their shares again as soon as one of them has to, `cellcut_blocks_follow_a_moving_wall_on_ranks`); the results do not change. A wall that came to a leaf without faces all the same stops the run
(`cellcut_blocks_round_the_wall_equal_the_face_list_bit_for_bit`).

The arrays numbered by leaf (primitive states, viscous cell quantities) have room for the whole mesh, but the parts that belong to leaves in tiles are never touched and take no memory.
When one level holds the whole mesh, the time scheme works on the state of the mesh itself, without the copies that show a level's stage states to its neighbours.

### Jump closure

At a coarse-fine face the fine side is evaluated with the fine leaf's own (second order)
reconstruction against the interpolated coarse state, and the coarse side with a second-order
reconstruction from the virtual cells under it (`interpolate_jumps`, `coarse_side_second_order`,
both on), taken to the centre of each fine face by the coarse leaf's limited tangential slopes
(a coarse face is two fine faces, four in 3-D: the value at the coarse face's centre would put an
error of the order of the cell size into every fine face, which cancels in the coarse leaf only). With the unreconstructed coarse state the scheme loses an order of accuracy
across every level jump (the manufactured-solution test would not reach the bound on the
adaptive mesh); this closure keeps it.

With a reconstruction the jump is closed at the next order where the coarse leaf allows it. The
quadratic of the coarse leaf in conserved variables is fitted to its own average, its neighbours along
every axis and its diagonal neighbours (leaves of its level, or means of the finer leaves there). The
interpolated cell a fine leaf sees is that quadratic averaged over the fine cell that would sit
across the face. The coarse side of each fine face is the fine side's own formula applied to two
virtual fine cells of the coarse leaf on the normal through that face (the quadratic averaged over
them) and the fine leaf. Beyond a slip wall the neighbour is the mirror image of the coarse
leaf (its velocity across the wall reversed), so a flow that is its own mirror image in that side gives the same values in half
of the domain as in the whole. The slope version above stays wherever a neighbour is missing (another
physical side, a slip wall with a body force across it, an injected coarser leaf) or a value of the quadratic leaves the range of the cells it reads
widened by that range. A quadratic field is then exact across the jump, and the seam error of WENO5-Z
falls from first to second order.

The viscous flux of a coarse-fine face takes its normal derivatives (velocity and temperature)
between the fine leaf and the same interpolated value: it lies on the normal through the fine
centre, one fine width away. The coarse leaf's own centre is offset along the face by a quarter
of its width, so a difference with it is not a normal derivative (its error is a third of the
tangential derivative, of either sign on the two fine faces), and on a Navier-Stokes solution the
whole domain would converge at first order. The cross derivatives are the mean of the two leaves'
cell gradients, as on any other face.

## Subcycling and flux replacement

A level $\ell$ advances with $\Delta t_\ell = \Delta t_0/2^\ell$, the finer level first:

```text
advance(L, dt):
    if a finer level exists: advance(L+1, dt/2); advance(L+1, dt/2)
    advance every leaf of level L by dt  using the stages of the time scheme
```

<img src="{{root}}img/amr_subcycling.svg">

*The order of `advance` for three levels in one coarse step: the finest level takes four steps of $\Delta t_0/4$ and the middle one two, the coarsest level last.*

With a reconstruction the coarse leaves the finer levels read are extrapolated in time while the
fine levels run: they hold $S + (\tau - t)\,(S - P)/(t - t_p)$, with $S$ the state at the start $t$ of
the coarse step, $P$ the state at the start $t_p$ of the previous coarse step and $\tau$ the time of
the fine stage (a leaf whose extrapolated state has no density or pressure keeps $S$). They are put
back to $S$ before the coarse level advances, so the coarse update and the conservation are
unchanged. A remesh keeps $P$ for the leaves that stay, also when they move to another rank; a leaf it
has just made has none and holds $S$ for one coarse step. The checkpoint holds $P$ and $t_p$ (`U_prev`, `t_prev`), so a resumed run, on any
number of ranks, makes the steps of the run that never stopped. With the first-order scheme the
coarse leaves are held at their value at the start of the coarse step.
At a coarse-fine face the fine side accumulates its
flux over the sub-steps with the time scheme's stage weights; when the coarse level advances
it **replaces** the flux it would have used by that accumulated one (the registers), so the
coarse cell and the fine cells exchange exactly the same amount. Mass, momentum and energy are
conserved to roundoff with every time scheme, including the multi-stage ones.

With `positivity_fallback = true` (experimental) each stage of a level is scanned on its owned leaves; a leaf
left without density or pressure joins a flagged set and the stage is repeated with first-order
faces (the two leaf values) around the set, until nothing new turns up. A repeated stage
replaces the registers it added, so the replacement stays conservative; on MPI ranks the flags
travel along the stage lists and the ranks repeat a stage together. A coarse leaf that is
flagged in its own stage repairs its same-level and boundary faces only: its coarse-fine faces
enter through the register and keep the flux of the fine stage.

## Error indicator

The indicator looks at the variation of the solution across faces, level by level (`CellIndicator`).
On the cells of a level (the leaves, plus the split ancestors of the deeper leaves, each holding the
mean of its children):

1. $\xi = 0$ everywhere.
2. For every face and every variable of `amr_indicator` (density, pressure, speed) with values
   $c_l$, $c_r$ on the two sides, $v = |c_r - c_l| / \max(\min(|c_l|, |c_r|), \text{floor})$.
   If $v \ge$ `amr_criterion`, both cells get $\xi = 1$.
3. `amr_diffusion` times: across every face where one cell has $\xi > 0.05$, add 0.1 to the cells on
   both sides. The refined band thus extends a few cells beyond the feature, so it holds a moving feature
   between two remeshes.
4. A leaf is **refined** when $\xi \ge$ `amr_refine_threshold` (below `amr_max_level`). The $2^d$ sibling
   leaves (four in 2-D, eight in 3-D) are **joined** when the $\xi$ of their **parent** cell, evaluated at the parent's own level,
   is below `amr_derefine_threshold`, where that $\xi$ is computed (steps 2 and 3) with the criterion
   lowered to 0.9 times `amr_criterion`. Judging the parent rather than the children keeps a marginal
   gradient from flickering: a refined child sees half the variation per face, and would fall under the
   threshold the moment it is refined. The lowered criterion is a dead band: a flow whose variation sits
   exactly at `amr_criterion` (a settled flow past a body does) would otherwise be joined and refined
   again every few remeshes.

Refinement ripples: a leaf that must be refined next to a coarser one first refines that neighbour
(2:1 balance, including diagonal neighbours). A relative variation floor (0.01 for density and pressure,
0.1 for the speed) keeps the indicator quiet where the variable is near zero. Use `density+velocity` for a
wake, where the density barely varies, and add `pressure` for shocks in a flow with little density change.

* **Initial condition.** At $t = 0$ each leaf evaluates the case's initial condition at its own cell
  centre, so a refined leaf sees the exact discontinuity. `amr_init_levels` first refines uniformly; the
  initial adaptation then repeats indicator and remesh until nothing changes. A hot start is
  interpolated at the leaf centres.
* **Immersed bodies.** With `use_ibm` every leaf whose footprint touches the
  body's surface, or lies in the band of the ghost cells' interpolation stencils on both sides of it (about 6
  finest cells), is kept at the finest level from $t = 0$ and never joined, so the sharp wall works on the finest level.
  The test is on the finest-level cells, so a thin trailing edge cannot slip between cell centres. With the
  [immersed wall](../ibm/wall.html#on-the-adaptive-mesh) the band is at least six finest cells round the body's outermost cells (solid and cut ones) in 2-D, seven finest cells
  round the surface in 3-D, and the wall works on the finest level alone; for a moving body four cells more, remeshed round the body when
  it is about to leave them. Deeper inside the body nothing flows and nothing is read, so the mesh coarsens there.
* **New leaves.** A joined cell takes the mean of its children. With a reconstruction, the children of a refined leaf take the
  averages of the parent's quadratic, built from the leaves of the parent's size round it: $u_P$ plus its central slopes at
  $\pm\tfrac14$ and its cross terms (the curvature averages out over a child), so it is exact for a quadratic and the children's
  mean is $u_P$. Beyond a slip wall it reads the mirror image of the leaves inside, as the level jumps do; at another physical side
  the slope is one-sided. If a child is not positive or leaves the range of the cells read, limited linear slopes are used, and if
  those leave it too, every child copies the parent. A first-order run always copies.
* **Remeshing** happens every `amr_refine_every` coarse steps. A remesh that changes no leaf costs only the
  indicator. After one that does, the face list, neighbour codes, stencils and virtual cells are updated, not rebuilt: a leaf
  is recomputed if it is new or a square of its size across one of its sides holds a new leaf, everything else is copied with
  the indices renumbered (virtual cells are numbered by key, so the numbering depends on the mesh only). The result is the
  same as a full rebuild, table for table (`FENICE_FULL_REBUILD=1` forces the full one). What depends on a body at rest and the
  leaf alone is kept for the leaves that stay: whether the leaf lies in the body's band and its distance to the wall
  (SST model). The table of the ghost cells is kept while the solid leaves of the finest level are the same.
* **Choosing the remesh interval.** The indicator smoothing refines one ring of cells round a flagged cell at each level, so a
  feature sits about three finest cells inside the finest region after a remesh. With subcycling a feature of speed $v$ crosses
  $r = 2^M\,\mathrm{CFL}\,v/S$ finest cells per coarse step ($M$ = `amr_max_level`, $S$ the largest wave speed), at most
  $2^M\,\mathrm{CFL}$. Past the margin it reaches coarser leaves and is smeared for good, so the loss of accuracy is sudden, not gradual.
  Rule: `amr_refine_every` $\le 3/r$, with $v$ the speed of the fastest feature that must stay sharp (a shock or contact; a vortex
  convects at about the flow speed). Measured on a square of ten times the ambient pressure in a closed box (64² base, three levels,
  CFL 0.3, shock $r = 1.4$, so $3/r = 2.2$), density error against a uniform 512² run: every 1, 2, 3 steps the same within 1.1 %,
  every 4 steps 11 % more; each remesh costs about the same whatever the interval, so the remesh time falls as 1/N (on 8 ranks the
  time loop of N = 3 is 46 % shorter than that of N = 1). The low-Mach body cases ($v/S \approx 0.1$-0.3) stay within the rule at 4-5.

## Physics on the adaptive mesh

Viscous terms, the body force, the immersed-boundary forcing, manufactured-solution sources
(steady and time dependent) and every boundary condition run on the
face list. The immersed boundary forcing acts in every residual, the solid reset once per complete step.
A leaf inside a body (it holds no fluid and is no cell of the wall's band) has no fluxes of its own: a pass leaves out the faces between two of them and the tiles that lie
inside, their residual is zero, and they have no say in the time step (`CellFluxEngine::inside_body`, `cutcell_the_inside_of_a_body_does_not_count`). The lists of the faces and
leaves that remain are kept per level and made again when the leaves change or the wall moves.
In 3-D the [Smagorinsky and WALE closures]({{root}}turbulence/les.html) run on it too, each leaf with the filter width of its own
size and a coarse-fine face with the finer one's, so its flux is replaced and conserved like the molecular one
(`cases/validation/amr/les_octree.py`).
The [k-omega SST model]({{root}}turbulence/sst.html) runs on it in 2-D and 3-D, with a layer of finest leaves beside the `no_slip` sides and the body's band of finest leaves.
A closed viscous box conserves energy to roundoff, and the airfoil study below uses the full
Navier-Stokes + IBM path.

<figure>
<img src="{{root}}img/sod_amr.svg">
<figcaption>Sod shock tube, base 10×2 and 4 levels, remeshed every 2 steps, against uniform meshes at the
two finest levels (<code>cases/validation/amr/sod_amr.py</code>): the error of the 160×32 mesh with
47 % of its cells.</figcaption>
</figure>

## Fourth-order face flux

`flux_quadrature = fourth` ([Schemes]({{root}}modules/Schemes.html)) runs with `weno5` on quadtrees and octrees with OpenMP and MPI.
The transverse correction uses faces of the same size, including fine faces along a coarse-fine interface.
A missing transverse neighbour, a pressure jump detected by the shock sensor or a non-positive point state
leaves the flux of the averaged states in place.

* Where the four inner cells are leaves of the face's level, the six-cell WENO5-Z reconstruction can use
  virtual cell averages at either end. A mean of finer cells and a subcell average of a coarser leaf both
  represent one cell at the face's resolution.
* At a jump and on the first interior faces beside it, the short stencil uses four consecutive conserved
  averages $a,b,c,d$ at the same resolution. The upwind quadratics give $(-a+5b+2c)/6$ and
  $(2b+5c-d)/6$. If the virtual cells cannot be formed at the jump, the inputs or face states have
  non-positive density or pressure, or the face fails the pressure jump check, the primitive reconstruction applies.
* Along an axis with one refined neighbour and one same-level neighbour, the two halves of the refined
  neighbour supply a fourth datum for the coarse split. The difference of their averages and the three
  whole-cell averages determine a cubic along that axis. Its two half-cell averages preserve the coarse
  mean. The mixed terms and the range check are those of the quadratic fit above.

For the coarse stages, the solver saves the finer leaves needed by the stencil at the start of each half-step.
The first stage reads the initial values, the second reads the final values, and the third reads the midpoint
values. The coarse-fine flux still comes from the fine stages through the register. A fully refined mesh
gives the uniform result bit for bit. The short stencil and the time coupling limit the order at a level jump.

Each rank keeps the faces up to two transverse steps from the faces it computes, along with the leaves needed to reconstruct their states.
The first neighbours supply the point fluxes and the second neighbours supply the face averages used to obtain those point fluxes.
Only the original faces contribute to the rank's flux balance and wave speed. A rank boundary therefore leaves the correction unchanged.

## Output, checkpoints, restart

Each snapshot is one `<case>_<step>.vtu` (an unstructured grid with one quad per leaf, or one hexahedron per leaf of a 3-D octree;
cell fields Density, Pressure, Temperature_nondim, Mach, Velocity and `AMR_Level`, and in an LES round a body the
[wall fields]({{root}}turbulence/les.html#wall-diagnostics)). Under MPI each rank writes the `.vtu` of
its owned leaves and rank 0 a `<case>_<step>.pvtu` that lists them; the `.pvd` series points at the
`.vtu` or `.pvtu`. `python/fenice` reads both with `fenice.read_vtu`.

The checkpoint `<case>_restart.npz` holds the leaf list (level, `i`, `j`, and `k` in 3-D), the state of every leaf (five columns in
3-D, with $\rho w$), `t`, the step number and the lagged wave-speed bound, so a restarted run continues the same trajectory bit for
bit, also on a different number of ranks. A checkpoint resumes only on the base mesh it was written for. The final state
(`dump_state`) is the per-leaf `U` plus `leaf_meta` with columns `x0, x1, y0, y1, level` (`x0, x1, y0, y1, z0, z1, level` in 3-D).
A hot start from a uniform or an adaptive checkpoint (of the same dimension) interpolates the source at the leaf centres, bilinearly
in 2-D and trilinearly in 3-D. Probes, sample lines and time averages work on the leaves in 3-D too, and so do the body loads
(`[[force]]`): Fx, Fy and Mz (about z) are the momentum balance of the solid leaves, summed in leaf order, the quantity the monitor
reports, so a 3-D row equals the serial one for any number of ranks.

## Parallel runs

OpenMP threads share the face loops of a level. With `use_mpi` each level is cut into contiguous blocks of equal cost along
its Morton order and a rank advances its owned leaves. The cost of a leaf is a fixed integer weight: a finest-level leaf of the
cut-cell wall's band (its centre within half a cell diagonal of the body's surface, or on the fluid side within two finest cells of it)
counts as several ordinary leaves (`kCutBandWeight2` / `kCutBandWeight3`), every other leaf as one, so the ranks that hold the
band own fewer leaves. The weight is computed from the leaf and the body's current pose only, so every rank gives the same cut; each
level is cut on its own because its stages synchronise the ranks on their own. A run without a body has blocks of equal leaf count.

* A rank keeps only its owned leaves and the halo, the leaves its faces read
(stencil points, virtual cells, gradients): its share of the mesh, faces, stencils and state, with the same numbers a whole-mesh
build gives for them (a face that read a leaf outside the share would be an error, checked when the share is made).
* The remesh
does not gather the state: each rank takes the indicator of its owned leaves from the leaves around them (the ones it does not hold
are fetched from their owners), the refine / coarsen flags of all ranks are gathered (one number per leaf), every rank applies
them to the topology of the whole mesh (leaves and faces, no state; the ripple and the merges are the same on every rank), builds
the state of its new leaves from the old leaves they come from, and builds its new share over the old one: only the margin
around its owned leaves is fetched and looked up, and the faces, neighbour codes and stencils of a leaf that had no leaf come
or go next to it are copied from the old share (`FENICE_FULL_REBUILD=1` computes them all; the tables are the same)
(`FENICE_REPLICATED_REMESH=1` keeps the whole mesh and state on every rank and remeshes it there instead).
* The owners exchange the halo after each stage, the final state of a level
after it advanced, and the registers of the coarse-fine faces.
* A same-level face is computed by both owners with the same inputs, a coarse-fine face
by the owner of the fine leaf.
* The result is identical to the serial run for any number of ranks (1 to 7 are checked in
`amr_mpi.py --check`, on cases with remeshing, an immersed body, viscosity, a non-reflecting outlet and a time-dependent source).

**Known limits.** The indicator, the flags and the state of the new leaves are local, each rank builds its share of the mesh and the engine tables directly from the leaves near its own (a wider reach is tried if a face reads what the share lacks), and the first mesh is adapted the same way, so no rank builds the engine of the whole mesh or adapts a mesh with faces (the base mesh itself is constructed once at setup, and released when the first share has been cut from it).

* No rank holds the topology of the whole mesh: the ranks fetch the leaves around their own from the owners, settle the ripple and the merges between them and migrate the new leaves; same result bit for bit).
* **Memory and time per rank** (the largest over the ranks, airfoil with 2 levels, 50 steps; the 1440×720 wall times are from the separate memory study):

  | Ranks | 720×360: end MB | peak MB | wall s | 1440×720 (1.06 M leaves): end MB | peak MB | wall s |
  |---|---|---|---|---|---|---|
  | 1 | 424 | 487 | 5.0 | 1315 | 1566 | 19.5 |
  | 2 | 246 | 300 | 3.9 | 897 | 1033 | 14.8 |
  | 4 | 178 | 187 | 2.3 | 548 | 626 | 10.2 |
  | 8 | 114 | 114 | 1.4 | 376 | 396 | 7.0 |
  | 16 | 83 | 83 | 0.88 | 268 | 273 | 4.3 |

  On 24 and 48 ranks the peak of the large mesh stays at 270 MB (the end falls to 237 and 212 MB).
* The peak is the remesh and the first share.
* A checkpoint is written by rank 0 as the leaves of each rank reach it, one rank after the other: it holds its own leaves and those of one other rank, never the whole state.
* The whole mesh is gathered on rank 0 only for the post-processing outputs (probes, samples, averages) and for `dump_state`.
* On one node
OpenMP is the better choice; MPI gives the same result for any rank count and a moderate speed-up.
* A checkpoint on several ranks is written rank after rank (an `NpzWriter` with reserved entries, zip64 for 4 GB and more), so no rank holds the whole state;
the final `dump_state` gathers the leaves on rank 0 (a transient copy of the whole state); a restart cuts each rank's share from the leaf list of the checkpoint (three integer arrays) and reads only the state rows of its own leaves and their halo (`NpzFile`), so no rank holds the whole state or mesh; a hot start reads the whole source field.
* At the end of a run the solver prints the resident memory of the ranks (after setup, after the initial adaptation, at the end,
the peak: minimum / maximum over the ranks) and the size of the tables of a rank: about 1.4 kB per leaf on the airfoil
(`cases/validation/amr/amr_memory.py` measures it on 1 to 48 ranks; the remesh is distributed as well, see below).

## Cost and scaling

Machine for all numbers: a workstation with a Threadripper PRO 5965WX (24 cores, 48 hardware threads), gcc build under Linux, `FENICE_PROFILE=1` where the time is split, on an idle
machine (the solver was also built and run on other x86-64 and ARM64 machines, see [Getting started]({{root}}guide/getting-started.html)). The right question is what an adaptive run costs **against a uniform run that gives the same answer**, that is, on the same finest mesh;
the adaptive run against itself on more cores (further below) only says how well it parallelises.

### Against a uniform run on the same finest mesh

<figure>
<img src="{{root}}img/amr_advantage.svg">
<figcaption>Left: the 2-D airfoil (Re 1000, 720×360 base mesh, two levels, so the finest mesh is 2880×1440; the airfoil and the wake refined)
on 1 to 16 OpenMP threads, adaptive and uniform for the same simulated time (<code>cases/validation/amr/amr_advantage.py</code>). Right: leaves
over uniform cells and time over uniform time for the 2-D airfoil and the 3-D octree sphere.</figcaption>
</figure>

| | 2-D airfoil, 2 levels | 3-D sphere, Re 20, 2 levels |
|---|---:|---:|
| uniform cells at the finest resolution | 4 147 200 | 432 000 |
| adaptive leaves at the end | 268 287 (6.5 %) | 76 323 (18 %) |
| time loop, adaptive / uniform, 1 thread | 4.8 s / 93.6 s: **19× faster** | 0.37-0.43 (steady state): **2.3-2.7× faster** |
| time loop, adaptive / uniform, 16 threads | 0.85 s / 12.1 s: **14× faster** | 0.29-0.33 (steady state): **3.0-3.5× faster** |
| difference of the result | loads of the fine mesh (see the [airfoil]({{root}}cases/airfoil.html) page) | $C_d$ within 0.01-0.12 % (Re 20 and 100, see the [sphere]({{root}}cases/sphere.html) page) |

Two things make the adaptive solver win by more than the cell count would suggest at first sight, and one limits the gain:

* A uniform mesh pays for the finest cell **everywhere**, and the time step of the finest level too: the uniform run takes four times more steps than
  one coarse step of the adaptive run (200 against 50 here), the adaptive one subcycles only the fine levels, which hold a small part of the cells.
* The 2-D airfoil needs 6.5 % of the cells, the 3-D sphere 17 %, at only two levels: a refined region of a given thickness is a smaller fraction of the
  domain the finer the target resolution is, so the saving grows with the number of levels.
* The adaptive run has overhead that a uniform mesh does not (the face list, the virtual cells, the flux registers, the remesh), and its step scales less well on threads (below). With more cores the ratio therefore creeps up (0.051 on one thread, 0.070 on 16 for the airfoil), it does not reverse.

A coarse uniform mesh is of course cheaper than a fine adaptive one (the 192×96 airfoil mesh takes 0.7 s); but it does not resolve the flow, and what
counts is the time to a given error: AMR reaches the loads of the 768×384 mesh in 8.7 s against 16.3 s (see the [airfoil]({{root}}cases/airfoil.html) page).

### Scaling on one node

The same airfoil run (720×360 base mesh, 2 levels, 50 steps, 268 287 leaves):

| run | wall time | speed-up | of which remesh |
|---|---:|---:|---:|
| serial, 1 thread | 4.69 s | 1.0 | 0.80 s |
| OpenMP, 2 / 4 / 8 / 16 threads | 2.63 / 1.74 / 1.24 / 0.83 s | 1.8 / 2.7 / 3.8 / 5.7 | 0.46 / 0.31 / 0.24 / 0.21 s |
| uniform 2880×1440, 1 / 16 threads (200 steps) | 93.6 / 12.1 s | 1.0 / 7.7 | |
| MPI, 2 / 4 / 8 / 16 ranks, each rank its share of the mesh | 3.74 / 2.36 / 1.53 / 0.91 s | 1.3 / 2.0 / 3.1 / 5.1 | 1.56 / 0.98 / 0.66 / 0.46 s |

Every final state is bit for bit the serial one (`amr_mpi.py`). Up to 16 workers OpenMP threads are ahead of MPI ranks at every count, and the two meet at 16 (5.7× and 5.1×);
the uniform run gains 7.7× on 16 threads and its time stays 15 times higher.

* The adaptive step parallelises less well than the uniform sweep because its levels are small (loops
under 512 items run on one thread), the remesh scales less than the stepping, and 50 steps are short (the remesh and the setup are a fixed part of them, which a long run
amortises less than it looks: the remesh stays 17-25 % of the time loop on threads, and 42-50 % on ranks).
* The remesh of a rank's share costs 0.5-1.6 s against 0.2-0.5 s on threads,
while the stepping alone scales on ranks as well as on threads, so MPI is for runs that do not fit in the memory of one node, or that go beyond it.
* The larger airfoil (1440×720 base mesh, 1.06 M leaves, 50 steps) takes 19.1 s serial, 3.4 s on 16 threads (5.7×) and 4.2 s on 16 ranks (4.6×), and its best time on MPI is 3.6 s on 48 ranks (5.3×);
with WENO5-Z the same run takes 35.8 s serial and 4.7 s on 48 ranks (7.7×), and the remesh is a smaller share of it (36 % against 45 % for MUSCL on 48 ranks). The scaling over 1 to 48 workers of this and
of the other adaptive and uniform cases is on the [Performance]({{root}}guide/performance.html#scaling-on-a-24-core-workstation) page.

<figure>
<img src="{{root}}img/amr_mpi.svg">
<figcaption>AMR airfoil on a 720×360 base mesh with 2 levels, 50 steps, 1 to 16 workers on the 24-core workstation
(<code>cases/validation/amr/amr_mpi.py</code>). Left: speed-up over the serial adaptive run on OpenMP threads and on MPI ranks,
for the time stepping alone and with the remesh. Right: time of the uniform run on the
same finest mesh over the time of the adaptive run, on the same number of threads. Every final state is bit for bit the serial one.</figcaption>
</figure>

The 3-D sphere (octree, 76 k leaves, Re 20, 200 steps from the steady state), time per unit of physical time:

| Workers | OpenMP threads (s) | MPI ranks (s) | Remesh share (ranks) | MB per rank at the end (peak) |
|---|---|---|---|---|
| 1 | 30.5 | | | |
| 2 | | 18.8 | 8 % | |
| 4 | 9.2 | 11.5 | 11 % | |
| 8 | 6.8 | 7.6 | 17 % | 64 (78) |
| 16 | 4.9 | | | 111 (144), one process of 16 threads |
| 24 | 4.7 | 4.9 | 31 % | 60 (77) |
| 48 | 4.7 | 5.0 | 42 % | 66 (77) |

Threads reach 6.3× on 16 and gain little more on 24 and 48.

<figure>
<img src="{{root}}img/amr_memory.svg">
<figcaption>Memory and time per rank of the airfoil on 1 to 16 MPI ranks (720×360 and 1440×720 base meshes, 2 levels, 50 steps; <code>cases/validation/amr/amr_memory.py</code>):
the resident memory of the largest rank, at the peak and at the end, and the wall time split into the time stepping and the remesh.</figcaption>
</figure>

### Where the time goes

<img src="{{root}}img/amr_time_split.svg">

The measured splits as stacked bars, each bar the whole measured time (`cases/validation/amr/time_split.py`; the "rest" parts are differences of measured totals). Reading them:

* **The step is faces.** In the 3-D sphere step (60 steps on one thread, 4.26 s) the face fluxes take 3.54 s (83 %): the convective faces 1.44 s, the primitive state and
  the virtual cells (means of the fine leaves under a coarse neighbour, interpolated values; the pass of a level evaluates those of the sizes it reads) 0.89 s, and the rest, the viscous cell quantities and faces, about 1.2 s. The stage copies, flux
  registers, the gather of the cell fluxes, the immersed-body forcing and the halo exchanges are the other 17 %.
* **The remesh is the price of adaptivity** and what limits the parallel efficiency: 17-25 % of the 50-step airfoil run on threads (17 % of the 60-step sphere run on 16 threads), but about 40-50 % of it on ranks:
  0.62 s of 1.53 s on 8 ranks for the airfoil above, where the leaves change at every remesh and each rank builds its new share over the old one, and 1.28 s of 1.87 s on 16 ranks
  for the sphere (60 steps), of which the rebuild is 0.96 s and the fetch of the leaves 0.46 s.
* **On the 2-D airfoil** (720×360 base mesh, 1 thread, 50 steps) the remesh is 0.86 s of 5.0 s: the wave-speed
  bound 0.31 s, the indicator 0.28 s, the adaptation of the mesh 0.24 s and the engine build 0.21 s. A remesh that changes no leaf costs only the indicator, and the engine tables are updated, not rebuilt.

`FENICE_PROFILE=1` prints these sections (the `amr:` and `fetch:` lines); `cases/validation/amr/amr_memory.py` measures the memory per rank, about 1.4 kB per leaf on the airfoil.

{{widget:AMR}}

### References

* Löhner, R. (1987). An adaptive finite element scheme for transient problems in CFD.
  *Comput. Methods Appl. Mech. Eng.* 61(3), 323-338.
* Morton, G. M. (1966). A computer oriented geodetic data base and a new technique in file
  sequencing. Technical report, IBM Ltd., Ottawa.

---

*Declarations: [`fv/CellMesh.hpp`]({{root}}api/AMR.html).*
