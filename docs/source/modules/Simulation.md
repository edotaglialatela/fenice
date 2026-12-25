---
title: Simulation - the run driver
nav: Simulation
section: Methods
order: 100
---

> **In short.** `Simulation` is the object that owns a whole run: it reads the parameters, builds the mesh, schemes and boundary
> conditions, then drives the time loop. This page is a tour of the order in which things happen; read it before changing the
> solver itself.

`Simulation` owns every solver object of a run and drives it:

```text
setup(params)        mesh, EOS, BCs, Riemann solver, MUSCL, Navier-Stokes, body force,
                     IBM, time scheme, leaf mesh and engine, exporter, test case
initialize_field()   test-case initializer or hot start -> IBM forcing -> case BCs
                     -> initial adaptation (AMR) -> checkpoint (when resuming)
solve()              the time loop, on any number of threads and ranks
```

`fenice` (`cpp/apps/main.cpp`) resolves the parameters and calls these in order.
`initial_field()` runs the case initializer. On a 3-D mesh, a 2-D case is extruded
unchanged along z; the 3-D Taylor-Green case requires `nz > 1`. If MPI
is requested it first re-launches itself under `mpiexec`; every rank then makes the same calls.

There are two engines: the leaf cells of a Cartesian mesh, uniform or adaptive, and the cells of a mesh file
([Unstructured]({{root}}modules/Unstructured.html)). They share one time loop (`run_loop`). The loop owns the output times, the decision that a snapshot is due, the
stop requests (Ctrl+C or a file named `STOP` in the output folder) and `max_steps`. Each engine gives it four operations: the
step itself (state, solid reset, time), what follows every step (remesh, monitor row, post-processing outputs), the snapshot with
its checkpoint, and the stop request agreed by all ranks.

## Spatial residual

`CellFluxEngine` builds the right-hand side of the leaves, on a uniform and on an adaptive mesh, for all of them or for those a rank owns:

$$\mathcal R = \mathcal R_{\rm conv} + \mathcal R_{\rm visc} + \mathbf S$$

1. **IBM forcing.** The solid cells that a stencil reads take their ghost values (every stage).
2. **Face states.** Interior faces take the adjacent cells; boundary faces take the BC
   ghost. Under MPI, the cells of other ranks come from the halo.
3. **MUSCL** reconstruction (optional).
4. **Riemann fluxes** $\mathbf F^*_f$, and the convective divergence
   $\mathcal R_{\rm conv,i} = -\frac1{V_i}\sum_f \mathbf F^*_f\,A_f$.
5. **Viscous residual** (optional) from the cells and their gradients. It returns the
   speed $\max_d|u_d| + c + h/\Delta t_{\rm visc}$ of the worst cell, where $\Delta t_{\rm visc} = 1/(2D\sum_d\Delta x_d^{-2})$ with $D = \max(\tfrac43\mu/\rho,\,k/\rho c_v)$ and $h$ = `dt_length` is the length the time loop uses ($\min(\Delta x,\Delta y)$
   in 2-D, $2/\sum_d \Delta x_d^{-1}$ in 3-D); $S_{\max}$ is the larger of this and the convective
   wave speed, so the convective and viscous stability limits are used together (see
   [TimeScheme]({{root}}modules/TimeScheme.html)).
6. **Body force** (optional).

The function returns $S_{\max}$; under MPI it is all-reduced.

Regular blocks of cells, on a uniform mesh nearly all of them, are swept row by row without storing a face; the cells beside a level jump, a
body or a special side go face by face, through the same expressions and with the same bits ([Blocks of regular leaves]({{root}}modules/AMR.html#blocks-of-regular-leaves)).

## Time loops

* **Uniform mesh.** Each step takes its $\Delta t$ from the wave speeds of its own first stage, advances all cells with the chosen scheme, and
  applies the IBM solid reset. The files of the run hold the cells row by row.
* **Adaptive mesh.** The coarse $\Delta t$ comes from the previous step's $S_{\max}$ (a one-step
  lag, bootstrapped from all leaves at $t = 0$). The recursion of `CellAdvance` subcycles the
  hierarchy, and every `amr_refine_every` steps the mesh is remeshed (indicator, flags, adaptation,
  face-list rebuild).
* **Several ranks.** Every rank advances its own leaves and exchanges halos inside each residual
  ([Domain decomposition]({{root}}modules/DomainDecomposition.html)). A Ctrl+C on any rank is agreed by all-reduce, so no rank is left waiting in a
  collective.

A snapshot and a checkpoint are written every `save_interval` steps and a monitor line every
`monitor_interval` steps; a final snapshot, the checkpoint and the `.pvd` index are written at the end.

The progress line reports step, time, $\Delta t$, $S_{\max}$ (and the number of AMR
leaves) and the wall time. The final line gives the
time-loop duration.

---

*Declarations: [`fv/Simulation.hpp`]({{root}}api/Simulation.html).*
