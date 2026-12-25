---
title: Domain decomposition - the cells on the MPI ranks
nav: Domain decomposition
section: Methods
order: 90
---

> **In short.** A run on several MPI ranks cuts the list of cells into blocks of equal cost and exchanges the cells beside them
> each stage. You do not set this up by hand: `use_mpi = true` and `n_cpus` are enough, on any mesh and any number of ranks, and the
> result is identical to the serial one, bit for bit.

A uniform mesh and an adaptive one are distributed in the same way, because both are a list of leaf cells
([AMR]({{root}}modules/AMR.html); on a uniform mesh every leaf has the same size and none is ever refined). The cells of each
refinement level are sorted along the **Morton curve**, which visits a square of cells before it goes on to the next one, and the sorted list
is cut into contiguous blocks, one per rank. Cells that are close on the curve are close in space, so a block is a compact region
and few of its cells touch another rank. The counts of the blocks differ by at most one; beside an immersed body the cells of the wall count more, so the ranks
that hold them get fewer cells ([Parallel runs]({{root}}modules/AMR.html#parallel-runs)).

<img src="{{root}}img/mpi_blocks.svg">

*Left: a uniform mesh of $16 \times 12$ cells on four ranks. Right: the halo of rank 1 for a viscous flow with MUSCL.*

There is no condition on the shape of the mesh: a nearly 1-D problem, such as Shu-Osher with $n_y = 2$, is cut along its length because
the curve runs that way. A rank may even own no cell, when there are fewer cells than ranks.

## Halo exchange

A rank stores the cells it owns and its **halo**: the cells of other ranks that its faces read, no more and no less. The list follows from the
faces: two cells along the axis of a face for MUSCL, three for WENO5-Z, the cells
beside them for the cross derivatives of the viscous terms, and the cells two rows further for the transverse correction of the fourth-order flux. The owners send the
halo states before every residual evaluation, so every face sees the values it would see in a serial run:

* **Faces between two ranks** are computed by both, from the same states by the same expressions.
* **Periodic sides** are ordinary faces: the cell across the seam is a neighbour like any other, on whichever rank it lies.
* **Immersed bodies.** The ranks share out the work of the wall and sum its loads in one fixed order ([The immersed wall]({{root}}ibm/wall.html#under-mpi)).
* **Mass-flow inlets.** Every rank receives the cells along the inlet and averages their density in the same order.
* **The dynamic subgrid model** filters whole rows of cells. It moves the states to strips of rows for that, one strip a rank, and brings the model's terms
  back to the cells ([Physics]({{root}}modules/Physics.html)).
* **Time step.** $S_{\max}$ is all-reduced, so every rank takes the same $\Delta t$.

The result is that **an MPI run reproduces the serial run** bit for bit, for any number of ranks, in 2-D and 3-D. On a uniform mesh rank 0 gathers the
field for every VTK snapshot and checkpoint; an adaptive run writes its leaves as they arrive from the ranks. Each rank uses one OpenMP thread unless `--threads` or `OMP_NUM_THREADS`
asks for more.

{{widget:domainDecomposition}}

---

*Declarations: [`fv/CellParallel.hpp`]({{root}}api/CellParallel.html).*
