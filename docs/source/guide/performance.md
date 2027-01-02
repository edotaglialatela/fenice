---
title: Performance and parallelism
nav: Performance
section: User guide
order: 50
---

> **In short.** Fenice uses vector instructions, OpenMP threads and MPI ranks together, and the result is the same bit for bit whichever you use.
> For one node use threads (the default); use MPI for several nodes or for more memory than one node has.
> The [practical notes](#practical-notes) are the quick answers; the tables are the measurements behind them.

Every kernel is native C++. Three levels of parallelism combine:

| Level | Mechanism | Used for |
|---|---|---|
| Vector | four faces or cells at a time: AVX2 (x86-64) or NEON (ARM64) | Riemann solvers, the MUSCL and WENO5-Z reconstructions, the viscous cell quantities and time-step bound |
| Tiles | OpenMP over regular blocks of cells | the convective and viscous terms of uniform meshes and of the smooth regions of adaptive ones |
| Faces | OpenMP over the faces and leaves of one refinement level | the cells beside a level jump, a body or a special side; time-scheme updates |
| Domain | MPI over the cells of each level, cut along a Morton curve | large meshes, multiple nodes (any rank count; see the limits below) |

**Vector kernels.** On x86-64 CPUs with AVX2 and on ARM64 (NEON) the Riemann solver (the three HLLC variants, ideal and stiffened gas) runs four faces
at a time, and the MUSCL and WENO5-Z reconstructions run four faces at a time too (on AMR meshes for the interior faces whose stencil is made
of leaves; MUSCL is fused with the Riemann solver there). Every lane performs the same
IEEE operations in the same order as the scalar code (no fused multiply-add, no vector min / max, every branch computed and
selected by a mask), so the results are **bit-identical** with and without it, on any CPU.
* The scalar code is used on other CPUs
and for the leftover faces of a batch; `FENICE_NO_SIMD=1` switches the vector kernels off (to time them, or to check the bits).
* The Riemann solver costs 47 / 71 ns per face (HLLC / Low-Mach) as scalar code and 16 / 21 ns vectorised
(`bench_riemann`).
* On ARM64, where a value is two NEON registers, the gain is smaller: 55 / 84 against 41 / 54 ns on a hosted Linux
runner and 63 / 101 against 30 / 32 ns on an Apple-silicon one (shared machines: indicative figures).
* The viscous cell quantities (velocities, temperature and the gradients from the four neighbours) and the viscous time-step bound of
AMR meshes also run four leaves at a time, for runs of consecutive leaves whose neighbours are leaves (the others take the scalar
path).
* On the 720×360 airfoil (50 steps, one thread) all the vector kernels together save 3.1 s: 4.6 s against 7.7 s with `FENICE_NO_SIMD=1`
(workstation, gcc).
* The kernels are written once, on a small set of operations (`SimdOps.hpp`: add, subtract, multiply, divide,
square root, comparisons that give a mask, bit logic and the selection of a lane) that each instruction set provides as one block of
that file: a value is four doubles, one AVX2 register or two NEON registers.
* On x86-64 the file of the kernels is compiled for AVX2 (`/arch:AVX2` with MSVC,
`-mavx2` with gcc / clang; FMA stays off): without `/arch:AVX2` the MSVC build of these kernels was 0.42 s *slower* than the scalar
loops.
* The CPU check that decides whether they run is compiled without AVX, so the program still starts on older CPUs.
* The viscous
face flux stays scalar: its vector version was slower than the scalar loop (1.1 to 1.25 s against 0.88 s), the kernel being dominated
by scattered loads with three divisions per face.

**Fused passes.** Uniform and adaptive meshes go through the same engine. It takes the regular cells in square or cubic **tiles** of
8, 16, 32 or 64 cells a side (8, 16 or 32 in 3-D), the [blocks of regular leaves]({{root}}modules/AMR.html#blocks-of-regular-leaves), and computes the residual of a tile in one pass: the reconstruction (MUSCL or
WENO5-Z, or the cell states, first order), the Riemann solver and the flux balance run on a row of faces at a time, so the face
fluxes and the left / right states never go to memory. `FENICE_NO_FUSED=1` goes face by face
over a list of all faces instead; the two give the same bits (`cellflux_tiles_equal_the_face_list_bit_for_bit`).

* A tile converts its own cells, and the two (WENO5-Z: three)
beyond each of its faces, to primitive variables in a small per-thread block, so the primitive state of the whole mesh is never stored.
A face between two tiles is solved by both, with the same bits, so the tiles do not show in the results.
* The viscous terms of a tile are one sweep over its rows as well. The velocity, temperature and their derivatives of two rows (in 3-D: of two planes)
stay in a small per-thread buffer, and nothing but the state and the residual goes through memory. The dynamic subgrid model is the
exception: it filters the cell quantities of the whole mesh, which are stored for it.
* With the SST model the same sweep also makes the eddy viscosity's part of the viscous fluxes and the transport of $k$ and $\omega$.
* The cells beside a level jump or a body, and beside a few special sides (with the SST model beside every side that is not periodic), go face by face. On a uniform mesh nearly every cell lies in a tile.
On an adaptive one the gain depends on how many leaves do: most of them in a smooth region refined as a whole, none in a thin refined layer round a body.
* Passes that only copy or convert a whole array run at the same
rate on one thread and on sixteen, so they limit the thread scaling of a large mesh; that is why removing them pays most on many
threads.
* The primitive
variables share one reciprocal of the density and the divergence multiplies by the reciprocal of the cell area, so the divisions
per face are few.
* Measured on the workstation (ns per cell-stage, 1 / 16 / 48 threads; $2048^2$ to $4096^2$ and $256^3$ meshes, SSP-RK2 for MUSCL and SSP-RK3 for WENO): MUSCL with the Euler equations 46 / 5.0 / 3.8
(the convective part of the viscous run), viscous Taylor-Green 66 / 8.4 / 6.9, 3-D viscous Taylor-Green 166 / 31 / 32, WENO5-Z 85 / 8.4 / 7.0,
WENO5-Z with the fourth-order flux 158 / 13 / 11. These are the numbers of the estimator below.

**Loop parallelism.** Loops shorter than `kOmpMinWork` (4096 items) run on one thread,
because OpenMP fork/join would cost more than the work; the loops over the cells and faces of a level, whose items cost more, use threads from
`kOmpMinCellWork` (512) items, and those over the cells of an immersed wall, whose items cost far more, from `kOmpMinHeavyWork` (128). All reductions, such as the
maximum wave speed, are order-independent maxima. Results are
therefore **bit-identical for any thread count**.

**AMR.** A level advances with the other levels frozen, so the face and leaf loops of a level are
ordinary OpenMP loops (serial below `kOmpMinCellWork`). The result does not depend on
the thread count.

**MPI.** The cells of each level are [distributed over the ranks]({{root}}modules/DomainDecomposition.html) along a Morton
(Z-order) curve. On an adaptive mesh the result is identical to the serial one for any number of ranks, but the speed-up is
limited: the indicator and the flags are local to each rank, but the adaptation of the whole mesh (its leaves and face list) and the
build of the stencils are repeated on every rank, while between remeshes a rank stores only its leaves and the halo. On one rank or thread the update after a remesh is
incremental: only the leaves the adaptation touched and their face neighbours are recomputed, the rest is copied. OpenMP threads
are faster on one node; see [AMR]({{root}}modules/AMR.html) for the timings.

Each rank runs one OpenMP thread by default, to avoid oversubscription. Pass
`--threads N` or set `OMP_NUM_THREADS` for hybrid MPI + OpenMP runs. The MPI result is
identical to the serial one.

## Graphics card

With `device = gpu` the time steps of a run are taken on an NVIDIA graphics card. The program has to be built with `FV_GPU`
(`build.ps1 -Gpu`, see the [build options]({{root}}guide/getting-started.html#build-options)). The state stays on the card between the steps and
comes back for snapshots, monitor rows, checkpoints and the scan of the state every 50 steps, so frequent output costs more there than on the CPU.
On a refined mesh all levels are stepped on the card, with their subcycling. The leaves to refine are chosen on the CPU: the state comes back for every
remesh, and goes up again with the new mesh when the leaves have changed. The geometry of a body is made on the CPU too; its wall is computed on the card. The loads
in the monitor table are evaluated on the CPU, one residual for each row.

```powershell
build\release\fenice.exe --case "Taylor-Green Vortex 3D" --set nx=128 --set ny=128 --set nz=128 --set device=gpu
```

**What it covers.** Uniform and refined meshes in 2-D and 3-D, with at least three cells of the base mesh along each axis, in one process: first order, MUSCL and WENO5-Z, every limiter, both Riemann solvers, the three time schemes, the
viscous terms, every kind of side, also with values that change in time, body forces and steady sources, ideal and stiffened gas, and immersed bodies at rest of every shape, with slip and no-slip walls, also cut by planes of symmetry or standing on a road.
The [SST model]({{root}}turbulence/sst.html) runs there too, with the wall law of `no_slip` sides, roads and bodies in 3-D, but not with a body in 2-D.
Bodies that move, the other wall models, LES, mesh files, the fourth-order flux, the positivity fallback, sources that depend on time and MPI stay on the CPU: such a run stops at the
start with an error that names the setting.

**Precision.** Cards made for graphics compute in double precision at a small part of their speed.

* `gpu_precision = mixed` (the default) computes the fluxes in single precision and keeps the state, the balance of each cell and the update in double. Mass and energy
  are conserved as on the CPU, with a body and between solid sides too. Small differences are kept apart from the large numbers they ride on: the pressure counts from the least pressure at the
  start of the run, which the checkpoint keeps, so a resumed run is the uninterrupted one.
  The wall of a body is computed in double.
* `gpu_precision = double` gives the final state of the CPU, bit for bit; only the slip wall of a curved 2-D body and runs with the SST model can differ, in the last digits (by less than $10^{-13}$ in the runs of `device_runs.py`). It suits a card with fast double precision, and a check of `mixed`.

The rounding of `mixed` is best read against the error of the mesh (the difference to a run with half the cell size), here on $128^2$ and $256^2$ cells:

| Flow | velocity | pressure | density |
|---|---:|---:|---:|
| isentropic vortex, MUSCL | 0.02 %, 0.1 % | 0.07 %, 0.3 % | 0.08 %, 0.5 % |
| isentropic vortex, `weno5` | 0.2 %, 1.1 % | 0.5 %, 2.7 % | 0.4 %, 2.3 % |
| Taylor-Green, Mach 0.1 | 0.04 %, 0.2 % | 0.07 %, 0.5 % | 0.1 %, 1.5 % |
| Taylor-Green, Mach 0.05 | 0.05 %, 0.3 % | 0.1 %, 0.7 % | 0.4 %, 2.5 % |
| Taylor-Green, Mach 0.03 | 0.08 %, 0.6 % | 0.3 %, 1.2 % | 0.5 %, 3.3 % |
| Taylor-Green, Mach 0.01 | 3 %, 12 % | 6 %, 43 % | 5 %, 33 % |

* The error of the mesh falls with the cell size and the rounding does not, so its share grows on a finer mesh and with a more accurate scheme.
* At Mach 0.01 the flow itself is that sensitive: in double precision, an initial pressure moved by one part in $10^{10}$ changes the velocity by 2 % and 7 % of the error of the mesh.
* On meshes refined by one or two levels in a fixed box (base $64^2$ and $128^2$) the shares are of the same size: at most 0.2 % for the vortex with MUSCL and the Taylor-Green flow at Mach 0.1, 0.7 % with `weno5`, 3 % at Mach 0.01.
* Where a shock crosses a refined mesh with a reconstruction, a rounding can decide which leaves are refined and where a level jump falls back to limited slopes. Single leaves
  then differ by about 1 % between `mixed` and `double`, and by as much between two runs in double precision whose initial states differ by one part in $10^{13}$. The error against the
  exact shock tube is the same within 0.1 %.
* With a body the drag of `mixed` was within 0.02 % of the one of `double` (cylinder up to $160\times80$ cells at low speed and $160^2$ at Mach 2, airfoil, sphere), the lift of the airfoil within 0.03 %.
* In a gas like water ($p_\infty = 6\cdot10^8$ Pa) the largest difference in pressure is 0.02 to 0.04 % of its range for a pulse of 1 MPa, and about 1 % for a vortex of 1 m/s (Mach 0.0006), where it is 1.6 % of the error of the mesh.

For flows slower than Mach 0.03, and for `weno5` on a very fine mesh of a smooth flow, compare with `double` once before relying on `mixed`.
A `mixed` run whose largest Mach number at the start (of the initial flow, a moving wall or an inlet) is below 0.03 prints a warning that recommends `gpu_precision = double`.

**Memory.** The line `[GPU] memory` at the end of a run says what it took on the card. As a guide in `mixed`: 0.55 kB for each leaf (1 kB in `double`) and, with a 3-D body, 4 kB for each cut cell and each cell beside one.
A run that needs a little more than the card has free keeps the arrays that a step reads least, up to about 0.08 kB for each leaf, in the computer's memory. It says so in a warning: the result is the same, the steps take longer, because that memory is reached over the slow link between the two (on a GeForce RTX 4060 11 % for a refined mesh round a car, 28 % for a uniform one).
If this is not enough, the run stops at the start. If its mesh outgrows the card later, it stops with an error after saving a checkpoint, from which it goes on with `resume = true` and `device = cpu`.

**Speed.** On a GeForce RTX 4060 the viscous Taylor-Green vortex on $128^3$ (MUSCL, SSP-RK2) takes 9.4 ms per step in `mixed`, against 87 ms on 8 threads of the desktop processor
beside it (Ryzen 7 7800X3D); in `double` this card is as fast as the 8 threads.
The same flow on $64^3$ cells refined once in a box (1.87 million leaves) takes 44 ms per step of the base level in `mixed`, against 270 ms, the remesh every three steps included.

With a body, on the same two machines, the remesh included and without monitor rows (ms per step):

| Flow | cells or leaves | 8 threads | card, `mixed` | gain |
|---|---:|---:|---:|---:|
| sphere, `ibm_sphere`, refined | 42 000 | 30.9 | 14.2 | 2.2 |
| blunt cone in a wind tunnel, `example_stl_wind_tunnel`, refined | 236 000 | 83.3 | 31.3 | 2.7 |
| airfoil, `ibm_airfoil`, uniform $1440\times720$ | 1 037 000 | 26.6 | 5.4 | 4.9 |
| airfoil, `ibm_airfoil`, uniform $2880\times1440$ | 4 147 000 | 108 | 19.1 | 5.7 |
| airfoil, `ibm_airfoil_amr`, refined | 21 000 | 2.9 | 4.8 | 0.6 |

A step costs the card some milliseconds however small the mesh, so the last case, a small 2-D mesh, is faster on the CPU.

## Cost of the reconstructions

Wall time of the whole run on the 24-core workstation of the next section (gcc, OpenMP, one process, 44 threads), cases as in the validation studies: the 2-D isentropic vortex
over one period (`nx = ny = 256`, 65 536 cells) and the 3-D Taylor-Green vortex at Re 1600 on $64^3$ to $t = 20$.
MUSCL uses the MC limiter with SSP-RK2, the WENO schemes SSP-RK3, CFL 0.5.

| Case | scheme | 1 thread | 44 threads | 44 threads vs 1 | $L_2$ density error / peak $\varepsilon$ |
|---|---|---:|---:|---:|---|
| vortex $256^2$ | MUSCL (MC) | 21.4 s | 2.6 s | 8.4× | $6.4\cdot10^{-5}$ |
| vortex $256^2$ | `weno5` | 64.0 s | 6.0 s | 10.6× | $2.1\cdot10^{-6}$ |
| Taylor-Green $64^3$ | MUSCL (MC) | 470 s | 101 s | 4.7× | 0.01133 |
| Taylor-Green $64^3$ | `weno5` | 1053 s | 188 s | 5.6× | 0.01267 |

`weno5` costs about 2.2 to 3.0 times the MUSCL run on one thread (on the 2-D mesh of 65 536 cells both schemes gain 8 to 11 times on 44 threads, on the 3-D mesh 4.7 to 5.6 times). The error is what the extra cost buys: on the smooth vortex `weno5` reaches at
$128^2$ (8.1 s on one thread) an error below that of MUSCL at $256^2$ (21.4 s), so for a given error it is the cheaper scheme there;
the Taylor-Green reference peak is 0.0127. The thread count never changes the result: all runs above are bitwise equal on 1 and 44 threads.

## Scaling on a 24-core workstation

The timings of the studies, here and on the [AMR]({{root}}modules/AMR.html) page, are measured on one workstation, a Threadripper PRO 5965WX (24 cores, 48 hardware threads, gcc, Linux). The solver was also built and run on other x86-64 machines (MSVC and gcc), on Apple M4 and on Linux ARM64, with the tests and the regression references passing, but no timing of those machines is quoted.

Strong scaling of the time loop, minimum of two runs, no output.
Each case is a fixed number of steps: the viscous Taylor-Green vortex on $4096^2$ (MUSCL, SSP-RK2, 40 steps), the 3-D Taylor-Green vortex on $256^3$ (MUSCL, 10 steps), the AMR airfoil on a $1440\times720$ base mesh with 2 levels (50 steps, MUSCL and `weno5`)
and the octree sphere of the [sphere case]({{root}}cases/sphere.html) (60 steps). The speed-up is the time loop on one rank (or one thread) over the time loop of the run; ranks are bound to
physical cores up to 24, and the counts above 24 use both hardware threads of a core.

The speed-up compares a run with the same case on one core, so it says how well a case parallelises, not what it costs. The adaptive cases parallelise less (their levels are small and the remesh
is a fixed part of the step) but they start from far less work. On the same finest mesh the adaptive time loop is the shorter one at every worker count, and the adaptive airfoil on **one** thread
(4.8 s) is faster than the uniform run on 16 threads (12.1 s):

| same finest mesh, time loop | uniform | adaptive | adaptive / uniform |
|---|---:|---:|---:|
| 2-D airfoil, Re 1000, 2 levels, 1 thread | 93.6 s | 4.8 s | 0.051 (19x faster) |
| 2-D airfoil, 16 threads | 12.1 s | 0.85 s | 0.070 (14x faster) |
| 3-D octree sphere, Re 20, 2 levels, 1 thread | - | - | 0.37-0.43 (2.3-2.7x faster) |
| 3-D octree sphere, 16 threads | - | - | 0.29-0.33 (3.0-3.5x faster) |

The measurements, and the error each pair reaches, are on the [AMR]({{root}}modules/AMR.html#against-a-uniform-run-on-the-same-finest-mesh) page; the table of speed-ups below is therefore read for the scaling of each case, not for the ranking of the cases.

| Case | 1 rank | best MPI | best OpenMP | best ranks x threads |
|---|---:|---:|---:|---:|
| uniform 2-D MUSCL $4096^2$ | 89.1 s | 10.1x (48 ranks) | 9.6x (48 threads) | 11.8x (6 x 8) |
| uniform 3-D MUSCL $256^3$ | 53.8 s | 8.7x (16 ranks) | 6.1x (24 threads) | 10.4x (12 x 4) |
| AMR airfoil, MUSCL | 19.1 s | 5.3x (48 ranks) | 5.7x (24 threads) | 4.9x (24 x 2) |
| AMR airfoil, `weno5` | 35.8 s | 7.7x (48 ranks) | 7.4x (48 threads) | 6.9x (24 x 2) |
| AMR octree sphere | 4.51 s | 2.6x (16 ranks) | 3.9x (16 threads) | 2.0x (8 x 3) |

<figure>
<img src="{{root}}img/workstation_speedup.svg" alt="Speed-up of the six cases on MPI ranks, OpenMP threads and ranks x threads">
<figcaption>Speed-up of the time loop of the six cases on MPI ranks, OpenMP threads and ranks x threads (triangles, at the number of ranks). The grey band marks the counts above the 24 physical cores.</figcaption>
</figure>

<figure>
<img src="{{root}}img/workstation_efficiency.svg" alt="Parallel efficiency of the six cases on MPI ranks, OpenMP threads and ranks x threads">
<figcaption>Parallel efficiency (speed-up divided by the number of workers) of the same runs.</figcaption>
</figure>

* **The uniform cases stop at 7 to 12 times the single-core speed**, whatever the mix of ranks and threads, and gain little past 16 to 24 workers: the same ceiling for MPI and OpenMP,
  as expected of passes over the whole array that are limited by the memory of the node. The hybrid runs (6 ranks of 8 threads, 4 of 12, 12 of 4) are 8 to 20 % faster than the best pure mode on the uniform meshes.
* **The adaptive cases scale less, and stay ahead in time.** The speed-ups of 4.9 to 7.7 (airfoil) and 2.0 to 3.9 (octree sphere) are against a run that is already 2.3 to 19 times shorter than the uniform one (table above); the part that limits them is the remesh, measured below.
* **MPI against OpenMP** is close on the uniform cases (ranks ahead on the 3-D mesh, 8.7x against 6.0x on 16 workers). On the adaptive meshes OpenMP is ahead up to 16 workers, and the remesh grows with the ranks:
  on the octree sphere 16 ranks take 1.77 s with 1.19 s in the remesh, 48 ranks take 2.9 s with 2.3 s in it, and 16 threads take 1.17 s. Use MPI to go beyond one node; on one node prefer threads, or a few ranks of several threads.
* **`weno5` scales better than MUSCL on the adaptive airfoil** (7.7x against 5.3x on 48 ranks): the larger arithmetic cost per cell hides part of the remesh (36 % of the time loop against 45 % for MUSCL on 48 ranks). On the uniform meshes the schemes differ little (10.1x for MUSCL and 10.8x for `weno3` on 48 ranks).
* A mesh of a few hundred cells gains nothing from threads: loops under 512 items run on one thread, because the fork/join would cost more than the work.
* The results are bitwise equal for every rank and thread count; only the time changes.

The weak scaling keeps $1024\times512$ cells per rank (viscous Taylor-Green vortex, MUSCL, 40 steps): the time grows from 2.6 s on one rank to 3.4 s on 4, 4.7 s on 16 and 11.6 s on 48, an efficiency of 0.78, 0.55 and 0.23;
threads give 0.78, 0.53 and 0.20.

<figure>
<img src="{{root}}img/workstation_weak_scaling.svg" class="w-52" alt="Weak scaling efficiency on MPI ranks and OpenMP threads">
<figcaption>Weak scaling (fixed cells per rank): $T(1)/T(N)$ on MPI ranks and OpenMP threads.</figcaption>
</figure>

<figure>
<img src="{{root}}img/workstation_time_split.svg" alt="Time of each section over the time loop, for each case and number of MPI ranks">
<figcaption>Where the time goes: (a) the sections of the uniform cases on one rank (the only rank they were profiled on); (b)-(d) the five largest sections of each adaptive case against the number of MPI ranks (maximum over ranks). Sections may nest, so the fractions of a case can add up to more than 1.</figcaption>
</figure>

The table of every run, with the time split by section, is `results/validation/workstation_scaling/scaling.md` (written by the scaling stage of the workstation script, see `cases/validation/workstation_postprocess.py`); `cases/validation/workstation_figures.py` draws the four figures from it.

{{widget:costEstimator}}

## Practical notes

* The final line of a run reports the **time-loop** duration. Snapshots are binary VTK
  by default (`vtk_format`); on very large meshes a high `save_interval` still keeps
  output from dominating the run time.
* `max_steps = N` stops a run after N steps, which is useful for timing.
* **Thread placement.** With an explicit `--threads N` of at most the physical cores the process may use, on a machine with SMT, the solver puts one thread on each physical core: two threads on the
  two siblings of one core compete for the same vector units (division, square root) while other cores idle. The cores come from the topology the system reports (Windows and Linux), so no processor is named.
  Nothing is placed with the default thread count (all logical CPUs), under MPI (the ranks of a node would overlap; leave that to `mpiexec`), when `OMP_PLACES`, `OMP_PROC_BIND`, `GOMP_CPU_AFFINITY` or `KMP_AFFINITY`
  is set, or with `FENICE_NO_PIN=1`. The results do not depend on the placement. On the workstation, whose Linux scheduler already spreads threads, placed and unplaced runs take the same time within 3 % at 8, 16 and 24 threads
  (`results/validation/ws_extra`); a system that puts two threads on one core gains more from it.

**Where the time goes.** `FENICE_PROFILE=1` prints the total time step and residual sections on uniform runs, including the time updates, viscous padding and conversion, viscous sweep, IBM forcing, body force and sources.

* It also prints the output and remesh sections on AMR runs (the region the indicator reads, the flags, the topology, the migration of the state, the rebuild of the share and its engine tables, the partition; inside the rebuild the fetch of the leaves, the mask, the partial mesh, the engine build, the partition and the localisation), with the minimum and maximum over the ranks.
* Sections are timed once per step or remesh, never per face.
* Nested sections are inclusive, so the total and its children must not be summed together.
* With the switch off, profile sections only take the cached flag check.
* An AMR time step is also split into the stage copy, the face fluxes (primitive state and virtual cells, convective faces with the blocks of regular leaves, viscous cell quantities, viscous faces), the search for those blocks, the flux registers, the gather into the cell residuals, the forcing and the halo exchanges (`amr: ...`), and `fetch_leaves` into its frontier, classification, exchange, serving and collection (`fetch: ...`).
* On one node a single process on all threads is faster than MPI ranks: on the octree sphere of the scaling table, 16 threads take 1.17 s against 2.16 s on 8 ranks (the remesh is 16 % of the first and 57 % of the second). Use MPI to go beyond one node, not within it.

## Adaptive meshes

The cost of an adaptive run against a uniform run on the same finest mesh, its scaling on threads and ranks and the split of its time
(the step, the remesh, the fetch) are measured on the [AMR]({{root}}modules/AMR.html#cost-and-scaling) page.
