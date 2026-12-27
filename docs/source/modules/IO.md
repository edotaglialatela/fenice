---
title: Output and restart - VTK files and checkpoints
nav: Output and checkpoints
section: Methods
order: 80
---

> **In short.** Fenice writes ParaView-readable snapshots (`.vtr`, `.vtu` for AMR), a `.pvd` time index, and a checkpoint (`.npz`)
> that resumes the run bit for bit. `save_interval` sets how often, `resume` continues a run, and `monitor_interval` writes a CSV
> of forces and norms. This page describes each file.

## VTK output

`VTKExporter` writes ParaView-readable VTK XML (inline base64 binary by default; `vtk_format = ascii` writes text). Every file is written to
`<file>.tmp` and then renamed, so ParaView never sees a partially written file, even if
the run is interrupted mid-write.

* **Uniform mesh.** One `RectilinearGrid` `<case>_<step>.vtr` per snapshot, with the
  cell fields `Density`, `Pressure`, `Temperature_nondim` ($p/\rho$), `Mach` and
  `Velocity` (3 components). A 2-D grid is one cell layer (z extent `0 0`, $w = 0$); a 3-D grid
  has the z coordinates $0 \ldots L_z$ and the real $w$.
* **AMR.** One `UnstructuredGrid` `<case>_<step>.vtu` with a quad per leaf (a hexahedron, `VTK_HEXAHEDRON`, in 3-D: the four
  corners of the lower face counter-clockwise, then the four above) and the same cell
  fields (`export_cells`), plus `AMR_Level`; an LES round a body adds the [wall fields]({{root}}modules/Physics.html#wall-diagnostics). Under MPI every rank writes the `.vtu` of its owned leaves and
  rank 0 a `.pvtu` that lists them.
* **Time series.** `write_pvd` writes `<case>.pvd` with one entry per snapshot (the
  `.vtr`, `.vtu` or `.pvtu`).

Values are sanitised for ParaView's float32 parser: NaN becomes 0, ±Inf becomes
±$10^{30}$, and $|x| < 10^{-30}$ becomes 0. The `cases/validation/` scripts parse these files
directly with `xml.etree`.

## Checkpoints (`.npz`)

Checkpoints are NumPy `.npz` archives (uncompressed zip of `.npy` arrays), written and
read without third-party libraries, so `numpy.load` reads them directly:

| Key | Content |
|---|---|
| `U` | state, `(nx*ny, 4)` float64 in 2-D, `(nx*ny*nz, 5)` in 3-D (columns $\rho, \rho u, \rho v, \rho E, \rho w$) |
| `t`, `step` | physical time and step |
| `nx`, `ny`, `Lx`, `Ly` | grid metadata (makes checkpoints self-describing for hot start) |
| `nz`, `Lz` | grid depth (`nz = 1` for 2-D; missing in older files, read as 1) |
| `leaf_level`, `leaf_i`, `leaf_j`, `leaf_k` | AMR only: the leaves (level and integer coordinates on the level's grid; `leaf_k` in 3-D); `U` has one row per leaf, in the order of these arrays, and `nx`, `ny`, `nz` are the base mesh |
| `U_prev`, `t_prev` | AMR with a reconstruction, when a level has one: the time history at the level jumps (`t_prev` per level, NaN without a history; `U_prev` as `U`, the state of each leaf at the start of its level's previous step, zero for a leaf the last remesh made), so that a resume continues bit for bit; a file without them resumes with no history |
| `gpu_pressure` | `device = gpu` with `gpu_precision = mixed`: what the fluxes in single precision count the pressure from (the least pressure at the start of the run), so that a resume continues bit for bit |
| `collection_time`, `collection_file` | `.pvd` index, restored on resume |

The writer (`NpzWriter`) stores entry after entry; an array can be reserved with its shape and filled later in pieces, which is
how an adaptive run on several ranks writes a state that no rank holds whole. Entries and archives of 4 GB and more are written
in the zip64 form. The reader handles zip64 headers, also as written by `numpy.savez`. Archives that store the
`.pvd` index as a pickled `collection` object instead of the two arrays are also accepted
for resume and hot start; the pickled index is skipped. Compressed archives (`savez_compressed`) are rejected
with an explicit error.

```python
import numpy as np
d = np.load("results/sod_shock_tube/sod_shock_tube_restart.npz")
rho = d["U"][:, 0].reshape(int(d["ny"]), int(d["nx"]))
# 3-D: rho = d["U"][:, 0].reshape(int(d["nz"]), int(d["ny"]), int(d["nx"]))
```

## Monitor (`monitor_interval`)

With `monitor_interval = N > 0`, the run appends one line every $N$ steps (plus the first
and last step) to `<case>_monitor.csv`:

```text
step,t,mass,kinetic_energy,total_energy
```

The three columns are the integrals of $q = \rho$, $\tfrac12\rho|\mathbf u|^2$ and $\rho E$ over
the domain $\Omega$, divided by a number of cells:

* on a uniform mesh, by the number of cells $N$: $Q = \frac1N\sum_c q_c = \frac1{|\Omega|}\int_\Omega q\,dV$,
  the cell average;
* on the adaptive mesh (`use_amr`), by the number of cells of the base mesh $N_0$ (`nx` $\times$ `ny`
  $\times$ `nz`): $Q = \frac1{N_0}\int_\Omega q\,dV = \frac{V_0}{|\Omega|}\int_\Omega q\,dV$. This is the
  cell average times the volume $V_0$ of one base cell (its area in 2-D); multiply by $N_0$ for the
  integral, or divide by $V_0$ to compare with a uniform run.

With an immersed body each cell counts with its fluid fraction ($\alpha_c q_c$; a
cell of the body counts zero), so the columns are the inventory the wall conserves, still divided by
$N$ or $N_0$ (the body's volume is not taken out). Under MPI the columns are all-reduced, so the file matches the serial one.
The monitor is much cheaper than snapshots for integral histories. The 3-D Taylor-Green validation
computes its dissipation rate $-dE_k/dt$ from it.

With an immersed body (`use_ibm`) five columns follow: `Fx,Fy,Cd,Cl,Cm`, the loads of the
fluid on the body and their coefficients (see
[Physics]({{root}}ibm/wall.html#loads-on-the-body)). They are computed from one extra
residual evaluation of the current state at each monitor step, so they do not change the
solution.

Three more columns, `res_rho,res_mom,res_E`, always end the row: the residual norms. With
$R = \mathrm{d}U/\mathrm{d}t$ the right-hand side of the semi-discrete equations at the current
state, each is the root mean square of $R$ over the fluid cells (weighted by the cell area or
volume; solid cells of an immersed body are left out), for $\rho$, for the momentum (the
magnitude of the vector) and for $\rho E$. They tend to zero as a flow becomes steady; they are
raw values, to be normalised by the reader (the GUI divides by the first row). They come from the
same extra residual evaluation, now made at every monitor step; under MPI they are all-reduced.

---

*Declarations: [`fv/IO.hpp`]({{root}}api/IO.html).*
