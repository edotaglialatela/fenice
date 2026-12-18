# Unstructured meshes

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

Use a single process with any thread count, 2-D Euler, `reconstruction = "none"` and midpoint quadrature. File meshes exclude adaptive refinement, immersed bodies, sources, built-in initial profiles, interpolated hot starts and sampling outputs.

Each face rotates the two momentum vectors into normal and tangential components, evaluates the x flux and rotates its momentum components back. Each cell gathers the stored fluxes in perimeter order. The CFL length is four times cell area divided by perimeter. The time step uses the largest ratio of local face wave speed to cell length across all cells.

## Output

Each snapshot stores shared points, cell connectivity and fields in a `.vtu` file. In `fenice.read_vtu(path)`, cell i uses indices from `connectivity` starting at the previous offset (zero for the first cell) and ending just before `offsets[i]`. Index `points` with that slice. The `types` array uses 5 for triangles and 9 for quadrangles.

A restart stores the five conserved components, time, step and mesh identity. Resume requires the same coordinates and indexed connectivity.
