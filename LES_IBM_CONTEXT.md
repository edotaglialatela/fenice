# LES and immersed walls

Worktree `fenice-les-ibm`, branch `les-ibm`. Commit `8711dbb` adds compressible LES at immersed and channel walls and tabulates the equilibrium shear solve. Commit `5217b66` moves the periodic channel sampling to the third cell and removes the exploratory scripts, decay tool and NACA 0012 LES case. Recover the removed case and scripts from `8711dbb`.

## Model and scope

- Smagorinsky LES requires viscous fluxes and a uniform 3-D ideal-gas mesh. DMM1 requires a triply periodic box. At immersed walls the resolved option uses the no-slip fit for molecular wall shear. The SGS flux on open cut-cell faces uses the fitted gradients, the full Cartesian cell filter width and the open face area.
- The opt-in equilibrium law uses the Griffin, Fu and Moin inverse transformation specialized to constant molecular viscosity and local adiabatic recovery. The wall traction acts against the tangential velocity relative to the body at the sample. The normal traction and the use of midpoint velocity for wall work follow the cut-cell treatment.
- The periodic channel reads the third cell at 2.5 wall-normal grid spacings. Wall diagnostics appear in the first cell. With six rows and three y strips, the sample can lie in the neighbouring rank's existing halo.
- The immersed law targets 2.5 projected grid spacings into the fluid and selects the nearest eligible point within one projected grid spacing of that target. The solver caches the sample with the geometry and requests its state in the MPI exchange. The actual normal distance sets the wall law. A missing sample selects resolved shear. Check `WallModelFallback` and `MatchingYPlus` when evaluating a new geometry.

[Model and equations](docs/source/modules/Physics.md) · [Parameter reference](docs/source/guide/parameters.md)

## Channel comparison

The runs use fixed forcing, low-Mach Thornber HLLC, MUSCL Van Leer, SSP-RK2 and Cs = 0.18. Nominal Reτ is 1000. Both grids have 32 wall-normal cells and the same 2π × 2 × π box. Evaluate bulk U⁺ using the mass-weighted bulk speed and friction velocity defined by signed streamwise drag and volume-mean density. The fixed acceptance interval is 19.5–20.5.

| Run | Mesh | Snapshot window | Bulk U⁺ | Drag / forcing | Bulk criterion |
| --- | --- | --- | ---: | ---: | --- |
| Third cell, coarse | 64 × 32 × 32 | 402.03–500 | 19.4948 | 1.00152 | Fail |
| Third cell, finer x/z | 128 × 32 × 64 | 402.34–500 | 20.7051 | 0.99209 | Fail |

The coarse velocity profile follows the model law within 0.4 wall units from the second cell up, as recorded with the coarse run. The acceptance result uses the unrounded bulk value. The old first-cell large-box checkpoint and workstation archive describe a different configuration.

The fine run continues the earlier fine x/z flow with third-cell sampling from t = 300. The local continuation resumed at step 119,000 and t = 301.72038. Its outputs are under `results/validation/les_channel/third_fine`. Analyse the late window alongside the coarse window. `les_channel.py` reports both signed-drag and shear-magnitude conventions for bulk U⁺.

## Checks

- Warnings-as-errors build and all 295 unit tests passed. The moving-sphere unit test checks the sampling distance and conservation of mass and wall work.
- Full regression matched the stored references in serial and with four MPI ranks.
- The six-row channel matched bit for bit between serial and three ranks, including sampling across a wall-strip boundary.
- The moving-sphere equilibrium case matched serial bit for bit on two through seven ranks. The full IBM per-push suite and its restart checks also matched.
- Documentation built successfully.

The fine continuation took 45 minutes on eight desktop threads. Both channel grids satisfy the mean drag balance check and miss the bulk-velocity band on opposite sides. The matched wall-normal spacing makes this a horizontal grid comparison.
