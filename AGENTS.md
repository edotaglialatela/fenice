# AGENTS.md — Fenice

Compressible finite-volume solver, Cartesian and unstructured (mesh files), for the Euler and Navier-Stokes equations in 2-D and 3-D
(`nz = 1` is 2-D, `nz > 1` is 3-D), C++17 (OpenMP + MPI). MUSCL / WENO reconstruction, HLLC solvers, Navier-Stokes,
body forces, Immersed Boundary Method, Euler / SSP-RK2 / SSP-RK3, cell-based AMR with subcycling (quadtree and octree),
VTK output, `.npz` checkpoints with hot start, a PyQt6 GUI. Entry points: `build/release/fenice.exe` (CLI),
`python gui/workbench.py` (workbench), `python gui/run.py` (single-window setup dialog); both talk to the CLI.

## Working rules

- Work on `main`; no leftover branches. Commit only when asked. A change that touches no numerics and lies outside `docs/**` and `*.md` ends its message with `[skip ci]`; a docs-only change does not (CI already ignores those paths, and `[skip ci]` would also stop the Docs build). After a `[skip ci]` commit that changed what the docs show (`cases/`, `python/`, `cpp/include/`), run `gh workflow run Docs --ref main`.
- Keep each file's line endings. The repository holds both (LF and CRLF, `git ls-files --eol`; `.gitattributes` stops git converting them); Python text-mode writes and `sed` silently flip LF <-> CRLF (use binary mode).
- Do not name other software (other solvers, codes, tools) in docs, comments or tests. Exceptions: Gmsh, the meshing tool (not a
  solver) that the workbench's Mesh file node opens, where that node is described; the CUDA toolkit and the NVIDIA driver, where the build for the graphics card is.
- The user chooses numerical methods: diagnose and propose options, do not implement a new method unasked.
- No new AMR tunables: use fixed constants.
- Runs worth keeping go under `results/`; scratch checks go in a temporary directory.
- Docs describe the current solver only (no port or changelog narrative). Regenerate figures only when results changed.
- Reference states may be regenerated only after a deliberate, physically validated change, and the commit says so.

## Layout

```
cpp/include/fv/   headers, one per module (Core, Boundaries, Schemes, Physics, TimeScheme, Cell* = the engine of uniform and adaptive meshes,
                  Unstructured* = mesh files, SolutionMapping, IO, Params, TestCases, Simulation)
cpp/src/          implementations; cpp/apps/main.cpp = CLI; Device*.cpp / .hpp / .inl / .cu = the graphics card; Switches.cpp = the FENICE_* environment switches
cpp/tests/        unit tests (harness test_common.hpp, main in test_main.cpp), regression.py + reference/*.npz
cpp/third_party/  toml++ and TinyExpr, vendored unmodified
cases/            one folder per case with a case.toml (read at run time); cases/validation/ = studies
python/fenice/    shared Python package (pip install -e python): runner, readers, uq / modal / spectra / convergence / vv20
gui/              PyQt6 workbench + setup dialog (no physics; talks to fenice)
docs/             source/*.md -> docs/site/ (gitignored) via docs/build.py (design notes and proposals are kept outside the repository)
results/, build/  output and builds, gitignored
```

## Commands

```powershell
.\cpp\build.ps1 -Test                      # build (MSVC + Ninja) + unit tests
.\cpp\build.ps1 -Gpu; build\release\fenice_tests.exe device; python cpp\tests\device_runs.py --card   # this machine's graphics card (before a release: CI has no card)
python cpp\tests\regression.py --mpi 4     # regression vs references: must print ALL MATCH
build\release\fenice_tests.exe --list      # unit test names; `fenice_tests NAME` runs the tests containing NAME
python cases\validation\check_all.py       # every check CI runs, in one command
build\release\fenice.exe --case "Sod Shock Tube"     # --print-config, --print-parameters, --print-switches
python docs\build.py                       # build the docs (fails on an undocumented parameter)
.\cpp\package.ps1                          # Windows package (zip): solver without MPI, workbench, its own Python; checks itself
```

Linux / macOS: `cmake --preset release && cmake --build build/release` (add `-DFV_USE_MPI=OFF` without an MPI SDK).
MPI needs the MS-MPI SDK; without it the build is OpenMP-only. `build.ps1 -MpiSdk <dir>` must not silently drop MPI.

## Data conventions

- **State**: `Field = std::vector<State>`, `State = std::array<double,5>`. Conservative `[rho, rho*u, rho*v, rho*E, rho*w]`,
  primitive `[rho, u, v, p, w]`. `w` is stored LAST so the first four slots keep the 2-D layout; momentum slot per axis is `kMom = {1, 2, 4}`.
- **Cells** are row-major `cell(i,j,k) = (k*ny + j)*nx + i`. **Faces**: x-faces, then y-faces, then (3-D) z-faces. `Mesh` stores sizes + origin only.
  Riemann solvers take the face axis: `face_flux(UL, UR, axis, smax)`.
- **Parameters** are `key = value` strings (`Params`) -> typed `SimParams`. Resolution order: `baseline_defaults()` -> case file -> `--config` -> `--set`.
  A new key goes into `parameter_table()` (`Params.cpp`: key, case-file section, default) AND into `docs/source/guide/parameters.md`.
- **Cases are files** (`cases/<folder>/case.toml`), never code; BCs come from the file plus overrides. New cases: `fenice --new-case NAME --from CASE`.
- **Checkpoints** are `results/{case}/{case}_restart.npz` (uncompressed zip, written by `IO.cpp`, no third-party code); `format_version` is checked on read.
  Hot start: 2-D->2-D, 2-D->3-D (extrusion) and 3-D->3-D are interpolated; 3-D->2-D is an error.
- **Writes are atomic**: VTK to `*.tmp` then rename; checkpoints to `*_tmp.npz` then rename.
- **VTK**: Python readers go through `fenice.vtk_array(node)` / `fenice.read_vtr(path)`, never `node.text`.

## Invariants (do not break; each has a test)

- **Bit-reproducibility.** `cpp/tests/reference/` holds the final states of every regression configuration; `regression.py` must match (tolerance 1e-8).
  Keep `/fp:precise` (no fast-math, no FMA contraction) and the operation order of existing kernels. Results are identical for any OpenMP thread count.
  After touching shared code, rerun the full regression first.
- **One engine for Cartesian meshes.** A uniform run (`Simulation::flat()`) is a mesh of level-0 leaves that never refines, on the same engine as an adaptive one (`CellFluxEngine`, `CellAdvance`, `CellParallel`); there is no other uniform solver. 2-D and 3-D sweeps are separate code: keep the 2-D expressions (`min(dx,dy)`, VTK layout) verbatim, 2-D states must not move when 3-D code is touched.
- **MPI == serial** bit for bit, any number of ranks. Anything new that reads a leaf in the residual goes into `CellFluxEngine::face_dependencies` (below); a sum that acts back on the run (inlet average, body loads) is taken in the serial order, never from per-rank partial sums.
- **Tiles and face list agree.** The sweeps over blocks of regular leaves and the face list (`FENICE_NO_FUSED=1`: the face list alone) give identical bits; anything the residual reads goes in both.
  The sweeps take aligned blocks of regular leaves (`CellTiles.cpp`), the face list the rest: a new term of the fluxes goes into both, and what makes a leaf irregular (it reads something else than leaves of its level) into `find_tiles`. A block may hold a few irregular leaves, whose results are dropped: a speed bound taken at the faces of a block must leave out the faces between two of them (`keep`). `CellFluxEngine::residual` never uses tiles on a mesh with all faces and is the reference of the tests. Beyond a side of the domain a tile reads ghost layers (`swept_sides`, `BlockRule::sides`; the viscous fluxes of the side's faces come from the face list, `SweepBox::wall`); a new boundary condition whose ghost state reads more than the leaf beside the side keeps its side out of `swept_sides`. With the low-Mach correction the faces of the leaves beside a non-reflecting side take the plain flux (`plain_sides`): blocks stay two leaves away (`BlockRule::apart`: a block reads nothing of such a side); with the SST model every side that is not periodic is one, and the blocks carry k and omega too (`apart_sides`, `sst_block`). Fourth-order fluxes run in tiles too (`fourth_block_residual`; a leaf is regular when all cells of `fourth_reads` are leaves of its level), on a mesh with all faces. Runs with midpoint fluxes and no positivity fallback set a `BlockRule`: the mesh has no face between two `inner` leaves of a regular block (`CellBlocks.cpp`). On several ranks a share has blocks of the leaves the rank owns only (`CellMesh::block_span`), and its halo is the one of a share with all faces (the shadow check of the remesh, `CellParallel::same_halo`). With a body the engine marks the leaves the blocks keep clear of (`mark_wall`), and `CellAdaptor::follow_body` (on ranks the collective `CellParallel::follow_body`) finds the blocks again before the wall of a moving body comes to one: a wall inside a block is an error. Anything new that makes a leaf irregular without the mesh knowing goes into these marks; anything that needs every face must keep the rule off (`Simulation::setup`).
  The whole-mesh sweeps of `Schemes.hpp` and `Physics.hpp` (`muscl_residual`, `first_order_residual_2d`, `fourth_order_residual_2d` / `_3d`, `viscous_residual_rows`, `viscous_residual_3d`) are the reference of the tests: a run calls the same kernels block by block. They equal the separate passes wherever the tiles' seams fall (`tiled_residual_equals_the_two_pass_residual_wherever_the_seams_fall`), the 2-D viscous one the gradient version `viscous_residual`, the 3-D one its passes over whole-mesh arrays (`viscous_3d_tile_sweep_equals_the_passes_bit_for_bit`).
  The leaves inside a body (`inside_body`) have a zero residual and no say in the speed bound, on both paths: a pass reads its faces and leaves from `pass_lists` (the whole lists `lface_`, `vcells_`, `need_` stay for the halo and the wall), and whatever changes `solid_`, `leaf_cut_` or the lists calls `drop_outside`.
  Round the cut-cell wall the tiles equal the face list too (`cutcell_tiles_round_the_wall_equal_the_face_list_bit_for_bit`, `cutcell3d_...`).
- **Periodic seams are exact** (the cell across the seam is an ordinary neighbour); `periodic_translation_invariance` guards it.
- **3-D tests** (extrusion equals 2-D per layer; rotated-plane, axis permutation, translation invariance) must keep passing when touching 3-D stencils.
  With an immersed body the extruded run is not the 2-D run (the 3-D wall fits over the 3 x 3 x 3 block): there every layer must equal the first bit for bit, with w = 0.
- **Failed runs** end with an error: `run_loop` scans the state (`scan_states`) every 50 steps, before outputs and at the end, the
  same for every engine; a new engine gives `LoopEngine::scan` and ends with `LoopResult::failure`. A value that is not finite
  stops the run before the next snapshot or checkpoint; rho or p <= 0 at t_end writes both, then fails without the final dump.
- **Time step**: `Simulation::dt_length` is `min(dx,dy)` in 2-D and `2/(1/dx+1/dy+1/dz)` in 3-D. The convective and viscous eigenvalues share one budget
  (the viscous speed counts twice); a max over cells is partition independent, a sum of per-partition maxima is not. The copies of the viscous expression must stay identical.
- **Shock-face dissipation** (`shock_blend`, default 0.2) lives in `RiemannSolver::hllc`; the vector twin `hllc4` must stay bit-identical; `shock_blend = 0` is the older solver.
- **OpenMP**: loops below `kOmpMinWork` (4096) are serial (`if()` clause), keep it; loops over the leaves or faces of a level use `kOmpMinCellWork` (512), loops whose items cost some hundred nanoseconds (the wall's band cells) use `kOmpMinHeavyWork` (128). MSVC is OpenMP 2.0: signed loop indices, no `max` reductions (thread-local max + critical).
- **Vector kernels** (`SchemesSimd.cpp`, written on the operations of `SimdOps.hpp`: AVX2 on x86-64, runtime-detected, and NEON on ARM64; `FENICE_NO_SIMD=1` disables) must be bit-identical to the scalar twin: only add / sub / mul / div / sqrt and masks,
  the scalar operation order, no FMA (check `dumpbin /disasm` or `objdump -d` for `vfm`), `std::min/max` as compare + blend, leftovers through the scalar function.
  Change a scalar kernel and its vector twin together. A kernel uses only the operations of `SimdOps.hpp` (no intrinsics); a new operation goes into every backend, and into `LaneOps.inl` if a kernel of `FluxKernels.inl` uses it. Keep CPU-independent code out of that file. Keep a new vector kernel only if it is faster with MSVC too.
- **Graphics card** (`-DFV_GPU=ON`, `build.ps1 -Gpu`; `device = gpu` for uniform and refined meshes, bodies at rest included): one source for CPU and card. `FluxKernels.inl` (gas law, HLLC, limiters, WENO values) is included as text inside a namespace: by `SchemesSimd.cpp` on four doubles,
  by `DeviceKernels.hpp` on one number (`LaneOps.inl`), once in double and once in single. No standard header in what the card's compiler reads (`KernelTypes.hpp`, `GhostStates.hpp` = the ghost formulas of `BoundaryManager` too, the `.inl` files, `DeviceKernels.*`). A kernel is a function `item(args, i)` and one plain argument struct in `DeviceLoops.inl`,
  with its entry in `DeviceKernels.cu`, its name in `DeviceCard.cpp` and its loop in `Device.cpp`. `Device::host()` runs the same functions on the CPU: what CI checks. It runs the items one after the other, so it cannot show two items that write the same number: no kernel may do that, and a new one needs `device_runs.py --card`. In double the card gives the CPU's bits (`device_kernels_in_double_equal_the_solver_bit_for_bit`; `BENCH_DEVICE=host|card bench_riemann`): no contraction, no
  function that rounds differently (`pow`, `exp`, `tanh`) in a kernel that must keep them. Nothing of the toolkit is linked: the driver is loaded at run time, and a build without the toolkit must stay the default.
  `DeviceFlow` takes the steps of a run (`FlowKernels.inl`: a new term of the residual goes there too, or its key is refused in `SimulationDevice.cpp`, where every parameter is in one of two lists); the state lives on the card, so whatever reads `cells->U` in the run loop calls `to_host` first (and `history_to_host` before it reads the time history of `CellAdvance`). The arrays that go to the computer's memory on a card too small (`DeviceFlow::fitted`) lose what they hold: memory is asked for in `follow_mesh` only, after which the run loop brings the states back.
  Refined meshes: `DeviceTables` numbers the leaves, then the cells that stand for what a leaf sees across a level jump, the means of finer leaves and the ghost cells; whatever a new stencil reads needs a place there, and `DeviceFlow::advance` follows `CellAdvance::advance` step by step: change both.
  A body at rest: `WallArrays` copies the tables of `CutWall2` / `CutWall3` into one `WallTable`, `WallKernels.inl` (the wall itself, always in double, also in a mixed run) and `WallFlow.inl` (its faces, balances and the ghost values, beside the flow) repeat their arithmetic,
  2-D expressions where `WallTable::dim` is 2: a change of the wall on the CPU goes there too. The stencils read the forced states (`DeviceFlow::seen`), the update the unforced ones; a face beside the band has one flux for both its cells. The redistribution (`DeviceFlow::redistribution`, `redistribute_turbulence`: `CutWall2::redistribute_change`) takes the change since the stage began, which is what the stencils saw; that its guard acts shows only in the `fast flow` rows of `device_runs.py`, so keep rows in 3-D and with the SST model that reach it. `pow` in the ghost value of a curved 2-D slip wall is the one place where the card's last digit may differ.
  The SST model on the card (`SstKernels.inl`, the turbulent fluxes in `FlowKernels.inl`) follows `CellSst.cpp` pass by pass: k and omega in `CellMesh::T` go up and come back with the state, a change of the model goes to both. Its `tanh`, `exp` and `log` round differently on the card, so there a run in double is held to 1e-8, while `Device::host()` keeps the CPU's bits. Outside the table of the wall law the kernels hold `kNoWallLaw` and the run stops with an error. The leaves below the samples of the sides (`no_slip`, and a road: `moving_wall`) are one list of the engine, `CellFluxEngine::SstTables::sides`. Not covered, refused by name: 2-D bodies with the model.
  What only a refined mesh needs goes into a kernel of its own (`RefinedFluxArgs`, `RefinedUpdateArgs`): in one kernel with a run-time switch the uniform mesh was 1.4x slower.
  `cpp/tests/device_runs.py` (`--card` on this machine's card): in double every run has the CPU's final state (and leaves) byte for byte, random refined meshes included. What is zero in exact arithmetic has to be exactly zero in single too where conservation hangs on it (`closed_side`: mass and energy through a solid side; the `closed box` rows of `device_runs.py`).
  In single precision keep small differences apart from large numbers (`kSmallDifferences`: star jumps as products of differences, pressures from `VEos::shift`).
  In a kernel no array with a run-time index (axis and dimension are template numbers) and `FV_UNROLL` before short loops: else the arrays leave the registers (3x slower).
- **IBM**: the cut-cell wall is the only wall (`ibm_method`, `ibm_wall`, `ibm_curvature`, `amr_refine_ibm` are retired keys: `auto`, `cut`, `true` are read, any
  other value is an error). The wall carries only pressure and shear: mass and energy are conserved to roundoff, and a moving wall changes the energy by exactly its
  work. The solid cells a stencil reads hold ghost values (`apply_forcing` inside every residual, all stages); `apply_solid_reset` once per complete step only; the
  small cells are redistributed inside every stage. With AMR the wall lives at the finest level (its band six finest cells round the body's outermost cells in 2-D, the inside is coarse,
  seven on the octree, four more for a moving body) and a run stops if the wall is not ready. `cases/validation/features/ibm_wall.py --check` must keep passing
  (serial vs 2-7 ranks, uniform and AMR, fixed, prescribed and driven bodies, resumes; CI runs `--per-push` on every push: each case against one of 2-4 ranks, one resume per family, short runs (`PER_PUSH_SETS`: a shorter row must keep its events, a remesh, cells covered by the body, the end of a rotation), all rows on Linux x64 and a third on each other platform; `benchmarks.yml` all of it on 2-7 ranks weekly).
- **Half a body** (a sphere or a surface at rest cut by a y or z side of type `wall` with no body force across it, `CutWall3::Options::mirror`; also one of each): the side is a plane of symmetry, and whatever the wall reads beyond it is the mirror image of its own cells, the velocity across it reversed (axis bits `kMirrorY`, `kMirrorZ`, which combine at an edge). The loads of a body cut by a y side are those of the pressure above `p_out` (`load_pressure`: no gas under a contact patch). A new stencil, flux or sample of the wall takes the image too, or the half no longer is the whole body (`symmetry_*` unit tests: one residual, the loads and the redistribution to roundoff). The card holds the same marks (`WallTable::mark`, `nearby_mark`, `member_mark`, `share_mark`) and the faces on a plane in a kernel of their own (`WallMirrorArgs`; `faces` = the pairs of band cells, then these).
  A y side of type `moving_wall` with viscosity and `v_in = 0` (`road_side`, `Options::road`) is a road that moves at `u_in`, read at every pass: the fits (`kRoad`, `Band3::wr`, `qr`) and the viscous flux there see the velocity reversed about the road's; the geometry, the pressure and the redistribution keep the plain mirror (a road's bit in `kf` or `mf` would exchange momentum with it), and the wall models read nothing beyond it (but for the SST law under a road, below). With the SST model a road has the wall law of a `no_slip` side relative to its speed; its leaves have any level (`sst_road_sample`: the third cell, finer ones or a coarser one; they go into `mark_face`). A body stands on such a road too: there the fits see it as a plane (`Img::beyond`, no road bit in `Band3`), the road's faces of the band cells are the engine's (`CutWall3::mirrored` leaves them out: the law's shear on the open area, `SstTables::Side::open`, and the small cells' bound, `share`), a sample beyond the road reads the image reversed about the road's velocity (`sample_flip_`), and the cells below both samples take the larger omega. Whatever adds a pass at a side takes the road under a body too, on the card as well (`plain_sides` of `WallFlow.inl` makes the flow's states beside a wall-law side again). On adaptive meshes the level jumps and the children of new leaves read the mirror image beyond every slip side (`CellFluxEngine::mirror_side`: `jump_quadratic`, `CellMesh::cell_value`, the card's `jump_item`): change them together.
- **Body driven by the flow** (`ibm_mass > 0` for its translation, `ibm_inertia > 0` for its rotation, `ibm_density > 0` for both of a surface from an STL file, about its centre of mass): the loads that advance it (forces and the moments about the pivot of the current pose; a centre of mass off the pivot, `ibm_cm_x` / `ibm_cm_y`, only changes the local law `coupled_accelerations`) are the wall's terms of the first stage of each step, summed over the
  whole wall in the serial order on every rank, never per-rank partial sums; every rank advances its own copy of `body_` from the same bits. With AMR the same loads come from the first stage of every finest substep.
  The move of the wall (swept volumes, covered and uncovered cells) runs on every rank from the states it reads, fetched, in the serial order. The `dynamic_*` and `cut_*` moving rows of `ibm_wall.py --check` guard it.
- **Source terms**: `[source]` expressions of x, y, z, t and the run parameters; time-dependent ones are evaluated at `TimeScheme::stage_time`. They are evaluated at the leaf centres with the variables of the domain (`evaluate_source_points` on the base mesh): `Lx`, `ny` and the bits of the centres never depend on the rank (`source_domain_vars` of the regression).
  The `manufactured_solution*` cases are GENERATED by `python -m fenice.mms --write`: never hand edit.

## The engine (leaves and faces, 2-D quadtree and 3-D octree; description in `docs/source/modules/AMR.md`)

- A mesh of level-0 leaves gives the bits of the sweeps over a uniform mesh; keep it that way when touching the physics.
- **Incremental rebuild**: anything `CellMesh::rebuild` / `CellFluxEngine::build` computes per leaf or face must depend only on the leaf and its neighbouring squares
  (copied for clean leaves) or be recomputed in full. `cellflux_incremental_rebuild_equals_full_rebuild` guards it; `FENICE_FULL_REBUILD=1` forces the full path.
  What is kept from one remesh to the next for a body at rest (ghost table, body band, wall distances) follows `prev_leaf`, is dropped for a moving body, a mesh it was not made for or a full rebuild,
  and has a test against a new engine (`cellremesh3d_what_a_build_keeps_of_a_body_equals_a_fresh_one`, `..._the_band_kept_for_a_leaf_is_that_of_the_body`, `CellFluxEngine::same_wall_distances`).
- **Distributed state** (`CellParallel`): a rank stores only its share; the halo is exactly what `CellFluxEngine::face_dependencies` reads. Anything new that reads a leaf
  in the residual must be added to `face_dependencies`, or MPI diverges from serial. No rank holds the whole-mesh topology.
- Checkpoints of an adaptive run hold the leaf list, those of a uniform run the cells row by row; both resume bit for bit, also on another rank count. AMR runs write to `results/<case>_amr/`.
- With midpoint quadrature, `weno5` on AMR uses six fluid leaves of the face's level or the four-cell WENO3-Z stencil. Fourth-order quadrature can use virtual outer cells, short conserved quadratics and fine states at the coarse stage times. Under MPI it
  needs both transverse rings of faces and their reconstruction stencils in the halo. The AMR join criterion uses the parent's indicator times `CellIndicator::join_band`; do not make refine and join use the same criterion.
- An adaptive run that never refines gives a body's residual of the uniform run to roundoff, not bit for bit (its body forcing rounds the state through the primitive variables; a uniform run forces the state in place, `forced_in_place`).

## GUI

A thin client: it holds no physics. Case list and defaults come from `fenice --list-gui-cases` / `--print-config`; `SetupDialog.sim_params` keys equal solver parameter keys.
Numerics for the analysis tools (spectra, modal decomposition, sensitivity, loads) belong in `python/fenice`, not in `gui/`; the GUI calls them.

## Testing and docs

- Unit tests: `TEST(name)` / `CHECK` / `CHECK_NEAR`; temporary files under `tmp_dir()`. Add a case to `CASES` in `regression.py` only together with a validated reference
  (`--create-missing` adds references without touching existing ones).
- For a change that must not move the bits, dump final states (`dump_state`) before and after and compare hashes (also with `FENICE_NO_SIMD=1` and `FENICE_FULL_REBUILD=1`).
- CI (`.github/workflows/ci.yml`, every push; Linux x64 / ARM64, macOS, Windows): unit tests, regression serial + 4 MPI ranks, `amr_mpi.py --check --per-push`, `ibm_wall.py --check --per-push`, file meshes, outputs; what does not depend on the platform runs once, in a second Linux x64 job (MMS quick study, `positivity_mpi.py`, unit tests without SIMD, `check_geometry.py`, `check_budget.py`, `check_analysis.py`, `check_workbench.py`). Weekly and on `gh workflow run CI` every platform runs all of it; the full lengths and the 5-7 rank runs are in `benchmarks.yml` (weekly, with the studies in three jobs; a job with studies left fails). Keep every job under its 45-minute limit.
  Warnings are errors there (`-DFV_WERROR=ON`, `build.ps1 -Werror`); two Linux jobs (`fenice_tests --shard K/2`) run the unit tests under the address and undefined-behaviour checks (`cmake --preset sanitize`), and one (`card`) compiles the graphics card's kernels and runs them on the CPU.
- Documentation: public C++ declarations carry a `//` comment directly above them (that is the API reference). Images live in `docs/img/`, prefixed by case.
  Validation figures come from `cases/validation/<group>/<study>.py --docs`. Never commit generated HTML.
