# Fenice — C++ solver

The solver itself: a 2-D / 3-D compressible finite-volume code for the Euler and
Navier-Stokes equations, in C++17 with OpenMP and MPI (`nz = 1` is 2-D, `nz > 1` 3-D). The full documentation is in `docs/`
(`python docs/build.py --open`); this file is the short version.

## Layout

```
cpp/
  include/fv/   Core (types, mesh, EOS), Boundaries, Schemes (Riemann, limiters, MUSCL, WENO5-Z),
                Physics (gradients, Navier-Stokes, body force, IBM), TimeScheme, Cell* (AMR),
                SolutionMapping, IO (VTK + npz), Params, TestCases, MPIDecomposition, Simulation
  src/          implementations
  apps/main.cpp fenice command-line driver
  tests/        test_main.cpp (unit tests), regression.py + reference/ (reference states)
  third_party/  toml++ and TinyExpr (case-file reading and expressions)
  build.ps1     Windows build script (MSVC + Ninja)
```

## Build

```powershell
.\cpp\build.ps1 -Test        # Release build + unit tests -> build\release\fenice.exe
.\cpp\build.ps1 -NoMpi       # OpenMP only
```

MPI needs the MS-MPI SDK: `winget install Microsoft.msmpisdk`. You can also pass
`-MpiSdk "<dir with Include and Lib>"` for an unpacked copy. Linux / macOS:
`cmake --preset release && cmake --build build/release` (from the repository root).

## Run

```powershell
build\release\fenice.exe --list-cases
build\release\fenice.exe --case "Sod Shock Tube"
build\release\fenice.exe --case "Shu-Osher Test" --set nx=4000 --set muscl_limiter=MC
build\release\fenice.exe --config run.cfg --threads 8
mpiexec -n 8 build\release\fenice.exe --case "IBM Supersonic Flow over Cylinder"
build\release\fenice.exe --case "Taylor-Green Vortex 3D" --set monitor_interval=10   # 32^3
python gui\run.py                                   # GUI front end
```

Test cases are the case files in `../cases/` (one `case.toml` per folder), read at run
time; `--new-case NAME --from CASE` copies one. Parameters resolve in this order, later
sources winning: baseline defaults, then the case file, then `--config` (`key = value`), then `--set key=value`. Every key is
documented on the Parameters page of the docs. With `use_mpi = true`, the solver
re-launches itself under `mpiexec -n n_cpus`. Ctrl+C stops cleanly, writing the
checkpoint and the `.pvd` index.

Output goes to `results/<case>/`: `.vtr` snapshots (`.vtu` with AMR), a `.pvd` time series
for ParaView, and a `<case>_restart.npz` checkpoint for `resume` / `use_hot_start`.

## Tests

```powershell
build\release\fenice_tests.exe             # unit tests (--list prints the names)
python cpp\tests\regression.py --mpi 4      # serial and MPI runs against the reference states
```

`cpp/tests/reference/` stores the final states of the regression configurations (see the testing page of the docs for what backs each
group). MPI runs reproduce the serial runs exactly, in 2-D and 3-D.
