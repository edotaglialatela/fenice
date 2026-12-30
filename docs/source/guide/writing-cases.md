---
title: Writing a test case
nav: Writing a test case
section: User guide
order: 20
---

> **In short.** A case is a folder `cases/<name>/` with one `case.toml`. Start from a [template](#starter-templates) with
> `fenice --new-case "My Case" --from template:channel`, edit the file, check it with `--check-case`, and run it with `--case`.
> No C++ and no recompilation are needed. [A complete example](#a-complete-example) comes first; the rest of the page is the
> reference for each section.

A test case is a folder under `cases/` holding one file, `case.toml`. The file describes
the mesh, physics, numerics, boundary conditions, run control and initial conditions. The
solver reads it at start-up, so adding or changing a case needs no C++ and no
recompilation. The approach is one folder per case with a plain-text description of it:

```text
cases/
  sod_shock_tube/case.toml
  lid_driven_cavity/case.toml
  ...
  my_new_case/case.toml        <- yours
```

The fastest way to start is to copy an existing case:

```powershell
# writes cases/shock_hot_spot/case.toml
build\release\fenice.exe --new-case "Shock Hot Spot" --from "Sod Shock Tube"
# edit cases/shock_hot_spot/case.toml, then
build\release\fenice.exe --case "Shock Hot Spot"
```

In the GUI, configure a run and press **Save as case…**, which does the same with the
dialog's settings (see [GUI]({{root}}guide/gui.html)).

## Starter templates

`cases/templates/` holds small, commented case files for the usual kinds of run. Each lists the keys that define the run, with the
walls and sizes written out even where the default would do, so the file reads as a whole. `fenice --list-templates` names them; `--from template:NAME` copies one:

| Template | The run |
|---|---|
| `shock_tube` | Two uniform states separated by a diaphragm, open ends, walls on the sides |
| `periodic_box` | A smooth density wave carried by a stream in a doubly periodic box |
| `channel` | Viscous flow between walls with a velocity inlet and an open outlet |
| `body_in_flow` | A cylinder in a stream, immersed boundary, Re = 100 |
| `box_3d` | A pressure ball bursting inside a closed 3-D box |

```powershell
build\release\fenice.exe --list-templates
# writes cases/my_channel/case.toml
build\release\fenice.exe --new-case "My Channel" --from template:channel
```

Templates are not in the case list or the GUI; the copy is a case like any other. `--check-case` on a template reports notes for the
defaults it states on purpose; delete those lines in your copy if you prefer a shorter file.

## Setting a case by Mach and Reynolds number

Numeric values in a case file may be expressions of the other parameters, so a flow can be written in the quantities it is defined by
instead of the raw states:

```toml
[boundaries]
u_in = "0.3*sqrt(gamma*p_out/rho_in)"     # inlet at Mach 0.3: u = Mach * c, with c = sqrt(gamma p / rho)
rho_in = 1.0
p_out = 1.0

[initial]
state = { rho = "rho_in", u = "u_in", v = 0.0, p = "p_out" }   # start from the flow of the inlet
```

- **Mach number.** Write the speed as `Mach * sqrt(gamma * p / rho)` with the parameters of the same flow (`gamma`, `p_out`, `rho_in`).
  The expression is evaluated at the start of the run.
- **Start state.** Write it with `rho_in`, `u_in` and `p_out`, as above: a run with other inlet values, or in SI
  ([Units]({{root}}guide/parameters.html#units)), then starts from its own flow. Where one of them is an expression of `t`, the start
  state reads its value at `t = 0`.
- **Reynolds number.** With an immersed body, `reynolds = 100` sets `mu = rho_in * u_in * L / reynolds` (`L` the diameter, or the chord
  of an airfoil). Without a body, give `mu` from `Re = rho u L / mu` yourself. Where 1.5 Ma / Re comes near 0.01 the gas is no longer a
  continuum for the solver: see the [range of validity]({{root}}modules/overview.html#range-of-validity).
- **Angle of attack.** An airfoil takes `ibm_aoa` in degrees; the stream stays along x.

The [channel and body-in-flow templates](#starter-templates) use both.

## Checking a case

`--check-case` resolves a run the way `--case` does and reports what the case says that is wrong, does nothing, or is not needed:

```text
> fenice --case "My Channel" --set gx=1 --check-case
unused: gx is set (--set) but has no effect: use_bodyforce is false
[CHECK] My Channel: 1 warning(s) or error(s), 0 note(s)
```

| Level | Meaning | Examples |
|---|---|---|
| `error` | The run cannot work as written | a 3-D case on a mesh with `nz = 1`, `device = gpu` with a setting the graphics card does not cover or on a machine without one |
| `warning` | Probably not what was meant | a `vel_inlet` with `u_in = v_in = 0`, a body centred outside the domain or across its edge (but for a sphere at rest on its plane of symmetry or on a road), `cfl` above 1, a case made for Navier-Stokes run with `use_viscous = false` |
| `unused` | A key with no effect: its switch is off, or another key overrides it | `mu` without `use_viscous`, `amr_*` without `use_amr`, the z keys in a 2-D run, `muscl_limiter` without `reconstruction = "muscl"`, `mu` next to `reynolds` |
| `note` | Information | a key set to its baseline default (it can be left out); a body spanning fewer than 10 cells per diameter |

The exit status is 1 for anything but a note. A value the solver rejects (an unknown key, a misspelt choice, a scheme that does not
combine with another) stops the command with the same message as a run.

`--print-config --explain` lists the resolved parameters with the layer that set each one (`baseline`, `case`, `config` or `--set`).

## A complete example

A shock wave hitting a hot spot: a circle of the same gas at lower density, in pressure
equilibrium, hence hotter. Fenice models a single gas, so this is not a bubble of another
fluid (that needs a multi-component model with its own $\gamma$); the density jump across the
spot's edge still makes the shock deposit vorticity, $\nabla\rho \times \nabla p \neq 0$, and
the spot rolls up into a vortex pair. This is the Sod case, with the spot added:

```toml
# cases/shock_hot_spot/case.toml
[case]
name = "Shock Hot Spot"                     # what --case and the GUI list show
description = "Shock wave hitting a hot, low-density spot"
order = 100                                 # position in the case list

[mesh]
Lx = 1.0
Ly = 0.5
nx = 300
ny = 150

[boundaries]
bc_xmin = "transmissive"
bc_xmax = "transmissive"
bc_ymin = "wall"
bc_ymax = "wall"

[numerics]
riemann_solver = "HLLC"
reconstruction = "muscl"
time_scheme = "SSP Runge-Kutta 2"
cfl = 0.5

[run]
t_end = 0.25
save_interval = 50

[initial]
state = { rho = 0.125, u = 0.0, v = 0.0, p = 0.1 }   # background: the low-pressure gas

[[initial.region]]          # high-pressure driver, x <= 0.3
shape = "halfspace"
point = [0.3, 0.0]
normal = [-1.0, 0.0]
state = { rho = 1.0, p = 1.0 }

[[initial.region]]          # hot spot: same pressure, 1/6 of the density, so 6x the temperature
shape = "sphere"            # a circle in 2-D
center = [0.55, "Ly/2"]
radius = 0.1
state = { rho = 0.02 }
```

Anything a case file leaves out takes its default from the
[Parameters]({{root}}guide/parameters.html) page. `--config` files and `--set` override the
case file: `fenice --case "Shock Hot Spot" --set nx=600 --set ny=300`.

## Sections

**`[case]`** describes the case itself:

| Key | Meaning |
|---|---|
| `name` | Name used by `--case`, `--list-cases` and the GUI (required, unique) |
| `description` | One line, shown in the docs |
| `order` | Sort position in the case list (default 1000; the built-in cases use 10 … 102) |
| `requires_viscous` | `true`: warn if the run has Navier-Stokes switched off |
| `requires_3d` | `true`: the initial condition needs `nz > 1` (otherwise a 2-D case, extruded along z on a 3-D mesh) |
| `gui` | `false`: not offered by the GUI (`--list-gui-cases`), for a case that only checks the code; default `true` |

**Parameter sections** hold the run parameters, with exactly the names on the
[Parameters]({{root}}guide/parameters.html) page. Each parameter has one home section:

<details markdown="1">
<summary>The section of every parameter</summary>

| Section | Parameters |
|---|---|
| `[mesh]` | `Lx`, `Ly`, `Lz`, `nx`, `ny`, `nz` |
| `[thermo]` | `eos_type`, `gamma`, `p_inf` |
| `[physics]` | `use_viscous`, `use_les`, `les_model`, `mu`, `pr`, `use_bodyforce`, `gx`, `gy`, `gz` |
| `[source]` | `source_rho`, `source_mx`, `source_my`, `source_mz`, `source_E` (expressions, for manufactured solutions) |
| `[boundaries]` | `bc_xmin`, `bc_xmax`, `bc_ymin`, `bc_ymax`, `bc_zmin`, `bc_zmax`, `u_in`, `v_in`, `rho_in`, `p_out`, `*_table` |
| `[numerics]` | `riemann_solver`, `reconstruction`, `muscl_limiter`, `weno_epsilon`, `boundary_order`, `time_scheme`, `cfl` |
| `[run]` | `t_end`, `save_interval`, `write_interval_time`, `dt_max`, `monitor_interval`, `max_steps`, `resume`, `output_root`, `dump_state` |
| `[parallel]` | `use_mpi`, `n_cpus` |
| `[ibm]` | `use_ibm`, `ibm_shape`, `ibm_radius`, `ibm_cx`, `ibm_cy`, `ibm_cz` |
| `[hot_start]` | `use_hot_start`, `hot_start_file`, `hot_start_src_nx`, `hot_start_src_ny` |
| `[amr]` | `use_amr`, `amr_*` |

</details>

Values use TOML types: numbers (`nx = 200`, `mu = 2.5e-3`), booleans (`use_viscous = true`)
and strings (`riemann_solver = "HLLC"`). The boundary conditions come from the case file
(and `--config` / `--set`) only: no case forces its own in code.

## Post-processing

Post-processing is declared with top-level array tables. All intervals are in completed
solver steps. A probe is a point; a sample is a line with both endpoints included. The
solver writes the primitive state from the cell containing each point, without
interpolation. Coordinates must lie inside the domain; a three-dimensional probe needs
`z`, and a three-dimensional sample uses three-component endpoints.

```toml
[[probe]]
name = "centre"
x = 0.5
y = 0.5
interval = 5

[[sample]]
name = "midline"
from = [0.0, 0.5]
to = [1.0, 0.5]
points = 101
interval = 10

[[average]]
name = "bulk"
variables = ["rho", "u", "v", "p"]
interval = 10
```

Each probe and sample writes its own CSV under the output folder. Rows contain step and
time, the requested and selected-cell coordinates, and `rho,u,v,p,w`. A sample writes
one row per point each time it is sampled. Each declared output writes the initial and
final states as well as its step interval; resuming appends without repeating the restart
row (rows past the checkpoint, left by a run that was killed, are dropped first). Names may contain letters, digits, hyphens and underscores.

`[[average]]` takes the volume mean of each listed primitive variable in fixed global
cell order, then reports its running time average using trapezoidal integration. An AMR
remesh starts a new average window; a resumed run starts a new window at its restart time.

For an immersed body, `[[force]]` writes the loads and their coefficients:

```toml
[[force]]
name = "body"
reference_length = 1.0
reference_density = 1.0
reference_velocity = 1.0
interval = 10
```

The dynamic pressure is `0.5 * reference_density * reference_velocity^2`; the reference
area is `reference_length` per unit depth in 2-D, or `reference_length * Lz` in 3-D. The
file contains `Fx,Fy,Mz,Cd,Cl,Cm`: the loads are those of the monitor (body force excluded), `Mz` is taken about the body
centre (`ibm_cx`, `ibm_cy`), `Cd = Fx/(q A)`, `Cl = Fy/(q A)` and `Cm = -Mz/(q A L)` with the dynamic pressure `q`, the
reference area `A` and the reference length `L`. A force declaration requires `use_ibm = true`. Rows are written at the
step interval and at the first and last step; a run stopped and resumed also holds the row of its stop step.

These outputs are off when their array tables are omitted. The time-step and snapshot
controls are ordinary run parameters: `dt_max > 0` caps the CFL step, while
`write_interval_time > 0` clips steps to exact multiples of that interval and writes a
snapshot plus a checkpoint at each one.

## Time-dependent boundary values

The boundary values `u_in`, `v_in`, `rho_in` and `p_out` accept expressions of `t`,
evaluated at each time-scheme stage. They can instead read a two-column CSV table through
`u_in_table`, `v_in_table`, `rho_in_table` or `p_out_table`:

```toml
[boundaries]
u_in = "1.0 + 0.2*sin(2*pi*t)"
p_out_table = "outlet-pressure.csv"
```

```csv
t,value
0.0,1.0
0.01,1.2
```

The header is optional. Rows need finite values and strictly increasing times; values are
linearly interpolated and held constant outside the table range. A relative table path is
resolved beside `case.toml`, then from the current folder. For each value, use either its
expression or its table key: an expression and a table for the same value are refused, and a table takes precedence
over a plain number. `--save-case` and *Save as case…* copy the tables, and the files of the body and the mesh, next to the new `case.toml`. `rho_in` and `p_out` must stay positive.

**`[initial]`** sets the initial condition (next section).

## Initial conditions

The initial field is built per cell, at the cell centre. Every case starts from a
background, given either as a **`state`** or as a built-in **`profile`**. Then the
**regions** are applied in order, each one overriding the variables it lists in the cells
it contains:

```toml
[initial]
state = { rho = 1.0, u = 0.0, v = 0.0, w = 0.0, p = 1.0 }   # rho and p required; u, v, w default to 0

[[initial.region]]
shape = "box"
min = [0.2, 0.0]
max = [0.4, "Ly"]
state = { rho = 2.0 }        # only rho changes here; u, v, w, p come from the background
```

States use the primitive variables `rho`, `u`, `v`, `w` (z-velocity, 3-D) and `p`. The
solver converts them to conservative form with the case's equation of state.

### Region shapes

| Shape | Keys | Contains the cell centre **c** when |
|---|---|---|
| `box` | `min`, `max` | `min <= c <= max` in every direction given (a missing z bound is unbounded) |
| `halfspace` | `point`, `normal` | `(c - point) · normal >= 0`: the side the normal points to |
| `sphere` | `center`, `radius` | the distance ‖c − center‖ is `<= radius` (a circle in 2-D; 3-D needs a 3-component center) |
| `cylinder` | `center`, `radius`, `axis` (`"x"`, `"y"` or `"z"`, default `"z"`) | the distance from the axis through `center` is `<= radius` (a circle in 2-D) |

Vectors have 2 or 3 entries. In 2-D only x and y are used. Geometry entries can be
expressions of the run parameters, such as `"Lx/2"` or `"Ly - 0.1"`, so a region follows
the domain when you change it with `--set`.

### Expressions

Any state value or geometry entry can be a string holding a formula instead of a number:

```toml
[initial]
state = { rho = "1 + 0.2*sin(5*(x - 5))", u = 0.0, v = 0.0, p = 1.0 }        # Shu-Osher entropy wave
state = { rho = "rho_in", u = "u_in", v = 0.0, p = "p_out + 12*mu*u_in/(Ly*Ly)*(Lx - x)" }   # Poiseuille
state = { rho = 1.0, u = "sin(x)*cos(y)*cos(z)", v = "-cos(x)*sin(y)*cos(z)", p = "1/(gamma*0.1*0.1)" }
```

| Available | |
|---|---|
| Coordinates | `x`, `y`, `z`: the cell centre (`z = 0` in 2-D) |
| Run parameters | every numeric parameter by name: `Lx`, `Ly`, `Lz`, `nx`, `mu`, `gamma`, `u_in`, `rho_in`, `p_out`, `gx`, ... (resolved values, so `--set` overrides apply) |
| Constants | `pi`, `e` |
| Functions | `sin cos tan asin acos atan atan2 sinh cosh tanh exp sqrt pow abs floor ceil`, `ln` (natural log); note that `log` is base 10, like `log10` |
| Operators | `+ - * / ^` and `%` (remainder), with the usual precedence: `-x^2` is $-(x^2)$, so `exp(-x^2)` is a Gaussian, and `2^3^2` is $2^{(3^2)}$ |

Expressions are evaluated in double precision by [TinyExpr](https://github.com/codeplea/tinyexpr).
An expression evaluates bit for bit like the same arithmetic written in C++ in the same
order, so an analytic initial condition needs no C++ profile to be exact (the built-in
Poiseuille, Shu-Osher and 3-D Taylor-Green cases are written this way).

### Built-in profiles

A few analytic fields stay in C++ (`cpp/src/TestCases.cpp`) and are selected by name:

| `profile = ` | Field |
|---|---|
| `"taylor_green"` | 2-D Taylor-Green vortex at t = 0 (periodic square, U₀ = 1, ρ₀ = 1, p₀ = 100) |
| `"isentropic_vortex"` | Isentropic vortex of strength β = 5 in a (1, 1) free stream |
| `"taylor_green_3d"` | 3-D Taylor-Green vortex (also written with expressions in its case file) |
| `"compressible_hit"` | Solenoidal random Fourier field (Saad et al.) with a fixed seed in a periodic cube of side $2\pi$, turbulent Mach number 0.6, averaged over each cell |

Regions can be added on top of a profile. Cells outside every region keep the profile's
state exactly.

## Checks and error messages

Every case file is checked when it loads, before anything runs. Mistakes stop with the
file, the line and a suggestion:

```text
cases/my_case/case.toml:15: unknown parameter 'gama' (did you mean 'gamma'?)
cases/my_case/case.toml:32: 'nx' belongs in [mesh], not [run]
cases/my_case/case.toml:26: unknown section [numeric] (did you mean 'numerics'?)
cases/my_case/case.toml:43: region 2: unknown shape 'sphear' (did you mean 'sphere'?)
cases/my_case/case.toml: region 2.state.rho: cannot evaluate "1 + sin(xx)" (error at character 13) (did you mean 'x'?)
cases/my_case/case.toml: [initial] needs a background state with at least rho and p, ...
```

A case file that fails to load is skipped by `--list-cases` and the GUI, with its error
printed. `--case` on that case shows the error.

## Command line

| Option | Effect |
|---|---|
| `--case NAME` | Run a case by its `[case] name` or its folder name |
| `--case PATH` | Run a case folder (or `case.toml`) anywhere, without adding it to `cases/` |
| `--new-case NAME --from CASE` | Copy `CASE` to `cases/<name>/case.toml` with the `[case] name` `NAME` |
| `--save-case TARGET` | Save the resolved run (case + `--config` + `--set`) as a new case. `TARGET` is a name (written under `cases/`) or a folder path |
| `--case-name NAME` | `[case] name` for `--save-case` (default: from `TARGET`) |
| `--list-cases` | List all cases in order |
| `--list-templates` | List the starter templates (`--from template:NAME` copies one) |
| `--check-case` | Report what is wrong, unused or restated in the resolved run; exit status 1 unless there are only notes |
| `--print-config --explain` | The resolved parameters with the layer that set each one |

Saving never overwrites an existing case. A saved case keeps the parameters its source sets
plus every parameter you changed, and copies the source's initial conditions.
`FENICE_CASES=<folder>` points the solver at a different case folder.
