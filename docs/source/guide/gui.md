---
title: GUI
nav: GUI
section: User guide
order: 40
---

Fenice's main GUI is the workbench: it connects geometry, solver setup, runs, monitoring and results in one graph. A separate setup
dialog remains available for running a case directly.

**Requirements:** Python 3.9+, `PyQt6`, `numpy` and, for the result viewer and analysis tools, `matplotlib` (`python prerequisites.py`), plus a
built solver (`.\cpp\build.ps1`). Set `FENICE_EXE` to use an executable other than
`build\release\fenice.exe`.

## Workbench

```powershell
python gui\workbench.py
```

The empty canvas offers a start: pick a case and press **Build workflow** to get a geometry, a solver, a monitor, the results and the
analysis, already linked, then *F5* to run it. **Open results...** shows a run made earlier, **Open workflow...** a saved workflow, and
**Restore last session** the canvas as it was when the workbench was last open.

To build a workflow by hand, select a module and use **Add selected module**, double-click a
palette item, or drag one onto the canvas. Each module is a node with
typed ports: drag from an output to a compatible input to link them. A Solver's results output can feed both the Postprocessing and
Analysis Tools modules. Selecting a node highlights its connected workflow; use **Edit** or a double click
to open its editor and **Fit view** to bring every node into view. The wheel zooms the canvas, the middle button pans it,
and *Delete* removes selected nodes or links. A right click on a node opens, renames, duplicates or deletes it, or shows its results
folder. Most editors open in their own window (closing it only hides it). The monitor panel
appears when a Monitor is linked, with separate **Plots** and **Console** tabs; its height is set when it first appears and is preserved
as modules are added. One Geometry node can feed multiple Solvers. Its
geometry is shared: edits and case-default reloads from any linked Solver update all of them.

<figure>
<img src="{{root}}img/gui_workflow.png">
<figcaption>The workbench with a full workflow: Geometry feeds a Solver, whose run output feeds a Monitor (plots and console in the bottom half) and whose results feed Postprocessing and Analysis Tools. The solver node carries Run and Stop, the Low-Mach slider, the recording interval and where the run goes.</figcaption>
</figure>

**Find...** (*Ctrl+K*) lists every action, module, case and setting that has the words typed; choosing a setting opens its editor there.

| Keys | Action |
|---|---|
| *F5*, *Shift+F5* | Run, stop: the selected solver, the one the selected module is linked to, or the only one |
| *Enter*, *F2*, *Ctrl+D* | Open, rename, duplicate the selected modules |
| *Delete*, *Ctrl+Z* | Delete the selection; bring back what was deleted, with its settings and links |
| *Ctrl+S*, *Ctrl+Shift+S*, *Ctrl+O* | Save the workflow, save it to another file, open one |
| *Ctrl+Shift+O* | Open a results folder |
| *Ctrl+A*, *Ctrl+0* | Select every module; fit them in the view |
| *Ctrl+K*, *F1* | Find; documentation |

**Save** writes the workflow to a `.fenice.json` file: graph nodes and links, their canvas positions, solver setup, geometry,
result-folder selections, analysis settings, open editor windows and monitor layout. **Open...** rebuilds that view; solver
processes return idle and are not resumed from a state file. Opening one replaces the current workflow after confirmation and is
unavailable while a solver is running.

<div class="fig-row">
<figure><img src="{{root}}img/gui_geometry.png"><figcaption>The Geometry editor on the cylinder case: domain, base mesh, immersed body and side conditions on the left, the mesh preview on the right.</figcaption></figure>
<figure><img src="{{root}}img/gui_geometry_amr.png"><figcaption>The same editor on the AMR airfoil case: the NACA section on the domain, with the inlet and the non-reflecting outlet labelled.</figcaption></figure>
</div>

### Geometry

Output: geometry. Its editor keeps the domain, base mesh, immersed body, adaptive mesh and boundary conditions in a
scrollable control column beside a larger mesh preview.

* **Preview.** The initial view and **Show domain** fit the exact simulation domain, without
  displaying space outside the solver mesh. It visualizes the Cartesian mesh, immersed body, side conditions
  and solid cells. The grid appears when a cell is a few
  pixels wide (the wheel zooms about the pointer, a drag pans, a double click shows the whole domain).
* **3-D view.** On a mesh with `nz` > 1 the box beside *Mesh level* chooses between the x-y section and the whole domain in 3-D, which
  follows every edit: the side conditions, the mesh of the chosen level on the far sides, the body and, dashed, a refined region
  (`amr_force_box`). A drag turns it, a drag with the right button moves it, the wheel zooms about the pointer, a double click shows the whole domain and
  *Zoom to body* the body. The processor draws it; with a graphics card, *Draw on the card* hands the body to it, which turns a file of many
  triangles more smoothly. Without a card the box switches itself off and the processor goes on. The box is about the picture only: where a run goes is a setting of the [Solver](#processor-or-graphics-card).
* **Body.** A cylinder, a sphere (cut through its centre in the section), a `NACA dddd` section, an airfoil file or, in the 3-D view only, a surface from an STL file,
  placed and rotated as the solver does; the cells whose centre is inside the body are drawn solid, and the *Mesh level* box shows
  the same body on the finer levels of an AMR run (cells across the chord or diameter, solid cells, the finest cell).
* **What is edited here.** The domain
  (`Lx`, `Ly`, `nz`, `Lz`), the adaptive mesh (AMR on or off, the finest and the initial levels, density/velocity/pressure indicators, criterion, refine and join thresholds, smoothing, remesh interval and an *Always refined box*, `x0 x1 y0 y1` and in 3-D also `z0 z1`, drawn dashed), the base mesh (`nx`, `ny`, typed, or with *2×* and *½×*: each doubles or halves `nx` and `ny`, four times
  or a quarter of the cells in 2-D), the body (shape, radius, centre; the file of an airfoil or a surface; chord and angle of attack), its motion and the side conditions.
* **Body motion.** Prescribed velocities and angular velocity (with the times between which the rotation runs), or a body driven by the
  flow: a mass frees the translation, a moment of inertia the rotation, with springs, dampers and the centre of mass off the pivot
  (the z components and the spin of a sphere about x and y appear in 3-D). An empty field keeps the solver's default;
  [Moving bodies]({{root}}ibm/moving-bodies.html) describes each key.
* **AMR fields.** Like every other field they start from the case's values, or the solver's defaults where the case sets none,
  so a case run from the GUI uses the same mesh settings as from the command line.
* **Side conditions.** Choosing *Periodic* on a side sets the opposite side too. A sphere or a surface at rest may be cut by one y side and one z side: a *Slip Wall* is
  its plane of symmetry ([half a body]({{root}}ibm/wall.html#half-a-symmetric-body)) or a road without friction, a *Moving Wall* on a y side a road that moves with the stream.
  A surface that reaches any other side is named under the preview.

**Linking.** The edits are written into the
fields of its linked solvers, which each run reads. The node holds its shared geometry (initially from a case's defaults) and can be
edited before it is linked; on its first link it adopts the solver's geometry if untouched, then sends its geometry to any additional
linked solver. Edits are sent to all linked solvers, and changing the case on any one of them reloads the shared geometry. Loading another case on the solver reloads the geometry.
A geometry value that is not a number is named by the solver's Run, with the advice to correct it in the Geometry node.

The shapes come from `fenice.geometry`, which follows the solver's rules;
`cases/validation/check_geometry.py` checks that the number of solid cells equals the solver's on every case with a body, and the extent and volume of a body from an STL file.

### Mesh file

Output: mesh, which feeds the Solver's geometry input in place of the Geometry node (delete the Geometry link first). The node takes an
MSH 4.1 ASCII file of an [unstructured mesh]({{root}}modules/Unstructured.html), or the `.geo` file it is made from; the mesh is then
the `.msh` of the same name beside it.

* **Gmsh.** **Open in Gmsh** starts [Gmsh](https://gmsh.info) on the chosen file, in its own process. Each save of the mesh is read
  again, also while Gmsh is open. It is found from its Python package (`pip install gmsh`), or as a program on `PATH`.
* **Boundaries.** One row per named boundary of the mesh with its condition: slip or no-slip wall, moving wall, velocity inlet, pressure
  outlet or transmissive. The first choice follows the name (`inlet`, `outlet`, `farfield`; else a wall) and is kept across reloads.
  A planar mesh is drawn with each boundary in the colour of its name.
* **The run.** The node writes `mesh_file` and one `patch.<name>` per boundary into its linked solvers. The domain, the dimension and the
  sides come from the file; the case still gives the initial state, the fluid and the inlet and outlet values, set on the Solver page.
  Initial-state expressions that use `Lx` or `Ly` take the case's values, not the size of the mesh.
* **Settings of a file mesh.** With viscous fluxes on, **Viscous gradients** offers `linear` or `quadratic`
  ([`viscous_gradient`]({{root}}modules/Unstructured.html#laminar-navier-stokes)); without a mesh the list is greyed. With
  **Shock-face dissipation** ticked the threshold is the case's, else the solver's: 0.1 for MUSCL on a file mesh, 0.2 otherwise.
  The **Slope limiter** offers Auto (MC on a file mesh), Van Leer, MC and Minmod; Koren and Superbee are greyed.
* **Greyed settings.** While the mesh is linked, what a file mesh cannot use is greyed and shows what will run: the turbulence model, LES, body forces, hot
  start, WENO5-Z, the fourth-order flux, the positivity fallback and the monitor interval;
  AMR and the immersed body are off. Unlinking gives the previous values back. A case with a built-in initial profile or sampling outputs
  cannot run on a file mesh: **Run** says so.

The Postprocessing viewer draws the cells of the mesh; a volume mesh is shown on its section at mid-height.

### Solver

Input: geometry; outputs: run, results. The setup dialog described below, without the geometry: case, thermodynamics,
physics, source terms, numerical scheme, output, processor or graphics card, MPI and hot start (the adaptive mesh is the geometry's). It does not run without a linked geometry.

With viscous fluxes on, **Turbulence model (mean flow)** offers the [k-omega SST model]({{root}}turbulence/sst.html); its
two stream values appear with it. The mean-flow model and LES exclude each other: the one that is on greys the other.

The inlet, moving-wall and outlet values are on the page **Inlet and outlet values**, shown when a side, an immersed body or the mean-flow model needs one.
The run goes to `results/<case>` unless **Results folder** (under Numerics and output) names another parent folder. Two solvers cannot
run the same case into the same folder; a duplicated solver gets a folder of its own.

The node itself carries:

* **Its state.** The case, then the percentage and the time left during a run, then how the run ended: finished, stopped, or failed with
  the solver's message (whole in the tool tip).
* **Run and Stop.** *Run* has the solver check the setup first: an error stops it, a warning is asked about once. *Stop*
  creates a `STOP` file in the output folder: the solver saves its checkpoint and the `.pvd` index, then exits, serial or under MPI.
* **The Low-Mach slider** (inactive / active; a click moves it): the Riemann solver of the dialog, `HLLC` or `HLLC (Low-Mach Thornber)`; it is
  disabled when another Riemann solver is chosen in the dialog, and leaves that choice alone.
* **Record every** *N* steps: the
  `monitor_interval` of the next run; *case* keeps the case's own value; each record costs one extra residual evaluation, on the processor also when the steps run on the graphics card.
* **Runs on**: the processor, a number of processes, or the graphics card with its precision.

A
solver is its own project, so several solvers can sit on the canvas and run at the same time; a running solver cannot be deleted or
have its geometry unlinked.

### Monitor

Input: run. Four panels share the time axis, the residuals being the largest:

* the time step $\Delta t$ and the wave
  speed $S_{\max}$ (small);
* the residual norms of the density, momentum and energy equations relative to their first value, $R/R_0$
  (`res_rho`, `res_mom`, `res_E`, log axis with whole decades only, the legend on a translucent white background behind the text only);
* one more quantity of your choice (a column of the monitor file, or
  the number of leaves of an AMR run).

When a Monitor is present, the lower panel takes a little more than a third of the work area, capped at half. In a low panel the plots
stand side by side; in a high one they are stacked.

* **Layout.** The name of each panel is written inside its top-left corner and its latest value inside the
  top-right one, a panel has at most three ticks (two for the small ones), and the vertical range follows the data (a nearly constant quantity is not
  magnified). The labels are typeset with mathtext (Computer Modern), which needs no TeX installation.
* **Data.** The curves are filled from the
  progress lines (every `save_interval` steps) and the monitor file: $\Delta t$ is the mean time step between two rows of the monitor
  file, so it is live at that pace, and $S_{\max}$ comes from the progress lines. Above the plots, a bar and a line give the percentage of the
  physical time, the step, $t$, $\Delta t$, $S_{\max}$ and an estimate of the time left.
* **Console tab.** It shows the solver's output with its original colours plus colour coding for plain lines (step lines with $t$, $\Delta t$, $S_{\max}$ and the leaves in their own colours, section tags, errors in
  red, warnings in amber, checkpoints and the end of the run in green); only rank 0 writes under MPI. The console states the total
  physical time and notes each time the run passes a multiple of 10 % of it.
* **History.** A monitor linked in the middle of a run shows it from its
  start (the project keeps the history), and every run starts with an empty console and empty plots.
* ***Stop* and *Kill*** are here too;
  *Kill* ends the solver and every process it started at once.

The monitor is light on the machine:

* The monitor file is read incrementally (only the bytes added since the last tick are parsed, so a run of
  hundreds of thousands of rows costs about the same per tick as a short one).
* A curve of more than about 1500 points is drawn thinned to the
  smallest and largest value of each bucket (no spike is lost).
* A panel on a tab that is not on show is redrawn only when it comes back, the
  redraw interval grows with its cost (at least one second; the plots take at most about 7 % of a core), and the console writes a burst of
  lines with one repaint. The plots are drawn by the CPU (matplotlib).

### Postprocessing

Input: results. The snapshot viewer, below, opens the folder the solver reports and follows it while the run goes
on; linked after a run, it opens that run's results. It clears the previous snapshot when a new run begins and waits for the new output
folder, so results from an earlier run are not left on screen.

### Analysis Tools module

Input: results. Inspect field statistics and sampled profiles, analyze any numeric monitor signal, compare
snapshot modes, and explore parameter sensitivity. The cylinder tools are one example; the controls accept other fields, signals,
and sample tables. The pages are described [below](#analysis-tools).

### Closing and saving

Closing the window with runs going asks whether to stop them (checkpoints saved) or kill them; if the workbench itself is ended (on
Windows) the solvers and their MPI processes end with it. Modules are files in `gui/modules/`, each defining a `MODULE` record (name,
title, ports, whether it owns a project, an editor factory, the Python packages it needs); a module whose packages are missing is
listed as unavailable. **Save** and **Open...** keep the graph and its editor state in a file. The last session is also kept, every minute and on closing, in the
user's application data folder.

## Run setup

The run setup uses a left navigation rail for **Configuration**, **Immersed body**, **Hot start** and **Adaptive mesh**. Configuration is
split into **Case and physics**, **Domain and boundaries**, and **Numerics and output**, so related settings stay together while longer
sections remain scrollable.

<figure>
<img src="{{root}}img/gui_run_setup.png" class="w-90">
<figcaption>The run setup dialog on the page Numerics and output, with a run on the graphics card: navigation rail on the left, the three Configuration pages as tabs, the change from the case marked, and Run, Save case, Check case and Cancel at the bottom.</figcaption>
</figure>

Run the setup dialog on its own with:

```powershell
python gui\run.py
```

It validates the selected parameters, writes a temporary config file and runs `fenice --config <file>` in the same terminal. Solver
output streams there. Ctrl+C reaches the solver, which writes its checkpoint and `.pvd` before exiting.

* **Configuration.** Test case, mesh, thermodynamics (ideal / stiffened gas), viscous
  fluxes, body forces, [source terms](#sources-and-values-that-change-in-time), boundary conditions, numerical schemes (spatial reconstruction: 1st order, MUSCL with a limiter, WENO5-Z, and the order of the
  faces on the physical boundaries; the face flux, midpoint or fourth order; the positivity fallback; Riemann solver,
  time integration; the WENO regularisation under WENO5-Z and the largest time step), output (end time, steps between snapshots, snapshot times, a largest number of steps for a short trial, binary or text snapshot files), and [where the run goes](#processor-or-graphics-card). Choosing a WENO reconstruction sets the time integration
  to SSP Runge-Kutta 3 and colours, with a tooltip, the integrators that do not suit it; a combination the solver refuses
  (WENO with SSP Runge-Kutta 2, the fourth-order face flux without WENO, with a body or under MPI with a mass-flow inlet or non-reflecting outlet,
  the positivity fallback without WENO) is explained under the list and
  blocked when the run is started. Explicit Euler with WENO is allowed with a warning.
  Setting **Nz > 1** makes the run 3-D and shows the z inputs: Lz, the front/back BCs and,
  when enabled, the body force gz. Nz = 1 is a 2-D run.
* **Immersed body.** Obstacle shape, radius and centre (CZ appears for 3-D), chord and angle of attack for an airfoil, the body file of the shapes
  `Airfoil` (an airfoil section or any closed polygon) and `Surface` (an STL file, 3-D, with its scale and reference area, drawn in the 3-D view of the Geometry node; a case that names its own file keeps it until the field is changed), and the body
  motion, as in the Geometry node.
* **Hot start.** Solution mapping from a checkpoint `.npz`. The source grid size is read
  from the file; legacy files without metadata ask for Nx / Ny.
* **Adaptive mesh.** Refinement levels, indicator variables (check boxes: density, velocity, pressure), the relative variation that flags a cell, the
  refine and join thresholds, smoothing iterations, remesh interval, initial levels and a box that is always refined. AMR runs in 2-D and 3-D, also on MPI ranks
  (the leaves are distributed over them; on one node OpenMP threads are usually faster).

### Processor or graphics card

The group **Processor or graphics card**, on the page *Numerics and output*, chooses where the time steps run: on the processor, alone or as several MPI processes, or on an NVIDIA
[graphics card]({{root}}guide/performance.html#graphics-card), which needs a solver built for it. With the card chosen, the solver is asked at every change whether it can take the
run, and its answer stands under the choice: that it can, or what it does not cover (a body that moves, LES, a source that depends on time...). **Run** refuses such a set-up with the same words.
**Precision on the card** is *Mixed*, the fast one, or *Double*, with the results of the processor.
Snapshots and the rows of the monitor are made by the processor; on a card *Record every* 10 steps made a run on $128^3$ cells 60 % longer, every 100 steps 5 %.

### Sources and values that change in time

**Add source terms** opens a field for each balance: numbers or expressions of x, y, z, t and the numbers of the case ([source terms]({{root}}guide/parameters.html#source-terms)). **Values that change in time, from files**, on the page
*Inlet and outlet values*, takes a CSV file with the columns `t,value` in place of a velocity, the density or the outlet pressure. A case's own expressions and files are shown, and go back to the solver only when they are changed.
The weights of the non-reflecting outlet appear with such a side.

### Air in SI units

**Air in SI units...** in the group *Thermodynamics* asks for an altitude (or a temperature and a pressure), a speed in m/s, km/h or as a Mach
number, and shows the Mach and Reynolds numbers of the flow. The length is the diameter or chord of the immersed body, taken as metres.
**Fill in the form** writes density, pressure, speed, viscosity, $\gamma$ and the Prandtl number, and scales the times (end, snapshots, largest step) and the
speeds of a moving body with the flow, so that the run covers as many body lengths as before; mass, inertia, springs and dampers are named and left to you. It says when the flow asks for more than the set-up gives: a low Mach number (many time steps), a boundary layer
thinner than the cells, a Reynolds number at which the real flow is turbulent.

With an immersed body **Reynolds number** sets the viscosity from the inlet's density and speed instead; 0 uses the viscosity of the form.
A case whose start state is written in numbers keeps it; with an inlet **Run** then warns that the two are in different units
([Units]({{root}}guide/parameters.html#units)).

An emptied optional field stands for the solver's default. A value that cannot be read gets a red border, and **Run** names it. A setting that differs from the selected case is marked at its left edge
and listed at the bottom; **Back to the case** resets them all.

## Postprocessing viewer

```powershell
python gui\viewer.py results\<case>          # a results folder, or one of its snapshot files
python gui\viewer.py results\<case> --screenshot view.png --field Mach --step 100 --zoom 2.5,4.2,2.6,3.5 --leaves
```

<figure>
<img src="{{root}}img/gui_viewer.png">
<figcaption>The Postprocessing viewer on a supersonic flow over a cylinder (Mach number at t = 3.5): field and colour map selectors, Field and Monitor tabs, and the snapshot slider with Play and Follow latest.</figcaption>
</figure>

The Postprocessing module shows the fields of a run snapshot by snapshot, and its monitor curves. Its toolbar groups folder, field and colour-map
selection separately from display options; 3-D slice controls appear only for 3-D results. The playback row keeps the snapshot slider,
Play and **Follow latest** together. It reads the `.vtr` snapshots of a uniform mesh and
the `.vtu` / `.pvtu` snapshots of an adaptive one (also from an MPI run) through `fenice.io`, with no physics of its own.

* **Field tab.** Density, pressure, temperature, Mach number, the speed and the velocity components, with the turbulence model $k$, $\omega$, the eddy viscosity and the friction at the walls, and for an adaptive mesh the
  refinement level and, for a run on MPI ranks, `MPI_Rank` (the rank that owns each leaf; a uniform-mesh MPI run writes one file and has
  none); the colour map, the colour range (typed, locked to that of the snapshot on show, or automatic), pan and zoom (matplotlib's toolbar), and the value under the
  pointer (with the leaf level). A 3-D snapshot on a uniform mesh is shown as a slice normal to z, y or x, picked with a slider; a 3-D adaptive snapshot (the sphere) is shown on its mid-plane z = Lz / 2. An adaptive mesh is
  sampled on the pixels of the view, so zooming shows the finest leaves in sight; *Leaf outlines* draws them when fewer than 4000
  are in the view.
* **Monitor tab.** Any column of the monitor CSV against time, with the time of the snapshot on show marked.
* **Snapshots.** A slider, *Play* with its speed and *Loop*; *Left*, *Right*, *Home* and *End* step through them and *Ctrl+Space* plays.
  A snapshot is read in the background, and the last ones stay in memory. The folder is rescanned every second, so a run in progress can be followed (*Follow latest*): the
  snapshots are found from the files, since the `.pvd` index is only written when a run ends. The time of a snapshot comes from the
  `.pvd` if there is one, else from the monitor CSV at that step. Snapshots older than one of a lower step were left by an earlier run (or
  copied in another order): they are hidden, and **Show N older snapshots** brings them in.
* **Export.** The picture (PNG, PDF, SVG), or an animation (WebP, GIF) with the field, the zoom and the colour range on show;
  of more than 200 snapshots it takes evenly spaced ones.

The viewer is a widget (`gui.viewer.ViewerPanel`), so it can sit in its own window, as here, or in a larger front end, the workbench
(`python gui/workbench.py`).

## Analysis Tools

The workbench's separate **Analysis Tools** module reads the same results folder as Postprocessing and groups quantitative work into
five general-purpose pages. The cylinder recipes in the case guide are examples of how to set them up.

<figure>
<img src="{{root}}img/gui_analysis.png">
<figcaption>Analysis Tools, POD / DMD page, on the vortex-shedding wake of the Re = 100 cylinder (82 snapshots of the y velocity): the two leading POD modes, the real and imaginary parts of the leading exact-DMD mode, the POD energy spectrum and the phase portrait of the first two coefficients, with the summary below. The other pages are Fields / profiles, Signals / spectra, Sensitivity and Load error bars.</figcaption>
</figure>

* **Fields / profiles.** See minimum, maximum, mean, standard deviation, RMS, median and the 5th/95th percentiles across the displayed
  cells or slice. Sample a line between editable coordinates and export it as CSV. A spatial spectrum can use a Hann window, even
  extension or no window; it reports peak wavelength and high-wavenumber leakage. On AMR data, the view reports how much of the line
  crosses leaves coarser than the finest level. The optional wake-line example applies coordinates from the low-blockage cylinder.
* **Signals / spectra.** Analyze any numeric monitor column. Set a start time with **From t**; analysis includes all later monitor
  rows. Choose a peak band, use raw frequency or nondimensional
  frequency `fL/U`, and select Hann, Hamming or no window with adjustable zero padding. Compare a second signal, inspect a selected
  harmonic, estimate cycles from upward zero crossings, and track peak drift with sliding windows. A reference band is optional and
  editable. Export the spectrum and sliding-window peaks to CSV.
* **POD / DMD.** Run weighted POD and exact DMD on a selected, uniformly timed snapshot series. The report includes modal energy,
  snapshot-step jitter, phase difference between the leading POD coefficients, DMD eigenvalue magnitude and growth, and the leading
  mode's projection onto the first two POD modes. Time-delay DMD works on any numeric monitor signal and can compare a second one,
  including when snapshots are sparse. Controls expose the first snapshot time, snapshot interval, step tolerance, delay embedding and
  optional `fL/U` scaling.
* **Sensitivity.** Load a Sobol `summary.json` to chart first-order and total indices with their 95% bootstrap intervals, or calculate
  them from a one-column CSV in Saltelli order `A, B, AB1, ...`. For that CSV workflow, set **Base samples n** to the sampler's base
  count and enter **Parameters** in the same order as the sampled inputs. Load a numeric sample table to choose an input for X, a response for Y,
  and an optional third input for point color; a reference value can be drawn on the response plot. Sensitivity scripts can place their
  A-sample columns in the summary or save them beside it as `a_sample.csv`. Intervals estimate sampling error in the indices; they do not
  include solver discretization error.
* **Load error bars.** How much of the drag, lift and moment of a body is the mesh. **Find error bars** takes the finished run in the folder as the
  finest of three meshes, runs the same case with half and a quarter of the cells along each axis (in 2-D about a seventh of the time of the
  run itself), and gives each load as value +- bar, marked *rough estimate* (a dashed bar) where the three values do not converge. A load that
  has not settled gets no number, and the text says so. The averages are over the last half of the
  run unless **Average from t** is set. The run needs a monitor file, numbers of cells that are multiples of 4, and at least 32 cells along
  the body and 16 across its thickness; the page says how much finer to go when it is too coarse. What the bar means, and how often it is
  right: [error bars on the loads]({{root}}guide/validation.html#error-bars-on-the-loads-of-a-run-feniceloads).

## Starting from a template, checking a setup

Below the cases, the test-case list offers the [starter templates]({{root}}guide/writing-cases.html#starter-templates) as
"Template: ..." (a shock tube, a periodic box, a channel, a body in a stream, a 3-D box). Pick one, change the form, and use
**Save case…** to keep it as a case of your own.

**Check case** lists what is probably wrong with the form (a `vel_inlet` with no inflow, a body across the domain edge, `cfl` above 1, a run the graphics card cannot take) by
running `fenice --check-case` on it. **Run simulation** does the same first and asks before it starts if there is anything to report.
The inlet speed field also takes an expression of the other parameters, such as `0.3*sqrt(gamma*p_out/rho_in)` for Mach 0.3.

## Saving a case

**Save as case…** (next to *Run Simulation*) saves the configured run as a new test case.
It asks for a name and writes `cases/<name>/case.toml` with the dialog's parameters and
the initial conditions of the selected case. The new case appears in the test-case list
right away. To change its initial conditions, edit the file; see
[Writing a test case]({{root}}guide/writing-cases.html).

## Single source of truth

The dialog has no physics or defaults of its own. The test-case list comes from
`fenice --list-gui-cases` (the cases that only check the code, such as the manufactured solutions, are run from the command line), and picking a case loads `fenice --case NAME --print-config`.
A new case file under `cases/` therefore appears in the GUI with its defaults
automatically.

| Module | Role |
|---|---|
| `gui/run.py` | Entry point: dialog, config file, solver launch |
| `gui/setup_dialog.py` | `SetupDialog` (four tabs, validation, `sim_params`) |
| `gui/workbench.py`, `gui/canvas.py`, `gui/graph.py`, `gui/project.py`, `gui/runner.py`, `gui/modules/` | The workbench window, the shared project, the solver as a child process, the modules |
| `python/fenice/geometry.py` | The immersed body for previews (outline, solid cells, triangles), shared with the validation scripts |
| `gui/view3d.py` | The 3-D view of the Geometry node (`DomainView`) and its two renderers |
| `gui/viewer.py`, `gui/viewer_data.py` | Postprocessing viewer (`ViewerPanel`) and its data reader (`Series`, `Frame`) |
| `gui/analysis.py`, `gui/analysis_tools.py`, `gui/modules/analysis.py` | Field, load, modal and sensitivity analysis tools |
| `gui/command_palette.py` | The search box of *Ctrl+K* |
| `gui/workbench_state.py` | Validated, atomic `.fenice.json` workbench state files |
| `gui/solver.py` | Bridge to the executable (`available_cases`, `case_defaults`, `write_config`, `save_case`) |
| `gui/theme.py` | Qt stylesheet and palette shared with the documentation theme |

The dialog's `sim_params` keys are exactly the solver's
[parameters]({{root}}guide/parameters.html), so a config written by the GUI can be
re-run from the command line.
