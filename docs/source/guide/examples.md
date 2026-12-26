---
title: Examples
nav: Examples
section: Start here
order: 15
---

Seven complete cases to run, look at and change. Each is one short, commented text file in `cases/`, runs on an adaptive mesh in one process, and needs no option on the command line.
In the workbench they are in the list of cases under the same names.

| Example | What it shows |
|---|---|
| [A shock ahead of a cylinder](#a-shock-ahead-of-a-cylinder) | a body in a supersonic stream, the simplest start |
| [An airfoil that pitches](#an-airfoil-that-pitches) | a motion you prescribe |
| [An airfoil that flutters](#an-airfoil-that-flutters) | a body on springs, moved by the flow |
| [A shock that carries a cylinder away](#a-shock-that-carries-a-cylinder-away) | a free body in 2-D |
| [Your own shape in a wind tunnel](#your-own-shape-in-a-wind-tunnel) | an STL file, SI units, a drag with an error bar |
| [A plate that tumbles](#a-plate-that-tumbles) | a free body in 3-D, from its shape and its density |
| [An airfoil in turbulent flow](#an-airfoil-in-turbulent-flow) | a turbulence model for the mean flow at a high Reynolds number |

The results of each go to a folder in `results/`: open its `.pvd` file in ParaView. The `_monitor.csv` file beside it has the loads and the motion of the body against time.
To make one of them your own, copy it and edit the copy:

```powershell
build\release\fenice.exe --new-case "My Flutter" --from "Example Flutter"
```

The examples show how things are done, on meshes chosen to be light. How accurate the solver is, and how that was measured, is on the [Validation]({{root}}guide/validation.html) page.

## A shock ahead of a cylinder

```powershell
build\release\fenice.exe --case "Example Bow Shock"
```

<figure>
<img src="{{root}}img/examples_bow_shock.webp" class="w-70">
<figcaption>The stream comes from the left at twice the speed of sound. The curved shock stands ahead of the cylinder; behind it the flow closes again through two weaker shocks and leaves a thin wake.</figcaption>
</figure>

The body is three lines of the `[ibm]` section: a shape, a radius and a place. No mesh is made for it: the cells it cuts keep the part that is gas ([The wall]({{root}}ibm/wall.html)).

**Change it.** `--set u_in=3` for Mach 3 (the shock comes closer). `--set amr_max_level=3` for cells half the size round the shock and the body. `ibm_shape = "Airfoil"` with `ibm_file` reads any closed outline from a text file.

## An airfoil that pitches

```powershell
build\release\fenice.exe --case "Example Pitching Airfoil"
```

<figure>
<img src="{{root}}img/examples_pitching_airfoil.webp">
<figcaption>Vorticity (blue: clockwise, red: counter-clockwise) before the motion, at its end and later: a vortex forms at the nose and passes over the airfoil.</figcaption>
</figure>

The motion is a speed of rotation and two times: `ibm_omega`, from `ibm_omega_from` to `ibm_omega_until`. The body moves through the mesh, which refines round it as it goes.

**Change it.** `--set ibm_omega=-0.349` turns twice as fast (halve the interval to stop at the same angle). `ibm_vx` and `ibm_vy` add a translation. `--set reynolds=500` for a thicker gas.
The [pitching airfoil]({{root}}cases/airfoil-pitch.html) page has this case on a finer mesh, with its loads.

## An airfoil that flutters

```powershell
build\release\fenice.exe --case "Example Flutter"
```

<figure>
<img src="{{root}}img/examples_flutter.webp">
<figcaption>Left: a small push at the start grows into a large motion, fed by the flow. Right: the wake of the moving airfoil near the end of the run.</figcaption>
</figure>

The airfoil can rise, fall and pitch, held by springs. A mass (`ibm_mass`) and a moment of inertia (`ibm_inertia`) above zero are what hands the motion to the flow; the centre of mass behind the axis (`ibm_cm_x`) couples the two motions.

**Change it.** With stiffer springs the same push dies out: `--set ibm_stiff_theta=2 --set ibm_stiff_y=4`. `ibm_damp_theta` and `ibm_damp_y` add dampers.

## A shock that carries a cylinder away

```powershell
build\release\fenice.exe --case "Example Shock on a Free Cylinder"
```

<figure>
<img src="{{root}}img/examples_shock_free_cylinder.webp">
<figcaption>A shock of Mach 1.5 hits the cylinder, reflects from it and closes again behind it; the gas that follows carries the cylinder along. Dotted: where it started.</figcaption>
</figure>

The cylinder has a mass and no springs, so it goes where the gas takes it. The shock is part of the start: the gas behind it fills the left of the box (`[[initial.region]]`).

**Change it.** `--set ibm_mass=2` for a lighter cylinder. A stronger shock needs the density, speed and pressure of the gas behind it, in the `[[initial.region]]` block of the case file.

## Your own shape in a wind tunnel

```powershell
build\release\fenice.exe --case "Example STL Wind Tunnel"
python -m fenice.loads results/example_stl_wind_tunnel_amr
```

<figure>
<img src="{{root}}img/examples_stl_wind_tunnel.webp">
<figcaption>A blunt cone 10 cm across, read from an STL file, in air at Mach 2 and 10 km of altitude.</figcaption>
</figure>

Everything is in metres, seconds, kilograms and pascals. The second command runs the same case on two coarser meshes and gives the drag with its error bar:

```text
Loads averaged from t = 0.0007497 to 0.001499, 36.8, 18.4, 9.201 cells along the body
  Cd = 0.532 +- 0.051 (9.6 %), rough estimate: its values go up and down as the mesh is refined
```

**Use your own file.** Put a closed STL file in the case folder and name it in `ibm_file`. `ibm_scale` turns its units into metres (0.001 for millimetres), `ibm_cx`, `ibm_cy`, `ibm_cz` say where the origin of the drawing goes, and `ibm_area` is the area the coefficients are divided by.
The error bar needs at least eight cells along the body, and four across its thinnest part, on the coarsest of the three meshes. `model.py` in the case folder wrote this shape and is a start for shapes made by a formula.
For another altitude or speed, *Air in SI units…* in the setup window fills in the numbers, or `fenice.air` does in Python.

## A plate that tumbles

```powershell
build\release\fenice.exe --case "Example Tumbling Body"
```

<figure>
<img src="{{root}}img/examples_tumbling_body.webp">
<figcaption>The plate, let go at rest in a stream from the left, at seven places along its way.</figcaption>
</figure>

One number makes a body from an STL file free: its density, `ibm_density`. Its mass, centre of mass and inertia follow from the shape, and the run prints them. The plate starts askew, so the flow turns it about all three axes while it carries it downstream.

**Change it.** `--set ibm_density=3` for a lighter plate. `ibm_omega_x`, `ibm_omega_y` and `ibm_omega` give it a spin to start with, `ibm_vx`, `ibm_vy` and `ibm_vz` a speed. The equations are on the [Moving bodies]({{root}}ibm/moving-bodies.html) page.

## An airfoil in turbulent flow

```powershell
build\release\fenice.exe --case "Example Turbulent Airfoil"
```

<figure>
<img src="{{root}}img/examples_turbulent_airfoil.webp">
<figcaption>Left: the stream speeds up over the nose and leaves a slow layer on the upper side. Right: the eddy viscosity, hundreds of times the viscosity of the gas in that layer and in the wake.</figcaption>
</figure>

At a Reynolds number of 3 million the layer along the airfoil is turbulent, with eddies far smaller than any affordable cell. `turbulence_model = "sst"` computes the mean flow and replaces the eddies by an eddy viscosity; a wall law gives the friction, so the mesh need not resolve the layer next to the wall ([k-omega SST model]({{root}}modules/Physics.html#k-omega-sst-model)).
The output has the eddy viscosity, $k$, $\omega$ and, in the cells at the wall, the friction coefficient.

**Change it.** `--set ibm_aoa=4` for a smaller angle. `--set amr_max_level=5` for cells half the size, which the friction and the separation depend on. `turbulence_intensity` and `turbulence_viscosity_ratio` describe the turbulence of the incoming stream.
