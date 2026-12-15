---
title: Blast waves around a body read from a file
nav: Blast waves on a logo (IBM)
section: Test cases
order: 43
group: Bodies in the flow
thumb: img/ibm_blast_logo.gif cover
summary: Five blast waves diffract around the "V:" of a university logo: any closed polygon in a file is an immersed body.
---

> **Run it** (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)):
>
> * `build\release\fenice.exe --case "IBM Blast Waves on the Logo"` (800 × 400 cells, about 5 minutes; the animation below is `--set nx=1200 --set ny=600`)

<figure style="margin:0">
<img src="{{root}}img/ibm_blast_logo.gif" style="width:100%">
<figcaption>Numerical schlieren ~ |∇ρ| (black, its opacity following its strength) of five blast waves in still air, over the vorticity (red: counter-clockwise, blue: clockwise, compressed by a tanh). Inviscid, WENO5-Z, SSP-RK3, 1200 × 600 cells, t = 0 to 1.</figcaption>
</figure>

The body is the closed polygon of `logo.dat`, next to the case file, read through `ibm_shape = "Airfoil"` and `ibm_file`: the shape need not be an airfoil, a closed polygon that does not cross itself is a body of the
[immersed boundary]({{root}}ibm/wall.html). The V is concave. The file is scaled so that its width is `ibm_chord` and placed by its quarter-chord point (`ibm_cx`, `ibm_cy`), as an airfoil is; see
[the parameters]({{root}}guide/parameters.html).

A case holds one body, one loop of vertices. The "V:" is three pieces, the V and two dots, so the file joins them with zero-width slits: each dot is reached from the V by a line travelled out and back, once
round the dot. The slits cancel in the polygon's area and in the inside test: a run of the case in still air keeps the velocity at roundoff, and the shocks that cross a slit leave no trace in the schlieren.

The five blasts are circular regions of high pressure (`[[initial.region]]` with `shape = "sphere"`, pressure 40 to 120 against 0.71 outside, density 1 everywhere) in air at rest, with transmissive sides.
Their shocks reach the V from different sides at different times, diffract round its tips and the dots and cross one another; the contact surfaces behind them roll up (Richtmyer-Meshkov). The solid is drawn from its polygon.

The cores of the blasts expand to near-vacuum (the density falls below 0.02 of its initial value), and without protection the 1200 × 600 run diverges at t = 0.66: the case switches on the experimental `positivity_fallback`, which repeats a stage with first-order faces where a cell leaves the admissible set. In the 1200 × 600 run it acted on 428 cells in 10,849 steps.

To regenerate the animation: run the case with `--set nx=1200 --set ny=600 --set write_interval_time=0.02 --set output_root=results/ibm_blast_logo` (51 snapshots, about 20 minutes on 16 cores) and draw them with
`python docs/logo_gif.py results/ibm_blast_logo docs/img/ibm_blast_logo.gif`: the numerical schlieren in black over the vorticity, the body rasterised from its polygon, one fixed 64-colour palette for all frames (4 MB at 560 px).
`--style 2` tints the schlieren by density instead, `--palette green` draws the vorticity in red and dark green.
