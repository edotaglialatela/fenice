---
title: The University of Campania logo in a blast-wave field
nav: University logo (IBM)
section: Test cases
order: -5
group: Showcase
thumb: img/ibm_blast_logo.gif
summary: The "V:" logo of the Università degli Studi della Campania "Luigi Vanvitelli" as an immersed body, a custom polygon read from a file.
---

> **Run it** (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)):
>
> * `build\release\fenice.exe --case "IBM Blast Waves on the Logo"` (800 × 400 cells, about 5 minutes; the animation below is `--set nx=1200 --set ny=600`)

<figure style="margin:0">
<img src="{{root}}img/ibm_blast_logo.gif" style="width:100%">
<figcaption>Five blast waves around the logo: numerical schlieren (black) over the vorticity (red and blue). Inviscid, WENO5-Z, 1200 × 600 cells.</figcaption>
</figure>

This is a showcase, not a validation test. The body is the "V:" logo of the Università degli Studi della Campania "Luigi Vanvitelli", the primary academic affiliation of Fenice's author.

What makes it interesting is that the body is a custom shape. No geometry is built into the solver for it: it is a closed polygon listed vertex by vertex in `logo.dat`, next to the case file, and read through
`ibm_shape = "Airfoil"` and `ibm_file`. The shape does not need to be an airfoil: any closed polygon that does not cross itself becomes a body of the [immersed boundary]({{root}}ibm/wall.html), concave corners included.
`ibm_chord` sets its width and `ibm_cx`, `ibm_cy` its position (see [the parameters]({{root}}guide/parameters.html)).

A case holds one body, so one loop of vertices. The "V:" is three pieces, the V and two dots, joined by zero-width slits: each dot is reached from the V by a line travelled out and back. The slits cancel in the
polygon's area and in the inside test, so they are not part of the body.

To regenerate the animation: run the case with `--set nx=1200 --set ny=600 --set write_interval_time=0.02 --set output_root=results/ibm_blast_logo` (about 20 minutes on 16 cores), then
`python docs/logo_gif.py results/ibm_blast_logo docs/img/ibm_blast_logo.gif`.
