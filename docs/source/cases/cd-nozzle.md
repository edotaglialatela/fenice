---
title: Converging-diverging nozzle on a triangle mesh
nav: Nozzle (file mesh)
section: Test cases
order: 56
group: Shocks and Riemann problems
thumb: img/covers/cd-nozzle.webp cover
summary: A planar nozzle on triangles: the start-up, a normal shock held in the diverging part, quasi-1D theory, characteristics and a mesh study.
---

> **Run it** (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)):
>
> * `build\release\fenice.exe --case cd_nozzle` (first order)
> * `build\release\fenice.exe --case cd_nozzle --set reconstruction=muscl --set time_scheme=ssprk2`

A reservoir drives an inviscid gas through a planar converging-diverging nozzle. The throat chokes, the flow turns supersonic
in the diverging part, and the outlet pressure puts a normal shock at $x_s \approx 2.49$, where the flow returns to subsonic.
The case runs on a [file mesh]({{root}}modules/Unstructured.html) of triangles with the
[total-pressure inlet]({{root}}modules/Unstructured.html#running-a-case) and checks the steady solution against quasi-1D theory and the method of characteristics.

## Set-up

The upper half of the nozzle is meshed: $-2 \le x \le 4$, $0 \le y \le h(x)$, with

$$h(x) = 0.5 + \begin{cases} 0.35\,\bigl(1-\cos(\pi x/2)\bigr), & x < 0 \\ 0.30\,\bigl(1-\cos(\pi x/4)\bigr), & x \ge 0 \end{cases}$$

The throat has half-height 0.5 at $x = 0$, the inlet 1.2 and the outlet 1.1. The mesh `cases/cd_nozzle/cd_nozzle.msh`
(2132 triangles, from `cd_nozzle.geo` in the same folder) has four boundaries:
`INLET` is a total-pressure inlet with $p_0 = 1.2$ and $T_0 = 1$, `OUTLET` holds $p = 1/1.4$, and `WALL` and the symmetry line
`AXIS` are slip walls. The gas starts uniform with $\rho = 1$, $u = 0.27$, $p = 1$ ($\gamma = 1.4$).

**Quasi-1D reference.** The throat is sonic, so $A/A^*$ gives the Mach number on each side. The shock sits where the
total-pressure loss across it lets the subsonic flow behind it reach the outlet pressure. That gives
$x_s = 2.4918$, a pre-shock Mach number of 2.09, total-pressure recovery 0.6774 (a loss of 32.26 %) and a half-channel mass flow of 0.41084.

Quasi-1D theory is a model, not the exact solution of this flow. It takes the state uniform across each section, the sonic line straight across the throat and the shock a flat front at one position. In the 2-D flow the Mach number at the wall differs from the axis value by about 0.1 in the diverging part, the sonic line is curved, so the throat passes slightly less mass than the 1-D value, and the shock is curved. So the 2-D solution does not converge to the quasi-1D numbers under mesh refinement: what is left at the finest meshes is the difference between the two models, not a discretisation error. For the supersonic core the [method of characteristics](#method-of-characteristics) gives the 2-D reference.

## Start-up

From the uniform start the gas accelerates through the throat, the throat chokes, and a starting shock is swept into the diverging part until
it settles near the quasi-1D position. The animation shows the second-order run (MUSCL, SSP-RK2) from $t = 0$ to 26 on a finer mesh (33 013 triangles, the size field of the supplied one times 0.25),
reflected about the axis; the dashed mark is $x_s$.

<img src="{{root}}img/cd_nozzle_startup.webp" alt="Mach number and pressure in the nozzle during start-up: a starting shock moves into the diverging part and stops near the quasi-1D position">

## Steady state against quasi-1D theory

The figure averages Mach number and pressure over vertical sections of the finest mesh of the [mesh study](#mesh-study) (33 013 triangles) at $t = 60$, weighted by
the cut length. Upstream of the shock both orders follow the isentropic profile. First order puts the shock midpoint at $x = 2.50$
and MUSCL at $x = 2.51$ (2.43 and 2.50 on the supplied mesh); the section total pressure at the inlet is within 0.07 % of $p_0$.

<img src="{{root}}img/cd_nozzle_quasi1d.svg" alt="Section-mean Mach number and pressure of the first-order and MUSCL runs against quasi-1D theory">

The 2-D solution has what quasi-1D cannot: the Mach number varies across each section, and the shock is slightly curved. The figure shows it on the finer
mesh of the animation, at $t = 40$. Every triangle has its own colour: the streaks behind the shock are the small differences between the triangles the shock crosses, carried downstream.

<img src="{{root}}img/cd_nozzle_contours.svg" alt="Mach number and pressure of the MUSCL run in the nozzle on 33 013 triangles at t = 40">

## Mesh study

Six meshes scale the size field of `cd_nozzle.geo` by 1.333, 1, 0.75, 0.5625, 0.375 and 0.25 (1225 to 33 013 triangles). Statistics are
taken over $t = 40$ to 60:

| | First order | MUSCL + SSP-RK2 | Quasi-1D |
|---|---|---|---|
| Shock midpoint $x_s$ | 2.410 → 2.502 | 2.489 → 2.514 | 2.492 |
| Shock width $\Delta x_{10-90}$ | 0.178 → 0.107 | 0.144 → 0.097 | 0 |
| Throat mass flow | 0.4039 → 0.4086 | 0.4096 to 0.4097 | 0.41084 |
| Total-pressure loss | 32.52 → 32.34 % | 32.22 to 32.28 % | 32.26 % |
| Shock position, standard deviation | below 6e-6 | below 6e-4 | |

First order converges towards the MUSCL values. MUSCL itself changes little with the mesh, and the remaining gaps to the quasi-1D column are the model's,
not the discretisation's: the mass flow is 0.3 % below the 1-D value on every mesh, because the 2-D sonic line is curved, and the shock midpoint moves
to 0.02 downstream of the quasi-1D position as the 2-D shock is resolved. The width levels off at 0.1 because the shock is curved, not because it is smeared: on the finest mesh it runs from $x = 2.46$
near the wall to 2.55 on the axis, and a vertical section averages over that. With MUSCL the shock position has a standard deviation below 6e-4; the pressure fluctuation behind the shock grows
from 0.05 to 0.12 % up to 6580 triangles and stays there on the two finer meshes. On triangles split from quadrangles, with diagonals running across the shock, MC lets the shock wander (standard deviation 0.042); the
[limiter table]({{root}}modules/Unstructured.html#second-order-reconstruction) gives the limiters that hold it still.

<img src="{{root}}img/cd_nozzle_convergence.svg" alt="Shock position, shock width, mass flow, total-pressure loss, end flow mismatch and downstream pressure fluctuation on six meshes">

## Method of characteristics

Between the throat and the shock the flow is homentropic and irrotational, so the method of characteristics gives the whole
2-D field there (`fenice.moc`; second order, checked on source flow in a wedge by `cases/validation/check_analysis.py`).
The march starts on Sauer's transonic solution at $x = 0.25$, built with the 5.40 radius of curvature of the diverging wall
at the throat, 81 points from the axis to the wall, and ends at $x_s$.

<img src="{{root}}img/cd_nozzle_moc.svg" alt="Mach number on the axis and at the wall from the method of characteristics, quasi-1D theory and the 2-D cells next to the axis and the wall; L1 difference between the 2-D runs and the characteristics on six meshes">

<img src="{{root}}img/cd_nozzle_moc_field.svg" alt="Mach field of the finest MUSCL run with its iso-Mach lines and those of the characteristics, and the characteristic net over the supersonic core">

The upper panel draws the iso-Mach lines of the finest MUSCL run (solid) over its Mach field and those of the characteristics
(dashed); the lower one draws the net of a coarse march from 9 points: each C+ characteristic leaves the axis, reflects at the wall
as a C- one and returns. The colour scale is centred on the sonic line, $M = 1$.

The Mach number at the wall is about 0.1 above the axis value, on either side of the quasi-1D curve, and the 2-D cells
next to the axis and the wall follow the characteristics. Over the cells from $x = 0.4$ to 0.3 before the shock, MUSCL
differs from the characteristics by 4.3e-3 to 4.7e-3 (L1) on all six meshes, on average 3.3e-3 to 3.8e-3 above them; first order's
difference falls to the same L1 level (7.9e-3 to 4.3e-3) and its mean turns from below to above them, towards MUSCL's. The MUSCL offset is the start line's:
Sauer's solution is first order in the throat's height over its radius and has no input for the converging wall, which is
4.7 times more curved (radius 1.16). Its line carries a mass flow of 0.41054, 0.22 % more than the 2-D throat's 0.4096, and a larger mass flow
through the same area lowers the supersonic Mach number by about 0.25 % at $M = 1.5$, the offset measured. The march itself
keeps the start line's mass flow to 1e-5. The bend in the wall curve near $x = 1.15$ is a wave from the start line's wall end, whose flow angle
is 4.4e-3 rad below the wall's, reflected at the axis.

The figures come from `cd_nozzle_convergence.py --docs` in `cases/validation/unstructured/` (the mesh study and the comparison with quasi-1D theory), `cd_nozzle_moc.py --docs` (the characteristics, from the mesh-study runs) and `cd_nozzle_animation.py --docs`
(the start-up and the contours; it needs `fine.msh`, see the script). `cd_nozzle.py --check` tests choking, shock position and conservation on the supplied mesh.

## Default parameters

{{defaults:cd_nozzle}}
