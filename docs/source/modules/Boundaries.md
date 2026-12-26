---
title: Boundary conditions - ghost cells
nav: Boundary conditions
section: Methods
order: 20
---

> **In short.** Each side of the domain has its own boundary condition: `bc_xmin`, `bc_xmax`, `bc_ymin`, `bc_ymax` and, in 3-D,
> `bc_zmin`, `bc_zmax`. The table [below](#boundary-condition-types) lists the types. Use `wall` or `no_slip` for solid walls,
> `vel_inlet` or `massflow_inlet` to feed a flow in, `outlet`, `transmissive` or `nonreflecting` where it leaves, and
> `periodic` (always in pairs) for a repeated box. `boundary_order` (default 2) controls whether the faces at the boundary
> are second order.

Every boundary condition is applied through a **ghost cell**. For each
boundary face, a fictitious exterior state $\mathbf{U}_g$ is chosen so that the
Riemann problem between the interior state $\mathbf{U}_i$ and $\mathbf{U}_g$
produces the desired physical flux. `BoundaryManager` keeps two consistent
representations:

* **Convective ghosts.** `apply_boundary_conditions` fills the face arrays
  $\mathbf{U}_L$, $\mathbf{U}_R$ fed to the Riemann solver. On a boundary face one
  side is the interior cell and the other side is the ghost.
* **Diffusive ghosts.** The gradients and the viscous flux use the state padded to
  $(n_y+2)\times(n_x+2)$, or $(n_z+2)\times(n_y+2)\times(n_x+2)$ in 3-D, so they see the same
  wall values as the convective solver. The padded array is not built: `get_padded_frame` returns
  only its ghost entries (the ring in 2-D, the six outer layers in 3-D) and the
  viscous sweep reads the interior from the cell field.

<details markdown="1">
<summary>Boundary order 2: measured effect</summary>

With `boundary_order = 2` (the default with a reconstruction) the physical sides also get **ghost layers**: `fill_ghost_slab` builds, in the layout of `Halos`
(`Schemes`), the ghost state of the interior cell $l$ cells from the boundary (layer $l$), two layers deep for MUSCL and
three for WENO5-Z, and the boundary faces are reconstructed through them. Periodic and
non-reflecting sides keep their treatment. For the viscous terms, `fix_frame_corners`
rebuilds the corner (2-D) and edge (3-D) entries of the padded state as the boundary ghost of the neighbouring ghost entry, so the tangential differences on a
boundary face see the wrapped or mirrored value; and the moving-wall ghost keeps the interior internal
energy. The adaptive mesh does the same (MUSCL and WENO5-Z, viscous terms included): a leaf on a side takes its first ghost layer from its own state and the second from the leaf or virtual cell behind it. Measured in [manufactured solutions]({{root}}cases/manufactured-solution.html).

</details>

A 2-D mesh has four sides: `bc_xmin` (left, $x = 0$), `bc_xmax` (right), `bc_ymin` (bottom) and `bc_ymax` (top). A 3-D mesh adds **front**
($z = 0$, `bc_zmin`) and **back** ($z = L_z$, `bc_zmax`), which default to periodic.

## Boundary-condition types

For a face with outward normal $\hat n$:

| Type | Ghost state |
|---|---|
| `wall`: inviscid slip wall | normal velocity reflected, tangential kept: $\mathbf{u}_g = \mathbf{u}_i - 2(\mathbf{u}_i\cdot\hat n)\,\hat n$ |
| `no_slip`: viscous wall | $\mathbf{u}_g = -\mathbf{u}_i$, so the face-average velocity is zero |
| `moving_wall`: moving viscous wall | $\mathbf{u}_g = 2\mathbf{u}_w - \mathbf{u}_i$ with $\mathbf{u}_w = (u_{\rm in}, v_{\rm in}, 0)$ |
| `vel_inlet`: velocity inlet | $\mathbf{u}_g = 2\mathbf{u}_{\rm in} - \mathbf{u}_i$ with $\mathbf{u}_{\rm in} = (u_{\rm in}, v_{\rm in}, 0)$; $\rho_g = 2\rho_{\rm in} - \rho_i$, at least $\rho_{\rm in}/2$; $p$ from the interior |
| `massflow_inlet`: mass-flow inlet | target velocity $u_t = \rho_{\rm in}u_{\rm in}/\langle\rho\rangle$, with $\langle\rho\rangle$ the inlet-averaged interior density; $u_g = 2u_t - u_i$ |
| `outlet`: pressure outlet | $p_g = p_{\rm out}$; outflow velocity kept, backflow ($V_n < 0$) clamped to zero |
| `transmissive`: zero gradient | $\mathbf{U}_g = \mathbf{U}_i$ (far field / outflow) |
| `nonreflecting`: characteristic outlet | only the incoming acoustic characteristic differs from the cell (see below) |
| `periodic` | ghost taken from the cell on the opposite boundary; MUSCL and the viscous cross-derivatives also wrap around, so a periodic seam is identical to an interior face |

All velocity-based ghosts are built in primitive variables and converted back
with the EOS. The padded array applies the matching momentum rules: no-slip
negates both momenta, a slip wall negates only the normal momentum, and a moving
wall sets the tangential momentum to $2\rho u_w - \rho u$. The energy is left
unchanged, which makes the walls adiabatic. In 3-D the same rules act on all three
momenta: the wall-normal one is negated and the tangential ones follow the BC.

The prescribed inlet and wall velocities have no z-component, so on the front and back
sides `vel_inlet`, `massflow_inlet` and `moving_wall` act as walls with tangential motion (`vel_inlet` also holds the density
at `rho_in`, so it is not adiabatic). Feed 3-D inflows through the x or y sides. A `vel_inlet` whose velocity points out of the domain
holds the density of the leaving gas at `rho_in` as well: use an outlet there.

Under MPI the mass-flow average $\langle\rho\rangle$ is reduced over every rank
sharing the inlet, so the inlet behaves exactly as in a serial run.

{{widget:ghostCells}}

## Non-reflecting outlet

`transmissive` passes plane waves at normal incidence almost perfectly with the plain `HLLC`
flux: with $\mathbf{U}_g = \mathbf{U}_i$ the Riemann solver lets no wave enter. But
nothing fixes the pressure level, so in subsonic flow it drifts, and oblique waves and
vortices crossing the boundary reflect. `nonreflecting` is a characteristic outlet in the
LODI / NSCBC framework (Rudy & Strikwerda 1980; Poinsot & Lele 1992; Lodato, Domingo &
Vervisch 2008). With $u_{\rm out}$ the outward normal velocity and $M = u_{\rm out}/c$, the
ghost differs from the cell only in the incoming acoustic characteristic
$w_1 = p - \rho c\,u_{\rm out}$; the outgoing acoustic, entropy and vorticity waves are
extrapolated. Its amplitude is

$$\mathcal{L}_1 = K\,(p - p_{\rm out}) - (1-\beta)\,\mathcal{T}_1, \qquad K = \sigma\,c\,(1-M^2)/L,$$

applied across the boundary face as the jump $\delta w_1 = -h\,\mathcal{L}_1/(c - u_{\rm out})$
($h$ the cell size, $L$ the domain length normal to the side):

* the **relaxation** $K\,(p - p_{\rm out})$ is a weak incoming wave that keeps the mean
  pressure at $p_{\rm out}$ (`nrbc_sigma`, default 0.28, Rudy & Strikwerda's optimum;
  0 gives no anchoring);
* the **transverse terms**
  $\mathcal{T}_1 = \sum_t \big(v_t'\,\partial_t p + \rho c^2\,\partial_t v_t - \rho c\,v_t'\,\partial_t u_{\rm out}\big)$,
  differentiated along the boundary, let vortices and oblique waves leave with less
  reflection. A pattern that leaves is carried by the mean velocity of the side, which enters twice: $\beta$ is
  the Mach number out of the domain averaged over the side (Granet et al. 2010), and $v_t' = v_t - \bar v_t$ is measured from
  the mean velocity along the side. With local values the terms would vanish or change sign where a strong
  vortex stops the flow or turns it back. A number in `nrbc_beta` replaces the averaged Mach number; 1 switches the terms off.

The averages are sums over the cells beside the side in a fixed order, weighted with their faces, so that they are the same for every number
of MPI ranks. The flow may come back in through a part of the side, as it does when a strong vortex passes: no special treatment is
needed there.

With the [low-Mach correction]({{root}}modules/Schemes.html) of the Riemann solver, the faces of the cells beside the side take the flux
without it (`CellFluxEngine::plain_sides`). The correction leaves small velocity jumps undamped: between the cells beside the side and the
next ones, waves of about eight cells along the side would grow on the transverse terms, and part of the sound would be sent back.

At supersonic outflow nothing enters and the ghost is the cell. Measured on a pulse of pressure travelling normal to the side, a
round pulse that meets sides and corners at all angles, and a vortex carried out at Mach 0.3 with half the speed of the stream
(MUSCL, 32 cells per unit length): the largest difference in pressure from the same run in a box so large that nothing reaches its sides,
over the amplitude of the pulse or of the vortex's own pressure drop.

| Test | Riemann solver | `transmissive` | `nonreflecting` |
|---|---|---|---|
| plane wave, normal incidence | `HLLC` | 0.02 % | 0.9 % (the $p_{\rm out}$ relaxation) |
| | with the low-Mach correction | 68 % | 1.1 % |
| round wave, all angles and corners | `HLLC` | 0.5 % | 1.0 % |
| | with the low-Mach correction | 7 % | 4 % |
| vortex, after it has left | `HLLC` | 39 % | 4 % |
| | with the low-Mach correction | 35 % | 4 % |
| mean pressure, tube open at both ends | `HLLC` | drifts | relaxes to $p_{\rm out}$ |

With the low-Mach correction and a fluid at rest beside it, a `transmissive` side sends back most of a plane wave: take `nonreflecting` for
sound in slow flow.

`nonreflecting` is meant for **subsonic** outlets (the cylinder, the airfoil, acoustics). Keep
`transmissive` for sides that carry supersonic flow or are crossed by shocks: on the Mach 2
cylinder, whose bow shock leaves through the top and bottom sides, the relaxation towards
$p_{\rm out}$ (the free-stream pressure) pulls the post-shock pressure next to those sides down
by up to 20 % of $p_\infty$, and two non-reflecting sides meeting at a corner leave a local
pressure dip (corners get no special NSCBC treatment). The drag of the cylinder is unchanged.

The derivatives along the boundary are central differences, one-sided at the ends of a side and wrapped on periodic axes, also between
cells of two MPI ranks.

## Accuracy at the boundary

* **Corners of two walls** need no special rule: a manufactured solution with all four wall combinations (no-slip and slip on the four sides,
  `mms_boundary.py --kinds box`) reaches L2 order 1.9 to 2.7 and L-infinity order 1.4 to 2.9 with `boundary_order = 2` for MUSCL and
  WENO5-Z, Euler and Navier-Stokes. A lid that meets a wall has a velocity discontinuity at the corner, which no ghost rule restores.

### Open sides with a normal gradient

Manufactured solutions that satisfy what an open side prescribes, and whose other variables have a slope there, give these $L_2$ orders
(worst variable, $64^2$ to $128^2$ cells, `boundary_order = 2`, MUSCL / WENO5-Z; `mms_boundary.py --kinds outletgrad,exitgrad,inletgrad_v,inletgrad_p,inletgrad_rho`):

| Side | Euler | Navier-Stokes |
|---|---:|---:|
| supersonic exit (`transmissive`) | 1.51 / 1.50 | -0.31 / -0.15 |
| `outlet` | 0.94 / 0.60 | 0.06 / 0.04 |
| `vel_inlet`, slope of the velocity | 2.15 / 1.97 | 1.59 / 1.26 |
| `vel_inlet`, slope of the density too | 2.15 / 1.97 | 1.88 / 1.71 |
| `vel_inlet`, slope of the pressure too | 1.25 / 1.46 | 0.27 / 0.23 |

An order near zero is an error that does not shrink with the grid. The causes:

* **The viscous ghosts of an outlet copy the cell**, that is zero normal gradients of velocity and temperature. This is a
  model of the flow outside, not an approximation that a finer grid improves: keep a viscous outlet where the normal gradients are small.
* **A velocity inlet** prescribes velocity and density, for the convective and the viscous fluxes, and takes the pressure of the cell: a pressure
  slope at the inlet costs accuracy, most of all through the temperature gradient of the viscous fluxes.
* **The pressure outlet** puts `p_out` in the ghost, not on the face.

---

*Declarations: [`fv/Boundaries.hpp`]({{root}}api/Boundaries.html).*
