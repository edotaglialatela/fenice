---
title: Physics - viscous fluxes, gradients, body forces
nav: Physics
section: Methods
order: 40
---

> **In short.** The physics beyond the Euler equations: viscous and heat fluxes (`use_viscous`, with `mu`, `reynolds` and `pr`), body forces
> (`use_bodyforce`). An immersed body in the flow (`use_ibm`) is described in the [immersed boundary section]({{root}}ibm/wall.html).

## Cell-centre gradients

`compute_gradients` evaluates central differences on the BC-aware padded state:

$$\left.\frac{\partial\phi}{\partial x}\right|_i = \frac{\phi_{i+1} - \phi_{i-1}}{2\Delta x}$$

(`compute_gradients_3d` adds $\partial/\partial z$ on 3-D meshes).

On a uniform orthogonal grid this is identical to both the Green-Gauss face average and
the least-squares reconstruction. Near walls the stencil uses the
[diffusive ghost cells]({{root}}modules/Boundaries.html), so wall velocities enter the
gradients correctly.

## Navier-Stokes viscous residual

For a Newtonian fluid under Stokes' hypothesis the viscous stress tensor is

$$\tau_{xx} = \mu\Bigl(\tfrac43\frac{\partial u}{\partial x} - \tfrac23\frac{\partial v}{\partial y}\Bigr), \quad
  \tau_{yy} = \mu\Bigl(\tfrac43\frac{\partial v}{\partial y} - \tfrac23\frac{\partial u}{\partial x}\Bigr), \quad
  \tau_{xy} = \mu\Bigl(\frac{\partial u}{\partial y} + \frac{\partial v}{\partial x}\Bigr)$$

In 3-D (`viscous_residual_3d`) the full tensor is used,

$$\tau_{ij} = \mu\Bigl(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i}
  - \tfrac23\,\delta_{ij}\,\nabla\cdot\mathbf u\Bigr)$$

which reduces to the expressions above when $w = 0$ and nothing varies along z.

The Fourier heat flux uses the conductivity $k = \mu\gamma/[\Pr(\gamma-1)]$:

$$\mathbf q = -k\,\nabla T, \qquad T = p/\rho$$

The residual is the divergence of the viscous flux, assembled face by face:
$[0,\ \tau_{xx},\ \tau_{xy},\ u\tau_{xx} + v\tau_{xy} + w\tau_{xz} - q_x,\ \tau_{xz}]$ on
x-faces and the analogues on y- and z-faces, scaled by the face area and divided by the
cell volume.

**Stencils.**

* *Normal derivatives* use a compact 2-point difference across the face,
  $(\phi_{i+1} - \phi_i)/\Delta x$. This gives a proper 3-point Laplacian, which damps the
  velocity checkerboard mode.
* *Cross derivatives*, such as $\partial^2u/\partial x\partial y$, use the face average
  of the cell-centre gradients.
* *On a physical boundary face* with `boundary_order = 2`, the cross derivatives are the tangential difference of the
  face values (ghost and cell average) instead of the face average of the cell values, which is $O(h)$ away from the wall
  (`set_second_order_boundary`).
* *At walls*, the ghost velocities and temperatures come from the padded state. The
  wall shear is therefore correct for no-slip walls, and the adiabatic ghost
  temperature gives zero wall heat flux.
* *Across an MPI interface*, the neighbour's gradients are rebuilt from the halo
  (`CrossGhosts`), so the stencil matches the serial run.
* *At a periodic boundary*, the cross derivatives use the opposite edge cell. The
  stencil is then the same as in the interior, and a periodic domain is exactly
  translation-invariant (checked bit for bit in 2-D and 3-D).

**Time-step limit.** The von Neumann condition of the heat equation gives

$$\Delta t_{\rm visc} = \frac14\,\frac{\min(\Delta x, \Delta y)^2}{\max(\nu, \alpha_{\rm th})}\ \ \text{(2-D)}, \qquad
  \Delta t_{\rm visc} = \frac{1}{2\max(\nu, \alpha_{\rm th})\sum_d \Delta x_d^{-2}}\ \ \text{(3-D)}$$

with $\nu = \mu/\rho_{\min}$ and $\alpha_{\rm th} = k/(\rho_{\min} c_p)$. On square/cubic cells
these are $h^2/4\nu$ and $h^2/6\nu$, the forward-Euler limits of the 2-D and 3-D heat
equation. The limit enters the CFL estimate as an equivalent speed
$S_{\rm visc} = \mathrm{CFL}\,h/\Delta t_{\rm visc}$, with the same length $h$ as the
convective step (see [How Fenice works]({{root}}modules/overview.html#one-time-step)).

## Compressible LES

Set `use_viscous = true` and `use_les = true` in `[physics]` for the compressible
Smagorinsky model. It applies to a uniform 3-D ideal gas without immersed bodies.
The molecular `mu` can be zero. There is no wall damping or explicit filtering.

The cell volume sets the filter width $\Delta=(\Delta x\Delta y\Delta z)^{1/3}$.
At each stage the viscous sweep uses its existing velocity and temperature derivatives
and averages the two remaining tangential derivatives at each face. With Favre velocity
$\tilde{\mathbf u}$, strain $S=(\nabla\tilde{\mathbf u}+\nabla\tilde{\mathbf u}^\top)/2$
and $|S|=\sqrt{2S:S}$, the dynamic eddy viscosity and subgrid stress are

$$\mu_t = \bar\rho(0.18\Delta)^2 |S|,\qquad
\tau_{\rm sgs} = -2\mu_t\left(S-\tfrac13\mathrm{tr}(S)I\right)
 + \tfrac{0.09}{3}\bar\rho\Delta^2 |S|^2 I.$$

Here $\bar\rho$ is the arithmetic face density. On a face normal to axis $j$, the added
diffusive momentum flux is $-\tau_{{\rm sgs},ij}$. The added energy flux is

$$\frac{\gamma\mu_t}{0.71(\gamma-1)}\partial_j(p/\rho)
 -\tfrac12\sum_i \tilde u_i\tau_{{\rm sgs},ij}.$$

This uses the Knight approximation for turbulent diffusion and neglects subgrid viscous
diffusion, following Taglialatela, De Stefano and Schmidmayer, *Towards Large Eddy Simulations
of Multiphase Compressible Flows*, Eqs. (2)-(3), and Pino Martin, Piomelli and Candler,
*Subgrid-scale models for compressible large-eddy simulations*, Eqs. (6), (16), (23) and (37).
Each cell's CFL estimate uses its largest face eddy viscosity in both the momentum and
heat diffusivities, together with molecular transport.

### Periodic decay cases

Both cases run on a $32^3$ grid and write kinetic and total energy to the monitor file.
Use separate output directories for comparisons at equal physical time.

```powershell
build\release\fenice.exe --case "LES Taylor-Green Vortex 3D"
build\release\fenice.exe --case "LES Compressible HIT"
build\release\fenice.exe --case "LES Compressible HIT" --set use_les=false --set output_root=results/unmodelled
```

* **Taylor-Green** uses the [3-D vortex]({{root}}cases/taylor-green-3d.html) at
  $\mathrm{Re}=1600$ and $\mathrm{Ma}=0.1$. Compare resolved kinetic energy through transition.
* **[Compressible HIT]({{root}}cases/compressible-hit.html)** starts at $M_t=0.6$ and $\mathrm{Re}_\lambda=100$.
  The `compressible_hit` profile is the Fourier synthesis of Saad et al. (AIAA Journal, 2017) with a fixed seed: 8000
  modes on log-spaced shells from $k=1$ to 32, $E(k)\propto k^4\exp[-2(k/4)^2]$, each wave vector moved to the nearest
  integer one so that the field is periodic. Each cell holds the average of the field over it, so every grid starts from
  the same field. The initial pressure is 101320 Pa,
  temperature 1200 K and $C_p=1173$ J/(kg K). The run covers four turnover times
  $\lambda_0/u_{\rm rms,0}$ with $\lambda_0=0.5$. It uses MUSCL with Superbee and
  SSP-RK2 at CFL 0.35. Run `python cases/validation/benchmarks/compressible_hit.py`
  for a $128^3$ comparison with and without LES from the same initial field.
  The reference is the filtered $512^3$ DNS digitized from Figure 3 of the DLES study.
  Its initial velocity field is a different realization. The script compares normalized
  mean square velocity, enstrophy, temperature variance and mean square dilatation at
  equal times. It uses periodic central differences for vorticity and dilatation.

## Body forces

`ConstantBodyForce` adds a uniform acceleration $\mathbf g = (g_x, g_y, g_z)$ (gravity or an
imposed pressure gradient; $g_z$ acts only on 3-D meshes):

$$\mathbf S = \bigl[0,\ \rho g_x,\ \rho g_y,\ \rho\,\mathbf u\cdot\mathbf g,\ \rho g_z\bigr]^\top$$

The energy component is the power delivered by the force, $\mathbf u\cdot\rho\mathbf g$.

## Immersed boundary

A body in the flow (`use_ibm`) has its own section: [the wall]({{root}}ibm/wall.html) (cut cells, wall terms, small cells, loads) and
[moving bodies and fluid-structure coupling]({{root}}ibm/moving-bodies.html).

---

*Declarations: [`fv/Physics.hpp`]({{root}}api/Physics.html).*
