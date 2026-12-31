---
title: The k-omega SST model
nav: k-omega SST
section: Turbulence modelling
order: 10
---

> **In short.** `turbulence_model = "sst"` computes the mean flow and models all of the turbulence with an eddy viscosity, in 2-D and 3-D, on uniform and adaptive
> meshes, with a wall law at `no_slip` sides, at bodies and at a road that moves under them.

## The equations

`turbulence_model = "sst"` solves for the mean flow, steady or unsteady, with the shear-stress transport model of Menter (1994). The production
comes from the vorticity $\Omega$ and is limited to 20 times the destruction of $k$:

$$\partial_t(\rho k)+\nabla\cdot(\rho\mathbf u k)=\min(\mu_t\Omega^2,\,20\,\beta^*\rho k\omega)-\beta^*\rho k\omega
 +\nabla\cdot[(\mu+\sigma_k\mu_t)\nabla k]$$

$$\partial_t(\rho\omega)+\nabla\cdot(\rho\mathbf u\omega)=\gamma\rho\Omega^2-\beta\rho\omega^2
 +\nabla\cdot[(\mu+\sigma_\omega\mu_t)\nabla\omega]+2(1-F_1)\frac{\rho\sigma_{\omega2}}{\omega}\nabla k\cdot\nabla\omega,\qquad
 \mu_t=\frac{\rho a_1 k}{\max(a_1\omega,\,\Omega F_2)}$$

$F_1$ blends the constants of the wall layer and of the outer flow and $F_2$ limits the shear stress in the layer; both use the distance to the
nearest `no_slip` side, road or body (without one it is infinite and both are zero). The eddy viscosity adds to `mu` in the stresses and, over a turbulent Prandtl
number of 0.9, to the conductivity. The term $\frac23\rho k$ of the stress is left out.

## Discretisation

$k$ and $\omega$ are carried by the mass flux of the Riemann solver, so a uniform $k$ stays uniform, with the limiter of the run
(Van Leer with `weno5`; the upwind value at first order) on the value per unit mass. Diffusion takes the mean diffusivity of the two cells. They follow the
stages of the time scheme, with the destruction implicit in each cell: that term is first order in time, and a steady state does not depend on the
time step. $k$ is kept from falling below zero and $\omega$ from giving more than $10^5$ times the molecular viscosity.

## Walls

At a `no_slip` side the shear is the one of the [equilibrium wall law]({{root}}turbulence/les.html#equilibrium-wall-model) read in the third cell, $2.5$ cells from
the wall, without heat flux. The flow slides along the wall: gradients and reconstructed
velocities beside it follow the first two cells, not a velocity that falls to zero at the wall. In the two cells
below the sample

$$\omega^2=\Bigl(\frac{6\nu}{0.075\,y^2}\Bigr)^2+\Bigl(\frac{u_*}{0.3\cdot0.41\,y}\Bigr)^2,\qquad u_*=\max\bigl(u_\tau,\ \tfrac12\,0.09^{1/4}\sqrt k\bigr),$$

and $k$ is free, with no flux through the wall. An attached layer has $u_*=u_\tau$. Where the friction vanishes under a turbulent flow, at a separation point or behind a
blunt body, the second velocity, half of the one $k$ has in a layer in equilibrium, keeps the eddy viscosity bounded. In a channel at a friction Reynolds number of 3000 the skin friction is within 3 % of the
resolved solution of the same model for a sample at $y^+=30$, 100 and 300.

## A moving road

A y side of type `moving_wall` with `v_in = 0` is a road that moves at `u_in`. It has the same wall law with the velocity relative to the road, so a stream that moves with
the road feels no friction; the shear does work on the gas, the force times the speed of the road. The leaves over it are not kept at the finest level.
The law reads the third cell of the leaf's own size; where the mesh has finer leaves there it reads the mean of the ones nearest to the road, and where it has a coarser
leaf, that one. With a logarithmic profile over leaves of four sizes the friction velocity of every leaf is the profile's within 1 %.
A body may stand on the road (a car on tyres with flat contact patches; see [the wall]({{root}}ibm/wall.html#a-body-that-stands-on-the-road)). Beside it the road's faces carry
the shear of the law on the part the body leaves open, and the cells below both samples, that of the road and that of the body, take the larger of the two values of $\omega$.

## Bodies

An [immersed body]({{root}}ibm/wall.html) is treated the same way, in 2-D and in 3-D (a sphere, a section extruded along z, a surface from a file).
Each cut cell reads the wall law in the fluid cell
about $2.5$ cells out along its normal and puts that shear on its piece of wall, without heat flux, and the flow slides along the wall.
The leaves closer than two cells take $\omega$ from the formula above with their own $k$ and the friction velocity of the nearest cut cell. $k$ and $\omega$ do not
cross the wall, and their change in the small cells is redistributed like the flow's (with the mass where a neighbourhood exchanges its states), so the totals of $\rho k$ and $\rho\omega$ are conserved. A wall along the
grid lines has the same friction as a `no_slip` side. A wall at an angle to the grid needs a finer mesh: on a flat plate at a Reynolds number of 5 million per unit length,
0.97 behind the nose, the friction is 3 % above the reference along the grid and 6 % and 12 % (the two sides) below it at 15 degrees with 25 cells across the layer, and 1 % above, 1 % and 6 % below with 50.

## Cells across the layer

The wall law holds in the inner part of a boundary layer. Where the layer is thinner than some 15 cells the sample lies in its outer part
and the friction comes out too high; a layer of only a few cells also spreads too fast, and the error is carried downstream. On the plate along the grid the friction 0.97 behind the nose is
10 % too high with 13 cells across the layer and 3 % with 25. Near the nose of a wing the layer is always thin: a NACA 0012 at zero incidence, a chord Reynolds number of 6 million and Mach 0.15 has
$C_d = 0.0089$ with 2048 cells along the chord (0.0090 with 1024) against 0.0081 of body-fitted solutions with the same model, 10 % too much; most of
the difference is friction ahead of mid-chord. At incidence the mesh itself adds drag: without viscosity, at 10 degrees and with 512 cells along the chord, the airfoil has a drag coefficient of 0.0010 instead of zero.

## Moving bodies (2-D)

The wall law reads the velocity relative to the wall. When the wall moves, $\rho k$ and $\rho\omega$ go with the mass: the gas its motion
carries out of a covered cell or into an uncovered one takes the $k$ and $\omega$ of the cell it comes from, so a uniform $k$ stays uniform and the totals are
conserved. The distances to the body follow it after every step of the finest level there, and once per time step on the coarser leaves.

## Adaptive meshes

$k$ and $\omega$ pass the level jumps like the flow: their fluxes at a coarse-fine face are replaced by the finer level's sums, a new
leaf takes the $k$ and $\omega$ of its parent, and joined leaves their mass-weighted mean, so the totals of $\rho k$ and $\rho\omega$ are conserved and a
uniform $k$ stays uniform. The finer levels read a coarse leaf's $k$ and $\omega$ at the start of its step: first order in time at the jumps. The six finest cells beside every
`no_slip` side stay at the finest level, whatever the indicator says, so the wall model always reads cells of one size. In the channel above, a core one level coarser changes
the friction by 0.05 %.

## Free stream

`turbulence_intensity` and `turbulence_viscosity_ratio` give $k$ and $\omega$ at the inlets and at the start, from the speed of
(`u_in`, `v_in`) and `rho_in`. Nothing sustains them, so they decay on the way to a body. Outlets, `wall` and `transmissive` sides have no gradient.

## Output

Snapshots hold `TurbulentKineticEnergy`, `SpecificDissipationRate`, `EddyViscosityRatio` and, beside the walls and the body, `WallShear`,
`FrictionVelocity`, `MatchingYPlus` and `SkinFrictionCoefficient`. A checkpoint holds $\rho k$ and $\rho\omega$ (`turbulence`); a hot start from a run without
them begins with the free stream's.

---

*Declarations: [`fv/Physics.hpp`]({{root}}api/Physics.html).*
