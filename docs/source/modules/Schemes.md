---
title: Schemes - Riemann solvers, TVD limiters, MUSCL, WENO
nav: Schemes
section: Methods
order: 30
---

> **In short.** The scheme decides how sharp and how robust the solution is. The Riemann solver (`riemann_solver`) computes the flux
> at each face; the reconstruction (`reconstruction`, default `none`) raises the order of the face states: `none` is first order, `muscl`
> is second order with a limiter (`muscl_limiter`), and `weno5` is the WENO5-Z scheme (it needs `time_scheme` SSP-RK3).
> The measurements [below](#measured-behaviour) show what each gains on smooth flow and what it costs. `shock_blend` (0.1 by default for file-mesh MUSCL, 0.2 otherwise) blends the flux toward the more dissipative HLL on any face whose pressure jump
> exceeds that fraction of the lower pressure.

## Riemann solvers

At each interface the solver receives the left and right conservative states
$\mathbf{U}_L$, $\mathbf{U}_R$ and returns the numerical flux $\mathbf{F}^*$
that approximates the exact solution of the Riemann problem. With the unit
normal $\hat{\mathbf n} = (n_x, n_y, n_z)$ and $V_n = \mathbf u\cdot\hat n$, the normal Euler flux is

$$\mathbf{F}\cdot\hat n = \bigl[\rho V_n,\ \rho u V_n + p n_x,\ \rho v V_n + p n_y,\ V_n(\rho E + p),\ \rho w V_n + p n_z\bigr]^\top$$

On a Cartesian mesh every face is normal to one axis, so the solvers take the axis
(`face_flux(UL, UR, axis, smax)`, axis 0/1/2 = x/y/z) and use the momentum slot
`kMom[axis]` as the normal one; the other two momenta are tangential and are simply advected.

`RiemannSolver` is stateless and evaluates every face in one OpenMP-parallel loop. It
also returns the largest wave speed $\max_f \max(|S_L|, |S_R|)$, which sets the CFL time step.

### HLLC (Toro, Spruce & Speares 1994)

HLLC estimates three waves: the left acoustic wave $S_L$, the contact $S_M$ and the
right acoustic wave $S_R$. It then builds intermediate "starred" states on each side
of the contact. The Einfeldt wave-speed bounds are

$$S_L = \min(V_{n,L} - c_L,\ V_{n,R} - c_R), \qquad S_R = \max(V_{n,L} + c_L,\ V_{n,R} + c_R)$$

and the contact speed (Toro 2009, eq. 10.37) is

$$S_M = \frac{p_L - p_R + \rho_R V_{n,R}(S_R - V_{n,R}) - \rho_L V_{n,L}(S_L - V_{n,L})}
            {\rho_R(S_R - V_{n,R}) - \rho_L(S_L - V_{n,L})}$$

The flux is selected by wave ordering:

- if $S_L \geq 0$: $\mathbf{F}^* = \mathbf{F}_L$
- if $S_L < 0 \leq S_M$: $\mathbf{F}^* = \mathbf{F}_L + S_L(\mathbf{U}^*_L - \mathbf{U}_L)$
- if $S_M < 0 \leq S_R$: $\mathbf{F}^* = \mathbf{F}_R + S_R(\mathbf{U}^*_R - \mathbf{U}_R)$
- if $S_R < 0$: $\mathbf{F}^* = \mathbf{F}_R$

The scheme resolves isolated shocks, contacts and rarefactions exactly, and
preserves positivity of density and pressure. Near-zero denominators are guarded
with a sign-preserving floor of $10^{-14}$.

{{widget:solveRiemann}}

### Low-Mach HLLC (Thornber et al. 2008)

Standard HLLC adds $O(1)$ dissipation to the velocity jump across each face. At low
Mach number this is far larger than the physical $O(\mathrm{Ma}^2)$ pressure
fluctuation, which causes odd-even decoupling and excessive diffusion. Thornber's fix
scales the velocity jump by the local Mach number:

$$z = \operatorname{clip}\bigl(\max(\mathrm{Ma}_L, \mathrm{Ma}_R),\ 10^{-4},\ 1\bigr), \qquad
  u_L^* = \bar u + z\,\delta u, \quad u_R^* = \bar u - z\,\delta u$$

with $\bar u = \tfrac12(u_L+u_R)$ and $\delta u = \tfrac12(u_L - u_R)$ (and the same for $v$ and $w$).
Standard HLLC is then applied to the modified states. Shock capturing is unaffected,
because $z = 1$ above Mach 1.

## TVD slope limiters

A limiter $\phi(a, b)$ constrains the reconstruction slope so that no new extrema
appear (the **Total Variation Diminishing** property). Its arguments are the upwind
difference $a = W_i - W_{i-1}$ and the downwind difference $b = W_{i+1} - W_i$:

| Limiter | $\phi(a,b)$ | Character |
|---|---|---|
| Minmod | $\tfrac12(\operatorname{sgn}a + \operatorname{sgn}b)\min(\lvert a\rvert, \lvert b\rvert)$ | most diffusive, unconditionally TVD |
| Van Leer | $\dfrac{2ab}{a+b}$ if $ab > 0$, else 0 | harmonic mean, smooth and symmetric (default) |
| Koren | $\operatorname{minmod}\bigl(2a, \tfrac{2a+b}{3}, 2b\bigr)$ | 3rd order in smooth regions |
| MC | $\operatorname{minmod}\bigl(2a, \tfrac{a+b}{2}, 2b\bigr)$ | centered slope clipped by the TVD bounds |
| Superbee | $\tfrac12(\operatorname{sgn}a+\operatorname{sgn}b)\min(2\min(\lvert a\rvert,\lvert b\rvert),\max(\lvert a\rvert,\lvert b\rvert))$ | compressive, can steepen smooth gradients |

All five return zero at extrema ($ab \le 0$) and stay inside the TVD region
$|\phi| \le 2\min(|a|, |b|)$.

A shock held still for a long time can tell the limiters apart. A planar normal shock that lies along a grid line picks up a
transverse velocity from roundoff with Van Leer (Mach 2, 64 x 16 cells: $\max|v|$ about $4\cdot10^{-5}$ of the inflow speed at
$t = 32$, then 0.25 to 2 % from $t = 40$), and Minmod keeps it at roundoff. A curved shock does not do this: the bow shock of a
cylinder at Mach 2 (200 x 300 cells, Van Leer, to $t = 40$) keeps its layer mirror symmetric to the last digit. For a long steady
run with a planar shock along the grid, take Minmod.

{{widget:limitersTVD}}

## MUSCL reconstruction

MUSCL upgrades the 1st-order Godunov scheme to **2nd-order spatial accuracy**. The
primitive variables are reconstructed linearly, with limiting, on each side of every
face before the Riemann problem is solved. At face $i+\tfrac12$:

$$W_{L,i+1/2} = W_i + \tfrac12\phi(a, b), \qquad W_{R,i+1/2} = W_{i+1} - \tfrac12\phi(a', b)$$

with $a = W_i - W_{i-1}$, $b = W_{i+1} - W_i$ and $a' = W_{i+2} - W_{i+1}$. The stencil
needs two cells on each side of a face (`kHaloDepth = 2`), the same depth as the MPI
halo exchange. Faces on a rank interface are therefore also reconstructed to 2nd
order, and so are periodic boundary faces, through wrap-around halos. The other
physical-boundary faces get ghost layers by default (`boundary_order = 2`: the mirror of the boundary condition) and are reconstructed too; with
`boundary_order = 1`, or with a first-order scheme, they keep their 1st-order ghost states ([measured]({{root}}cases/manufactured-solution.html)). In 3-D,
`reconstruct_3d` applies the same 1-D reconstruction along x, y and z; each direction
reads its own pair of halo slabs (`Halos::l/r`, `b/t`, `f/bk`).

Without limiting ($\phi = b$) the scheme is 2nd order but oscillatory near shocks.
With limiting it is TVD and drops locally to 1st order at extrema.

{{widget:MUSCL}}

## WENO-Z reconstruction

`reconstruction = weno5` replaces the limited linear reconstruction by a
weighted combination of candidate stencils whose weights fall to zero across a discontinuity. The primitive
variables are reconstructed component by component, as MUSCL does, and the rest of the face update (Riemann solver, shock blend,
time integration) is unchanged. The WENO-Z weights (Borges et al. 2008) are

$$\alpha_k = d_k\Bigl(1 + \frac{\tau}{\beta_k + \varepsilon}\Bigr), \qquad \omega_k = \frac{\alpha_k}{\sum_m \alpha_m}, \qquad
  W_{L,i+1/2} = \sum_k \omega_k\,p_k$$

with $d_k$ the weights that make the combination the linear upwind-biased scheme, $\beta_k$ the smoothness indicators of the
stencils, $p_k$ their face values and $\tau$ a global indicator of the stencil.

| | stencil | candidates | $d_k$ | $\tau$ |
|---|---|---|---|---|
| WENO5-Z | 5 cells $(i-2\ldots i+2)$ | 3 quadratic, 3 cells each | $\tfrac1{10}, \tfrac35, \tfrac3{10}$ | $\lvert\beta_0 - \beta_2\rvert$ |
| WENO3-Z (the four-cell fallback) | 3 cells $(i-1\ldots i+1)$ | 2 linear, 2 cells each | $\tfrac13, \tfrac23$ | $\lvert\beta_0 - \beta_1\rvert$ |

The second row is not a scheme of its own: where the six cells of a face are not all available (next to an immersed body, at a level
jump of the adaptive mesh) the face takes the WENO3-Z formula on its four central cells.

The right state of the face is the mirror image of the left one. $\varepsilon$ is relative to the data of the stencil,
$\varepsilon = \texttt{weno\_epsilon}\cdot\overline{c^2}$: a fixed absolute $\varepsilon$ lowers the order at smooth extrema
to about 2.5 whatever the units of the variable. The reconstruction is dimension by dimension on the cell averages, so the
formal order of a multi-dimensional run is limited by the quadrature and by the nonlinear flux evaluation at the faces to second order, whatever the
one-dimensional order; the higher order shows as a smaller error constant.

{{widget:wenoReconstruction}}

### Measured behaviour

* **Order of accuracy** (1-D entropy wave with exact cell-average data, one period, SSP-RK3, observed order between successive meshes, $16\to128$ cells):
  `weno5` converges at 5.0 (CFL 0.1; at CFL 0.5 the time error takes over and the order falls to 3).
* **2-D isentropic vortex** at $256^2$: density error $6.4\cdot10^{-5}$ with MUSCL (MC) and $2.1\cdot10^{-6}$ with `weno5`.
* **3-D Taylor-Green vortex** at $64^3$, Re 1600:
  peak dissipation $-10.8\,\%$ (MUSCL) and $-0.2\,\%$ (`weno5`) from the reference value 0.0127; at $32^3$ the two
  give $-13.3\,\%$ and $-8.8\,\%$, so a single peak value is a trend, not a convergence result.
* **Cost.** `weno5` takes about 3 to 5 times as long as MUSCL on one thread for the same run (it also uses a three-stage time scheme): 2.7 on this case,
  4.8 on the vortex at $256^2$ (table in [Performance]({{root}}guide/performance.html)).

### Limits

* `weno5` reads three cells on each side: on MPI ranks the strip halos are three cells deep, and the results are identical to the serial run bit
  for bit and independent of the thread count (a strip needs at least three cells).
* Faces on a non-periodic physical boundary are reconstructed through ghost layers with `boundary_order = 2` (the default; three layers for `weno5`); with 1 they keep the first-order ghost states, as with MUSCL.
* `weno5` does not run with SSP-RK2 (rejected when the case is read).
* With `flux_quadrature = midpoint`, `weno5` on the adaptive mesh uses its six cells only where they are fluid leaves of the face's level; the faces at and next to a level jump or the
  immersed body use the WENO3-Z formula on four cells ([AMR]({{root}}modules/AMR.html)). On a coarse-fine face both sides are reconstructed
  with WENO-Z from the data the limited formula uses: the fine side from its two fine cells and the interpolated coarse value, the coarse side
  from its own cell, its neighbour away from the face and the mean of the fine leaves. The interpolated value itself still uses the limited
  slopes of the coarse leaf, and those and the averaged values are second order; the halo, the virtual cells and the flux registers are those of MUSCL.
  * The transmissive ends of a WENO run leak about 1e-10 of the mass (the tails of the waves), also on a uniform grid.
  * The level-0 mesh equals the uniform solver bit for bit, and the state is the same on any number of ranks.

<details markdown="1">
<summary>Positivity: the face floor, the repair, and the strong-shock and near-vacuum evidence</summary>

Estimate (1-D tubes of `stress_shocks.py` on 400 x 4 cells, HLLC, the suite's CFL): no shock is strong enough to need a limiter. A shock of Mach 30000 into gas at rest (pressure ratio about 1e9) and a 1e10 pressure-ratio Sod tube keep rho and p positive and finite with MUSCL and `weno5` (the smallest pressure is 0.88 of the ambient one, an undershoot of `weno5`).

**Face floor.** A WENO5-Z face state whose density, or whose pressure plus `p_inf`, is below 1 % of that of the cell it belongs to (or is not a number) is replaced by the cell's own primitive state (`keep_positive`, `kFaceFloor`; the four-cell faces and the vector kernels do the same, bit for bit). Where the reconstruction stays near its cell it changes nothing. At the edge of a vacuum it matters for the time step: a face state at the floor of `cons_to_prim` has a velocity of momentum over the floored density (1e9 in the jets case below), and the first residual of a step, from which the time step comes, is evaluated before any repair. Two jets pulling apart at Mach 90 round a cylinder (60 x 60 cells, CFL 0.6, `positivity_fallback`) took 1310 steps and 3878 repairs without the floor and take 25 steps and 30 with it; the same case without a body takes 19 steps. The faces between a coarse and a fine leaf of the adaptive mesh and the conserved reconstruction of `flux_quadrature = fourth` do not apply it.

What breaks a WENO scheme is an expansion into near-vacuum, not a shock. Two receding rarefactions with speed +-u (p = 0.4, rho = 1, 400 x 4 cells, HLLC, SSP-RK3): vacuum forms at u = 3.7. Without the face floor `weno5` ran u = 8 up to CFL 0.3 and diverged at u = 12 and 20 even at 0.3; with it u = 8 runs up to CFL 0.6 and u = 12 and 20 up to CFL 0.4 (0.6 diverges). MUSCL survives u = 20. The strong-shock suite (Sod with a 1000:1 pressure ratio, the 123 problem, the near-vacuum tube, Mach 10, 20 and 100 tubes, the Mach 10 cylinder, the odd-even test) is passed by `weno5` at CFL 0.3, the Mach 10 cylinder included (its wake opens to near vacuum next to the wall). For problems that open a vacuum use a lower CFL, or set `positivity_fallback = true`. A run whose state diverges stops with an error naming the step.

The cells of the wake lose their positivity in the update, not in the reconstruction: the face states around them are still positive when they go negative (HLL does not do it, HLLC does). `positivity_fallback` (experimental, off by default) scans each stage's result; where a cell has a density or a pressure of 0 or less, the stage is repeated with the two cell values as the states of every face of that cell, which is the first-order update, and the scan is repeated until nothing new turns up. The flags of the cells across a periodic seam and across the interface of two MPI strips are taken into account (the strips exchange them like the states, and the ranks decide together whether a stage is repeated), so serial, threaded and MPI runs give the same bits. On the adaptive mesh the same repair runs inside each level's stage (see [AMR](AMR.html)). A run in which no stage leaves the admissible set is bit-identical to one without the key, apart from the scan.

</details>

<details markdown="1">
<summary>Other weights (tried, not adopted)</summary>

A search for a better `weno5` weighting (2026-11-17) found no variant that is a general gain. At four to eight
points per wave the present nonlinear weights cost resolution (dissipation -0.19 against -0.13 for the linear fifth-order scheme at $kh = \pi/2$). Ideal weights wherever
the three Z ratios agree (a hard switch) and TENO5 recover most of it, but a hard switch breaks the time order (about 1 instead of 3 with SSP-RK3, the weights jumping with the
sensor) and TENO5 overshoots 3-8 times more at discontinuities. A continuous blend of the Z weights into the ideal ones keeps the time order and gains 1-2 % of the Sod error and
a third of the dissipation at 4-8 points per wave, for 16 % more cost per step and 2-4 % more error on the finest Shu-Osher grid. A fourth, downwind stencil was unstable at
discontinuities. Bypassing the weights where all sensors agree could save at most 19 % of a step (the linear weights with no sensor at all), less with a real sensor, so it was not built.
The cost went elsewhere: the vector kernels and the fused residual above.

</details>

## Spectral response

`cases/validation/verification/fourier.py --docs` measures how a scheme treats each wavenumber. A unit cosine of wavenumber $k$, advected
along the grid diagonal at a Courant number of 0.35 per axis, is sampled at every phase offset, advanced by the residual of the scheme or by
one complete SSP step (limiters and nonlinear weights included) and projected on its fundamental. The result is the equivalent linear
response of the scheme to that mode: with $\lambda$ the growth rate in units of $u/h$, the damping is $D=-\operatorname{Re}\lambda$
(zero for the exact advection) and the numerical wavenumber is $k^*h=-\operatorname{Im}\lambda$ (equal to $kh$ for the exact advection).
It is not a stability bound, and the harmonics the nonlinear schemes generate are left out of the amplitude.

<figure>
<img src="{{root}}img/fourier_schemes.svg" style="width:100%">
<figcaption>Damping $D$ and numerical wavenumber $k^*h$ against $kh/\pi$ ($kh/\pi=1$ is the Nyquist wavenumber) for first order, the five
MUSCL limiters, WENO5-Z with and without the fourth-order flux quadrature, and WENO5 with its linear weights (a reference, not a solver option):
the spatial operator alone and with a complete SSP-RK2 or SSP-RK3 step.</figcaption>
</figure>

* The five limiters differ little from each other, and all damp more than WENO5-Z; Minmod is the most diffusive.
* WENO5-Z is nearly undamped up to about two fifths of the Nyquist wavenumber, where the limited schemes already damp visibly; with the
  spatial operator alone it damps the Nyquist wavenumber about half as much as they and first order do.
* The fourth-order flux quadrature changes the curves by less than the width of the lines at this scale.
* SSP-RK2 adds damping around two thirds of the Nyquist wavenumber and, for the limited schemes, turns the numerical wavenumber negative
  above about seven tenths of it: the shortest waves then travel against the flow. SSP-RK3 keeps it positive.
* The tool is checked against closed forms before anything is reported: first-order upwind and a central average (which the solver does not
  offer) match their analytic response, with the time-integration polynomials of SSP-RK2 and SSP-RK3, to round-off (the central average damps nothing
  and has $k^*h=\sin kh$).

## Fourth-order flux quadrature

The Riemann flux of the face-averaged states is a midpoint-type quadrature of the flux over the face: in 2-D and 3-D it makes the flux
balance second order whatever the reconstruction (the one-dimensional orders of the WENO schemes need exact cell averages and a flux that
is constant across the face). `flux_quadrature = fourth` removes that limit with `weno5` where the full stencil is available, with one Riemann
solve per face (the transverse correction of Buchmüller and Helzel, 2014):

1. the **conserved** variables are reconstructed componentwise to both sides of every face (reconstructing the primitive variables
   adds two $O(h^2)$ errors that the correction cannot remove, and the order then stays at about 2);
2. each face state $\bar U$ becomes a face-centre value, $U_{pt} = \bar U - \frac{1}{24}\sum_t \delta_t^2 \bar U$, the sum running over the directions
   $t$ transverse to the face (one in 2-D, two in 3-D), the differences taken on the faces of the same family;
3. the Riemann solver runs on the point values;
4. the flux is turned back into a face average, $\bar F = F_{pt} + \frac{1}{24}\sum_t \delta_t^2 F_{pt}$, so the balance stays conservative.

A face keeps the flux of its averaged states (the `midpoint` flux) where the correction cannot be completed: a face on a physical side or
next to one (a transverse neighbour is missing), a face where the shock sensor of the Riemann solver fires (`shock_blend`), and a face whose
point value has a non-positive density or pressure. Reconstructing conserved variables does not keep density and pressure positive, so a
six-cell reconstruction whose density or pressure is not positive, or lies outside the range of its stencil cells by more than the width of that
range, takes the two neighbouring cell states instead (the width is the margin that a smooth extremum needs: with the range itself the guard
fires at every extremum and the order of the vortex below falls to 1.2).

On an [adaptive mesh]({{root}}modules/AMR.html), virtual cell averages and a short upwind reconstruction
allow the transverse correction to extend to level jumps. The short reconstruction falls back to primitive
variables when it fails the positivity or pressure jump check.

On a uniform mesh under MPI the correction of a face next to an interface reads faces up to two cells across it, and the faces that give those states need the
three-deep halos. A rank therefore computes the whole fourth-order residual on its cells together with the three layers of each halo, as one block, and keeps
its own cells: the result is the serial one bit for bit for any number of ranks (strips along x or y, 2-D and 3-D). Only the faces of its own cells count
in its wave speed (the faces of the halo layers are the neighbour's, and are partly reconstructed). The price is the redundant work on six rows (planes) per
rank. The mass-flow inlet and the non-reflecting outlet are not supported with MPI yet.

Measured on the isentropic vortex with exact cell-averaged initial data (a restart file written from $5 \times 5$ Gauss points per cell,
`cases/validation/verification/flux_quadrature_order.py`), `weno5` and SSP-RK3, density $L_2$ error at $t = 1$:

| cells per side | `midpoint` | order | `fourth` | order |
|---:|---:|---:|---:|---:|
| 32 | 8.63e-4 | | 6.29e-4 | |
| 48 | 4.01e-4 | 1.89 | 1.22e-4 | 4.05 |
| 64 | 2.29e-4 | 1.95 | 3.38e-5 | 4.46 |
| 96 | 1.03e-4 | 1.98 | 5.27e-6 | 4.58 |

**Limits.**

* Not available with an immersed body, or under MPI with the mass-flow inlet or the non-reflecting outlet
  (each is rejected). The result does not depend on the thread
  count, and the key off is bit-identical to the solver without it. Three dimensions run, an extruded field gives its 2-D fluxes layer by layer
  (`fourth_order_flux_properties`), and the order was measured in 2-D only.
* The viscous terms, the source terms and the body force stay second order, and initial states given at cell centres carry an $O(h^2)$ error
  of their own: the order shows with cell-averaged data.
* The strong-shock suite (`stress_shocks.py`, also with `weno5_fourth`) is passed. Its 1-D tubes have walls on the transverse
  sides, so the correction is inactive there and only the conserved reconstruction and its guard act. The density $L_1$ error of the 123 problem
  is larger than with `midpoint` (`weno5` 0.0013 to 0.0029) and that of the Mach 10, 20 and 100 tubes smaller
  (`weno5` 0.0127 to 0.0117, 0.0134 to 0.0123, 0.0136 to 0.0125).


<details markdown="1">
<summary>Cost of the fourth-order flux, measured</summary>

Cost: a `fourth` step does more work than a `midpoint` one (the reconstruction of the conserved variables, the point values and the transverse correction, with one Riemann solve per face). The whole step
(reconstruction, point values, Riemann solves, correction and flux balance) runs in one pass, over blocks of rows in 2-D and over tiles (a strip of rows times a block of planes, streamed plane by plane) in 3-D, the face states and fluxes kept for a few rows or planes only
(`FENICE_NO_FUSED=1` runs the separate passes, with identical bits), so that it scales over threads like the other schemes. Measured on the workstation of the [performance guide]({{root}}guide/performance.html) (`cases/validation/benchmarks/flux_quadrature_cost.py`, vortex and Taylor-Green box, SSP-RK3, ms per step):
a `fourth` step takes 1.7 to 2.1 times a `midpoint` step on one thread, and 1.3 to 1.8 times on 16 or 48 threads on the larger meshes ($1024^2$ and above, $128^3$ and $256^3$: 1.33 to 1.83; $2048^2$ 1.56 to 1.62), up to 2.4 times on the small $512^2$ mesh on 48 threads.
It scales better than `midpoint`: at $2048^2$ from 1 to 48 threads `fourth` gains 14.3 times with `weno5`, `midpoint` 12.1. For example `weno5` at $2048^2$: 1073 / 105 / 88 ms with `midpoint` and 1987 / 164 / 139 ms with `fourth` on 1 / 16 / 48 threads;
at $256^3$: 11.0 / 2.0 / 1.7 s and 19.0 / 3.0 / 2.7 s.

</details>

### References

* Toro, E.F., Spruce, M. & Speares, W. (1994). Restoration of the contact surface in
  the HLL-Riemann solver. *Shock Waves* 4(1), 25-34.
* Toro, E.F. (2009). *Riemann Solvers and Numerical Methods for Fluid Dynamics*, 3rd ed. Springer.
* Thornber, B. et al. (2008). An improved reconstruction method for compressible flows
  with low Mach number features. *J. Comput. Phys.* 227(10), 4873-4894.
* Borges, R., Carmona, M., Costa, B. & Don, W.S. (2008). An improved weighted essentially non-oscillatory scheme for
  hyperbolic conservation laws. *J. Comput. Phys.* 227(6), 3191-3211.
* Shu, C.-W. & Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing schemes.
  *J. Comput. Phys.* 77(2), 439-471.
* LeVeque, R.J. (2002). *Finite Volume Methods for Hyperbolic Problems*. Cambridge University Press.
* Koren, B. (1993). A robust upwind discretisation method for advection, diffusion and
  source terms. *Notes on Numerical Fluid Mechanics* 45.

---

*Declarations: [`fv/Schemes.hpp`]({{root}}api/Schemes.html).*
