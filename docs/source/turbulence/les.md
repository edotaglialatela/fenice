---
title: Large eddy simulation of compressible flow
nav: Large eddy simulation
section: Turbulence modelling
order: 20
---

> **In short.** `use_les` resolves the large eddies and models those below the cell size, on 3-D meshes: with the Smagorinsky or the WALE model, and an equilibrium
> wall model for walls whose layers are too thin to resolve.

## Setting it up

Set `use_viscous = true` and `use_les = true` in `[physics]` on a 3-D
ideal-gas mesh, uniform or adaptive. The molecular `mu` can be zero.
Choose `les_model = "smagorinsky"` (default) or `"wale"`; `"dmm1"` is [experimental](#dynamic-mixed-model).

## Adaptive meshes and bodies

On an adaptive mesh Smagorinsky and WALE run, with either immersed wall shear. The filter
width follows each leaf's own size, and a face between two levels takes the finer one's,
so the eddy viscosity changes by a factor of four across a jump for the same strain. Turbulence that enters a finer region
arrives without the scales the coarser cells could not hold, and nothing is added
to make up for them: they develop inside the region, so begin the refinement upstream of what it must
resolve. A fixed refined region ([`amr_force_box`]({{root}}guide/parameters.html))
keeps the filter constant in time where statistics are taken.

Only Smagorinsky and WALE support immersed bodies. On open faces between cells in the
wall band, the model uses the cut-cell velocity and temperature gradients,
the mean density of the two fluid states and the full Cartesian cell volume
for the filter width. The open area weights the flux once. Both adjacent cells
include turbulent diffusion in their time-step bound.

The immersed surface remains adiabatic. With `ibm_wall_model = "resolved"`
(the default), the no-slip fit supplies molecular shear and `mu = 0` removes
wall shear. A moving wall retains its pressure and shear work.

## Equilibrium wall model

For a uniform 3-D immersed-body case, select the following physics settings
and supply positive molecular viscosity directly or through `reynolds`.

```toml
[physics]
use_viscous = true
use_les = true
les_model = "smagorinsky"
ibm_wall_model = "equilibrium"
```

The equilibrium wall model targets 2.5 projected grid spacings along the normal
into the fluid. It uses the closest eligible point to that target in the
three-cell neighbourhood, within one projected grid spacing of the target.
Mirror points, linked slivers and cells less than half full are excluded.
If none qualifies, the resolved traction is retained. The model uses the
actual normal distance of the selected point. At each stage, subtracting
rigid motion at the sample gives the tangential speed
$U_m$ at normal distance $h$. The shear opposes that relative velocity. The
normal viscous traction, wall pressure and reconstruction are unchanged.
The body receives the opposite force and wall work uses the wall midpoint velocity.

The shear calculation specializes the [Griffin, Fu and Moin inverse transformation](https://arxiv.org/abs/2307.04958)
(Eq. 2.2) to constant dynamic viscosity. At constant pressure, adiabatic recovery
gives $T=T_m+Pr^{1/3}(U_m^2-U^2)/(2c_p)$ and density follows the ideal gas law.
A shooting solve matches $U(h)=U_m$ starting from no slip, using semi-local
damping with $A^+=17$ and $\kappa=0.41$. The resulting shear magnitude is
$\rho_w u_\tau^2$. The solve is tabulated once over the matching Reynolds number
$\rho_w U_m h/\mu$ from $10^{-5}$ to $10^7$ and $1-T_m/T_w$ from 0 to 0.5, and the shear is
interpolated to within $2\times10^{-5}$ of the solve. Samples outside the table are
solved directly. The model assumes local equilibrium and uses instantaneous
samples. Strong pressure gradients, separation and shock interactions can
violate this assumption. It does not model wall heat transfer.

No physical validation case covers the equilibrium model at immersed walls. Where
the boundary layer is thinner than the sample distance, the model reads the outer
flow, where the wall law does not apply.

## Wall diagnostics

For Smagorinsky or WALE LES with IBM or `use_channel_wall_model`, the snapshots
include the following cell fields (on an adaptive mesh all but `SGSViscosityRatio`). The wall is sampled again on the saved
state, including at step zero. Select `WallMask = 1` for wall quantities.

| Field | Meaning |
| --- | --- |
| `WallMask` | One in cut cells or first channel cells, zero elsewhere |
| `WallShear`, `WallShearX` | Tangential traction magnitude and signed x component on the fluid, per unit area |
| `FrictionVelocity` | $\sqrt{|\tau_w|/\rho_w}$ using adiabatic recovery density for modeled shear and cell density for resolved shear |
| `SkinFrictionCoefficient` | $2|\tau_w|/(\rho_{ref} U_{ref}^2)$ using `rho_in`, `u_in` for IBM or volume-mean density and mass-weighted bulk velocity for the channel. Omitted at zero reference dynamic pressure |
| `MatchingYPlus` | $h\rho_w u_\tau/\mu$ at the matching point. Zero when no sample was used |
| `WallModelFallback` | One when equilibrium sampling failed and the solver used resolved shear |
| `SGSViscosityRatio` | Full-field cell-centred estimate of $\mu_t/\mu$ using velocity differences between fluid cells, one-sided at solids and physical boundaries. Zero inside solids. Omitted at zero viscosity |

The viscosity estimate is for visualization. The flux calculation evaluates
the strain at each face, with the wall fit on faces inside the immersed band.

## Periodic channel

`LES Turbulent Channel` uses the same equilibrium law at both stationary
`no_slip` y walls. The model reads the third cell from each wall, at
$h=5\Delta y/2$, and its shear acts along that cell's velocity. The cells next
to a wall are under-resolved, and a model that reads them shifts the mean
profile off the log law. This needs `ny` of at least 6. The x and z directions are
periodic. The half-height is one. Acceleration $g_x=0.0025$ sets a nominal
$u_\tau=0.05$ at unit density, hence $Re_\tau=1000$ with $\mu=0.00005$.
A uniform energy sink cancels the forcing power at the target bulk velocity
of one. Streaks and rolls perturb the initial mean profile.

Run `python cases/validation/benchmarks/les_channel.py --quick` for a startup
momentum check. Omit `--quick` for the 64 × 32 × 32 case through $t=200$.
The study folds both halves and time-weights the snapshots from $t=100$.
Check `history.csv` for stationary bulk velocity, persistent velocity fluctuations
and mean drag balancing the forcing before interpreting the averages.
The [Lee and Moser LM1000 reference](https://arxiv.org/abs/1410.7809)
has nominal $Re_b=20000$ based on half-height and $C_f=2(Re_\tau/Re_b)^2=0.005$.
The reference uses constant mass flux. This case fixes the forcing, so check
the attained Reynolds numbers. For the mean profile comparison, pass
`--dns LM_Channel_1000_mean_prof.dat` from the
[channel data archive](https://turbulence.oden.utexas.edu/). The study compares
$U^+$ at matched outer coordinates and writes `profile.csv`, `summary.json` and
`channel.png` under `results/validation/les_channel/`.

**Accuracy.** Against channel DNS, with a bulk $U^+$ of 20.0, time averages over
100 time units of developed flow give 19.5 on $64\times32\times32$ cells and 20.7
on $128\times32\times64$. The case is not grid converged: away from the walls the
mean profile lies below the DNS on the first grid and above it on the second,
where the two cells next to each wall are also well below it. The two grids
differ in x and z only. The bulk velocity settles slowly, over a few hundred
time units, longer than the default end time.

`les_channel_dns.py` starts the same case from a box-filtered snapshot of channel
DNS and scores it against the DNS averaged over each LES cell: the first cell
(0 < y+ < 62) has a DNS mean $U^+$ of 12.0, not the 13.6 of its centre. The
density is one and the pressure uniform, so the pressure of the DNS is not used.

## Fixed Smagorinsky model

The volume of the cell (at a level jump, of the finer one) sets the filter width $\Delta=(\Delta x\Delta y\Delta z)^{1/3}$.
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

## WALE model

`les_model = "wale"` takes the wall-adapting local eddy viscosity of Nicoud and Ducros (1999). With the velocity gradient
$g_{ij}=\partial_j\tilde u_i$ and $S^d$ the traceless symmetric part of $g\,g$,

$$\mu_t = \bar\rho(0.5\Delta)^2\,
 \frac{(S^d:S^d)^{3/2}}{(S:S)^{5/2}+(S^d:S^d)^{5/4}}.$$

It is zero in a plain shear, whatever the strain, so a laminar boundary layer keeps its molecular viscosity; Smagorinsky's $|S|$ is largest
there. The isotropic part of the subgrid stress is left out, as its model grows with $|S|$ too. The deviatoric stress, the energy flux, the filter
width and the CFL estimate are those of the Smagorinsky model.

## Dynamic mixed model

> **Experimental, for research on subgrid models.** It runs only in a triply periodic box on a uniform mesh: no walls, no bodies, no adaptive mesh. It also costs more
> per step than the other two, and its benefit is small: in [decaying turbulence at $128^3$]({{root}}cases/compressible-hit.html) it is a little closer to the reference than
> Smagorinsky in three of four quantities and less close in the kinetic energy. For applications use Smagorinsky or WALE.

`les_model = "dmm1"` assumes a triply periodic box. It uses the one-coefficient
mixed stress of Martin, Piomelli and Candler (Eqs. 21--22) and the energy
closures evaluated together in their Figure 12 (Eqs. 26--28 and 42--47).
Write $T=p/\rho$ in solver units and let $A_{ij}$, $A_{jT}$ and $H_j$ denote
density times the Favre central moments of $(u_i,u_j)$, $(u_j,T)$ and
$(u_j,u_k,u_k)$, summed over $k$ in the last expression. Then

$$\tau_{ij}=A_{ij}-2C\rho\Delta^2 |S|\,\mathrm{dev}(S)_{ij},\qquad
Q_j=A_{jT}-D\rho\Delta^2 |S|\,\partial_j T.$$

The similarity term supplies the stress trace. The added diffusive energy flux is
$-C_p Q_j-u_i\tau_{ij}-C_J H_j/2$, with $C_p=\gamma/(\gamma-1)$.
This includes the full stress work and omits subgrid viscous diffusion.

Each stage fits $C$, $D=C/Pr_t$ and $C_J$ by volume-averaged least squares.
For example, with $\alpha=-2\rho\Delta^2 |S|\,\mathrm{dev}(S)$, a hat denoting
test filtering, and a superscript $*$ denoting evaluation on the test field at
$2\Delta$, the stress fit uses

$$M=\alpha^*-\widehat{\alpha},\quad N=A^*-\widehat{A},\quad
L_{ij}=\widehat{\rho u_i u_j}-\widehat{\rho u_i}\widehat{\rho u_j}/\widehat{\rho},
\qquad C=\frac{\langle (L-N):M\rangle}{\langle M:M\rangle}.$$

A zero denominator gives zero for that fit. The solver clips negative $C$ and
$D$ to zero and retains the sign of $C_J$. The CFL estimate uses the two
diffusive coefficients independently.

The separable test filter uses $(1,2,1)/4$ on each axis. The grid filter
uses $(1,14,1)/16$ to give one quarter of the test filter's second moment.
The solver filters density-weighted products before forming Favre moments,
then averages the cell similarity terms onto faces. The fit reuses the cell
velocity gradients and adds the cell temperature gradient and test-field
derivatives. The three directions of a filter are applied in one sweep over the z planes, and on several MPI ranks
the states are moved to strips of rows for the filter, and each filtered field exchanges one plane across the strip boundaries.
Global sums accumulate vertical columns in mesh order.

## Periodic decay cases

Both cases run on a $32^3$ grid and write kinetic and total energy to the monitor file.
Use separate output directories for comparisons at equal physical time.

```powershell
build\release\fenice.exe --case "LES Taylor-Green Vortex 3D"
build\release\fenice.exe --case "LES Compressible HIT"
build\release\fenice.exe --case "LES Compressible HIT" --set les_model=dmm1 --set output_root=results/dmm1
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
  Add `--dynamic` to include DMM-1, and `--grid 32` for a quick comparison below LES resolution.
  The reference is the filtered $512^3$ DNS digitized from Figure 3 of the DLES study.
  Its initial velocity field is a different realization. The script compares normalized
  mean square velocity, enstrophy, temperature variance and mean square dilatation at
  equal times. It uses periodic central differences for vorticity and dilatation.

---

*Declarations: [`fv/Physics.hpp`]({{root}}api/Physics.html).*
