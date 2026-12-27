---
title: Taylor-Green vortex 3-D - transition to turbulence
nav: Taylor-Green vortex 3-D
section: Test cases
order: 90
group: Vortices, instabilities and turbulence
thumb: img/covers/taylor-green-3d.webp cover
summary: Transition to turbulence at Re = 1600: kinetic energy and dissipation against reference data.
---

> **Run it:** `build\release\fenice.exe --case "Taylor-Green Vortex 3D"` (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)).

The 3-D Taylor-Green vortex is the standard check for 3-D compressible Navier-Stokes
solvers (the "TGV" of the High-Order CFD Workshops). A single large-scale vortex
arrangement on the periodic box $[0, 2\pi]^3$,

$$u = U_0 \sin x \cos y \cos z, \qquad v = -U_0 \cos x \sin y \cos z, \qquad w = 0$$

$$p = p_0 + \frac{\rho_0 U_0^2}{16}\bigl(\cos 2x + \cos 2y\bigr)\bigl(\cos 2z + 2\bigr), \qquad \rho = \rho_0$$

has no exact solution. Vortex stretching, which exists only in 3-D, transfers energy to
ever smaller scales, the flow becomes turbulent around $t \approx 9$, and the kinetic
energy then decays. The rate of decay $\varepsilon = -dE_k/dt$ peaks at
$\varepsilon \approx 0.0127$ near $t \approx 9$ in the spectral DNS at $512^3$
(van Rees et al. 2011).

The case uses $U_0 = \rho_0 = 1$, $\mathrm{Ma} = 0.1$ ($p_0 = 1/(\gamma\,\mathrm{Ma}^2)$),
$\mathrm{Re} = \rho_0 U_0 L/\mu = 1600$ ($\mu = 6.25\times10^{-4}$, $L = 1$), Low-Mach
HLLC, MUSCL with Van Leer, SSP-RK2 and periodic boundaries on all six sides.

**What it validates.** The default **32³** grid is deliberately coarse: the case is a
quick check of the 3-D solver, not a DNS. What it exercises:

* **The z-direction everywhere**: z-faces, front/back periodic halos, 3-D MUSCL, the full
  viscous stress tensor and the 3-D time-step limits.
* **Vortex stretching**: the flow only becomes turbulent if all three directions are
  coupled correctly. A 2-D-like bug (missing $w$ coupling, a wrong cross-derivative)
  leaves it laminar.
* **The dissipation balance**: at $t = 0$ the exact dissipation is
  $2\nu\zeta = \nu\langle|\boldsymbol\omega|^2\rangle = 0.75\,\nu$.

```powershell
build\release\fenice.exe --case "Taylor-Green Vortex 3D" --set monitor_interval=10
# 32³ + 64³ (~6 min with 16 threads)
python cases\validation\benchmarks\taylor_green_3d.py
# 32³ only (~20 s)
python cases\validation\benchmarks\taylor_green_3d.py --skip-64
# 192³ with WENO5-Z on the graphics card: the vorticity figure and the animation
python cases\validation\benchmarks\taylor_green_3d_fields.py
# energy and dissipation on every grid, 192³ with MUSCL included
python cases\validation\benchmarks\taylor_green_3d.py --grids 32 64 96 128 192 --vorticity-n 192 --card --fine
# MUSCL against WENO5-Z, and the spectra at the peak
python cases\validation\benchmarks\taylor_green_3d_schemes.py --fine
python cases\validation\benchmarks\spectra_application.py --grids 32 96 192 --fine --no-wake
```

The last four lines produced the figures below, in this order. On a GeForce RTX 4060 ([the graphics card]({{root}}guide/performance.html#graphics-card), mixed precision) the 192³ run takes
24 minutes with WENO5-Z and 19 with MUSCL; its pictures need PyVista (`python prerequisites.py --viz3d`).

`monitor_interval` writes the domain-averaged mass and kinetic / total energy to
`<case>_monitor.csv` (see [IO]({{root}}modules/IO.html#monitor-monitor_interval)), which
is all a kinetic-energy history needs.

## Default parameters

{{defaults:Taylor-Green Vortex 3D}}

## Results

<figure>
<img src="{{root}}img/taylor_green_3d_validation.svg">
<figcaption>Left: kinetic energy. Right: total dissipation rate −dE<sub>k</sub>/dt from the monitor,
the resolved physical part 2νζ (enstrophy) from the 32³ and the two 192³ runs, and the DNS peak. MUSCL (blue) from 32³ to 192³, WENO5-Z (red) at 192³.
The peaks are in the tables below; E<sub>k</sub>(20)/E<sub>k</sub>(0) = 0.231, 0.206, 0.188, 0.180 and 0.175 with MUSCL, 0.170 with WENO5-Z.</figcaption>
</figure>

<figure>
<img src="{{root}}img/taylor_green_3d_vorticity_weno5.svg">
<figcaption>Vorticity magnitude of the WENO5-Z run at 192³ on three faces of the box (top) and on the periodic
plane x = 0 (bottom). The initial large-scale vortices (t = 0) roll up into vortex sheets
(t ≈ 4), the sheets break up near the dissipation peak (t ≈ 8), and small-scale structures
fill the box (t ≈ 12). The colours end at 8; the cores of the strongest vortices lie above.</figcaption>
</figure>

<figure>
<img src="{{root}}img/taylor_green_3d_q.webp" class="w-70" alt="Vortex tubes of the 3-D Taylor-Green vortex forming, breaking down into turbulence and decaying in a turning box">
<figcaption>Coherent vortices at 192³ (WENO5-Z): iso-surface Q = 3 of the Q-criterion
Q = ½(‖Ω‖² − ‖S‖²) (rotation dominating strain), coloured by the vorticity ω<sub>z</sub>
(blue negative, red positive), from t = 3.4 to 20. Vortex tubes
form and pair, break up at the dissipation peak (t ≈ 9) into small-scale turbulence, in which rings stand out
near the top of the box (t ≈ 12), and decay. The camera turns 60° over the animation.</figcaption>
</figure>

Reading the curves:

* **Physical transition.** Every grid follows the textbook sequence: a laminar phase with
  slowly rising dissipation, a peak, then turbulent decay.
* **Grid convergence.** At 32³ the scheme's numerical dissipation adds to the viscous one, so the energy drops too early and the peak
  comes too soon. With MUSCL every finer grid from 64³ on moves the energy and the curve after the peak towards the finest run, but the height of the peak
  does not grow at every step: 0.0125, 0.0122 and 0.0121 at 96³, 128³ and 192³, at t = 8.3, 8.5 and 8.7. With WENO5-Z at 192³ it is 0.0126 at t = 8.9,
  1 % below the DNS (0.0127 at t ≈ 9). The observed orders are on the [validation page]({{root}}guide/validation.html).
* **Resolved vs total dissipation.** $2\nu\zeta$ equals $-dE_k/dt$ at $t = 0$ (the exact
  $0.75\,\nu$). At 32³ it is only a small part of the total later on, so most of the
  dissipation there is numerical: the smallest eddies are far below the grid scale. At the peak of the 192³ runs it is 64 % of the
  total with MUSCL and 74 % with WENO5-Z. The enstrophy of this figure comes from central differences and is a lower bound (see the spectra below).
* **Small oscillations** of the 32³ $-dE_k/dt$ come from acoustic waves at Ma 0.1
  exchanging kinetic and internal energy; the total energy is conserved to round-off.

### Reconstruction: MUSCL and WENO5-Z

<figure>
<img src="{{root}}img/taylor_green_3d_schemes.svg">
<figcaption>(a) Dissipation rate −dE<sub>k</sub>/dt of the two reconstructions at 32³ (dotted), 64³ (dashed) and 192³ (solid), and the DNS peak.
(b) Shell spectrum E(k) of the velocity at the peak of the dissipation at 192³, log-log up to the Nyquist shell k = 96 (dotted),
with the k<sup>−5/3</sup> slope as a guide. (c) Spectrum of the 192³ WENO5-Z run from t = 4 to t = 20
(<code>benchmarks/taylor_green_3d_schemes.py</code>).</figcaption>
</figure>

| grid | scheme | peak ε | time of the peak, t | E<sub>k</sub>(20)/E<sub>k</sub>(0) | share of ε added by the scheme at the peak |
|---|---|---:|---:|---:|---:|
| 32³ | MUSCL (Van Leer, SSP-RK2) | 0.0110 | 6.4 | 0.231 | 78 % |
| 32³ | WENO5-Z (SSP-RK3) | 0.0116 | 7.4 | 0.282 | 69 % |
| 64³ | MUSCL | 0.0113 | 8.6 | 0.206 | 59 % |
| 64³ | WENO5-Z | 0.0127 | 8.0 | 0.182 | 43 % |
| 192³ | MUSCL | 0.0121 | 8.7 | 0.175 | 23 % |
| 192³ | WENO5-Z | 0.0126 | 8.9 | 0.170 | 9 % |
| 512³ | spectral DNS | 0.0127 | ≈ 9 | | |

On every grid WENO5-Z adds less dissipation of its own than MUSCL, and at 192³ less than half as much. At 64³ its peak has the height of the DNS but comes one time unit early, with 43 % of it
numerical: the height alone says little on a coarse grid. At 192³ height and time both agree. At the peak WENO5-Z carries more energy than MUSCL from about shell 20 on.
The last panel shows the energy reaching the small scales up to t = 8 to 12 and the whole spectrum then decaying.
At 32³ the WENO5-Z peak is only a little higher than MUSCL's and its energy decays more slowly (0.28 at $t = 20$): at that resolution the
smallest scales are under-resolved with every scheme.

### Spectrum at the peak of the dissipation

<figure>
<img src="{{root}}img/spectra_application.svg">
<figcaption>(a) Shell-averaged energy spectrum of the velocity at the snapshot nearest to the peak of the dissipation, up to the Nyquist shell of each grid.
(b) Total dissipation −dE<sub>k</sub>/dt (monitor, solid) and the viscous part 2νZ from the spectral enstrophy of
the snapshots (dashed); the gap is what the scheme dissipates. (c) That gap as a share of the total; before t ≈ 3 the dissipation itself is very small and the share says little.
MUSCL in blue, WENO5-Z in red.</figcaption>
</figure>

From the snapshots of the runs above (`benchmarks/spectra_application.py`, `fenice.spectra`):

| grid | scheme | peak $\varepsilon$ | time of the peak, t | enstrophy $Z$, spectral | enstrophy, central differences | Taylor micro-scale | integral scale | $Re_\lambda$ | share of $\varepsilon$ added by the scheme |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32³ | MUSCL | 0.0110 | 6.4 | 1.98 | 1.09 | 0.46 | 0.84 | 177 | 78 % |
| 96³ | MUSCL | 0.0125 | 8.3 | 5.09 | 3.72 | 0.29 | 0.67 | 111 | 49 % |
| 192³ | MUSCL | 0.0121 | 8.7 | 7.35 | 6.16 | 0.24 | 0.63 | 94 | 23 % |
| 192³ | WENO5-Z | 0.0126 | 8.9 | 9.14 | 7.40 | 0.22 | 0.62 | 83 | 9 % |

The share is $(-dK/dt - 2\nu Z)/(-dK/dt)$ at the snapshot nearest to the peak. At 96³ about half of the dissipation at the peak is still numerical; at 192³ with WENO5-Z
nine tenths are the viscosity of the gas, and the micro-scale ($0.22$ against a cell of $0.033$) is seven cells wide.
The central-difference enstrophy that the first figure uses falls short of the spectral one by
a factor 1.8 at 32³ and 1.2 at 192³, so the "resolved" part drawn there is a lower bound. The dilatational part of the velocity
is at most $0.14$ % of its energy (Mach 0.1), and the density-weighted spectrum sums to the monitor's kinetic energy to $4\cdot10^{-7}$.
Spectra of the same 16³ run on one process and on four MPI ranks are identical bit for bit.

The automated 3-D checks are listed under [Testing]({{root}}guide/testing.html). They include
the initial dissipation (0.5 % from $0.75\,\nu$) and a stability check of this default case.

## References

* Brachet, M.E. et al. (1983). Small-scale structure of the Taylor-Green vortex.
  *J. Fluid Mech.* 130, 411-452.
* van Rees, W.M., Leonard, A., Pullin, D.I. & Koumoutsakos, P. (2011). A comparison of
  vortex and pseudo-spectral methods for the simulation of periodic vortical flows at
  high Reynolds numbers. *J. Comput. Phys.* 230(8), 2794-2805.
* Wang, Z.J. et al. (2013). High-order CFD methods: current status and perspective.
  *Int. J. Numer. Meth. Fluids* 72(8), 811-845.
