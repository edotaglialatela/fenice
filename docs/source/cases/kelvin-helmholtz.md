---
title: Kelvin-Helmholtz instability
nav: Kelvin-Helmholtz
section: Test cases
order: 56
group: Vortices, instabilities and turbulence
thumb: img/covers/kelvin-helmholtz.webp cover
summary: Growth of the most unstable mode of a shear layer against linear theory.
---

> **Run it:** `build\release\fenice.exe --case "Kelvin-Helmholtz"` (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)).

A smooth shear layer $u = U \tanh\bigl((y - 8)/\delta\bigr)$ with $U = 0.2$, $\delta = 1$, density 1 and sound speed 1 (Mach 0.2
on each side) is periodic in $x$ and closed by slip walls at $y = 0$ and $16$. The box is one wavelength of the most unstable
mode of the tanh layer, $\alpha\delta = 0.4446$ ($L_x = 14.1319$); a small transverse velocity of that wavelength seeds the
growth. The incompressible layer without walls grows at $\sigma = 0.1897\,U/\delta$ (Michalke 1964), here $\sigma = 0.03794$.

```powershell
build\release\fenice.exe --case "Kelvin-Helmholtz"
# 96 x 109 and 144 x 163 cells (about 10 s)
python cases\validation\verification\kelvin_helmholtz.py
```

## Default parameters

{{defaults:Kelvin-Helmholtz}}

## Validation results

The transverse kinetic energy $\sum \rho v^2$ is fitted as $\exp(2\sigma t)$ on $30 \le t \le 80$. Bands, fixed before the first
run: $\sigma$ within 20 % of the incompressible value on the finer grid; the two grids within 10 % of each other; mass and
energy conserved to $10^{-11}$; $\rho, p > 0$. A fifth band was added when the rates were known: $\sigma$ within 2 % of the linear theory
of this very set-up.

| Growth rate | $\sigma$ |
|---|---:|
| incompressible, no walls, the unstable mode alone | 0.03794 |
| Mach 0.2, walls at $\pm 8\delta$, the unstable mode alone | 0.03618 |
| the same from the case's seed, fitted like the runs | 0.03395 |
| solver, 96 x 109 | 0.03410 |
| solver, 144 x 163 | 0.03401 |

The solver is within 0.5 % of the linear theory and 10 % below the incompressible value, for two reasons. The Mach number (and, a little, the walls)
lowers the rate of the unstable mode by 4.6 %. The rest is the seed: it is not the unstable mode, so it also starts
sound waves, which the fit from $t = 30$ still sees; the rate fitted later in the growth tends to that of the mode.

<figure>
<img src="{{root}}img/kelvin_helmholtz.svg" class="w-52">
<figcaption>Growth of the transverse kinetic energy (a sum over the cells, so the finer grid lies higher). Dashed: the compressible Euler
equations linearised about the layer, between the walls and from the case's seed, scaled to the first point of the 144-cell run.</figcaption>
</figure>

## Beyond the linear growth

The case ends while the wave is still small. Carried on, the layer rolls up: the vorticity of each wavelength gathers in one vortex, joined to the next by a thin braid.

<figure>
<img src="{{root}}img/kelvin_helmholtz_rollup.webp" alt="Vorticity of the shear layer from t = 91 to 260: a wave grows on the layer and rolls up into a row of vortices">
<figcaption>Vorticity from $t = 91$ to 260 on 1152 x 1306 cells with WENO5-Z and SSP-RK3, two wavelengths side by side.</figcaption>
</figure>

```powershell
build\release\fenice.exe --case "Kelvin-Helmholtz" --set nx=1152 --set ny=1306 `
  --set reconstruction=weno5 --set "time_scheme=SSP Runge-Kutta 3" `
  --set t_end=260 --set write_interval_time=1.3 --set save_interval=1000000 --set device=gpu
```

It takes nine and a half minutes on a GeForce RTX 4060 ([the graphics card]({{root}}guide/performance.html#graphics-card)); without `device=gpu` it runs on the processor, much longer.

## References

* Michalke, A. (1964). On the inviscid instability of the hyperbolic-tangent velocity profile. *J. Fluid Mech.* 19(4), 543-556.
