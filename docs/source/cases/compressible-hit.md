---
title: Decaying compressible homogeneous isotropic turbulence
nav: Compressible HIT
section: Test cases
order: 91
group: Vortices, instabilities and turbulence
thumb: img/compressible_hit_128_dynamic.png
summary: How the Smagorinsky closure changes kinetic energy, enstrophy, temperature variance and dilatation.
---

The [Smagorinsky model]({{root}}modules/Physics.html#compressible-les) brings the peak
enstrophy from **30.04 to 26.96**, close to the filtered DNS value of **26.56**.
The model also improves kinetic energy decay. Both runs underestimate the early
peaks of temperature variance and mean square dilatation, and LES increases those errors.

## Comparing the two runs

Both $128^3$ runs use HLLC, MUSCL with Superbee and SSP-RK2 at CFL 0.35.
They start from the same velocity field and differ only in `use_les`. The run without
LES retains molecular viscosity and heat conduction.

<figure>
<img src="{{root}}img/compressible_hit_128.svg" style="width:100%" alt="LES follows the reference enstrophy peak closely. Both runs retain excess kinetic energy and underestimate early dilatation.">
<figcaption>Blue and orange show the two Fenice runs. Black shows the filtered
512<sup>3</sup> direct numerical simulation (DNS) digitized from Figure 3 of Taglialatela,
De Stefano and Schmidmayer, <em>Towards Large Eddy Simulations of Multiphase
Compressible Flows</em>.</figcaption>
</figure>

The table gives the root-mean-square difference from the filtered DNS in the
normalized units of each panel. The script linearly interpolates the reference to
41 equally spaced times from $t/\tau=0$ to $4$.

| Quantity | Without LES | With LES | Change in error |
|---|---:|---:|---:|
| Kinetic energy | 0.0717 | 0.0470 | 34% lower |
| Enstrophy | 3.73 | 1.04 | 72% lower |
| Temperature variance | 0.0168 | 0.0194 | 16% higher |
| Mean square dilatation | 0.358 | 0.434 | 21% higher |

At four turnover times, the remaining kinetic energy is 30.9% with LES,
32.6% without LES and 27.1% in the filtered DNS. The DNS starts from a different
realization with normalized enstrophy 18.43, compared with 14.80 in both Fenice runs.
The errors therefore include differences in the initial field.

## Setup and diagnostics

The `compressible_hit` profile follows the Fourier synthesis of Saad et al. (*AIAA Journal*, 2017) in a periodic cube
of side $2\pi$. It draws 8000 modes with a fixed seed, one on each of 8000 log-spaced shells from $k=1$ to 32, with
random direction, polarisation and phase, and amplitudes $\sqrt{E(k)\,\Delta k}$ for
$E(k)\propto k^4\exp[-2(k/4)^2]$. Each wave vector is moved to the nearest integer one, so that the field is periodic in
the box, and its velocity is taken normal to that vector. The turbulent Mach number of this field is 0.6 and the
Taylor-scale Reynolds number is 100. A cell holds the exact average of the field over it: every grid starts from the
same field, filtered to its cells, and runs that differ only in the model start identically. On the $128^3$ grid the
initial kinetic energy is 99.6% of that of the unfiltered field and the normalized enstrophy 14.9. The turnover time is
$\tau=\lambda_0/u_{\rm rms,0}$ with $\lambda_0=0.5$ and
$u_{\rm rms,0}^2=\langle u_i u_i\rangle_0/3$.

The kinetic energy panel uses volume-averaged squared velocity divided by its
initial value. The monitor file instead records the volume average of
$\rho u_i u_i/2$. The script computes curl and divergence with periodic
centered differences. The temperature variance uses $p/\rho$ and the same gas
constant in the initial temperature scale, so the gas constant cancels.

## Three runs on a coarser grid

A $32^3$ grid is too coarse for large eddy simulation of this flow: it resolves too little of the energy spectrum for
a subgrid model to be judged. The comparison is kept as a reference. Its initial field, the average of the same field
over the larger cells, holds 94% of the kinetic energy and a normalized enstrophy of 11.3 instead of 15. Here the
[dynamic mixed model]({{root}}modules/Physics.html#dynamic-mixed-model) gives smaller RMS differences than fixed
Smagorinsky in all four quantities, and the run with molecular transport alone gives the smallest. The runs use the
same numerical schemes and reference as at $128^3$.

<figure>
<img src="{{root}}img/compressible_hit_32_dynamic.svg" style="width:100%" alt="On the coarse grid all three solutions lose kinetic energy too rapidly and underestimate the enstrophy peak.">
<figcaption>All three runs start from the same field on a 32<sup>3</sup> grid. The black curve is the filtered 512<sup>3</sup> DNS.</figcaption>
</figure>

| RMS difference | Without LES | Smagorinsky | DMM-1 |
|---|---:|---:|---:|
| Kinetic energy | 0.1004 | 0.1544 | 0.1447 |
| Enstrophy | 15.82 | 16.71 | 16.59 |
| Temperature variance | 0.0618 | 0.0709 | 0.0636 |
| Mean square dilatation | 1.080 | 1.108 | 1.093 |

## Reproduce the comparison

The case defaults to $32^3$ for a quick run. The benchmark runs both $128^3$
configurations and saves the curves, errors and figure under
`results/validation/compressible_hit/ssp_rk2/`. Use `--force` to repeat cached runs.

```powershell
build\release\fenice.exe --case "LES Compressible HIT"
python cases/validation/benchmarks/compressible_hit.py --threads 8
python cases/validation/benchmarks/compressible_hit.py --grid 32 --dynamic --threads 8
```

{{defaults:LES Compressible HIT}}
