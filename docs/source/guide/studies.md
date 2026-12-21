---
title: Studies, cost tiers and the analysis layer
nav: Studies and analysis
section: Verification
order: 30
---

> **In short.** How the validation studies are run in bulk: the cost tiers and the resumable queue, the strong-shock stress cases, and the Python
> analysis layer (spectra, modal decomposition, uncertainty) behind the GUI's analysis tools.

## Cost tiers and the queue

Every validation study declares a tier in `cases/validation/run_all.py`: `quick` (under 2 minutes on one core), `medium`
(under 30 minutes on 4 cores) or `long` (hours, or MPI). `run_all.py --list` prints the tier and the estimated core-hours;
`--tier medium` selects the studies up to that tier (default: quick), `--all` adds the long ones.

* **Budget.** `--budget MINUTES` (or `$FENICE_STUDY_BUDGET`) makes a study run its simulations in chunks of steps with the
  checkpoint and `resume`; when the budget is spent the study exits with code 75 and is reported `PART`. The next call resumes
  from the checkpoint, bit for bit (checked in `check_budget.py` against an uninterrupted run).
* **Polite by default.** Study runs use 2 OpenMP threads (`--threads`, `$FENICE_STUDY_THREADS`) and, on Windows, below-normal
  priority.
* **Queue.** `python cases/validation/study_queue.py --tier medium --budget 120` runs the pending studies in cost order,
  skips those whose result is current (hash of the script, all case files and the solver executable), records every study in
  `results/validation/queue.json` (done / partial / failed) and can be killed at any time. It exits with 0 when every study
  of the selection is current, 1 when one failed and 75 when some are still to run; `--shard K/N` runs one of N parts of the
  queue.
* **Every study script** takes `--budget` and `--threads` as well (`fenice.study.parser`).
* **Weekly.** `.github/workflows/benchmarks.yml` runs the quick and medium tiers through the queue on Linux x64 every Sunday,
  in three jobs that share the queue, but only when the sources changed since the last complete run, and on request (tier and
  minutes as inputs). A job with studies left to run fails, so a green run means every study ran and passed. The results
  folder is cached, so a study stopped by the budget resumes on the next run of the same sources, and the summaries and
  figures are uploaded as artifacts. Measured on the workstation (4 threads): the quick tier takes 6.6 minutes in all, the medium tier adds 35 minutes
  (the cavity study alone is 32). The per-push CI does not run them: its budget is the unit tests, the regression and the
  bitwise checks, and the quick tier alone would cost more than twice the three minutes it was allowed.
* **Estimate.** `fenice.budget.estimate(cells, steps, stages)` gives cell updates and core-hours from a cells-per-second
  constant, and the tier they fit; `fenice.budget.steps_for` gives the step count from the CFL condition.
* **Summaries.** `fenice.write_summary(study, data)` writes `results/validation/<study>/summary.json`.

## Strong-shock stress cases

<details markdown="1">
<summary>What the strong-shock study runs and finds</summary>

`verification/stress_shocks.py` runs 1-D tubes (Sod with a 1000:1 pressure ratio, the 123 problem and a variant that opens a
vacuum, shock tubes at Mach 10, 20 and 100), Mach 10 flow past the immersed cylinder and Quirk's odd-even test (a Mach 6 shock whose
centre row starts one cell ahead), each with 1st-order Godunov and with MUSCL (MC) + SSP-RK2, HLLC. The criterion is robustness:
the run finishes, every cell is finite with $\rho, p > 0$, and for the tubes the change of mass, momentum and energy equals the
time integral of the far-field boundary fluxes to $10^{-10}$. Every run finishes with positive density and pressure and
conserves to $10^{-13}$ or better (the smallest pressure in the vacuum run is $10^{-4}$ with MUSCL): the solver needs no
positivity protection at these settings. The odd-even test is the one finding: with first-order HLLC the shock front is kinked,
its position differing between rows by 9.6 cells (not only in the perturbed row), while with MUSCL the rows agree to 0.2 cells.
The 16 runs meet the robustness criterion; the odd-even spread is reported, not judged.

</details>

**Positivity.** MUSCL reconstructs the primitive variables with a TVD limiter, so each reconstructed density and pressure lies
between the two neighbouring cell values: with positive cells the reconstructed face states are positive by construction, and a
fallback to first order at those faces could never act. What remains is the update itself, which B0 did not break.

**Shock-face dissipation (`shock_blend`,** defined in [Parameters]({{root}}guide/parameters.html)**).** Blending a shock face toward HLL
removes the contact and shear waves that let row-to-row differences along a shock grow; the sensor reads only the face's own two
states, so the flux is still a function of (UL, UR) in every path.

* `verification/shock_blend.py` gates it: the odd-even spread falls from 9.6 to 0.5 cells
(first order) and from 0.2 to 0.05 (MUSCL), the Sod L1 error grows by 1.0 % and 2.1 %, and all 12 strong-shock tube runs still
pass.
* A sweep over 0.2 to 5 showed that only 0.2 brought the first-order spread under one cell; larger thresholds leave the
shock-face smear partly undissipated.
* The price: on meshes so coarse that a smooth flow changes pressure by 20 % per cell the
sensor fires there too (the tiny regression meshes of the vortex and manufactured solutions moved by 1e-3 to 1e-1); on the
validation meshes the observed orders are unchanged.
* The GUI exposes it as the checkbox "Shock-face dissipation" (on by default;
unticked writes `shock_blend = 0`).
* Measured with it off: a blunt-body cylinder at Mach 10 and 20 (400 x 600, MUSCL, WENO5-Z) keeps a
straight, symmetric bow shock, but the Woodward-Colella blast waves pass the self-convergence band in only 1 of 6 rounding-level
perturbations of the run (6 of 6 with it on; see `cases/blast-waves.md`), so the default stays on.

## Analysis layer (Python, no solver change)

NumPy only; SciPy is optional (Sobol sequences). Each module is verified against exact answers in
`cases/validation/check_analysis.py`.

### `fenice.uq`: sampling and sensitivity

| Function | Purpose |
|---|---|
| `grid`, `latin_hypercube` | Parameter samples |
| `saltelli` / `sobol_indices` | First-order and total indices |
| `sobol_bootstrap` | Percentile confidence intervals by resampling the base rows |
| `run_sweep` | Parallel runs, cached by the hash of case file, overrides and solver; one `summary.json` per run |

* **Samplers.** A sampler is any function `sampler(n, d, seed) -> array (n, d)`: a sampler from an external UQ package is used by passing
  that function, and the package itself is never imported or required (the Saltelli estimator is a few lines, checked against the
  analytic Ishigami indices).
* **Centring.** `sobol_indices` works on outputs centred by their mean (the first-order estimator is not shift-free at
  finite sample size).
* **Verified.** The Ishigami function is reproduced to 0.03 with 20000 random points, to under 0.001 with Sobol points; the 99 % intervals
  of the Ishigami indices contain the analytic values.
* **Worked studies.** [Sod]({{root}}cases/sod.html) (CFL, resolution, limiter on the L1
  error, quick) and [cylinder]({{root}}cases/cylinder.html) (`features/cylinder_sensitivity.py --full`: inlet speed, resolution, limiter on the Re = 40 drag; resolution and Re carry comparable variance at 6-12 cells per diameter).

### `fenice.modal`: POD and DMD

| Function | Purpose |
|---|---|
| `load_snapshots` | A `.pvd` series of `.vtr` or adaptive `.vtu` files, the latter resampled to the finest level; `tol` and the reported `jitter` for series that are uniform in time only to about $10^{-3}$ |
| `pod` | Snapshot method, weighted |
| `dmd` | Exact DMD |
| `delay_embed` | Time-delay DMD of a scalar record such as a lift signal |
| `export_modes_vtr` | Modes as VTK files |

* **Verified.** DMD
  recovers the exponents of a travelling wave, of a damped oscillation and of two damped oscillations in one delay-embedded
  record to $10^{-14}$; POD recovers the energies of two orthogonal modes to $10^{-15}$.
* **Sampling.** Snapshots must be sampled above the
  Nyquist rate of the dynamics (more than two per period): the application on the cylinder wake
  (`benchmarks/cylinder_modal.py`, [cylinder page]({{root}}cases/cylinder.html)) uses the run with 3.33 snapshots per period.

### `fenice.spectra`: spectra and dissipation

| Function | Purpose |
|---|---|
| `psd` (Welch, Hann, detrend) with `peaks` and `strouhal` | Signal spectra and the Strouhal number |
| `resample_uniform` | Uniform resampling of a record |
| `energy_spectrum` | Shell averaged, Parseval exact; the Taylor-Green field has all its energy in one shell |
| `helmholtz` | Solenoidal / dilatational split |
| exact enstrophy, `taylor_microscale`, `integral_scale`, `dissipation_spectrum` | Derived quantities of a shell spectrum |
| `numerical_dissipation` | $-dK/dt - 2\nu Z$ |
| `spectrum_1d` | Non-periodic lines, with a Hann window or a mirror extension |
| `resample_amr` | Adaptive meshes: resampling to a uniform grid over a region, which reports the cells it makes and the fraction of the region where leaves are coarser than the grid (there the field is a staircase, and its spectrum carries the steps) |

* **Verified.** On the Taylor-Green initial field the derived quantities equal the analytic values to $10^{-16}$,
  and on the exact decaying 2-D solution the numerical dissipation is below $10^{-5}$ of the total.
* **Windows.** The window lowers the leakage above four peak wavenumbers by $10^4$ for a
  sine of 3.37 periods, the mirror only by a factor 1.4, since it keeps the break of the slope.
* **Application** to the solver's output,
  with serial and MPI spectra identical: [Taylor-Green 3-D]({{root}}cases/taylor-green-3d.html).

Not provided: spectra written during the run (offline from snapshots is enough).
