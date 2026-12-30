---
title: Pitching airfoil - a NACA 0012 turned about its quarter chord
nav: Pitching airfoil (IBM, Re = 1000)
section: Test cases
order: 46
group: Bodies in the flow
thumb: img/covers/airfoil-pitch.webp cover
summary: An airfoil pitching nose-up on an adaptive mesh, and a sprung airfoil free to pitch.
---

> **Run it** (output in `results/`; [how to open it]({{root}}guide/getting-started.html#your-first-run)):
>
> * `build\release\fenice.exe --case "IBM Airfoil Pitch"`

A NACA 0012 at Re = $\rho\,u_{\rm in}\,c/\mu = 1000$ and Ma = 0.2 that rests at 0° until $t = 15$ (the wake develops), turns nose-up about its quarter chord to a higher angle and holds it. It exercises the
[moving immersed boundary]({{root}}ibm/moving-bodies.html) with a prescribed rotation on an [adaptive mesh]({{root}}modules/AMR.html), and it is the reference for what the wall should reproduce after the motion stops: a static airfoil at the final angle.
Lengths are in chords, times in $c/u_{\rm in}$; the box is $12c \times 6c$ with the quarter chord at $(3c, 3c)$, a velocity inlet on the left, the
[non-reflecting outlet]({{root}}modules/Boundaries.html#non-reflecting-outlet) on the right and slip walls three chords above and below (a blockage of 1/6).

The rotation is set by three keys: `ibm_omega` [rad per unit time, negative = nose-up], `ibm_omega_from` and `ibm_omega_until` (see [Moving bodies]({{root}}ibm/moving-bodies.html#kinematics)). The default is the fast pitch-up of the figures below, 0 to 15° in 1.5 time units:

```powershell
# fast pitch-up to 15 degrees
build\release\fenice.exe --case "IBM Airfoil Pitch"
# slow pitch-up to 6 degrees (1 degree per time unit)
build\release\fenice.exe --case "IBM Airfoil Pitch" --set ibm_omega=-0.017453292519943 --set ibm_omega_until=21
# the static airfoil at 6 degrees
build\release\fenice.exe --case "IBM Airfoil Pitch" --set ibm_omega=0 --set ibm_omega_from=0 --set ibm_omega_until=0 --set ibm_aoa=6
# the resolution of the results below
build\release\fenice.exe --case "IBM Airfoil Pitch" --set amr_max_level=3
```

The base mesh is $720 \times 360$ (60 cells per chord). The default has two refinement levels (240 cells per chord at the body, which is always at the finest level); the results below use three (480 cells per chord, about 3·10⁵ leaves).
A run to $t = 45$ at three levels takes 1.1 to 1.2 h on 8 cores of the workstation (16 threads); the same run at two levels takes 21 min.

## Default parameters

{{defaults:IBM Airfoil Pitch}}

## Static airfoil

The static airfoil at five angles (three levels, run to $t = 40$; 3°, 6° and 10° continued to $t = 100$). Means and oscillation amplitudes (half the peak-to-peak) over the last 10 time units of each run:

| angle | $C_l$ | $C_l$ amplitude | $C_d$ | $C_d$ amplitude | $C_m$ (quarter chord) |
|---:|---:|---:|---:|---:|---:|
| 0° | 0.0000 | 0.0000 | 0.1228 | 0.0014 | 0.0000 |
| 3° | 0.1610 | 0.057 | 0.1257 | 0.0033 | +0.0079 |
| 6° | 0.2836 | 0.060 | 0.1352 | 0.0057 | +0.0147 |
| 10° | 0.4278 | 0.029 | 0.1724 | 0.0046 | +0.0107 |
| 15° | 0.7073 | 0.246 | 0.2929 | 0.0444 | −0.0425 |

At 0° the lift is zero to round-off ($|\overline{C_l}| = 6\cdot10^{-16}$): the symmetric airfoil in a symmetric box gives a symmetric flow.

<figure>
<img src="{{root}}img/airfoil_pitch_polar.svg">
<figcaption>Static polar of the NACA 0012 at Re = 1000. Markers: means over the last 10 time units of each run; bars: oscillation amplitude in that window. The red triangle is the slow pitch-up
to 6° after the hold (below). The dotted line marks 8°, near which published two-dimensional studies of this flow report the onset of unsteadiness (free air, incompressible: the comparison is qualitative here, with
slip walls at ±3 chords and Ma = 0.2).</figcaption>
</figure>

**Steady below, shedding above.** At 3°, 6° and 10° the lift oscillation that follows the impulsive start decays; at 15° it settles into a vortex street.

<figure>
<img src="{{root}}img/airfoil_pitch_decay.svg" class="w-70">
<figcaption>Amplitude of the lift oscillation (half the peak-to-peak) in windows of 10 time units, after the impulsive start of the static runs. 3°, 6° and 10° decay; 15° is a sustained cycle
(amplitude 0.25 and $f\,c/u_{\rm in} = 0.70$).</figcaption>
</figure>

| angle | amplitude, $t = 30$–40 | $t = 60$–70 | $t = 90$–100 |
|---:|---:|---:|---:|
| 3° | 0.084 | 0.063 | 0.057 |
| 6° | 0.131 | 0.082 | 0.060 |
| 10° | 0.120 | 0.054 | 0.029 |
| 15° | 0.246 | – | – |

The mean lift does not move while the oscillation decays (0.161, 0.284, 0.428). At 3° the decay has slowed to about 0.3 % per time unit by $t = 100$, so that run has not reached a steady state in the window; at 6° and 10° the amplitude is still falling.
The transition from decaying to sustained oscillation lies between 10° and 15°: the angles in between were not run, so the onset is not bracketed.

**The oscillation at $f\,c/u_{\rm in} = 2.7$ is acoustic.** The decaying oscillation at 3°, 6° and 10° has the same dominant frequency, 2.7 (at 10° the dominant peak moves to 0.9 once the amplitude is small, after $t = 70$). It is not vortex shedding: it does not depend on the remesh interval (`amr_refine_every` 5 or 10: same frequency, same amplitude to four digits) or on the time step (the whole 6° run at CFL 0.5 and at CFL 0.25: the same dominant frequency and amplitudes within 0.3 % in every window up to $t = 40$), but it scales with the sound speed. At Ma = 0.3 the 6° run oscillates at $f\,c/u_{\rm in} = 1.8$ over $t = 10$-20, against 2.7 at Ma = 0.2, so $f\,\mathrm{Ma} = 0.54$ in both and the wavelength is $1/(f\,\mathrm{Ma}) = 1.85$ chords. The mean lift hardly changes (0.281 at Ma = 0.3, 0.286 at Ma = 0.2 over the same window). The acoustic path that sets the 1.85 chords is not identified.

## Pitching: the moving wall

Both runs below start at 0° and hold the final angle. The wall velocity of the rotation enters the ghost-cell fill, and the geometry is rebuilt as the body turns.

**Slow pitch-up to 6°** ($t = 15$ to 21, 1° per time unit). After the hold the flow settles on the static 6° solution: $C_l = 0.2829$ against 0.2835 (0.19 %) and $C_d = 0.1352$ against 0.1353 (0.06 %), over $t = 35$–45.
Going from two to three levels changes the settled loads by 1.05 % ($C_l$) and 0.79 % ($C_d$). During the ramp $C_l$ runs above the static polar at the instantaneous angle, by 0.055 on average and 0.104 at the end of the ramp: the lag of an unsteady
flow behind the quasi-steady value.

<figure>
<img src="{{root}}img/airfoil_pitch_slow.png">
<figcaption>Slow pitch-up from 0 to 6° ($t = 15$ to 21), at two and three levels. Top left: angle. Top right and bottom left: $C_l$ and $C_d$ against the static 6° values (dotted). Bottom right: $C_l$ against the angle
during the ramp, with the static polar.</figcaption>
</figure>

**Fast pitch-up to 15°** ($t = 15$ to 16.5, 10° per time unit). The airfoil goes through a **dynamic stall**. While it turns the flow stays attached and the lift rises past the static value. The flow then leaves the upper side and a vortex rolls up over the rear half; as long as it grows the lift stays high, 1.04 on average
over $t = 17$ to 19 against the static mean of 0.71, with $C_d$ up to 0.40 against 0.29. From $t = 19$ a vortex of the opposite sign forms at the trailing edge and the lift collapses, down to 0.24 at $t = 20$. The flow then turns into the shedding of the static
15° airfoil: over $t = 30$ to 45 the mean $C_l$ is 0.716 against 0.707 and the mean $C_d$ 0.292 against 0.293. This is an effect of the motion: at rest the mean lift still rises with the angle up to 15° ([static polar](#static-airfoil)).

<figure>
<img src="{{root}}img/airfoil_pitch_stall.webp" alt="Lift against time with four marks, and the vorticity at the four times: attached flow at 0 degrees, attached flow while turning, a vortex growing over the rear half with high lift, a second vortex at the trailing edge at the lift minimum">
<figcaption>Dynamic stall: $C_l$ (dotted: the static mean at 15°) and the vorticity at the four marked times.</figcaption>
</figure>

<figure>
<img src="{{root}}img/airfoil_pitch_lift.webp" alt="Animation of the vorticity around the pitching airfoil with the lift coefficient drawn as it develops">
<figcaption>The same motion with the lift as it develops.</figcaption>
</figure>

The narrow spike at $t = 16.25$ ($C_l = 1.44$, 0.1 time units wide) is not the vortex but an echo: the sudden start of the rotation sends a pressure pulse to the slip walls, three chords away, and the pulse is back at the airfoil after
$6c$ at the speed of sound ($5\,u_{\rm in}$), 1.2 time units later. The jumps at $t = 15$ and 16.5 are the sudden start and stop themselves.

<figure>
<img src="{{root}}img/airfoil_pitch_fast.svg" alt="Angle, lift, drag and moment coefficients of the fast pitch-up from t = 14 to 45">
<figcaption>Fast pitch-up from 0 to 15° ($t = 15$ to 16.5), then hold. Angle, $C_l$, $C_d$ and $C_m$; the dotted lines are the means of the static 15° run.</figcaption>
</figure>

<figure>
<img src="{{root}}img/airfoil_pitch_vorticity.gif">
<figcaption>Vorticity (red: counter-clockwise) after the fast pitch-up, $t = 14$ to 27: the leading-edge vortex and the starting wake, then the vortex street at 15° (three levels).</figcaption>
</figure>

## Adaptive mesh

The airfoil is kept at the finest level and the indicator (`density+velocity`) follows the shear layers and the vortices, so the refined region turns with the airfoil and then trails the leading-edge vortex. At $t = 20$, with the vortices over the airfoil and at its trailing edge,
the mesh has 324 870 leaves: 256 777 at level 0, 3 423 at level 1, 11 878 at level 2 and 52 792 at level 3. A uniform mesh at the finest resolution would have $720 \times 360 \times 64 = 16.6$ million cells, so the leaves are 2 % of it.

<figure>
<img src="{{root}}img/airfoil_pitch_mesh.gif">
<figcaption>The leaves around the airfoil during the fast pitch-up, $t = 14$ to 34. Colour: refinement level (white: level 0, then three darker blues; the airfoil is black); the lines are the leaf edges.</figcaption>
</figure>

## What the runs check

| Check | Result |
|---|---|
| symmetry at 0° | $\overline{C_l} = -6\cdot10^{-16}$ |
| rest phase of the pitching runs equals the static 0° run | identical (difference 0) |
| the moving wall after the hold equals the static wall at the same angle | $C_l$ 0.19 %, $C_d$ 0.06 % (slow run, 6°) |
| mesh: two levels against three, settled loads | $C_l$ 1.05 %, $C_d$ 0.79 % |

The static runs and the slow pitch-up are workstation runs (24 cores), the fast pitch-up a desktop run; the case is not part of the automatic checks. The prescribed-rotation schedule itself is covered by a unit test and by the serial / MPI checks of
`features/ibm_wall.py --check` ([Moving bodies]({{root}}ibm/moving-bodies.html#validation)).

**Limits.** Slip walls at ±3 chords and Ma = 0.2 differ from the free-air incompressible set-up of most published results; the rotation starts and stops impulsively (constant rate); the angle at the start of the rotation is exactly 0.

## A sprung airfoil free to pitch

The pitch can also be left to the flow: `ibm_inertia` ($I$, about the quarter chord), a torsional spring `ibm_stiff_theta` ($K$, rest position at `ibm_aoa`) and `ibm_damp_theta` make the airfoil a one-degree-of-freedom
[driven body]({{root}}ibm/moving-bodies.html#the-coupled-system), $I\ddot\theta = M_f - K\theta - c\,\dot\theta$ ($M_f$: the moment of the flow about the quarter chord, positive nose-up on the airfoil). Here $I = 0.5$, no structural damping, the airfoil at
0° released with $\dot\theta = 0.1$ (`ibm_omega` is then the initial spin; the angle in the figure is positive nose-down, like the monitor's `body_angle`):

```powershell
build\release\fenice.exe --case "IBM Airfoil Pitch" --set ibm_omega=0.1 --set ibm_omega_from=0 --set ibm_omega_until=0 --set ibm_aoa=0 `
  --set ibm_inertia=0.5 --set ibm_stiff_theta=1 --set t_end=30 --set nx=360 --set ny=180 --set amr_max_level=2
```

<figure>
<img src="{{root}}img/airfoil_pitch_response.svg">
<figcaption>The pitch angle of the sprung airfoil after a release at 0°, for four spring stiffnesses; base mesh $360\times180$ (30 cells per chord), one refinement level (solid) and two (dashed, for $K = 0.3$ and 1).</figcaption>
</figure>

| $K$ | behaviour | period | peak ratio per half period | $\zeta$ | $K_{\rm eff}$ |
|---:|---|---:|---:|---:|---:|
| 0.05 | statically divergent: settles at 8.9° | | | | |
| 0.1 | creeps back and stops at 1.7° (0.9°) | | | | |
| 0.3 | damped oscillation | 7.5 (9.2) | 0.41 (0.31) | 0.27 (0.35) | 0.38 (0.27) |
| 1 | damped oscillation | 4.73 (4.74) | 0.72 (0.70) | 0.11 (0.11) | 0.89 (0.89) |

(Two levels in brackets.) At $K=1$ the two meshes agree within 1 % in the period. At $K=0.3$ they do not (18 % apart, outside the 5 % the study asks for): the motion is
nearly gone after two swings, and the period rests on peaks of a few hundredths of a degree. With no structural damping all of the damping is aerodynamic: the pitch is damped by the flow, with $\zeta \approx 0.1$ at $K = 1$ and more at the lower frequency. The flow also has a stiffness, destabilising: from the static polar above
($C_m = +0.0079$ at 3°) $K_a = -\mathrm{d}C_m/\mathrm{d}\theta \cdot q c^2 = -0.075$, and the response at $K = 1$ gives $K_{\rm eff} - K = -0.11$ on both meshes. A spring weaker than $0.075$ cannot hold the airfoil at 0°: $K = 0.05$ leaves it at 8.9°. $K = 0.1$ is so near
that boundary that a small moment decides where the airfoil stops: 1.7° on the coarse mesh, outside the 1° the study asks for, and 0.9° on the finer one (`features/ibm_pitch_response.py`).

**This is not flutter.** One pitch degree of freedom about the quarter chord is damped by the flow; flutter needs the pitch to be coupled to a plunge ([below](#pitch-and-plunge-flutter)). A run at 15° with the same spring is a stall-driven problem and needs the three levels of the results above: on a $30$-cells-per-chord base mesh with one level the static 15° airfoil itself fails (an unphysical load at about $t = 50$), so no response at that angle is reported here.

## Pitch and plunge: flutter

With the plunge free as well, and the centre of mass behind the elastic axis (`ibm_cm_x`, see [Moving bodies]({{root}}ibm/moving-bodies.html#the-coupled-system)), the airfoil is the typical section of flutter. Here: $m=4$,
$I=0.5$ about the quarter chord, the centre of mass $0.15\,c$ behind it, springs in plunge and pitch with uncoupled frequencies in the ratio $\omega_h/\omega_\theta=0.5$, a stiff spring in $x$, no structural damping, released at 0° with
$\dot\theta=0.05$. The reduced velocity $U^*=u_{\rm in}/(b\,\omega_\theta)$, $b=c/2$, is set by the springs ($K_\theta=I\omega_\theta^2$, $K_h=m\omega_h^2$). At $U^*=2$:

```powershell
build\release\fenice.exe --case "IBM Airfoil Pitch" --set ibm_omega=0.05 --set ibm_omega_from=0 --set ibm_omega_until=0 --set ibm_mass=4 --set ibm_inertia=0.5 `
  --set ibm_cm_x=0.15 --set ibm_cm_y=0 --set ibm_stiff_theta=0.5 --set ibm_stiff_y=1 --set ibm_stiff_x=100 --set t_end=40 --set nx=360 --set ny=180 --set amr_max_level=1
```

<figure>
<img src="{{root}}img/airfoil_pitch_flutter.svg">
<figcaption>Plunge and pitch of the sprung section at four reduced velocities, each to the end of its run; base mesh $360\times180$ with one refinement level (colour) and, for $U^*=1.5$ and 2, two (dashed).</figcaption>
</figure>

<figure>
<img src="{{root}}img/airfoil_pitch_flutter_motion.webp" alt="The airfoil heaves and pitches with growing amplitude and sheds vortices from its nose">
<figcaption>Flutter at $U^*=2$, $t = 12$ to 40: vorticity (red: counter-clockwise) and the motion so far. At large angles the flow leaves the nose and rolls up into a vortex over the airfoil. The run is the case
<code>Example Flutter</code> ([Examples]({{root}}guide/examples.html#an-airfoil-that-flutters)).</figcaption>
</figure>

| $U^*$ | pitch peaks, factor per half period: one level (two) | $\omega/\omega_\theta$ | behaviour |
|---:|---:|---:|---|
| 1 | 0.87 | 1.07 | decays |
| 1.5 | 0.91 (0.82) | 0.81 (0.95) | decays |
| 2 | 1.36 (1.39) | 0.86 (0.85) | grows: flutter |
| 3 | | | grows faster, 72° of pitch by $t=30$ |

The reference is our evaluation of Theodorsen's loads on the thin section (inviscid, incompressible, free air; harmonic motion, a scan in the reduced frequency): flutter at $U^*=1.70$ with $\omega/\omega_\theta=0.87$. The runs decay at 1.5 and grow at 2, at a frequency of $0.86\,\omega_\theta$. The comparison is not a
validation of the onset: it only brackets it, and the flow here is viscous ($Re=1000$), compressible ($Ma=0.2$) and between slip walls three chords away. The factors at small amplitude come from few peaks, and those at $U^*=1.5$ differ between the two
meshes. A growing oscillation is not followed to saturation: it ends the run when the airfoil reaches a wall (at $U^*=3$ near $t=65$). The study is `features/ibm_flutter.py`.
