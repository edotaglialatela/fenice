---
title: Moving bodies and fluid-structure coupling
nav: Moving bodies and FSI
section: Immersed boundary
order: 20
---

> **In short.** The body can follow a prescribed path, or be a rigid body driven by the flow: mass $m$, spring $K$, damper $C$ and weight, advanced by the force the
> fluid exerts on it. Fluid and body are coupled explicitly, once per step. The [wall]({{root}}ibm/wall.html#moving-bodies) follows the body conservatively, and every run (serial, any rank count,
> uniform or adaptive mesh) gives the same bits.

## Kinematics

The body has a pose, the position of its reference point $\mathbf x_b(t)$ (its placement at $t=0$: `ibm_cx`, `ibm_cy`, `ibm_cz`) and, for a polygon, an angle $\theta(t)$ about the pivot
$\mathbf x_p$ (the quarter chord of an airfoil). The surface moves as a rigid body, so the wall velocity that enters the [wall]({{root}}ibm/wall.html) is

$$\mathbf u_w(\mathbf x,t)=\mathbf U_b(t)+\Omega(t)\,\hat{\mathbf z}\times(\mathbf x-\mathbf x_p),\qquad \mathbf U_b=\dot{\mathbf x}_b,\ \ \Omega=\dot\theta .$$

**Prescribed motion:** $\mathbf x_b = \mathbf x_b(0) + \mathbf U t$ and $\theta=\Omega t$ with constant $\mathbf U=$ (`ibm_vx`, `ibm_vy`, `ibm_vz`) and $\Omega=$ `ibm_omega`. Any
nonzero value makes the body move. A circle only translates. A sphere also spins, about any axis through its centre: with $\boldsymbol\Omega=$ (`ibm_omega_x`, `ibm_omega_y`, `ibm_omega`) the wall velocity is

$$\mathbf u_w=\mathbf U_b+\boldsymbol\Omega\times(\mathbf x-\mathbf x_b),$$

the sphere itself does not change, so a spin only changes the velocity of the wall (and of the cells inside the body).

A **body read from an STL file** (`ibm_shape = "Surface"`) translates and turns in any direction. It turns about the axis $\boldsymbol\Omega/|\boldsymbol\Omega|$ through its pivot, which is the origin of the file
(placed at `ibm_cx`, `ibm_cy`, `ibm_cz`): choose that origin in the drawing (a body free to turn turns about its centre of mass instead, see below). The wall velocity is that of the sphere with the pivot in place of the centre, and the triangles turn with it by the angle $|\boldsymbol\Omega|\,t$.
Every pose is computed from the placed body, never from the pose before it, so no error builds up over many steps.

The rotation can be limited in time (all its components): with `ibm_omega_from` $=t_0$ and `ibm_omega_until` $=t_1$ the angle is
$\theta(t)=\Omega\,\bigl(\min(\max(t,t_0),t_1)-t_0\bigr)$ and $\Omega(t)=\Omega$ only for $t_0\le t<t_1$: the body rests, turns, and holds the new angle (`ibm_omega_until = 0`: it never stops).
A nose-up pitch is clockwise, so `ibm_omega` is negative. The case [`IBM Airfoil Pitch`]({{root}}cases/airfoil-pitch.html) uses it for a NACA 0012 at Re = 1000 that rests at 0 degrees, pitches to 15 degrees and holds.

<img src="{{root}}img/ibm_kinematics.svg">

*Left: the wall velocity $\mathbf u_w$ along the surface of an airfoil that rises at $\mathbf U_b$ and pitches nose up ($\Omega<0$) about its quarter chord. Right: the angle of a limited rotation: at rest until $t_0$, turning at $\Omega$ until $t_1$, then held.*

## The coupled system

With a body driven by the flow (`ibm_mass` $= m > 0$) the unknowns are the fluid state $\mathbf U(\mathbf x,t)$ on the moving domain $\Omega_f(t)=\Omega\setminus\Omega_b(t)$ and the body
state $(\mathbf x_b,\mathbf U_b)$. The system solved is

$$\begin{aligned}
&\partial_t \mathbf U + \nabla\!\cdot\!\mathbf F(\mathbf U) = \nabla\!\cdot\!\mathbf F_v(\mathbf U,\nabla\mathbf U) + \rho\,[0,\ \mathbf g,\ \mathbf u\!\cdot\!\mathbf g]^\top && \text{in } \Omega_f(t),\\
&\mathbf u=\mathbf U_b\ \ (\text{no-slip}),\quad (\mathbf u-\mathbf U_b)\!\cdot\!\mathbf n=0\ \ (\text{slip}) && \text{on } \Gamma(t)=\partial\Omega_b(t),\\[4pt]
&m\,\dot{\mathbf U}_b = \mathbf F_f(t) - \mathsf K\,(\mathbf x_b-\mathbf x_b(0)) - \mathsf C\,\mathbf U_b + m\,\mathbf g, \qquad \dot{\mathbf x}_b=\mathbf U_b, &&\\
&\mathbf F_f=-\oint_{\Gamma(t)}\bigl(p\,\mathbf n-\boldsymbol\tau\,\mathbf n\bigr)\,\mathrm dS, &&
\end{aligned}$$

with $\mathbf g$ the gravity of `use_bodyforce` (zero without it), $\mathsf K=\operatorname{diag}(k_x,k_y,k_z)$ and $\mathsf C=\operatorname{diag}(c_x,c_y,c_z)$. The two
subsystems communicate through the surface only: the fluid sees the pose $\mathbf x_b(t)$ (the shape of $\Omega_f$) and the velocity $\mathbf U_b(t)$ (the wall condition); the body sees the load $\mathbf F_f$.

**A rotation driven by the flow** (`ibm_inertia` $=I>0$: a polygon or a cylinder in 2-D, a sphere in 3-D) adds the angle $\theta$ about the pivot $\mathbf x_p$ (`ibm_cx`, `ibm_cy`) to the body state:

$$I\,\ddot\theta = M_f(t) - k_\theta\,\theta - c_\theta\,\dot\theta,\qquad M_f=-\oint_{\Gamma(t)}(\mathbf x-\mathbf x_p)\times\bigl(p\,\mathbf n-\boldsymbol\tau\,\mathbf n\bigr)\,\mathrm dS ,$$

the moment of the same wall load, summed over the cut cells about the pivot of the current pose in the same order as the force. The body is either pinned at its placement (`ibm_mass` $=0$:
it only turns, about the pivot) or free to translate too: a cylinder or a sphere about its centre of mass (the two motions are not coupled), or, in 2-D, any body whose centre of mass is given relative to the pivot (`ibm_cm_x`, `ibm_cm_y`).

**A centre of mass away from the pivot** (the typical section of pitch and plunge). The state stays that of the pivot, $\mathbf x_p$ and $\theta$; with $\mathbf r(\theta)$ the vector from the pivot to the centre of mass, $\mathbf F$ the load of the flow plus the
springs and dampers at the pivot, $M_p$ the moment of the flow about the pivot minus $k_\theta\theta+c_\theta\Omega$, and $I_p$ the inertia about the pivot (`ibm_inertia`), Newton's and Euler's laws about the centre of mass give

$$
\dot\Omega=\frac{M_p-(\mathbf r\times\mathbf F)_z}{I_p-m|\mathbf r|^2},\qquad \ddot{\mathbf x}_p=\frac{\mathbf F}{m}+\mathbf g-\dot\Omega\,\hat{\mathbf z}\times\mathbf r+\Omega^2\mathbf r,
$$

both evaluated at the start of the step and advanced by the same law as above (the weight acts at the centre of mass). The loads are those already summed, so serial and MPI runs agree bit for bit.

A **sphere** has the isotropic inertia $I$ and no angle (its geometry does not change): the state is the angular velocity vector $\boldsymbol\Omega=(\Omega_x,\Omega_y,\Omega_z)$, started from (`ibm_omega_x`, `ibm_omega_y`, `ibm_omega`),
$I\,\dot{\boldsymbol\Omega}=\mathbf M_f-c_\theta\boldsymbol\Omega$ (no gyroscopic term, as $I$ is a scalar; no spring: `ibm_stiff_theta` is rejected), and the three moments are summed in the same global order.

**A surface from an STL file free to move and turn** takes one number, its density $\rho_b=$ `ibm_density`. The mass, the centre of mass and the inertia tensor $\mathsf I_b$ about it are the exact
integrals over the volume inside the surface (cavities do not count; the run prints them). The body translates with, and turns about, its centre of mass, so the two motions are not coupled. The state of the rotation is
the angular momentum $\mathbf L$ about that centre and the turn from the placement, a unit quaternion $q$ with the rotation matrix $\mathsf R(q)$:

$$\dot{\mathbf L}=\mathbf M_f-c_\theta\boldsymbol\Omega,\qquad \boldsymbol\Omega=\mathsf R\,\mathsf I_b^{-1}\mathsf R^\top\mathbf L,\qquad \dot q=\tfrac12\,\boldsymbol\Omega\,q .$$

The gyroscopic terms are in the second relation, and without a torque $\mathbf L$ is constant to the last bit. (`ibm_vx`, `ibm_vy`, `ibm_vz`) and (`ibm_omega_x`, `ibm_omega_y`, `ibm_omega`) are the initial velocity of the centre of mass and
the initial spin; springs and dampers act on the centre of mass, `ibm_damp_theta` on the spin. With `ibm_mass` in place of the density the body only translates and keeps its attitude. The monitor holds the displacement of the
centre of mass, the velocities and the quaternion (`body_q0` to `body_q3`, scalar first); its moment coefficient is about the centre of mass.

<img src="{{root}}img/ibm_coupling.svg">

*The coupled system. The body hands the fluid its pose and velocity, and the fluid hands the body its load. The spring, damper and weight act on the body only. Buoyancy needs no term of its own: it is part of the pressure load $\mathbf F_f$.*

| Symbol | Key | Meaning |
|---|---|---|
| $m$ | `ibm_mass` | mass [kg per unit depth in 2-D, kg in 3-D: a body extruded along z has the mass of the depth $L_z$, as its loads are totals over $L_z$]; $>0$ switches the mode on |
| $\mathbf U_b(0)$ | `ibm_vx`, `ibm_vy`, `ibm_vz` | initial velocity (the prescribed velocity when $m=0$) |
| $\mathsf K$ | `ibm_stiff_x`, `ibm_stiff_y`, `ibm_stiff_z` | spring stiffness, force $-k\,(x_b-x_b(0))$ toward the placement |
| $\mathsf C$ | `ibm_damp_x`, `ibm_damp_y`, `ibm_damp_z` | damping, force $-c\,U_b$ |
| $\mathbf g$ | `gx`, `gy`, `gz` with `use_bodyforce` | weight $m\mathbf g$ on the body, and the gravity of the fluid |
| $I$ | `ibm_inertia` | moment of inertia about the pivot [kg m$^2$ per unit depth]; $>0$ frees the rotation; `ibm_omega` is then its initial angular velocity |
| $\rho_b$ | `ibm_density` | density of a surface from an STL file [kg m$^{-3}$]; $>0$ frees its translation and its rotation about every axis |
| $k_\theta$, $c_\theta$ | `ibm_stiff_theta`, `ibm_damp_theta` | torsional spring (moment $-k_\theta\theta$ toward the placement) and damper (moment $-c_\theta\dot\theta$) |

**Buoyancy needs no model.** In a gas at rest, $\nabla p_0=\rho_0\mathbf g$, the pressure part of $\mathbf F_f$ is $-\oint p_0\,\mathbf n\,\mathrm dS=-\int_{\Omega_b}\nabla p_0\,\mathrm dV=-\rho_c V\,\mathbf g$
($\rho_c$: the gas density at the body, $V$: its volume), Archimedes' principle; the solver adds only the weight $m\mathbf g$. The net force is $(m-\rho_c V)\,\mathbf g$.

## One step

Let $\mathbf x_b^n,\mathbf U_b^n$ be the body at the start of step $n$ and $\Delta t=t^{n+1}-t^n$.

<img src="{{root}}img/ibm_step.svg">

*One coupled step. The fluid advances with the body frozen at its state at $t^n$. The load is read from the first stage, and only then does the body advance. The fluid is not solved again with the new pose within the step.*

1. **Pose.** The pose is fixed during the step, at the pose the wall was last built at. A body may not travel more than half a cell in a step (with a rotation,
   $\Delta t\,|\Omega|\,r_{\max}$ counts, $r_{\max}$ the largest distance of the body from its pivot; for a surface from a file, the largest move of a corner); otherwise the run stops (lower the CFL number).
2. **Fluid step.** The usual Runge-Kutta step with the wall at $\mathbf x_b^n$, moving at the rigid velocity of $\mathbf U_b^n$ (and $\Omega^n$).
3. **Loads.** $\mathbf F_f^n=\sum_{c\ \rm cut}\bigl(p_w\mathbf L_c-\boldsymbol\tau_w\mathbf L_c\bigr)$, the [wall's loads]({{root}}ibm/wall.html#loads-on-the-body) of the first Runge-Kutta stage (with AMR, of the first stage of each finest substep:
   the body advances after every one of them). The wall terms are summed in the serial order on every rank, so every rank adds the same bits and advances its own copy of the body identically.
4. **Body update.** With $\mathbf a^n=\bigl(\mathbf F_f^n-\mathsf K(\mathbf x_b^n-\mathbf x_b(0))-\mathsf C\mathbf U_b^n\bigr)/m+\mathbf g$ and $r=\Delta t^n/\Delta t^{n-1}$ (Adams-Bashforth 2 for a variable step; Euler on the first step and after a step more than twice the previous one):

$$\mathbf U_b^{n+1}=\mathbf U_b^n+\Delta t\Bigl[\bigl(1+\tfrac r2\bigr)\mathbf a^n-\tfrac r2\,\mathbf a^{n-1}\Bigr],\qquad
\mathbf x_b^{n+1}=\mathbf x_b^n+\tfrac{\Delta t}{2}\bigl(\mathbf U_b^n+\mathbf U_b^{n+1}\bigr).$$

A driven rotation is advanced by the same law, with $\alpha^n=(M_f^n-k_\theta\theta^n-c_\theta\Omega^n)/I$ in place of $\mathbf a^n$ and $\theta,\Omega$ in place of $\mathbf x_b,\mathbf U_b$ (a sphere: each component of $\boldsymbol\Omega$).
A free surface from a file: the same law advances each component of $\mathbf L$; the body then turns by the vector $\tfrac{\Delta t}2(\boldsymbol\Omega^n+\boldsymbol\Omega^{n+1})$, the second one from $\mathbf L^{n+1}$ and a predicted turn.
5. **Move.** The wall is built again at the new pose and the states are carried over to it conservatively: the swept volume of every face, the cells the body covers and uncovers
   ([the wall's move]({{root}}ibm/wall.html#moving-bodies)).

The coupling is explicit and loose: one fluid solve per step, no sub-iterations. It is stable for the bodies tested, down to a mass of 0.3 times that of the fluid the body displaces. The body law is integrated with a second-order scheme; the order of the coupled
system as a whole is not established. The body runs with a Runge-Kutta or Euler time scheme, without `positivity_fallback`.

**A light rotating body.** The torque of a body turning in a viscous fluid has no inertial part (a sphere or a cylinder has no added moment of inertia: the torque grows only like $\sqrt{s}$ at high
frequency, a history term), yet the explicit coupling is unstable for a light enough body. Measured on a disk released with a spin: at CFL 0.4 it is stable down to $\rho_b/\rho\approx0.4\,h/R$ ($h$: cell size, $R$: radius)
and at 20 cells per diameter follows the exact angular velocity to 1 % of its initial value (from $t=0.01$ on; 4.5 % at 10 cells per diameter); below that it grows without bound. A smaller CFL number lowers the threshold (at $h/R=0.1$ a disk of $\rho_b/\rho=0.02$ is stable and accurate at CFL 0.2 and
diverges at CFL 0.4), so a lighter body needs a smaller time step or an implicit coupling (not built).

## What is supported

| Body | Mesh | Prescribed | Driven by the flow |
|---|---|---|---|
| cylinder, airfoil | uniform, 2-D (serial, MPI) | translation, rotation (polygon) | translation; rotation (pinned, or with free translation about a pivot on or off the centre of mass) |
| cylinder, airfoil | adaptive, 2-D (serial, MPI) | translation, rotation (polygon) | translation; rotation (pinned, or with free translation about a pivot on or off the centre of mass) |
| sphere | uniform, 3-D (serial, MPI) | translation, spin about any axis | translation; spin about any axis |
| sphere | adaptive, 3-D octree (serial, MPI) | translation, spin about any axis | translation; spin about any axis |
| surface from an STL file | uniform, 3-D, and octree (serial, MPI) | translation in any direction, rotation about any axis through the file's origin | translation in any direction; translation and rotation about every axis through the centre of mass |
| cylinder, airfoil extruded along z | uniform, 3-D, and octree (serial, MPI) | translation in x and y, rotation about z (polygon) | translation in x and y; rotation about z (pinned, or with free translation about a pivot on or off the centre of mass) |

Not available: a surface from an STL file driven about a fixed point or axis (a hinge), a centre of mass away from the pivot for a sphere, a body extruded along z moving along z, `positivity_fallback` with a body driven by the flow.
On the adaptive mesh the wall follows the body after every substep of the finest level, and a body driven by the flow advances its law after every one of those substeps.

**Checkpoints.** The checkpoint keeps the pose the geometry was last built at (a surface from a file: also its turn in space) and, for a driven body, its position, velocity and last acceleration, and for a driven rotation its angle, angular velocity and last angular acceleration and for a free surface its turn, angular momentum and last torque (the key `body_pose`). A resumed run continues bit
for bit, also on another rank count.

## Validation

Two reference problems have a closed-form answer through the added-mass oscillator: the fluid moving with a slowly accelerating body behaves as an extra inertia $m_a$ (cylinder
$\rho\pi R^2$ in an incompressible fluid, $1.0535\,\rho\pi R^2$ at $kR=0.169$ in a gas; sphere $\tfrac12\rho V$),

$$(m+m_a)\,\ddot x + k\,x = 0 \ \ \Rightarrow\ \ \omega^2=\frac{k}{m+m_a},\qquad\qquad (m+m_a)\,\ddot{\mathbf x}=-(m-\rho_cV)\,\mathbf g .$$

In a gas the added mass of a body started impulsively or released builds up over the acoustic time, so for the cylinder the studies compare with the
exact linear response instead: the added mass $m_a(s)=\rho\pi R^2\,K_1(x)/\bigl(xK_0(x)+K_1(x)\bigr)$, $x=sR/c$, in
$\hat x=m v_0/\bigl(s^2(m+m_a(s))+k\bigr)$ (spring) and $\hat y=F/\bigl(s^3(m+m_a(s))\bigr)$ (a force step), inverted numerically (`fenice.exact`).

| Study | What it checks |
|---|---|
| `features/ibm_wall.py --check` | serial $=$ 2-7 ranks bit for bit, uniform and adaptive (quadtree and octree), prescribed and driven bodies (a sphere with strips along y and along x); a sphere started in a gas at rest on the octree against the uniform mesh of its finest resolution (the 40-step mean of the force within 2 % of the peak); resume with `--only resume` |
| `features/ibm_spring.py` | a cylinder on a spring started impulsively, against the exact linear response: frequency within 0.32 %, rms error of the trajectory within 1.5 % of the amplitude at 20 cells per diameter (1.1 % at 40), stable down to $m=0.3\rho V$ |
| `features/ibm_gravity.py`, `ibm_gravity3d.py` | bodies released in a stratified isothermal gas at mass ratios 3, 1 and 0.5: the cylinder against the exact linear response of a force step, the sphere against $(m+m_a)\ddot{\mathbf x}=-(m-\rho_cV)\mathbf g$ |
| `features/ibm_spin_sphere.py` | a sphere spun up in a viscous gas at rest: the torque against the exact Stokes transient (within 2 % at 10 cells per diameter), spin about x and y equal to spin about z with the axes relabelled (roundoff) |
| `features/ibm_flutter.py` | pitch and plunge of a sprung NACA 0012: decay at the reduced velocity 1.5, growth at 2, against the inviscid flutter boundary 1.70 (reported, not gated) ([pitching airfoil]({{root}}cases/airfoil-pitch.html#pitch-and-plunge-flutter)) |
| `features/ibm_pitch_response.py` | a sprung NACA 0012 released in the flow, its pitch free: damping, effective stiffness, and the divergence boundary $K<0.075$ against the static polar (two meshes) ([pitching airfoil]({{root}}cases/airfoil-pitch.html)) |
| `features/ibm_spin_down.py` | a cylinder released with a spin in a viscous gas at rest, its rotation free: the angular velocity against the exact transient $\hat\omega=I\omega_0/\bigl(Is+2\pi\mu R^2(2+xK_0(x)/K_1(x))\bigr)$, $x=R\sqrt{s/\nu}$ (within 0.3 % of $\omega_0$ from $t=0.1$ and within 2.5 % from $t=0.01$, at $\rho_b/\rho=10$, 1 and 0.1); a sphere with $\hat\omega=I\omega_0/\bigl(Is+\tfrac{8\pi}{3}\mu R^3\,\tfrac{x^2+3x+3}{x+1}\bigr)$ (within 1.4 % of $\omega_0$ from $t=0.1$ at 10 cells per diameter, 7.7 % from $t=0.01$: the first steps after an impulsive release are not resolved; spin about x and about z equal); the stability limit of the loose coupling in $\rho_b/\rho$ against $h/R$ and the CFL number |
| `features/ibm_falling_sphere.py` | a sphere falling to its terminal speed (Re 32, Mach 0.13, octree, 30 diameters of fall): terminal speed 7 % below the Schiller-Naumann reference (band 10 %), the load of a sphere prescribed at that speed equal to the free fall's within 1 % |

The neutral bodies stay. The cylinder's displacement is within 0.33 % of the exact response when it sinks and 0.56 % when it rises; on the adaptive mesh
the spring's amplitude is within 0.06 % of the exact one at every mass ratio. The sinking sphere is within 0.3 % of the constant-added-mass law at the finest mesh; a sphere lighter than the
gas it displaces rises about 12 % faster than that law. The cause is not isolated (it does not depend on the time step, and the 3-D start-up transient
decays faster than the 2-D one), so that case is reported, not gated.
