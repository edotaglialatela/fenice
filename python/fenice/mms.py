"""Manufactured solutions of the compressible Euler / Navier-Stokes equations (Roache 2009, ch. 3).

A smooth periodic solution U_m(x, y, z) is chosen, pushed through the equations the solver discretises, and the
residual that remains is the source term S that makes U_m an exact (steady) solution:

    dU/dt + div(F - F_v) = S,     S = div(F(U_m) - F_v(U_m)),

with U = [rho, rho u, rho v, rho E, rho w] (the slot order of the solver), the energy rho E = (p + gamma p_inf) /
(gamma-1) + rho |u|^2 / 2 (ideal gas: p_inf = 0; stiffened gas otherwise), the Stokes stress tau_ij = mu (u_i,j + u_j,i) - 2/3 mu delta_ij div u and the Fourier heat flux
q = -k grad T with T = p / rho and k = mu gamma / (Pr (gamma - 1)) (read off cpp/src/Physics.cpp). The solution is
non-separable (different wave numbers and phases in every variable, the sine and cosine arguments mix x, y, z), so
that every derivative term of the truncation error is exercised: a pure product solution would let cross terms
vanish. The source is emitted as TinyExpr strings (only + - * / pow sin cos and numbers), the same expressions the
solver evaluates at the cell centres (source_rho, source_mx, ... in the case file).

    from fenice import mms
    sol = mms.Solution(dim=2, viscous=True)
    sol.write_cases(directory)            # cases/manufactured_solution*/case.toml
    rho, u, v, w, p = sol.exact()(x, y, z)   # numpy arrays

Needs sympy (``python prerequisites.py``). ``python -m fenice.mms --check`` verifies that the case files of the
repository are what this generator writes.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import sympy as sp
except ImportError as exc:   # pragma: no cover
    raise ImportError("fenice.mms needs sympy (pip install sympy)") from exc

x, y, z, t = sp.symbols("x y z t", real=True)
SLOTS = ("source_rho", "source_mx", "source_my", "source_E", "source_mz")   # order of the state [rho, mx, my, E, mz]
K = 2 * sp.pi   # wave number of the unit domain [0, 1]^d
U_WALL = "0.1"   # velocity of the moving bottom wall of the "walls" solution
IN_OUT = {"u_in": "0.4", "v_in": "0.1", "rho_in": "1.0", "p_out": "1.0"}   # inlet and outlet of "inflow" / "massflow"
OPEN = ("outletgrad", "exitgrad", "inletgrad_v", "inletgrad_p", "inletgrad_rho")   # open sides with a normal gradient


def _r(value: str) -> sp.Rational:
    """An exact decimal (0.2 is the rational 1/5, not the nearest double)."""
    return sp.Rational(value)


@dataclass
class Solution:
    """The manufactured solution and its source terms.

    dim: 2 or 3; viscous: Navier-Stokes (the source contains the viscous terms) or Euler; mu, pr, gamma: the
    constants of the equations (they are written into the case file and must match the solver's parameters).
    kind: "periodic" (the default), or a 2-D solution with non-periodic sides whose variables are even or odd
    about the boundary exactly as the solver's ghost cells assume, so that the ghost state IS the extension of
    the solution across the boundary and the boundary condition itself is verified:

    * "walls": x periodic; bottom MovingWall (u = U_WALL, v = 0), top Wall (slip: v = 0). rho, p even about
      y = 0 and y = 1, v odd about both, u - U_WALL odd about y = 0 and u even about y = 1;
    * "outflow": y periodic; left NoSlip, right Transmissive. rho, p even about x = 0 and x = 1, u and v odd about
      x = 0 and even about x = 1 (zero normal gradient);
    * "inflow" / "massflow": y periodic; left velocity inlet / mass-flow inlet, right pressure outlet, IN_OUT. rho, u, v even
      about x = 1, and p - p_out = O((1 - x)^4): the outlet writes p_out itself into the ghost cell. At x = 0 the Euler solution has
      u - u_in and v - v_in odd (the reflection of the inlet); with viscosity they are O(x^4), which suits both the reflection and
      the viscous ghost of the mass-flow inlet, a copy of the cell. "inflow": rho - rho_in behaves like them, since the velocity inlet
      sets the density too. "massflow": rho even, its mean over y rho_in at every x, so the velocity rho_in u_in / mean(rho) is u_in;
    * "box": walls on all four sides, of both kinds at every corner: left NoSlip, right Wall (slip), bottom Wall (slip), top NoSlip.
      rho, p even about all four sides; u odd about x = 0 and x = 1, even about y = 0 and odd about y = 1; v odd about x = 0, even
      about x = 1, odd about y = 0 and y = 1. The four corners are no-slip/slip, slip/slip, no-slip/no-slip and slip/no-slip; the
      velocity is zero on every wall (no moving wall: it cannot meet a side wall in a smooth solution). With dim = 3 (used on file
      meshes; no case file is generated): the same two kinds on the six sides, left, top and back NoSlip, right, bottom and front
      Wall (slip).
    * the open sides on a flow whose normal gradient does NOT vanish there (OPEN; used by a study, no case file is generated), one
      side at a time, y periodic. "outletgrad": the inlet of "inflow" on the left; on the right a pressure outlet, p = p_out on the
      side itself, and rho, u, v, p all with a slope across it. "exitgrad": NoSlip on the left, a supersonic flow through a
      Transmissive right side, every variable with a slope. "inletgrad_v", "inletgrad_p", "inletgrad_rho": the outlet of "inflow" on
      the right; on the left a velocity inlet, u = u_in and v = v_in on the side itself, with a slope of the velocity (the reflected
      ghost, odd, is exact for it), of the pressure as well, or of the density as well. The density is rho_in on that side.

    The symmetry is checked numerically at construction (check_symmetry).

    unsteady (2-D periodic only): the waves of the solution travel (the time t enters their phases), the source gets
    the dU_m/dt term and its expressions use the variable `t`, which the solver evaluates at the time of every
    stage; the initial state is the solution at t = 0. It verifies the time integration (stage times)."""
    dim: int = 2
    viscous: bool = True
    mu: float = 0.02
    pr: float = 0.72
    gamma: float = 1.4
    kind: str = "periodic"
    unsteady: bool = False
    p_inf: float = 0.0   # stiffness pressure: a stiffened gas when positive (2-D and 3-D, every kind)

    def __post_init__(self):
        if self.dim not in (2, 3):
            raise ValueError("dim must be 2 or 3")
        if self.kind not in ("periodic", "walls", "outflow", "box", "inflow", "massflow", *OPEN):
            raise ValueError("kind must be periodic, walls, outflow, box, inflow, massflow or one of " + ", ".join(OPEN))
        if self.kind not in ("periodic", "box") and self.dim != 2:
            raise ValueError("the walls, outflow, inflow and massflow solutions are 2-D")
        if self.unsteady and (self.kind != "periodic" or self.dim != 2):
            raise ValueError("the unsteady solution is the 2-D periodic one")
        tt = t if self.unsteady else 0   # a zero phase disappears from the expression: the steady text is unchanged
        k = K
        if self.kind == "walls":
            c = sp.cos(sp.pi * y)   # even about y = 0 and y = 1
            self.rho = 1 + _r("0.2") * sp.sin(k * x + _r("0.4") + _r("0.5") * c) * (_r("0.7") + _r("0.3") * c)
            self.u = _r(U_WALL) + sp.sin(sp.pi * y / 2) * (_r("0.3") * sp.sin(k * x + _r("0.5") + _r("0.6") * c)
                                                           + _r("0.1") * sp.cos(2 * k * x + _r("0.3") * c))
            self.v = sp.sin(sp.pi * y) * (-_r("0.25") * sp.cos(k * x + _r("0.2") + _r("0.4") * c)
                                          + _r("0.1") * sp.sin(2 * k * x + _r("0.9") - _r("0.3") * c))
            self.w = sp.Integer(0)
            self.p = 1 + _r("0.2") * sp.cos(k * x + _r("0.6") - _r("0.5") * c) + _r("0.1") * c
            self.check_symmetry()
        elif self.kind == "outflow":
            c = sp.cos(sp.pi * x)   # even about x = 0 and x = 1
            s2 = sp.sin(sp.pi * x / 2)   # odd about x = 0, even about x = 1
            self.rho = 1 + _r("0.2") * sp.sin(k * y + _r("0.4") + _r("0.5") * c) * (_r("0.7") + _r("0.3") * c)
            self.u = s2 * (_r("0.3") * sp.sin(k * y + _r("0.5") + _r("0.6") * c) + _r("0.1") * sp.cos(2 * k * y + _r("0.3") * c))
            self.v = s2 * (-_r("0.25") * sp.cos(k * y + _r("0.2") + _r("0.4") * c)
                           + _r("0.1") * sp.sin(2 * k * y + _r("0.9") - _r("0.3") * c))
            self.w = sp.Integer(0)
            self.p = 1 + _r("0.2") * sp.cos(k * y + _r("0.6") - _r("0.5") * c) + _r("0.1") * c
            self.check_symmetry()
        elif self.kind in ("inflow", "massflow"):
            c = sp.cos(sp.pi * x)   # even about x = 0 and x = 1
            flat_out = ((1 + c) / 2) ** 2   # O((1 - x)^4) at the outlet
            # the departure from the inlet values: odd about x = 0 (Euler) or O(x^4) there (viscous), even about x = 1
            ramp = ((1 - c) / 2) ** 2 if self.viscous else sp.sin(sp.pi * x / 2)
            # the mass-flow inlet sets the mean density only; the velocity inlet sets it like the velocity
            self.rho = 1 + _r("0.2") * sp.sin(k * y + _r("0.4") + _r("0.5") * c) * (
                ramp if self.kind == "inflow" else _r("0.7") + _r("0.3") * c)
            self.u = _r(IN_OUT["u_in"]) + ramp * (_r("0.15") * sp.sin(k * y + _r("0.5") + _r("0.6") * c)
                                                  + _r("0.05") * sp.cos(2 * k * y + _r("0.3") * c))
            self.v = _r(IN_OUT["v_in"]) + ramp * (-_r("0.2") * sp.cos(k * y + _r("0.2") + _r("0.4") * c)
                                                  + _r("0.05") * sp.sin(2 * k * y + _r("0.9") - _r("0.3") * c))
            self.w = sp.Integer(0)
            self.p = _r(IN_OUT["p_out"]) + _r("0.2") * sp.cos(k * y + _r("0.6") - _r("0.5") * c) * flat_out
            self.check_inflow()
        elif self.kind in OPEN:
            self._open_side()
            self.check_open_side()
        elif self.kind == "box" and self.dim == 3:
            cx, cy, cz = sp.cos(sp.pi * x), sp.cos(sp.pi * y), sp.cos(sp.pi * z)   # even about both ends of their axis
            even = _r("0.7") + _r("0.3") * cx * cy * cz
            self.rho = 1 + _r("0.2") * sp.sin(_r("1.7") * cx - _r("1.2") * cy + _r("0.8") * cz + _r("0.4")) * even
            # per axis: the factor of the velocity normal to its walls, and of one tangential to them (odd about a
            # no-slip side, even about a slip side)
            nx_, ny_, nz_ = sp.sin(sp.pi * x), sp.sin(sp.pi * y), sp.sin(sp.pi * z)
            tx, ty, tz = sp.sin(sp.pi * x / 2), sp.cos(sp.pi * y / 2), sp.sin(sp.pi * z / 2)
            self.u = nx_ * ty * tz * _r("0.9") * sp.sin(_r("1.3") * cx + _r("1.1") * cy - _r("0.7") * cz + _r("0.5"))
            self.v = -tx * ny_ * tz * _r("0.8") * sp.cos(_r("1.1") * cx - _r("1.4") * cy + _r("0.6") * cz + _r("0.2"))
            self.w = tx * ty * nz_ * _r("0.7") * sp.sin(_r("0.9") * cx + _r("0.6") * cy + _r("1.2") * cz + _r("0.9"))
            self.p = 1 + _r("0.2") * sp.cos(_r("1.5") * cx + _r("1.0") * cy - _r("0.9") * cz + _r("0.6")) + _r("0.1") * cx * cy * cz
            self.check_symmetry_3d()
        elif self.kind == "box":
            cx, cy = sp.cos(sp.pi * x), sp.cos(sp.pi * y)   # even about x = 0, 1 and y = 0, 1
            g = _r("0.7") + _r("0.3") * cx * cy
            self.rho = 1 + _r("0.2") * sp.sin(_r("1.7") * cx - _r("1.2") * cy + _r("0.4")) * g
            self.u = sp.sin(sp.pi * x) * sp.cos(sp.pi * y / 2) * (_r("0.9") * sp.sin(_r("1.3") * cx + _r("1.1") * cy + _r("0.5"))
                                                                  + _r("0.3") * cx * cy)
            self.v = sp.sin(sp.pi * x / 2) * sp.sin(sp.pi * y) * (-_r("0.8") * sp.cos(_r("1.1") * cx - _r("1.4") * cy + _r("0.2"))
                                                                  + _r("0.3") * sp.sin(_r("0.9") * cx + _r("0.6") * cy + _r("0.9")))
            self.w = sp.Integer(0)
            self.p = 1 + _r("0.2") * sp.cos(_r("1.5") * cx + _r("1.0") * cy + _r("0.6")) + _r("0.1") * cx * cy
            self.check_symmetry()
        elif self.dim == 2:
            self.rho = 1 + _r("0.2") * sp.sin(k * x + _r("0.4") - 3 * tt) * sp.cos(2 * k * y - _r("0.3") - 2 * tt)
            self.u = _r("0.3") * sp.sin(k * (x + y) + _r("0.5") - 4 * tt) + _r("0.1") * sp.cos(2 * k * x + 2 * tt)
            self.v = -_r("0.25") * sp.cos(k * (x - y) + _r("0.2") + 3 * tt) + _r("0.1") * sp.sin(2 * k * y + _r("0.9") - 3 * tt)
            self.w = sp.Integer(0)
            self.p = 1 + _r("0.2") * sp.cos(k * x - 2 * k * y + _r("0.6") + 4 * tt) + _r("0.1") * sp.sin(k * y + _r("0.3") - 2 * tt)
        else:
            self.rho = (1 + _r("0.2") * sp.sin(k * x + _r("0.4")) * sp.cos(2 * k * y - _r("0.3"))) * (
                1 + _r("0.15") * sp.sin(k * z + _r("0.1")))
            self.u = _r("0.3") * sp.sin(k * (x + y) + _r("0.5")) + _r("0.1") * sp.cos(2 * k * x) \
                + _r("0.1") * sp.cos(k * (x + z) + _r("0.4"))
            self.v = -_r("0.25") * sp.cos(k * (x - y) + _r("0.2")) + _r("0.1") * sp.sin(2 * k * y + _r("0.9")) \
                + _r("0.1") * sp.sin(k * (y - z) + _r("0.2"))
            self.w = _r("0.2") * sp.sin(k * (y + z) + _r("0.3")) + _r("0.1") * sp.cos(k * x - k * z + _r("0.7"))
            self.p = 1 + _r("0.2") * sp.cos(k * x - 2 * k * y + _r("0.6")) + _r("0.1") * sp.sin(k * y + _r("0.3")) \
                + _r("0.1") * sp.cos(k * (x + y + z))

    def _open_side(self):
        """The fields of the OPEN kinds."""
        k, c = K, sp.cos(sp.pi * x)
        waves = lambda a: (_r("0.15") * sp.sin(k * y + _r("0.5") + _r("0.6") * a) + _r("0.05") * sp.cos(2 * k * y + _r("0.3") * a),
                           -_r("0.2") * sp.cos(k * y + _r("0.2") + _r("0.4") * a) + _r("0.05") * sp.sin(2 * k * y + _r("0.9") - _r("0.3") * a))
        self.w = sp.Integer(0)
        u_in, v_in, p_out = (_r(IN_OUT[q]) for q in ("u_in", "v_in", "p_out"))
        if self.kind in ("outletgrad", "exitgrad"):
            e = x ** 2   # even about x = 0, slope 2 at x = 1
            self.rho = _r(IN_OUT["rho_in"]) + _r("0.2") * e * sp.sin(k * y + _r("0.4") + _r("0.5") * e)   # rho_in at x = 0
            wu, wv = waves(e)
            if self.kind == "outletgrad":
                ramp = x ** 4 if self.viscous else sp.sin(sp.pi * x / 3)   # as at the inlet of "inflow"; not flat at x = 1
                self.u, self.v = u_in + ramp * wu, v_in + ramp * wv
                self.p = p_out + _r("0.2") * sp.cos(k * y + _r("0.6") - _r("0.5") * e) * (1 - e)   # p_out at x = 1, slope there
            else:
                s = sp.sin(sp.pi * x / 3)   # odd about x = 0
                self.u, self.v = s * (3 + wu), s * wv
                self.p = 1 + _r("0.2") * sp.cos(k * y + _r("0.6") - _r("0.5") * e) - _r("0.2") * e
        else:
            flat_out = ((1 + c) / 2) ** 2                # even about both sides, O((1 - x)^4) at the outlet
            odd = sp.sin(sp.pi * x / 2)                  # slope at x = 0, even about x = 1
            q = 1 - (1 - x) ** 2                         # slope 2 at x = 0, even about x = 1
            wu, wv = waves(c)
            self.u, self.v = u_in + odd * wu, v_in + odd * wv
            er, ep = q if self.kind == "inletgrad_rho" else q ** 2 * (3 - 2 * q), q if self.kind == "inletgrad_p" else c
            self.rho = _r(IN_OUT["rho_in"]) + _r("0.2") * er * sp.sin(k * y + _r("0.4") + _r("0.5") * er)   # rho_in at x = 0
            self.p = p_out + _r("0.2") * sp.cos(k * y + _r("0.6") - _r("0.5") * ep) * (
                (1 - q) ** 2 if self.kind == "inletgrad_p" else flat_out)

    def check_open_side(self):
        """The values an open side sets are met on the side, and the slopes the kind is named after do not vanish there."""
        ys = np.arange(16) / 16
        side = 0.0 if self.kind.startswith("inlet") else 1.0
        val = [np.broadcast_to(np.asarray(g(side, ys), float), ys.shape) for g in (sp.lambdify((x, y), q, "numpy") for q in (self.rho, self.u, self.v, self.p))]
        slope = [np.max(np.abs(sp.lambdify((x, y), sp.diff(q, x), "numpy")(side, ys) * np.ones_like(ys))) for q in (self.rho, self.u, self.v, self.p)]
        want = {"outletgrad": (0, 1, 2, 3), "exitgrad": (0, 1, 2, 3), "inletgrad_v": (1, 2), "inletgrad_p": (1, 2, 3), "inletgrad_rho": (0, 1, 2)}[self.kind]
        assert all((slope[q] > 0.05) == (q in want) for q in range(4)), f"'{self.kind}': slopes at the open side {slope}"
        if self.kind == "outletgrad":
            assert np.allclose(val[3], float(IN_OUT["p_out"]), atol=1e-12) and val[1].min() > 0.1, "outletgrad: p_out or outflow"
        elif self.kind == "exitgrad":
            assert np.min(val[1] / np.sqrt(self.gamma * val[3] / val[0])) > 1.2, "exitgrad: the exit is not supersonic"
        else:
            assert np.allclose(val[1], float(IN_OUT["u_in"]), atol=1e-12) and np.allclose(val[2], float(IN_OUT["v_in"]), atol=1e-12)
            assert np.allclose(val[0], float(IN_OUT["rho_in"]), atol=1e-12)

    def check_symmetry(self, tol=1e-12):
        """The parities the boundary conditions of `kind` need, checked at random points (raises AssertionError)."""
        rng = np.random.default_rng(7)
        f = sp.lambdify((x, y), [self.rho, self.u, self.v, self.p], "numpy")
        t, s = rng.random(20), rng.random(20) * 0.4   # tangential coordinate, distance from the boundary

        def ev(a, b):
            return [np.broadcast_to(np.asarray(q, float), t.shape) for q in f(a, b)]

        if self.kind == "walls":
            lo, mid, hi, hi_m = ev(t, -s), ev(t, s), ev(t, 1 + s), ev(t, 1 - s)
            checks = {"rho even at y=0": lo[0] - mid[0], "p even at y=0": lo[3] - mid[3], "v odd at y=0": lo[2] + mid[2],
                      "u - U_WALL odd at y=0": (lo[1] - float(U_WALL)) + (mid[1] - float(U_WALL)),
                      "rho even at y=1": hi[0] - hi_m[0], "p even at y=1": hi[3] - hi_m[3], "v odd at y=1": hi[2] + hi_m[2],
                      "u even at y=1": hi[1] - hi_m[1]}
        elif self.kind == "box":
            xl, xm, xh, xhm = ev(-s, t), ev(s, t), ev(1 + s, t), ev(1 - s, t)   # about x = 0 and x = 1
            yl, ym, yh, yhm = ev(t, -s), ev(t, s), ev(t, 1 + s), ev(t, 1 - s)   # about y = 0 and y = 1
            checks = {"rho even at x=0": xl[0] - xm[0], "p even at x=0": xl[3] - xm[3], "u odd at x=0": xl[1] + xm[1],
                      "v odd at x=0": xl[2] + xm[2],
                      "rho even at x=1": xh[0] - xhm[0], "p even at x=1": xh[3] - xhm[3], "u odd at x=1": xh[1] + xhm[1],
                      "v even at x=1": xh[2] - xhm[2],
                      "rho even at y=0": yl[0] - ym[0], "p even at y=0": yl[3] - ym[3], "u even at y=0": yl[1] - ym[1],
                      "v odd at y=0": yl[2] + ym[2],
                      "rho even at y=1": yh[0] - yhm[0], "p even at y=1": yh[3] - yhm[3], "u odd at y=1": yh[1] + yhm[1],
                      "v odd at y=1": yh[2] + yhm[2]}
        else:
            lo, mid, hi, hi_m = ev(-s, t), ev(s, t), ev(1 + s, t), ev(1 - s, t)
            checks = {"rho even at x=0": lo[0] - mid[0], "p even at x=0": lo[3] - mid[3], "u odd at x=0": lo[1] + mid[1],
                      "v odd at x=0": lo[2] + mid[2], "rho even at x=1": hi[0] - hi_m[0], "p even at x=1": hi[3] - hi_m[3],
                      "u even at x=1": hi[1] - hi_m[1], "v even at x=1": hi[2] - hi_m[2]}
        for what, d in checks.items():
            assert np.max(np.abs(d)) < tol, f"manufactured solution '{self.kind}' is not symmetric: {what} ({np.max(np.abs(d)):.2e})"

    def check_inflow(self, tol=1e-12):
        """What the inlet and outlet ghost cells assume, at random points (raises AssertionError)."""
        rng = np.random.default_rng(7)
        f = sp.lambdify((x, y), [self.rho, self.u, self.v, self.p], "numpy")
        t, s = rng.random(20), rng.random(20) * 0.4
        u_in, v_in, p_out = (float(IN_OUT[key]) for key in ("u_in", "v_in", "p_out"))

        def ev(a):
            return [np.broadcast_to(np.asarray(q, float), t.shape) for q in f(a, t)]

        lo, mid, hi, hi_m = ev(-s), ev(s), ev(1 + s), ev(1 - s)
        exact = {"rho even at x=1": hi[0] - hi_m[0], "u even at x=1": hi[1] - hi_m[1],
                 "v even at x=1": hi[2] - hi_m[2], "p even at x=1": hi[3] - hi_m[3], "p even at x=0": lo[3] - mid[3]}
        flat = {"p - p_out at x=1": hi[3] - p_out}
        rho_in = float(IN_OUT["rho_in"])
        if self.kind == "massflow" or self.viscous:
            exact["rho even at x=0"] = lo[0] - mid[0]
        else:
            exact["rho - rho_in odd at x=0"] = lo[0] + mid[0] - 2 * rho_in
        if self.kind == "inflow" and self.viscous:
            flat["rho - rho_in at x=0"] = mid[0] - rho_in
        if self.viscous:   # even and flat: zero normal gradient and, to fourth order, the reflection
            exact.update({"u even at x=0": lo[1] - mid[1], "v even at x=0": lo[2] - mid[2]})
            flat.update({"u - u_in at x=0": mid[1] - u_in, "v - v_in at x=0": mid[2] - v_in})
        else:
            exact.update({"u - u_in odd at x=0": lo[1] + mid[1] - 2 * u_in, "v - v_in odd at x=0": lo[2] + mid[2] - 2 * v_in})
        for what, d in exact.items():
            assert np.max(np.abs(d)) < tol, f"manufactured solution '{self.kind}' is not symmetric: {what} ({np.max(np.abs(d)):.2e})"
        for what, d in flat.items():   # (pi s / 2)^4 times an amplitude of at most 0.25
            assert np.all(np.abs(d) <= 0.25 * (np.pi * s / 2) ** 4 + tol), f"manufactured solution '{self.kind}' is not flat: {what}"
        ys = np.arange(64) / 64   # the mass-flow inlet divides by the mean density of the inlet cells
        mean = np.mean(np.broadcast_to(np.asarray(f(0.01, ys)[0], float), ys.shape))
        assert abs(mean - float(IN_OUT["rho_in"])) < tol, f"manufactured solution '{self.kind}': mean rho is {mean}, not rho_in"

    def check_symmetry_3d(self, tol=1e-12):
        """The parities of the 3-D box, checked at random points (raises AssertionError)."""
        rng = np.random.default_rng(7)
        f = sp.lambdify((x, y, z), [self.rho, self.u, self.v, self.w, self.p], "numpy")
        a, b, s = rng.random(20), rng.random(20), rng.random(20) * 0.4
        no_slip = {(0, 0), (1, 1), (2, 0)}   # (axis, side)
        for axis in range(3):
            for side in (0, 1):
                out, into = [a, b], [a, b]
                out.insert(axis, side + (s if side else -s))
                into.insert(axis, side - s if side else s)
                for q, (g, m) in enumerate(zip(f(*out), f(*into))):
                    odd = q in (1, 2, 3) and (q - 1 == axis or (axis, side) in no_slip)
                    d = np.max(np.abs(g + m if odd else g - m))
                    assert d < tol, f"3-D box solution: field {q} at side {side} of axis {axis} is not symmetric ({d:.2e})"

    # ------------------------------------------------------------------ the equations
    def conservative(self):
        """[rho, rho u, rho v, rho E, rho w]."""
        rho, u, v, w, p = self.rho, self.u, self.v, self.w, self.p
        stiff = p + sp.Float(self.gamma) * sp.Float(self.p_inf) if self.p_inf else p   # ideal gas: the expression as it was
        E = stiff / (sp.Float(self.gamma) - 1) + rho * (u ** 2 + v ** 2 + w ** 2) / 2
        return [rho, rho * u, rho * v, E, rho * w]

    def source(self) -> dict[str, sp.Expr]:
        """S = div(F - F_v) of the manufactured solution, one expression per slot (SLOTS)."""
        rho, u, v, w, p = self.rho, self.u, self.v, self.w, self.p
        U = self.conservative()
        E = U[3]
        vel = [u, v, w]
        coords = [x, y, z][:self.dim]
        # convective fluxes F_d = [rho u_d, rho u u_d + p delta, rho v u_d + p delta, (E + p) u_d, rho w u_d + p delta]
        flux = []
        for d in range(self.dim):
            ud = vel[d]
            f = [rho * ud, rho * u * ud + (p if d == 0 else 0), rho * v * ud + (p if d == 1 else 0),
                 (E + p) * ud, rho * w * ud + (p if d == 2 else 0)]
            flux.append(f)
        if self.viscous:
            mu = sp.Float(self.mu)
            gamma = sp.Float(self.gamma)
            k_cond = mu * gamma / (sp.Float(self.pr) * (gamma - 1))
            T = p / rho
            div = sum(sp.diff(vel[i], coords[i]) for i in range(self.dim))
            for d in range(self.dim):
                # viscous flux through the face normal to d: [0, tau_xd, tau_yd, u_i tau_id + k dT/dx_d, tau_zd]
                tau = [mu * (sp.diff(vel[i], coords[d]) + (sp.diff(vel[d], coords[i]) if i < self.dim else 0))
                       - (sp.Rational(2, 3) * mu * div if i == d else 0) for i in range(3)]
                fv = [0, tau[0], tau[1], sum(vel[i] * tau[i] for i in range(3)) + k_cond * sp.diff(T, coords[d]), tau[2]]
                flux[d] = [flux[d][q] - fv[q] for q in range(5)]
        S = [sum(sp.diff(flux[d][q], coords[d]) for d in range(self.dim)) + (sp.diff(U[q], t) if self.unsteady else 0)
             for q in range(5)]
        return dict(zip(SLOTS, S))

    # ------------------------------------------------------------------ evaluation
    def exact(self):
        """f(x, y, z, t=0) -> (rho, u, v, w, p) as numpy arrays (z may be 0 in 2-D)."""
        f = sp.lambdify((x, y, z, t), [self.rho, self.u, self.v, self.w, self.p], "numpy")
        return lambda X, Y, Z=0.0, T=0.0: tuple(np.broadcast_to(np.asarray(a, float), np.broadcast(X, Y, Z).shape)
                                                for a in f(X, Y, Z, T))

    def source_functions(self):
        """{slot: f(x, y, z, t=0)} of the source terms, for checking what the solver computes."""
        src = self.source()
        out = {}
        for k, e in src.items():
            f = sp.lambdify((x, y, z, t), e, "numpy")
            out[k] = (lambda f: lambda X, Y, Z=0.0, T=0.0: f(X, Y, Z, T))(f)
        return out

    # ------------------------------------------------------------------ case files
    def primitive_strings(self) -> dict[str, str]:
        at0 = lambda e: sp.sympify(e).subs(t, 0)   # the initial state is the solution at t = 0
        out = {"rho": tinyexpr(at0(self.rho)), "u": tinyexpr(at0(self.u)), "v": tinyexpr(at0(self.v)),
               "p": tinyexpr(at0(self.p))}
        if self.dim == 3:
            out["w"] = tinyexpr(self.w)
        return out

    def source_strings(self) -> dict[str, str]:
        return {k: tinyexpr(e) for k, e in self.source().items() if not (self.dim == 2 and k == "source_mz")}

    def name(self) -> str:
        return ("Manufactured Solution" + {"periodic": "", "walls": " Walls", "outflow": " Outflow", "box": " Box",
                                          "inflow": " Inflow", "massflow": " Mass Flow", "outletgrad": " Outlet", "exitgrad": " Exit",
                                          "inletgrad_v": " Inlet V", "inletgrad_p": " Inlet P", "inletgrad_rho": " Inlet Rho"}[self.kind] +
                (" Stiffened" if self.p_inf else "") +
                (" Unsteady" if self.unsteady else "") + ("" if self.viscous else " Euler") +
                (" 3D" if self.dim == 3 else ""))

    def kind_label(self) -> str:
        if self.unsteady:
            return "periodic, unsteady"
        if self.p_inf:
            return "periodic, stiffened gas" if self.kind == "periodic" else "stiffened gas"
        return {"periodic": "periodic", "walls": "moving and slip walls", "outflow": "no-slip wall and outflow",
                "box": f"no-slip and slip walls on {'six' if self.dim == 3 else 'four'} sides",
                "inflow": "velocity inlet and pressure outlet", "massflow": "mass-flow inlet and pressure outlet",
                "outletgrad": "pressure outlet with a normal gradient", "exitgrad": "supersonic outflow with a normal gradient",
                "inletgrad_v": "velocity inlet, velocity slope", "inletgrad_p": "velocity inlet, velocity and pressure slope",
                "inletgrad_rho": "velocity inlet, velocity and density slope"}[self.kind]

    def boundaries(self) -> dict[str, str]:
        """bc_xmin ... bc_ymax of the case file."""
        if self.kind == "walls":
            return {"bc_xmin": "periodic", "bc_xmax": "periodic", "bc_ymin": "moving_wall", "bc_ymax": "wall"}
        if self.kind in ("outflow", "exitgrad"):
            return {"bc_xmin": "no_slip", "bc_xmax": "transmissive", "bc_ymin": "periodic", "bc_ymax": "periodic"}
        if self.kind in ("inflow", "massflow", *OPEN):
            return {"bc_xmin": "massflow_inlet" if self.kind == "massflow" else "vel_inlet", "bc_xmax": "outlet",
                    "bc_ymin": "periodic", "bc_ymax": "periodic"}
        if self.kind == "box":
            sides = {"bc_xmin": "no_slip", "bc_xmax": "wall", "bc_ymin": "wall", "bc_ymax": "no_slip"}
            if self.dim == 3:
                sides.update(bc_zmin="no_slip", bc_zmax="wall")
            return sides
        out = {k: "periodic" for k in ("bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax")}
        if self.dim == 3:
            out.update(bc_zmin="periodic", bc_zmax="periodic")
        return out

    def interior_mask(self, n, margin=2):
        """Boolean n x n array (2-D), False within `margin` cells of a non-periodic boundary."""
        m = np.ones((n, n), bool)
        if self.kind == "walls":
            m[:margin, :] = m[-margin:, :] = False
        elif self.kind in ("outflow", "inflow", "massflow", *OPEN):
            m[:, :margin] = m[:, -margin:] = False
        elif self.kind == "box":
            m[:margin, :] = m[-margin:, :] = False
            m[:, :margin] = m[:, -margin:] = False
        return m

    def folder(self) -> str:
        return self.name().lower().replace(" ", "_")

    def case_toml(self) -> str:
        """The text of cases/<folder>/case.toml."""
        order = {("periodic", 2, True): 100, ("periodic", 2, False): 101, ("periodic", 3, True): 102,
                 ("walls", 2, True): 103, ("outflow", 2, True): 104, ("box", 2, True): 106,
                 ("inflow", 2, True): 108, ("massflow", 2, True): 109, ("box", 3, True): 112}.get((self.kind, self.dim, self.viscous), 105)
        if self.unsteady:
            order = 107 if self.viscous else 105
        if self.p_inf:
            order = 110 if self.viscous else 111
        n = 32 if self.dim == 2 else 16
        lines = [
            f"# Manufactured solution of the {'Navier-Stokes' if self.viscous else 'Euler'} equations, {self.dim}-D, "
            + {"periodic": "periodic unit", "walls": "moving wall below, slip wall above, periodic in x,",
               "outflow": "no-slip wall on the left, transmissive on the right, periodic in y,",
               "inflow": "velocity inlet on the left, pressure outlet on the right, periodic in y,",
               "massflow": "mass-flow inlet on the left, pressure outlet on the right, periodic in y,",
               **{q: "an open side crossed by a flow with a normal gradient, periodic in y," for q in OPEN},
               "box": "no-slip walls at x = 0, y = 1 and z = 0, slip walls on the other three sides," if self.dim == 3 else
                      "no-slip walls left and top, slip walls right and bottom,"}[self.kind],
            "# domain (Roache 2009, ch. 3). GENERATED by `python -m fenice.mms --write`: do not edit by hand. The source",
            *(["# terms S = dU/dt + div(F - F_v) of the exact solution below are evaluated at the cell centres and at the",
               "# time of every stage (t); the initial state is the solution at t = 0 and the error against the exact",
               "# solution at the end time falls at the order of the scheme in space and time."] if self.unsteady else
              ["# terms S = div(F - F_v) of the exact solution below are evaluated at the cell centres, so the run should",
               "# stay close to the initial state; the error against it falls at the order of the scheme."]),
            "[case]",
            f'name = "{self.name()}"',
            f'description = "Code verification by manufactured solution, {self.kind_label()}, source terms"',
            f"order = {order}",
            f"requires_viscous = {'true' if self.viscous else 'false'}",
            "gui = false",
            *(["requires_3d = true"] if self.dim == 3 else []),
            "",
            "[mesh]",
            "Lx = 1.0",
            "Ly = 1.0",
            *(["Lz = 1.0"] if self.dim == 3 else []),
            f"nx = {n}",
            f"ny = {n}",
            *([f"nz = {n}"] if self.dim == 3 else []),
            "",
            "[thermo]",
            *(['eos_type = "Stiffened Gas"'] if self.p_inf else []),
            f"gamma = {self.gamma}",
            *([f"p_inf = {self.p_inf}"] if self.p_inf else []),
            "",
            "[physics]",
            f"use_viscous = {'true' if self.viscous else 'false'}",
            *([f"mu = {self.mu}", f"pr = {self.pr}"] if self.viscous else []),
            "",
            "[boundaries]",
            *[f'{k} = "{v}"' for k, v in self.boundaries().items()],
            *([f"u_in = {U_WALL}"] if self.kind == "walls" else []),
            *([f"{key} = {value}" for key, value in IN_OUT.items()] if self.kind in ("inflow", "massflow", *OPEN) else []),
            "",
            "[numerics]",
            'riemann_solver = "HLLC"',
            'reconstruction = "muscl"',
            'muscl_limiter = "Van Leer"',
            'time_scheme = "SSP Runge-Kutta 2"',
            "cfl = 0.5",
            "",
            "[run]",
            "t_end = 0.5",
            "save_interval = 100000",
            "",
            "[source]",
            *[f'{k} = "{v}"' for k, v in self.source_strings().items()],
            "",
            "[initial]",
            "state = { " + ", ".join(f'{k} = "{v}"' for k, v in self.primitive_strings().items()) + " }",
            "",
        ]
        return "\n".join(lines)

    def write_cases(self, cases_dir) -> Path:
        d = Path(cases_dir) / self.folder()
        d.mkdir(parents=True, exist_ok=True)
        path = d / "case.toml"
        path.write_bytes(self.case_toml().encode("utf8"))   # bytes: always LF, whatever the platform
        return path


# ---------------------------------------------------------------------------- TinyExpr
def tinyexpr(e: sp.Expr) -> str:
    """A sympy expression as a TinyExpr string: numbers, x y z, + - * /, pow(a, b), sin, cos, exp, sqrt. Every
    operand is parenthesised, so TinyExpr's precedence rules cannot matter."""
    if e.is_Number:
        v = float(e)
        s = repr(v)
        return f"({s})" if v < 0 else s
    if e is x or e is y or e is z or e is t:
        return str(e)
    if e == sp.pi:
        return repr(float(sp.pi))
    if e.is_Add:
        return "(" + "+".join(tinyexpr(a) for a in e.args) + ")"
    if e.is_Mul:
        return "(" + "*".join(tinyexpr(a) for a in e.args) + ")"
    if e.is_Pow:
        b, p = e.args
        if p == sp.Rational(1, 2):
            return f"sqrt({tinyexpr(b)})"
        return f"pow({tinyexpr(b)},{tinyexpr(sp.Float(p))})"
    if isinstance(e, (sp.sin, sp.cos, sp.exp)):
        return f"{type(e).__name__}({tinyexpr(e.args[0])})"
    raise ValueError(f"cannot write {e} for TinyExpr")


def default_solutions() -> list[Solution]:
    """The manufactured cases of the repository."""
    return [Solution(2, True), Solution(2, False), Solution(3, True), Solution(kind="walls"), Solution(kind="outflow"),
            Solution(2, False, unsteady=True), Solution(kind="box"), Solution(2, True, unsteady=True),
            Solution(kind="inflow"), Solution(kind="massflow"), Solution(2, True, gamma=4.4, p_inf=1.0),
            Solution(2, False, gamma=4.4, p_inf=1.0), Solution(3, True, kind="box")]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the case files into the cases/ folder")
    ap.add_argument("--check", action="store_true", help="check that the case files are what the generator writes")
    ap.add_argument("--cases", default=None, help="the cases folder (default: <repository>/cases)")
    args = ap.parse_args(argv)
    from .solver import ROOT
    cases = Path(args.cases) if args.cases else ROOT / "cases"
    bad = 0
    for sol in default_solutions():
        text = sol.case_toml().encode("utf8")
        path = cases / sol.folder() / "case.toml"
        n = sum(len(v) for v in sol.source_strings().values())
        if args.write:
            sol.write_cases(cases)
            print(f"wrote {path} ({n} characters of source terms)")
        elif args.check:
            ok = path.exists() and path.read_bytes().replace(b"\r\n", b"\n") == text   # git may check out CRLF
            print(f"{'OK ' if ok else 'DIFFERENT'} {path}")
            bad += 0 if ok else 1
        else:
            print(f"{sol.name():30s} source terms: {n} characters")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
