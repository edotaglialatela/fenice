"""Method of characteristics for the supersonic core of a planar nozzle that is symmetric about y = 0.

The flow is homentropic and irrotational, so in plane flow the characteristic relations are exact Riemann invariants:
theta + nu is constant along a C- characteristic (dy/dx = tan(theta - mu)) and theta - nu along a C+ characteristic
(dy/dx = tan(theta + mu)), with nu the Prandtl-Meyer function and mu = asin(1/M). Only the paths are approximated
(straight segments at the mean characteristic angle, one corrector pass), which makes the march second order in the
spacing of the initial line.

    line = sauer_line(x0, height, radius, n)          # the start line downstream of the throat
    field = march(line, wall, wall_slope, x_end)       # axis, wall and every point up to x_end

The march stops at x_end; it cannot pass a shock. Points of one family crossing (a compression wave coalescing) raise
a ValueError.
"""
import numpy as np

__all__ = ["prandtl_meyer", "mach_from_nu", "mach_from_area", "sauer_line", "march"]


def prandtl_meyer(mach, gamma=1.4):
    """Prandtl-Meyer angle nu(M) in radians, M >= 1."""
    a = np.sqrt((gamma + 1) / (gamma - 1))
    b = np.sqrt(np.asarray(mach, dtype=float) ** 2 - 1)
    return a * np.arctan(b / a) - np.arctan(b)


def mach_from_nu(nu, gamma=1.4):
    """Supersonic M with prandtl_meyer(M) = nu (bisection to roundoff)."""
    nu = np.asarray(nu, dtype=float)
    lo, hi = np.ones_like(nu), np.full_like(nu, 60.)
    for _ in range(80):
        mid = .5 * (lo + hi)
        below = prandtl_meyer(mid, gamma) < nu
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return .5 * (lo + hi)


def mach_from_area(ratio, gamma=1.4, supersonic=True):
    """M from the isentropic area ratio A/A* (bisection to roundoff)."""
    ratio = np.asarray(ratio, dtype=float)
    k = (gamma + 1) / (2 * (gamma - 1))

    def area(m):
        return ((2 + (gamma - 1) * m * m) / (gamma + 1)) ** k / m

    lo = np.ones_like(ratio) if supersonic else np.full_like(ratio, 1e-12)
    hi = np.full_like(ratio, 60.) if supersonic else np.ones_like(ratio)
    for _ in range(100):
        mid = .5 * (lo + hi)
        grow = (area(mid) < ratio) == supersonic
        lo, hi = np.where(grow, mid, lo), np.where(grow, hi, mid)
    return .5 * (lo + hi)


def _mach_from_speed(q, gamma):
    """M from the speed over the critical sound speed."""
    return np.sqrt(2 * q * q / ((gamma + 1) - (gamma - 1) * q * q))


def sauer_line(x0, height, radius, n=81, gamma=1.4, top=None):
    """Sauer's transonic solution of a planar throat (half-height `height`, wall radius of curvature `radius` at the throat,
    throat at x = 0) on the vertical line x = x0 from the axis to `top` (the wall's height there; default `height`):
    (x, y, theta, M) with n points. x0 must lie
    downstream of the sonic point on the axis, which Sauer's solution puts at x = (gamma + 1) alpha height^2 / 6."""
    alpha = np.sqrt(1 / ((gamma + 1) * radius * height))
    xi = x0 - (gamma + 1) * alpha * height ** 2 / 6   # Sauer's abscissa: zero at the sonic point of the axis
    if xi <= 0:
        raise ValueError(f"x0 = {x0} is not downstream of the sonic point on the axis")
    y = np.linspace(0, height if top is None else top, n)
    u = alpha * xi + (gamma + 1) * alpha ** 2 * y ** 2 / 2
    v = (gamma + 1) * alpha ** 2 * xi * y + (gamma + 1) ** 2 * alpha ** 3 * y ** 3 / 6
    q = np.hypot(1 + u, v)
    return np.full(n, float(x0)), y, np.arctan2(v, 1 + u), _mach_from_speed(q, gamma)


def _angles(theta, mach):
    mu = np.arcsin(1 / mach)
    return theta + mu, theta - mu


def _interior(lower, upper, gamma):
    """Points where the C+ from each lower point meets the C- from the upper point above it."""
    (xa, ya, ta, na), (xb, yb, tb, nb) = lower, upper
    r_minus, q_plus = ta - na, tb + nb    # invariants carried along C+ (from a) and C- (from b)
    theta, nu = .5 * (q_plus + r_minus), .5 * (q_plus - r_minus)
    mach = mach_from_nu(nu, gamma)
    pa, _ = _angles(ta, mach_from_nu(na, gamma))
    _, mb = _angles(tb, mach_from_nu(nb, gamma))
    sp, sm = np.tan(pa), np.tan(mb)
    for _ in range(2):   # predictor with the end values, then the mean angles
        x = (yb - ya + sp * xa - sm * xb) / (sp - sm)
        y = ya + sp * (x - xa)
        p, m = _angles(theta, mach)
        sp, sm = np.tan(.5 * (pa + p)), np.tan(.5 * (mb + m))
    return x, y, theta, nu


def _axis(upper, gamma):
    xb, yb, tb, nb = (float(v) for v in upper)
    nu = tb + nb
    _, mb = _angles(tb, mach_from_nu(nb, gamma))
    _, m = _angles(0., mach_from_nu(nu, gamma))
    x = xb - yb / np.tan(.5 * (mb + m))
    return x, 0., 0., nu


def _wall(lower, wall, wall_slope, gamma):
    xa, ya, ta, na = (float(v) for v in lower)
    r_minus = ta - na
    pa, _ = _angles(ta, mach_from_nu(na, gamma))
    slope = np.tan(pa)
    for _ in range(3):
        lo, hi = xa, xa + 1.
        while ya + slope * (hi - xa) < wall(hi):   # widen until the C+ has crossed the wall
            hi = xa + 2 * (hi - xa)
        for _ in range(80):
            mid = .5 * (lo + hi)
            lo, hi = (mid, hi) if ya + slope * (mid - xa) < wall(mid) else (lo, mid)
        x = .5 * (lo + hi)
        theta = float(np.arctan(wall_slope(x)))
        nu = theta - r_minus
        p, _ = _angles(theta, mach_from_nu(nu, gamma))
        slope = np.tan(.5 * (pa + p))
    return x, float(wall(x)), theta, nu


def march(line, wall, wall_slope, x_end, gamma=1.4):
    """March from the initial line (x, y, theta, M from the axis to the wall) until both the axis and the wall
    point pass x_end. Returns dict(axis=(x, M), wall=(x, M), points=(x, y, theta, M), rows=[(x, y), ...]); the rows
    alternate between n points (axis to wall) and the n - 1 interior points between them, so the C+ characteristic runs
    from point i of a full row to point i of the next row and the C- from point i + 1."""
    x, y, theta, mach = (np.asarray(v, dtype=float) for v in line)
    if np.any(mach <= 1):
        raise ValueError("the initial line must be supersonic")
    row = (x, y, theta, prandtl_meyer(mach, gamma))
    axis, top, cloud, rows = [(x[0], mach[0])], [(x[-1], mach[-1])], [np.c_[x, y, theta, mach]], [(x, y)]
    while min(axis[-1][0], top[-1][0]) < x_end:
        mid = _interior(tuple(v[:-1] for v in row), tuple(v[1:] for v in row), gamma)
        inner = _interior(tuple(v[:-1] for v in mid), tuple(v[1:] for v in mid), gamma)
        a = _axis(tuple(v[0] for v in mid), gamma)
        w = _wall(tuple(v[-1] for v in mid), wall, wall_slope, gamma)
        row = tuple(np.r_[a[k], inner[k], w[k]] for k in range(4))
        if np.any(np.diff(row[1]) <= 0) or not np.all(np.isfinite(row[0])):
            raise ValueError("characteristics of one family crossed (a compression wave steepened into a shock)")
        for pts in (mid, row):
            cloud.append(np.c_[pts[0], pts[1], pts[2], mach_from_nu(pts[3], gamma)])
            rows.append((pts[0], pts[1]))
        axis.append((a[0], float(mach_from_nu(a[3], gamma))))
        top.append((w[0], float(mach_from_nu(w[3], gamma))))
    return dict(axis=np.array(axis).T, wall=np.array(top).T, points=np.vstack(cloud).T, rows=rows)
