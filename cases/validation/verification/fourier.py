"""Positive scalar characteristic on a square grid, Courant number per axis.

Sample a unit cosine at all phase offsets. Project the residual or a complete
SSP step onto its fundamental. This equivalent linear response includes stage
limiting but excludes harmonics from the reported amplitude. It is not a
nonlinear stability bound. The central average (KEEP) is checked against its
closed form (no damping, phase sin(kh)) and tabulated, not drawn: the solver
has no central flux.
"""
import argparse
from pathlib import Path

from fenice import study
import numpy as np


def face(name, q, shift):
    left, right = shift(q, -1), shift(q, 1)
    if name == "Upwind":
        return q
    if name == "KEEP":
        return (q+right)/2
    if name.startswith("WENO"):
        l2, r2 = shift(q, -2), shift(q, 2)
        p = np.array([2*l2-7*left+11*q, -left+5*q+2*right, 2*q+5*right-r2])/6
        weights = np.array([.1, .6, .3])[:, None, None]
        if name == "WENO optimal":
            return (weights*p).sum(axis=0)
        s = np.array([l2-2*left+q, left-2*q+right, q-2*right+r2])
        t = np.array([l2-4*left+3*q, left-right, 3*q-4*right+r2])
        beta = 13*s*s/12 + t*t/4
        eps = 2e-7*(l2*l2+left*left+q*q+right*right+r2*r2)+1e-300
        weights = weights*(1+abs(beta[0]-beta[2])/(beta+eps))
        return (weights*p).sum(axis=0)/weights.sum(axis=0)
    a, b = q-left, right-q
    x, y = abs(a), abs(b)
    small = np.minimum(x, y)
    slope = {"Minmod": small, "MC": np.minimum(2*small, (x+y)/2),
             "Van Leer": 2*x*y/(x+y+1e-300),
             "Koren": np.minimum(2*small, (2*x+y)/3),
             "Superbee": np.minimum(2*small, np.maximum(x, y))}[name]
    return q + np.where(a*b > 0, np.sign(a)*slope/2, 0)


def response(name, dimensions, cfl, size=512):
    # Equal phase increments on active axes. Every row samples one kh.
    phase = 2*np.pi*np.arange(size)/size
    steps = np.arange(1, size//2+1)
    q = np.broadcast_to(np.cos(phase), (len(steps), size))

    def shift(v, offset):
        return v[np.arange(len(steps))[:, None], (np.arange(size)+offset*steps[:, None]) % size]

    def residual(v):
        f = face(name, v, shift)
        if name.endswith("fourth") and dimensions == 2:
            # Point conversion then flux averaging, one transverse direction.
            def correction(z):
                return (shift(z, -1)-2*z+shift(z, 1))/24
            point = f-correction(f)
            f = point+correction(point)
        return dimensions*(shift(f, -1)-f)

    def project(v):
        return 2*np.mean(v*np.exp(-1j*phase), axis=1)

    r = residual(q)
    first = q+cfl*r
    second = first+cfl*residual(first)
    middle = (3*q+second)/4
    third = (q+2*(middle+cfl*residual(middle)))/3
    return np.array([project(r), np.log(project((q+second)/2))/cfl,
                     np.log(project(third))/cfl])/dimensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfl", type=float, default=.35)
    parser.add_argument("--docs", action="store_true")
    args = parser.parse_args()
    if not 0 < args.cfl <= .5:
        parser.error("Use a per-axis CFL in (0, 0.5]")
    root = Path(__file__).resolve().parents[3]
    out = root / "results/fourier"
    out.mkdir(parents=True, exist_ok=True)
    theta = np.pi*np.arange(1, 257)/256
    for name, exact in [("Upwind", np.exp(-1j*theta)-1), ("KEEP", -1j*np.sin(theta))]:
        for d in (1, 2):
            z = exact*d*args.cfl
            expected = [exact, np.log(1+z+z*z/2)/(d*args.cfl),
                        np.log(1+z+z*z/2+z**3/6)/(d*args.cfl)]
            np.testing.assert_allclose(response(name, d, args.cfl), expected, atol=1e-12)
    plt = study.use_style()
    fig, axes = plt.subplots(3, 2, figsize=(study.FULL, 7), sharex=True, sharey="col")
    colors = ["#222831", "#006da8", "#21834f", "#bf511b", "#74439a", "#ad3050",
              "#006da8", "#21834f", "#bf511b", "#222831"]
    lines = ["--", "-", "-", "-", "-.", "-", ":", "--", ":", "-"]
    names = ["Upwind", "Minmod", "Van Leer", "MC", "Koren", "Superbee",
             "WENO optimal", "WENO5-Z", "WENO5-Z fourth", "KEEP"]
    labels = {"Upwind": "First order", "WENO optimal": "WENO5, linear weights", "WENO5-Z": "WENO5-Z",
              "WENO5-Z fourth": "WENO5-Z, fourth-order quadrature"}
    for d in (1, 2):
        for i, name in enumerate(names):
            rates = response(name, d, args.cfl)
            np.savetxt(out / f"{d}d_{name}.csv", np.column_stack([theta, -rates.real.T, -rates.imag.T]),
                       delimiter=",", comments="", header="kh,D_space,D_RK2,D_RK3,K_space,K_RK2,K_RK3")
            if d == 2 and name != "KEEP":
                for pair, rate in zip(axes, rates):
                    for ax, y in zip(pair, (-rate.real, -rate.imag)):
                        ax.plot(theta/np.pi, y, label=labels.get(name, name), color=colors[i], ls=lines[i])
    for row, method in zip(axes, ("Space only", "SSP-RK2", "SSP-RK3")):
        row[0].axhline(0, color="#222831", lw=.6)
        row[1].plot(theta/np.pi, theta, ":", color="#222831", label="Exact phase")
        for ax, quantity in zip(row, (r"Damping $D$", r"Phase $k^*h$")):
            ax.set_title(method + r" $\cdot$ " + quantity, loc="left")
            ax.set_xlim(0, 1)
    for ax in axes[-1]:
        ax.set_xlabel(r"$kh/\pi$")
    fig.suptitle(r"Diagonal advection  $\cdot$  Fundamental response  $\cdot$  CFL "
                 + f"{args.cfl:g} per axis")
    fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center",
               ncol=4, frameon=False, columnspacing=1.1)
    path = study.save(fig, "fourier", "fourier_schemes.png", args.docs)
    (out / "schemes.svg").write_bytes(path.with_suffix(".svg").read_bytes())
    plt.close(fig)


if __name__ == "__main__":
    main()
