"""A priori stress checks for periodic compressible HIT on the 2 pi cube.

Pass the fine no-model folder containing the PVD. The reference is the
Favre covariance of the saved field, not a fully resolved DNS stress.
Compare block averaging and spherical truncation at the same coarse grid.
The diagnostic sharp test changes only the test filter of the mixed fit.
--baselines scores DMM-1 against the pure similarity term and the eddy-viscosity
models on the same fields, with the centred correlation of each stress component.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import fenice
from fenice import study
from compressible_hit import TAU


CONSTANT_C = 0.17**2   # the Smagorinsky constant 0.17, squared


def box(x, weight):
    """Separable three-point filter on the trailing spatial dimensions."""
    for axis in (-1, -2, -3):
        x = (1-2*weight)*x + weight*(np.roll(x, 1, axis)+np.roll(x, -1, axis))
    return x


def sharp_filter(n, m, cutoff):
    """Keep |k| < cutoff and sample at m cell centres, excluding Nyquist."""
    k = np.fft.fftfreq(m, 1/m)
    indices = np.ix_(*(k.astype(int),)*3)
    z, y, x = np.ix_(k, k, k)
    mask = x*x+y*y+z*z < cutoff**2
    # The first fine centre is at pi/n and the first coarse one at pi/m.
    phase = np.exp(1j*np.pi*(1/m-1/n)*(x+y+z))*mask

    def apply(a):
        if a.ndim > 3:
            return np.stack([apply(v) for v in a])
        modes = np.fft.fftn(a, norm="forward")[indices]
        return np.fft.ifftn(modes*phase, norm="forward").real
    return apply


def restrict(n, m):
    if m < 8 or m % 2 or n <= m or n % m:
        raise ValueError("Expected an even coarse divisor >= 8 below the fine size")
    r = n//m

    def average(a):
        return a.reshape(m, r, m, r, m, r).mean(axis=(1, 3, 5))
    return {"box": average, "sharp": sharp_filter(n, m, m/2)}


def moments(rho, u, filt):
    """Filtered density, Favre velocity and density-weighted covariance."""
    d = filt(rho)
    if not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("Invalid filtered density")
    v = np.stack([filt(rho*q) for q in u])/d
    stress = np.empty((3, 3, *d.shape))
    for i in range(3):
        for j in range(i, 3):
            stress[i, j] = stress[j, i] = filt(rho*u[i]*u[j])-d*v[i]*v[j]
    return d, v, stress


def strain(rho, u):
    """Cell gradient of momentum corrected by the density gradient."""
    h = 2*np.pi/len(rho)
    g = np.empty((3, 3, *rho.shape))
    for j in range(3):
        def derivative(a):
            return (np.roll(a, -1, -1-j)-np.roll(a, 1, -1-j))/(2*h)
        g[:, j] = (derivative(rho*u)-u*derivative(rho))/rho
    return (g+g.swapaxes(0, 1))/2


def dev(a):
    b = a.copy()
    i = np.arange(3)
    b[i, i] -= np.trace(a)/3
    return b


def contract(a, b):
    return np.einsum("ij...,ij...->...", a, b)


def alpha(rho, s, width):
    return -2*rho*width**2*np.sqrt(2*contract(s, s))*dev(s)


def pieces(rho, u, s, test):
    """Terms of the cell stress fit: grid similarity, Smagorinsky base, DMM-1 residual operator and Leonard stress."""
    h = 2*np.pi/len(rho)
    d, _, a = moments(rho, u, lambda x: box(x, 1/16))
    a *= rho/d
    r, v, leonard = moments(rho, u, test)
    rr, _, twice = moments(r, v, test)
    twice *= r/rr
    base = alpha(rho, s, h)
    m = alpha(r, strain(r, v), 2*h)-test(base)
    return dict(a=a, base=base, m=m, leonard=leonard, twice=twice)


def mixed(rho, u, s, test):
    """Cell stress fit, with the grid and repeated test moments of DMM-1."""
    p = pieces(rho, u, s, test)
    a, base, m = p["a"], p["base"], p["m"]
    denom = contract(m, m).mean()
    c = max(0., contract(p["leonard"]-p["twice"]+test(a), m).mean()/denom) if denom else 0.
    return a+c*base, c


def candidates(rho, u, s, test):
    """Predicted stress of DMM-1 and of the models it is compared with: similarity alone, dynamic and constant Smagorinsky."""
    p = pieces(rho, u, s, test)
    m = p["m"]
    denom = contract(m, m).mean()
    dynamic = max(0., contract(dev(p["leonard"]), m).mean()/denom) if denom else 0.
    return {"DMM-1": mixed(rho, u, s, test)[0], "similarity": p["a"],
            "dynamic Smagorinsky": dynamic*p["base"], "constant Smagorinsky": CONSTANT_C*p["base"]}


def scores(ref, pred, s):
    """Relative tensor errors, deviatoric alignment and signed energy transfer."""
    a, b = dev(ref), dev(pred)

    def norm(x):
        return np.sqrt(contract(x, x).mean())

    def ratio(x, y):
        return x/y if y else np.nan

    return dict(relative_error=ratio(norm(pred-ref), norm(ref)),
                dev_error=ratio(norm(b-a), norm(a)),
                alignment=ratio(contract(a, b).mean(), norm(a)*norm(b)),
                reference_transfer=-contract(ref, s).mean(),
                model_transfer=-contract(pred, s).mean())


def pearson(a, b):
    """Centred correlation coefficient of two fields over the volume."""
    a, b = a-a.mean(), b-b.mean()
    denom = np.sqrt((a*a).mean()*(b*b).mean())
    return (a*b).mean()/denom if denom else np.nan


def ranking(field, m):
    """Per reference filter and model: centred correlations, rms ratio, deviatoric error and transfer ratio."""
    rho = field["Density"].astype(float)
    u = np.moveaxis(field["Velocity"].astype(float), -1, 0)
    n = len(rho)
    for name, filt in restrict(n, m).items():
        d, v, ref = moments(rho, u, filt)
        s = strain(d, v)
        a = dev(ref)
        pi_ref = -contract(a, s)
        spread = lambda x: np.sqrt(((x-x.mean())**2).mean())
        for model, pred in candidates(d, v, s, lambda x: box(x, .25)).items():
            b = dev(pred)
            pi = -contract(b, s)
            yield dict(reference=name, model=model,
                       corr=np.mean([pearson(a[i, j], b[i, j]) for i in range(3) for j in range(i, 3)]),
                       corr_12=pearson(a[0, 1], b[0, 1]), corr_transfer=pearson(pi_ref, pi),
                       rms_12=spread(b[0, 1])/spread(a[0, 1]),
                       dev_error=np.sqrt(contract(b-a, b-a).mean()/contract(a, a).mean()),
                       transfer_ratio=pi.mean()/pi_ref.mean())


def evaluate(field, m):
    rho = field["Density"].astype(float)
    u = np.moveaxis(field["Velocity"].astype(float), -1, 0)
    n = len(rho)
    if rho.shape != (n,)*3 or u.shape != (3, n, n, n) or not np.all(rho > 0) or not np.isfinite(u).all():
        raise ValueError("Expected a physical cubic field")
    for name, filt in restrict(n, m).items():
        d, v, ref = moments(rho, u, filt)
        s = strain(d, v)
        for label, test in [("native", lambda x: box(x, .25)),
                            ("sharp", sharp_filter(m, m, m/4))]:
            pred, c = mixed(d, v, s, test)
            yield dict(fine=n, coarse=m, reference=name, test=label, C=c, **scores(ref, pred, s))


def check():
    """Analytic periodic modes, exact Favre moments and limiting fits."""
    close = np.testing.assert_allclose
    n, m = 32, 8
    z, y, x = (np.indices((n,)*3)+.5)*2*np.pi/n
    filters = restrict(n, m)
    sharp = filters["sharp"]
    a, b, c = (np.indices((m,)*3)+.5)*2*np.pi/m
    close(sharp(np.cos(x+2*y-z)), np.cos(c+2*b-a), atol=1e-13)
    close(sharp(np.sin(4*x)+np.cos(3*x+3*y)), 0, atol=1e-13)
    close(box(np.sin(x), .25), np.sin(x)*np.cos(np.pi/n)**2, atol=1e-13)
    close(box(np.sin(x), 1/16), np.sin(x)*(1-.25*np.sin(np.pi/n)**2), atol=1e-13)
    # Opposite velocities with densities 1 and 3 give Favre mean 1/2.
    q = (-1.)**np.indices(x.shape)[2]
    u = np.stack([q, -2*q, 0*q])
    for filt in filters.values():
        d, v, stress = moments(2+q, u, filt)
        close(d, 2)
        close(v[0], .5)
        close(stress[0, 0], 1.5)
        close(stress[0, 1], -3)
        close(stress[1, 1], 6)
        pred, coeff = mixed(d, v, strain(d, v), lambda t: box(t, .25))
        close(pred, 0, atol=1e-13)
        close(coeff, 0)
    # The comparison models: the same DMM-1 prediction, a similarity term with no fit, and the sign of the transfer.
    t = np.random.default_rng(1).standard_normal((3, n, n, n))
    rho = 1+.1*np.sin(x)*np.cos(y)
    p = candidates(rho, t, strain(rho, t), lambda q: box(q, .25))
    close(p["DMM-1"], mixed(rho, t, strain(rho, t), lambda q: box(q, .25))[0])
    close(p["constant Smagorinsky"], CONSTANT_C*alpha(rho, strain(rho, t), 2*np.pi/n))
    assert contract(dev(p["constant Smagorinsky"]), strain(rho, t)).mean() < 0
    close(pearson(t[0], 3*t[0]+2), 1)
    close(pearson(t[0], 2-t[0]), -1)
    # Check tensor orientation and the signed energy transfer independently.
    v = np.stack([np.sin(a), 0*a, 0*a])
    s = strain(np.ones_like(a), v)
    close(s[0, 2], .5*np.cos(a)*np.sinc(2/m), atol=1e-13)
    close(np.trace(s), 0)
    close(scores(-s, -s, s)["model_transfer"], .25*np.sinc(2/m)**2)
    print("Periodic filter and stress checks passed")


def plot(path, docs):
    plt = study.use_style()
    data = np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="ascii")
    n, m = data["fine"][0], data["coarse"][0]
    fig, axes = plt.subplots(3, 2, figsize=(study.FULL, 6.7), sharex=True)
    fig.suptitle(r"Compressible HIT  $\cdot$  DMM-1 stress  $\cdot$  $%d^3\to %d^3$" % (n, m))
    panels = [("relative_error", r"Stress error $\varepsilon_\tau$"),
              ("dev_error", r"Deviatoric error $\varepsilon_{\rm dev}$"),
              ("alignment", r"Deviatoric alignment"),
              ("C", r"Dynamic coefficient $C$"),
              ("reference_transfer", r"Reference transfer $\langle\Pi\rangle$"),
              ("model_transfer", r"Model transfer $\langle\Pi\rangle$")]
    for ax, (key, title) in zip(axes.flat, panels):
        ax.set_title(title, loc="left")
        for ref, color in [("box", "#006da8"), ("sharp", "#bf511b")]:
            for test, style in [("native", "-"), ("sharp", "--")]:
                if key == "reference_transfer" and test == "sharp":
                    continue
                rows = data[(data["reference"] == ref) & (data["test"] == test)]
                ax.plot(rows["t_tau"], rows[key], color=color, ls=style,
                        label=f"{ref.capitalize()} reference, {test} test")
        if key in ("relative_error", "dev_error"):
            ax.set_yscale("log")
            ax.axhline(1, color="#222831", lw=.65, ls=":")
        if key.endswith("transfer"):
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
            ax.set_xlabel(r"$t/\tau$")
        ax.margins(x=.01)
    axes[2, 1].sharey(axes[2, 0])
    axes[2, 0].autoscale(axis='y')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center",
               ncol=2, frameon=False)
    study.save(fig, "hit_filters", f"compressible_hit_filters_{n}_{m}.png", docs)
    plt.close(fig)


def baselines(folder, coarse, stride):
    """Time mean over 1 <= t/tau <= 4 of the ranking table, printed and written to baselines_<coarse>.csv."""
    snapshots = [(t, path) for t, path in fenice.read_pvd(folder) if 1 <= t/TAU <= 4][::stride]
    if not snapshots:
        raise SystemExit("No snapshots between t/tau = 1 and 4")
    rows = [row for _, path in snapshots for row in ranking(fenice.read_vtr(path), coarse)]
    keys = [k for k in rows[0] if k not in ("reference", "model")]
    table = {}
    for row in rows:
        table.setdefault((row["reference"], row["model"]), []).append([row[k] for k in keys])
    out = study.study_dir("hit_filters") / f"baselines_{coarse}.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["reference", "model", *keys])
        for (reference, model), values in table.items():
            mean = np.mean(values, axis=0)
            writer.writerow([reference, model, *(f"{v:.4f}" for v in mean)])
            print(f"{reference:6}{model:22}" + "".join(f"{k}={v:7.3f}  " for k, v in zip(keys, mean)))
    print(f"{len(snapshots)} snapshots; {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--coarse", type=int, default=32)
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--baselines", action="store_true", help="rank DMM-1 against the similarity term and the eddy-viscosity models")
    parser.add_argument("--stride", type=int, default=6, help="every STRIDE-th snapshot between t/tau = 1 and 4 (--baselines)")
    args = parser.parse_args()
    if args.check:
        check()
        if not args.folder and not args.replot:
            return
    if args.baselines:
        if not args.folder:
            parser.error("--baselines needs the snapshot folder")
        baselines(args.folder, args.coarse, args.stride)
        return
    if not args.folder and not args.replot:
        parser.error("Pass a periodic HIT snapshot folder or --replot")
    out = study.study_dir("hit_filters") / f"stress_{args.coarse}.csv"
    if not args.replot:
        rows = []
        for t, path in fenice.read_pvd(args.folder):
            print(Path(path).name, flush=True)
            rows.extend(dict(t_tau=t/TAU, **row) for row in evaluate(fenice.read_vtr(path), args.coarse))
        if not rows:
            parser.error("No snapshots")
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(out)
    plot(out, args.docs)


if __name__ == "__main__":
    main()
