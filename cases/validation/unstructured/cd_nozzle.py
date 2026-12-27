"""Run the planar nozzle and check section averages on the triangular mesh."""
import argparse

import numpy as np

from fenice import read_vtu, study

P0, T0, BACK = 1.2, 1., 1/1.4
STUDY = "unstructured/cd_nozzle_total"


def cut(data, x):
    """Cells and intersection lengths along a vertical cut."""
    triangles = data["connectivity"].reshape(-1, 3)
    a, b = data["points"][triangles, :2].transpose(2, 0, 1)
    i, j = np.nonzero((a <= x) != (np.roll(a, -1, axis=1) <= x))
    k = (j + 1) % 3
    t = (x - a[i, j]) / (a[i, k] - a[i, j])
    y = b[i, j] + t * (b[i, k] - b[i, j])
    dy = np.abs(np.diff(y.reshape(-1, 2), axis=1)).ravel()
    return i[::2], dy


def section(data, x):
    """Integrate piecewise constant cell values over a vertical cut."""
    cells, dy = cut(data, x)
    flux = data["Density"][cells] * data["Velocity"][cells, 0]
    return (dy.sum(), np.average(data["Mach"][cells], weights=dy),
            np.average(data["Pressure"][cells], weights=dy), dy @ flux)


def colormaps():
    """Mach number: teal below the sonic line, terracotta above, cream at M = 1 (use with mach_norm); pressure: cream to teal."""
    from matplotlib.colors import LinearSegmentedColormap
    mach = LinearSegmentedColormap.from_list("nozzle_mach", ["#0f2a36", "#1b5361", "#5f9ea6", "#f6f6ef",
                                                             "#e0a17f", "#b64e40", "#5e2018"])
    pressure = LinearSegmentedColormap.from_list("nozzle_p", ["#f6f6ef", "#a9cfcf", "#4f8f9a", "#1b5361", "#0f2a36"])
    return mach, pressure


def mach_norm(top=2.3):
    """Colour scale of the Mach number: linear on each side of M = 1."""
    from matplotlib.colors import TwoSlopeNorm
    return TwoSlopeNorm(1., 0., top)


def height(x):
    return .5 + np.where(x < 0, .35*(1 - np.cos(np.pi*x/2)),
                         .30*(1 - np.cos(np.pi*x/4)))


def area(m):
    """Isentropic A/A* for gamma = 1.4."""
    return ((5 + m*m)/6)**3 / m


def invert(ratio, supersonic):
    lo, hi = np.where(supersonic, 1., 0.), np.where(supersonic, 5., 1.)
    for _ in range(50):
        mid = (lo + hi)/2
        lower = (area(mid) < ratio) == supersonic
        lo, hi = np.where(lower, mid, lo), np.where(lower, hi, mid)
    return (lo + hi)/2


def static(m):
    return (1 + .2*m*m)**-3.5


def shock_state(x):
    """Downstream critical height, total pressure recovery and exit p/p01."""
    m1 = invert(height(x)/.5, True)
    m2 = np.sqrt((1 + .2*m1*m1)/(1.4*m1*m1 - .2))
    critical = height(x)/area(m2)
    recovery = static(m1)*(7*m1*m1 - 1)/6/static(m2)
    return critical, recovery, recovery*static(invert(1.1/critical, False))


def shock_location():
    target = BACK/P0
    lo, hi = 0., 4.
    if not shock_state(hi)[2] < target < shock_state(lo)[2]:
        raise ValueError("Back pressure outside the internal shock range")
    for _ in range(45):
        mid = (lo + hi)/2
        if shock_state(mid)[2] > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def compare(folder, x, mach, pressure, axes, label, color):
    xs = shock_location()
    critical, recovery, _ = shock_state(xs)

    def profiles(z, after):
        m = invert(height(z)/np.where(after, critical, .5), (z > 0) & ~after)
        return m, static(m)*np.where(after, recovery, 1.)

    mt, pt = profiles(x, x > xs)
    # Duplicate the shock station to draw the exact jump.
    z = np.sort(np.r_[x, xs, xs, 0.])
    curves = profiles(z, np.arange(len(z)) > np.searchsorted(z, xs))
    numerical = pressure/P0
    np.savetxt(folder / "profiles.csv", np.c_[x, mach, mt, numerical, pt],
               delimiter=",", header="x,M_2D,M_theory,p_over_p0_2D,p_over_p0_theory", comments="")
    print(f"Section p0 {pressure[0]/static(mach[0]):.5f}, theory shock x {xs:.4f}, total pressure recovery {recovery:.4f}")
    axes[0].set_title(label)
    for ax, values, curve, label in zip(axes, (mach, numerical), curves, (r"$M$", r"$p/p_{0,1}$")):
        ax.plot(z, curve, color="0.2", ls="--", label="Quasi-1D theory")
        ax.plot(x, values, color=color, marker="o", mfc="white", ms=3,
                markevery=15, label="2D section mean")
        ax.set(xlim=(-2, 4), ylabel=label)
    axes[-1].set_xlabel(r"$x$")
    return xs


def analyze(folder, axes, label, color, check):
    files = sorted(folder.glob("*/*.vtu"), key=lambda p: int(p.stem.split("_")[-1]))
    previous = read_vtu(files[-2])
    for path in files[-2:]:
        data = read_vtu(path)
        print(path.name, len(data["types"]), "triangles")
        print("      x   height     Mach        p   mass flow")
        for x in (-1.999, 0., .5, 1., 2., 3., 3.999):
            print(f"{x:7.3f}", *(f"{v:8.5f}" for v in section(data, x)))

    stations = np.linspace(-2., 4., 301)
    stations[[0, -1]] = -1.999, 3.999
    _, mach, pressure, flow = np.array([section(data, x) for x in stations]).T
    shock = np.argmax(-np.diff(mach))
    drift = np.max(np.abs(mach - [section(previous, x)[1] for x in stations]))
    choked = .5*P0*np.sqrt(1.4/T0)*(5/6)**3
    print(f"Peak section Mach drift {drift:.3g}, theoretical half-channel mass flow {choked:.5f}")
    measured = .5*(stations[shock] + stations[shock+1])
    print(f"Steepest Mach drop near x = {measured:.2f}")
    predicted = compare(folder, stations, mach, pressure, axes, label, color)
    if check:
        h, mt, _, _ = section(data, 0.)
        upstream = section(data, measured - .3)
        downstream = section(data, measured + .3)
        if not (abs(h - .5) < .002 and .93 < mt < 1.05 and
                mach[0] < .3 and upstream[1] > 1.4 and downstream[1] < .7 and
                abs(measured - predicted) < .2 and downstream[2] > 2 * upstream[2] and abs(pressure[-1] - BACK) < .01 and
                abs(pressure[0]/static(mach[0])/P0 - 1) < .005 and abs(flow[0]/choked - 1) < .03 and
                drift < .01 and
                abs(flow[-1] / flow[0] - 1) < .02):
            raise SystemExit("Nozzle geometry, choking, shock or end flux check failed")
        print("PASS")

    return data


def contours(plt, data, study_name, title, name="cd_nozzle.png", docs=False):
    fig, axes = plt.subplots(2, 1, figsize=(study.FULL, 3.4), layout="constrained", sharex=True)
    mach, pressure = colormaps()
    for ax, field in zip(axes, ("Mach", "Pressure")):
        ax.set_aspect("equal")
        scale = dict(cmap=mach, norm=mach_norm()) if field == "Mach" else dict(cmap=pressure, vmin=0, vmax=P0)
        im = ax.tripcolor(*data["points"][:, :2].T, data["connectivity"].reshape(-1, 3),
                          facecolors=data[field], rasterized=True, **scale)
        fig.colorbar(im, ax=ax, label=field)
        ax.set_ylabel("y")
    axes[-1].set_xlabel("x")
    fig.suptitle(title)
    study.save(fig, study_name, name, docs=docs)
    plt.close(fig)


def against_theory(runs, study_name, name, docs=False, check=False):
    """Section means of a first-order and a MUSCL run ((folder, label, colour) each) against quasi-1D theory; returns their last snapshots."""
    plt = study.use_style()
    fig, axes = plt.subplots(2, 2, figsize=(study.FULL, 4.35), sharex=True, sharey="row")
    last = []
    for column, (folder, label, color) in enumerate(runs):
        print(label)
        last.append(analyze(folder, axes[:, column], label, color, check))
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    study.save(fig, study_name, name, docs=docs)
    plt.close(fig)
    return last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--force", action="store_true", help="rerun both orders")
    args = parser.parse_args()
    runs = [("cd_nozzle_total", "First order", "#166998", ()),
            ("cd_nozzle_total_muscl", "MUSCL + SSP-RK2", "#b34919",
             ("reconstruction=muscl", "time_scheme=ssprk2"))]
    folders = [study.run_cached("unstructured", tag, "cd_nozzle", *overrides, threads=1, force=args.force) for tag, _, _, overrides in runs]
    last = against_theory([(folder, label, color) for folder, (_, label, color, _) in zip(folders, runs)], STUDY, "comparison.png", check=args.check)
    for data, (tag, label, _, _) in zip(last, runs):
        contours(study.use_style(), data, "unstructured/" + tag, label + r" at $t=240$")


if __name__ == "__main__":
    main()
