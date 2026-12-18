"""Attached and detached shocks on first-order body-fitted meshes.

Run with --check to test both bands, or --docs to also publish the figure.
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np

from fenice import read_vtu, study
from fenice.msh import cylinder as cylinder_mesh

STUDY = "unstructured"
GAMMA = 1.4
ANGLE_BAND, ANGLE_DRIFT = 1., .1
DISTANCE_BAND, DISTANCE_DRIFT = .10, .02


def weak_angle():
    """Weak root of the theta-beta-M relation for M=2 and theta=10 degrees."""
    lo, hi = math.asin(.5), math.pi/3
    for _ in range(60):
        b = (lo + hi)/2
        turn = 2*(4*math.sin(b)**2 - 1)/(math.tan(b)*(4*(GAMMA + math.cos(2*b)) + 2))
        if turn < math.tan(math.radians(10)):
            lo = b
        else:
            hi = b
    return (lo + hi)/2


def crossing(distance, pressure, normal_mach):
    """First crossing of the pressure midpoint in upstream-to-wall order."""
    target = 1/GAMMA + (normal_mach**2 - 1)/(GAMMA + 1)
    hits = np.flatnonzero(pressure >= target)
    if not hits.size or hits[0] == 0:
        raise ValueError("shock is not bracketed by the sampled pressures")
    j = hits[0]
    return np.interp(target, pressure[j-1:j+1], distance[j-1:j+1])


def samples(path):
    data = read_vtu(path)
    for field in ("Density", "Pressure"):
        if not np.all(np.isfinite(data[field]) & (data[field] > 0)):
            raise ValueError(f"{path} has invalid {field}")
    if not np.all(data["types"] == 9):
        raise ValueError("expected quadrangles")
    xy = data["points"][data["connectivity"].reshape(-1, 4), :2].mean(axis=1)
    return xy[:, 0], xy[:, 1], data["Pressure"]


def wedge(path):
    x, y, pressure = samples(path)
    beta = weak_angle()
    columns = np.unique(x[(x >= .65) & (x <= 1.25)])
    heights = []
    for column in columns:
        ids = np.flatnonzero(x == column)
        ids = ids[np.argsort(-y[ids])]
        heights.append(crossing(y[ids], pressure[ids], 2*math.sin(beta)))
    offset = columns - .25
    slope, _ = np.polyfit(offset, heights, 1)
    return math.degrees(math.atan(slope)), (offset, heights)


def cylinder(path):
    x, y, pressure = samples(path)
    angle = np.arctan2(y, -x)
    ids = np.flatnonzero(angle < 2*angle.min())
    radius = np.hypot(x, y)
    ids = ids[np.argsort(-radius[ids])]
    distance = radius[ids] - 1
    return crossing(distance, pressure[ids], 3.), (distance, pressure[ids]*GAMMA)


def measure(name, end, evaluate):
    case = Path(__file__).resolve().parents[2] / ("unstructured_" + name)
    start = time.perf_counter()
    folder = study.run_cached(STUDY, name, case)
    with np.load(folder / "final.npz") as state:
        if not np.isclose(float(state["t"]), end):
            raise ValueError("incomplete study")
        step = int(state["step"])
    files = {int(p.stem.rsplit("_", 1)[1]): p for p in folder.glob("*/*.vtu")}
    earlier, = [k for k in files if 0 < k < step]
    previous, _ = evaluate(files[earlier])
    final, plot = evaluate(files[step])
    print(f"{name} {step} steps in {time.perf_counter()-start:.3f}s including lookup and analysis")
    print(f"t={end-1}: {previous:.7f}, t={end}: {final:.7f}, drift {abs(final-previous):.7f}")
    return final, abs(final-previous), plot


def late_history(n):
    """Continue past the early acceptance window on the original and a finer grid."""
    directory = study.study_dir(STUDY) / f"resolution_{n}"
    directory.mkdir(exist_ok=True)
    mesh = directory / "test.msh"
    cylinder_mesh(mesh, n)
    folder = study.run_cached(STUDY, f"resolution_{n}_late", "unstructured_cylinder",
                              "t_end=24", "write_interval_time=1", f"mesh_file={mesh}", threads=4)
    files = sorted(folder.glob("*/*.vtu"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    if len(files) != 25:
        raise ValueError("expected initial state and 24 unit-time snapshots")
    values = np.array([cylinder(f)[0] for f in files[1:]])
    print(f"{3*n} x {2*n}, t=24: {values[-1]:.7f}, last change {abs(values[-1]-values[-2]):.7f}")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the bands without plotting")
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--extended", action="store_true", help="check the refined late-time solution too")
    args = parser.parse_args()
    angle, da, front = measure("wedge", 3, wedge)
    distance, dd, profile = measure("cylinder", 6, cylinder)
    theory = math.degrees(weak_angle())
    # Billig (1967), circular cylinder in air, distance measured from the nose.
    fit = .386*math.exp(4.67/9)
    error = abs(distance/fit - 1)
    print(f"Wedge reference {theory:.6f} deg, error {abs(angle-theory):.6f} deg")
    print(f"Cylinder reference {fit:.6f} radii, error {error:.3%}")
    if not (abs(angle-theory) <= ANGLE_BAND and da <= ANGLE_DRIFT and
            error <= DISTANCE_BAND and dd <= DISTANCE_DRIFT):
        raise SystemExit("Shock validation failed")
    if args.extended or args.docs:
        coarse, fine = (late_history(n) for n in (32, 96))
        print(f"Late stand-off errors: original {abs(coarse[-1]/fit-1):.3%}, refined {abs(fine[-1]/fit-1):.3%}")
        if abs(fine[-1]/fit-1) > DISTANCE_BAND or abs(fine[-1]-fine[-2]) > DISTANCE_DRIFT:
            raise SystemExit("Late refined shock validation failed")
    if args.check and not args.docs:
        return
    plt = study.use_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(study.FULL, 2.8), layout="constrained")
    x, y = front
    a.plot(x, x*math.tan(weak_angle()), color="black", label="Weak shock")
    a.plot(x, y, "o", ms=3, markevery=2, label="Pressure midpoint")
    a.set(xlabel="Distance from corner", ylabel="Shock height", title="Mach 2 wedge")
    b.plot(*profile, label="Pressure")
    b.axvline(fit, ls="--", color="black", label="Billig")
    b.plot(distance, 1 + GAMMA*8/(GAMMA+1), "o", label="Midpoint")
    b.set(xlabel="Distance from nose / radius", ylabel="Pressure / upstream pressure",
          title="Mach 3 cylinder", xlim=(0, 1.3))
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=8)
    study.save(fig, STUDY, "unstructured_shocks.png", docs=args.docs)
    if args.extended or args.docs:
        fig, ax = plt.subplots(figsize=(study.FULL, 2.8), layout="constrained")
        ax.axhspan(fit*(1-DISTANCE_BAND), fit*(1+DISTANCE_BAND), color="#dcefe5", label="10% band")
        ax.axhline(fit, color="black", ls="--", label="Billig")
        for history, label in ((coarse, "96 x 64"), (fine, "288 x 192")):
            ax.plot(range(1, 25), history, "o-", ms=3, label=label)
        ax.set(xlabel="Time", ylabel="Stand-off / radius", xlim=(1, 24))
        ax.legend(frameon=False, loc="lower right", ncol=2)
        study.save(fig, STUDY, "unstructured_standoff.png", docs=args.docs)


if __name__ == "__main__":
    main()
