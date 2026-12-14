"""Screen the developed LES Turbulent Channel using saved snapshots only.

Pass the run folder, case output folder, or PVD index. The default window starts
at t=100 (use --start 0 for startup). In a live folder, a VTR outside the PVD
index is usable when its step has a timestamp in the monitor CSV.
The thresholds are screening criteria for this case. Correlated snapshots and
seeded startup modes limit what can be inferred from a short window.
Exit codes: 0 meets the screening criteria, 1 fails, 3 insufficient coverage.
"""
import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import fenice
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
COMPONENTS = ("u_rms", "v_rms", "w_rms")
SHEAR = ("lower_minus_uv", "upper_plus_uv")
METRICS = ("bulk_velocity", "wall_drag", "drag_over_forcing", *COMPONENTS, *SHEAR)
PROFILES = ("mean_u", *COMPONENTS, "minus_uv")
LIMITS = {
    "mean_flow_block_relative_range": 0.05,
    "turbulence_block_relative_range": 0.20,
    "drag_balance_error": 0.10,
    "min_rms_over_bulk": 0.005,
    "min_signed_shear_over_drag_velocity_squared": 0.05,
    "min_last_over_first": 0.80,
    "min_snapshots_per_block": 3,
    "max_snapshot_gap_over_block_duration": 0.50,
}


def locate(source):
    if source.is_file() and source.suffix.lower() == ".pvd":
        return source.parent, source
    if not source.is_dir():
        raise ValueError(f"Expected a case output folder, run folder or PVD index: {source}")
    for pattern in ("", "*/"):
        folders = {p.parent for glob in ("*.pvd", "*_monitor.csv", "*.vtr")
                   for p in source.glob(pattern + glob)}
        if len(folders) == 1:
            return folders.pop(), None
        if folders:
            raise ValueError(f"Multiple case output folders in {source}; specify one case or PVD")
    return source, None


def catalog(folder, index):
    explicit_index = index is not None
    if index is None:
        indices = sorted(folder.glob("*.pvd"))
        if len(indices) > 1:
            raise ValueError(f"Multiple PVD indices in {folder}; specify one PVD")
        index = indices[0] if indices else None
    indexed = {}
    if index is not None:
        for time, filename in fenice.read_pvd(index):
            path = Path(filename).resolve()
            if path.suffix.lower() != ".vtr":
                raise ValueError(f"Expected VTR in {index}: {path.name}")
            if path in indexed and indexed[path] != time:
                raise ValueError(f"Conflicting PVD times for {path.name}")
            indexed[path] = time

    live, unmatched = {}, []
    if not explicit_index:
        monitors = sorted(folder.glob("*_monitor.csv"))
        if index is not None:
            monitors = [p for p in monitors if p.name == f"{index.stem}_monitor.csv"]
            prefix = index.stem
        elif len(monitors) == 1:
            prefix = monitors[0].name.removesuffix("_monitor.csv")
        elif len(monitors) > 1:
            raise ValueError(f"Multiple monitors in {folder}; specify a PVD")
        else:
            stems = {p.stem.rpartition("_")[0] for p in folder.glob("*.vtr")}
            if len(stems) > 1:
                raise ValueError(f"Multiple VTR series in {folder}; specify a PVD")
            prefix = next(iter(stems), "")
        # A monitor can be growing. Ignore a trailing row that has not been flushed in full.
        monitor_times = {}
        if monitors:
            complete_lines = monitors[0].read_bytes().split(b"\n")[:-1]
            for row in csv.DictReader(line.decode("utf-8").rstrip("\r") for line in complete_lines):
                monitor_times[int(row["step"])] = float(row["t"])
        for path in sorted(folder.glob(f"{prefix}_*.vtr")):
            path = path.resolve()
            if path in indexed:
                continue
            step = path.stem.rpartition("_")[2]
            if step.isdecimal() and int(step) in monitor_times:
                live[path] = monitor_times[int(step)]
            else:
                unmatched.append(path.name)

    frames = sorted((t, p) for p, t in (indexed | live).items())
    times = np.array([t for t, _ in frames])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Snapshot times must be finite and distinct")
    return frames, {"pvd": str(index) if index is not None else None,
                    "pvd_frames": len(indexed), "monitor_matched_frames": len(live),
                    "unmatched_vtrs": unmatched}


class Channel:
    def __init__(self, field, gx):
        self.nodes = tuple(field[axis] for axis in "xyz")
        dx, dy, dz = (np.diff(nodes) for nodes in self.nodes)
        if any(not np.isfinite(widths).all() or np.any(widths <= 0) for widths in (dx, dy, dz)):
            raise ValueError("Expected finite, strictly increasing grid coordinates")
        y = self.nodes[1] - self.nodes[1][0]
        self.delta = y[-1] / 2
        self.y = (y[:-1] + y[1:]) / (2 * self.delta)
        self.xw, self.yw, self.zw = dx / dx.sum(), dy / dy.sum(), dz / dz.sum()
        # Split a cell that crosses the centerline between the two half-channel averages.
        below = np.clip(self.delta - y[:-1], 0, dy)
        self.half_weights = np.stack((below, below - dy)) / self.delta
        self.gx = gx

    def planes(self, field):
        return np.einsum("k,i,kji...->j...", self.zw, self.xw, field)

    def sample(self, field):
        if any(not np.array_equal(nodes, field[axis]) for nodes, axis in zip(self.nodes, "xyz")):
            raise ValueError("Grid changed within the averaging window")
        vel, rho = field["Velocity"], field["Density"]
        if vel.ndim != 4 or vel.shape[-1] != 3 or min(vel.shape[:3]) < 2:
            raise ValueError("Expected a three-dimensional channel with three velocity components")
        wall = np.zeros_like(rho, dtype=bool)
        wall[:, (0, -1), :] = True
        if not np.array_equal(field["WallMask"], wall) or np.any(field["WallModelFallback"]):
            raise ValueError("Expected modeled walls on both y boundaries without fallback")
        wall_shear = field["WallShearX"]
        if any(not np.isfinite(a).all() for a in (vel, rho, wall_shear)) or np.any(rho <= 0):
            raise ValueError("Expected finite velocities and wall shear and positive density")
        density = self.yw @ self.planes(rho)
        bulk = (self.yw @ self.planes(rho * vel[..., 0])) / density
        drag = -self.planes(wall_shear)[[0, -1]].mean()
        if bulk <= 0 or drag <= 0:
            raise ValueError("Expected positive streamwise bulk velocity and opposing wall drag")
        plane_mean = self.planes(vel)
        prime = vel - plane_mean[None, :, None, :]
        variance = self.planes(prime**2)
        minus_uv = -self.planes(prime[..., 0] * prime[..., 1])
        scalars = np.r_[bulk, drag, drag / (density * self.gx * self.delta),
                        self.yw @ variance, self.half_weights @ minus_uv]
        return scalars, np.column_stack((plane_mean[:, 0], variance, minus_uv)), density


def average(times, data, left, right):
    """Integrate linearly interpolated moments on an interval bounded by observed times."""
    if left == right:
        return data[0].copy()
    endpoints = np.array([left, right])
    i = np.clip(np.searchsorted(times, endpoints) - 1, 0, len(times) - 2)
    fraction = (endpoints - times[i]) / (times[i + 1] - times[i])
    shape = (2,) + (1,) * (data.ndim - 1)
    interpolated = data[i] + fraction.reshape(shape) * (data[i + 1] - data[i])
    inside = (times > left) & (times < right)
    values = np.concatenate((interpolated[:1], data[inside], interpolated[1:]))
    weights = np.diff(np.r_[left, times[inside], right])
    return np.average((values[1:] + values[:-1]) / 2, axis=0, weights=weights)


def rms_columns(values, columns):
    values = values.copy()
    values[..., columns] = np.sqrt(values[..., columns])
    return values


def relative_range(values):
    scale = np.mean(np.abs(values), axis=0)
    return np.divide(np.ptp(values, axis=0), scale, out=np.zeros_like(scale), where=scale > 0)


def assess(blocks, block_profiles, y_weights, mean, shear_scale, adequate):
    levels = blocks if len(blocks) else mean[None]
    spreads = relative_range(blocks) if len(blocks) else None
    profile_spreads = None
    if len(block_profiles):
        scale = np.sqrt(y_weights @ np.mean(np.abs(block_profiles), axis=0)**2)
        change = np.sqrt(y_weights @ np.ptp(block_profiles, axis=0)**2)
        profile_spreads = np.divide(change, scale, out=np.zeros_like(scale), where=scale > 0)
    ratios = [float(last / first) if first > 0 else None
              for first, last in zip(blocks[0, 3:], blocks[-1, 3:])] if len(blocks) else [None] * 5
    rms_over_bulk = (levels[:, 3:6] / levels[:, :1]).min(axis=0)
    signed_shear = (levels[:, 6:] / shear_scale).min(axis=0)
    checks = {
        "bulk_and_wall_drag_stationary": spreads is not None
        and spreads[0] <= LIMITS["mean_flow_block_relative_range"]
        and spreads[1] <= LIMITS["turbulence_block_relative_range"],
        "rms_and_signed_shear_stationary": spreads is not None
        and np.all(spreads[3:] <= LIMITS["turbulence_block_relative_range"]),
        "wall_normal_profiles_stationary": profile_spreads is not None
        and profile_spreads[0] <= LIMITS["mean_flow_block_relative_range"]
        and np.all(profile_spreads[1:] <= LIMITS["turbulence_block_relative_range"]),
        "mean_drag_balances_forcing": abs(mean[2] - 1) <= LIMITS["drag_balance_error"],
        "all_three_components_resolved": np.all(rms_over_bulk >= LIMITS["min_rms_over_bulk"]),
        "reynolds_shear_expected_sign_and_magnitude_in_both_halves":
            np.all(signed_shear >= LIMITS["min_signed_shear_over_drag_velocity_squared"]),
        "fluctuations_and_shear_persist": all(r is not None and r >= LIMITS["min_last_over_first"]
                                            for r in ratios),
    }
    return {
        "checks": {name: bool(value) if adequate else None for name, value in checks.items()},
        "block_relative_ranges": dict(zip(METRICS, spreads)) if spreads is not None else None,
        "profile_relative_ranges": dict(zip(PROFILES, profile_spreads)) if profile_spreads is not None else None,
        "last_over_first_block": dict(zip((*COMPONENTS, *SHEAR), ratios)),
        "minimum_rms_over_bulk": dict(zip(COMPONENTS, rms_over_bulk)),
        "minimum_signed_shear_over_drag_velocity_squared": dict(zip(SHEAR, signed_shear)),
    }


def save_plots(output, times, history, y, profile, blocks, block_profiles, mean, shear_scale, coverage, status):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, layout="constrained")
    groups = [(0,), (2,), (3, 4, 5), (6, 7)]
    labels = [("Bulk velocity",), ("Wall drag / forcing",), ("u", "v", "w"),
              ("Lower half", "Upper half")]
    units = ["Velocity", "Drag / forcing", "RMS / mean bulk velocity",
             "Signed shear / (mean drag / mean density)"]
    scales = [1, 1, mean[0], shear_scale]
    for ax, columns, names, ylabel, scale in zip(axes.flat, groups, labels, units, scales):
        for i, name in zip(columns, names):
            style = "x--" if i == 7 else ".-"
            line, = ax.plot(times, history[:, i] / scale, style, label=name)
            for block, row in zip(coverage, blocks):
                if block["snapshots"]:
                    ax.hlines(row[i] / scale, block["start"], block["end"],
                              color=line.get_color(), linewidth=2.5, alpha=0.65)
        if len(names) > 1:
            ax.legend()
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0, 1].axhline(1, color="0.35", ls="--", lw=1)
    axes[1, 0].set_xlabel("Simulation time")
    axes[1, 1].set_xlabel("Simulation time")
    fig.suptitle("Channel history and time-block averages\n" + status.replace("_", " ").capitalize())
    fig.savefig(output / "history.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, layout="constrained")
    axes[1, 2].remove()
    labels = ["Mean streamwise velocity", "Streamwise RMS", "Wall-normal RMS",
              "Spanwise RMS", r"$-\langle u'v'\rangle$"]
    for i, (ax, label, scale) in enumerate(zip(axes.flat, labels, [mean[0]] * 4 + [shear_scale])):
        for block, row in zip(coverage, block_profiles):
            if block["snapshots"]:
                ax.plot(y, row[:, i] / scale, alpha=0.75, label=f'{block["start"]:.3g}–{block["end"]:.3g}')
        ax.plot(y, profile[:, i] / scale, color="k", lw=1.8, label="Full window")
        ax.axvline(1, color="0.6", ls=":", lw=1)
        ax.set(xlabel=r"Distance from lower wall / $\delta$", ylabel=label)
        ax.grid(alpha=0.25)
    axes[1, 1].axhline(0, color="0.6", ls="--", lw=1)
    axes[0, 0].legend(fontsize="small", ncol=2)
    fig.suptitle(r"Wall-normal profiles  |  velocities / mean bulk velocity, shear / (mean drag / mean density)")
    fig.savefig(output / "profiles.png", dpi=150)
    plt.close(fig)


def analyse(args):
    folder, index = locate(args.source.resolve())
    frames, provenance = catalog(folder, index)
    output = args.out or folder.with_name(f"{folder.name}_stationarity")
    output.mkdir(parents=True, exist_ok=True)
    selected = [(t, p) for t, p in frames if args.start <= t <= args.end]
    report = {
        "status": "insufficient_coverage",
        "source": str(folder), **provenance,
        "available_window": [frames[0][0], frames[-1][0]] if frames else None,
        "requested_window": [args.start, args.end if np.isfinite(args.end) else None],
        "analysed_window": [selected[0][0], selected[-1][0]] if selected else None,
        "snapshots": len(selected), "requested_blocks": args.blocks, "gx": args.gx,
        "limits": {**LIMITS, "min_bulk_half_height_crossings_per_block": args.min_block_crossings},
        "method": {
            "fluctuations": "Velocity minus the area-weighted x-z plane mean at each y and snapshot",
            "averages": "Mass-weighted bulk, volume-weighted fluctuation moments, area-weighted wall drag",
            "time": "Integrate linearly interpolated moments before taking RMS",
            "shear": "Half-channel means of -<u'v'> below and +<u'v'> above the centerline",
            "relative_range": "(largest block value - smallest block value) / mean absolute block value",
            "profile_relative_range": "Wall-normal weighted L2 norm of pointwise block range / norm of mean absolute profile",
        },
        "artifacts": [],
    }
    if selected:
        channel = None
        samples = []
        for _, path in selected:
            try:
                field = fenice.read_vtr(path)
                if channel is None:
                    channel = Channel(field, args.gx)
                samples.append(channel.sample(field))
            except (OSError, KeyError, ValueError, ET.ParseError) as err:
                raise ValueError(f"{path.name}: {err}") from err
            del field

        times = np.array([t for t, _ in selected])
        history, profiles, density = map(np.array, zip(*samples))
        scalar_rms, profile_rms = slice(3, 6), slice(1, 4)
        left, right = selected[0][0], selected[-1][0]
        mean = rms_columns(average(times, history, left, right), scalar_rms)
        profile = rms_columns(average(times, profiles, left, right), profile_rms)
        shear_scale = mean[1] / average(times, density, left, right)
        max_gap = float(np.diff(times).max()) if len(times) > 1 else None
        block_duration = (right - left) / args.blocks
        coverage, blocks, block_profiles = [], [], []
        if right > left:
            edges = np.linspace(left, right, args.blocks + 1)
            counts = np.diff(np.searchsorted(times, edges, side="left"))
            counts[-1] += 1
            for a, b, count in zip(edges[:-1], edges[1:], counts):
                row = rms_columns(average(times, history, a, b), scalar_rms)
                prof = rms_columns(average(times, profiles, a, b), profile_rms)
                coverage.append({"start": a, "end": b, "snapshots": int(count),
                                 "bulk_half_height_crossings": (b - a) * row[0] / channel.delta,
                                 **dict(zip(METRICS, row))})
                blocks.append(row)
                block_profiles.append(prof)
        blocks = np.array(blocks)
        coverage_checks = {
            "snapshots_per_block": bool(coverage)
            and all(b["snapshots"] >= LIMITS["min_snapshots_per_block"] for b in coverage),
            "bulk_crossings_per_block": bool(coverage)
            and all(b["bulk_half_height_crossings"] >= args.min_block_crossings for b in coverage),
            "maximum_snapshot_gap": max_gap is not None
            and max_gap <= LIMITS["max_snapshot_gap_over_block_duration"] * block_duration,
        }
        adequate = all(coverage_checks.values())
        report.update(assess(blocks, np.array(block_profiles), channel.yw, mean, shear_scale, adequate))
        if adequate:
            report["status"] = "meets_screening_criteria" if all(report["checks"].values()) else "fails_screening_criteria"
        report.update(mean=dict(zip(METRICS, mean)), half_height=channel.delta,
                      shear_velocity_squared_scale=shear_scale, blocks=coverage,
                      max_snapshot_gap=max_gap, coverage_checks=coverage_checks)

        history = rms_columns(history, scalar_rms)
        np.savetxt(output / "history.csv", np.column_stack((times, history)), delimiter=",",
                   header="time," + ",".join(METRICS), comments="")
        with (output / "profiles.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("window", "y_over_delta", *PROFILES))
            for name, data in zip(("full", *range(1, len(coverage) + 1)), (profile, *block_profiles)):
                writer.writerows((name, y, *row) for y, row in zip(channel.y, data))
        save_plots(output, times, history, channel.y, profile, blocks, block_profiles,
                   mean, shear_scale, coverage, report["status"])
        report["artifacts"] = ["history.csv", "profiles.csv", "history.png", "profiles.png"]

    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f'{report["status"]} | {report["snapshots"]} snapshots | {output.resolve()}')
    if selected:
        print(f"t = {selected[0][0]:.6g} to {selected[-1][0]:.6g}")
        print("Window means  " + "  ".join(f"{key}={value:.5g}" for key, value in report["mean"].items()))
        for i, b in enumerate(coverage, 1):
            print(f'Block {i}  t={b["start"]:.5g} to {b["end"]:.5g}  {b["snapshots"]} snapshots  '
                  f'{b["bulk_half_height_crossings"]:.4g} bulk half-height crossings')
        if all(report["coverage_checks"].values()):
            for label, result in report["checks"].items():
                print(f'{label}  {"pass" if result else "fail"}')
        else:
            missing = [key for key, passed in report["coverage_checks"].items() if not passed]
            print("Coverage criteria unmet  " + ", ".join(missing))
    if provenance["unmatched_vtrs"]:
        print(f'{len(provenance["unmatched_vtrs"])} VTRs awaiting matching timestamps')
    return {"meets_screening_criteria": 0, "fails_screening_criteria": 1, "insufficient_coverage": 3}[report["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = ROOT / "results" / "validation" / "les_channel" / "production"
    parser.add_argument("source", type=Path, nargs="?", default=default, help="run folder, case folder, or PVD")
    parser.add_argument("--out", type=Path, help="report folder (default: sibling <case>_stationarity)")
    parser.add_argument("--start", type=float, default=100, help="first eligible time (default: 100)")
    parser.add_argument("--end", type=float, default=np.inf, help="last eligible time (default: latest available)")
    parser.add_argument("--blocks", type=int, default=3, help="equal-duration blocks (default: 3)")
    parser.add_argument("--min-block-crossings", type=float, default=10,
                        help="minimum block duration in delta/U_bulk (default: 10)")
    parser.add_argument("--gx", type=float, default=0.0025, help="streamwise acceleration (default: 0.0025)")
    args = parser.parse_args()
    if not np.isfinite(args.start) or np.isnan(args.end) or args.end < args.start:
        parser.error("require finite --start and --end >= --start")
    if args.blocks < 2 or not all(np.isfinite(v) and v > 0 for v in (args.gx, args.min_block_crossings)):
        parser.error("require at least two blocks and positive finite --gx and --min-block-crossings")
    try:
        return analyse(args)
    except (OSError, ValueError, ET.ParseError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    raise SystemExit(main())
