"""Error bars on the loads of an immersed body: how much of Cd, Cl and Cm is the mesh.

    python -m fenice.loads results/<case>              # the folder of a finished run
    python -m fenice.loads results/<case> --from 20    # average from t = 20 instead of over the last half of the run

The finished run is the finest of three meshes. The same case runs again with half and with a quarter of the cells along each axis
(on an adaptive mesh the base mesh is divided and the levels stay). Each load is averaged over the same time window on every mesh,
and the Grid Convergence Index of the triplet (`fenice.convergence`) is its error bar.

The index needs values that converge. Where they do not, the bar is a "rough estimate", three times the larger of the last change and
half the change before it, and the text says why:

* the values go up and down as the mesh is refined, or their changes do not shrink;
* the changes shrink faster than any scheme here converges (observed order above 2.5): the last change is small by chance and the
  index would be too short.

There is no number at all, with the reason, when

* the body is less than 8 cells long or 4 cells thick on the coarsest mesh: nothing runs, and the message says how much finer to go;
* on one of the meshes the averages over the two halves of the window differ by more than half the bar: the flow has not settled, or
  the window holds too few cycles.

The index takes the observed order, but never more than one, the order of the wall's loads, and the factor of safety 3. The bar is computed
for the whole window and for each half and covers all three. It covers the mesh and the time step (which follows the mesh), not the
size of the domain, the boundary conditions or the physical model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import geometry
from .convergence import gci_triplet
from .io import read_monitor
from .solver import run
from .uq import run_sweep

WALL_ORDER = 1.0               # the loads of the cut-cell wall converge at first order, whatever the reconstruction
SAFETY = 3.0                   # factor of safety, always: three meshes show the right order by chance too often
MAX_ORDER = 2.5                # an observed order above this: the last change is small by chance
ZERO = 1e-6                    # of the largest load: changes below it do not matter
MIN_ROWS = 8                   # monitor rows in each half of the window
MIN_CELLS = 8                  # finest cells along the body's length on the coarsest mesh ...
MIN_THICKNESS = 4              # ... and across its smallest width: on a thinner body the three meshes see three different bodies


@dataclass
class LoadBar:
    """One load with its error bar (absolute), or without one and the reason why."""
    name: str
    value: float                  # average over the window on the finest mesh
    bar: float | None
    rough: bool                   # the bar is a rough estimate: the three values do not converge
    reason: str                   # why there is no bar or only a rough one, or ""
    order: float | None           # observed order over the whole window
    values: list                  # averages over the window, finest mesh first
    drift: list                   # second half of the window minus the first, finest mesh first

    def text(self) -> str:
        if self.bar is None:
            return f"{self.name} = {self.value:.4g}, not assessable: {self.reason}"
        if self.reason and not self.rough:
            return f"{self.name} = {self.value:.4g} on every mesh ({self.reason})"
        digits = max(0, 1 - math.floor(math.log10(self.bar))) if self.bar > 0 else 6
        share = f" ({100 * self.bar / abs(self.value):.2g} %)" if abs(self.value) > self.bar else ""
        return (f"{self.name} = {round(self.value, digits) + 0.0:.{digits}f} +- {self.bar:.{digits}f}{share}, "
                + (f"rough estimate: {self.reason}" if self.rough else f"observed order {self.order:.2f}"))


def window_mean(t, y, start, end):
    """Time average of y(t) over [start, end], the ends interpolated."""
    inside = (t > start) & (t < end)
    x = np.concatenate(([start], t[inside], [end]))
    v = np.concatenate(([np.interp(start, t, y)], y[inside], [np.interp(end, t, y)]))
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(x)) / (end - start))


def triplet_bar(values, h):
    """(bar, observed order, reason) of three values, finest first. A reason: the index does not apply and the bar is a rough estimate."""
    g = gci_triplet(values, h, WALL_ORDER, relative=False, fs_three_grids=SAFETY, fs_two_grids=SAFETY)
    rough = SAFETY * max(abs(values[0] - values[1]), 0.5 * abs(values[1] - values[2]))
    if g.gci_fine is None:
        why = "its values go up and down as the mesh is refined" if g.p_obs is None else "its changes do not shrink as the mesh is refined"
        return rough, g.p_obs, why
    if g.p_obs > MAX_ORDER:
        return rough, g.p_obs, f"its last change is small by chance (observed order {g.p_obs:.1f})"
    return g.gci_fine, g.p_obs, ""


def assess(histories, h, start, end) -> list[LoadBar]:
    """The loads of three runs (monitor tables, finest mesh first; cell sizes `h`) over the window [start, end]."""
    middle = 0.5 * (start + end)
    names = [n for n in ("Cd", "Cl", "Cm") if n in histories[0].dtype.names]
    if not any(np.any(histories[0][n]) for n in names):   # no free-stream speed to scale with: the forces themselves
        names = [n for n in ("Fx", "Fy") if n in histories[0].dtype.names]
    if not names:
        raise ValueError("the monitor file has no loads: the run has no immersed body")
    for m in histories:
        for a, b in ((start, middle), (middle, end)):
            if np.count_nonzero((m["t"] >= a) & (m["t"] <= b)) < MIN_ROWS:
                raise ValueError(f"a run has fewer than {MIN_ROWS} monitor rows between t = {a:.4g} and {b:.4g}: write the monitor more often")
    means = {n: [[window_mean(m["t"], m[n], a, b) for m in histories] for a, b in ((start, end), (start, middle), (middle, end))]
             for n in names}
    largest = max(abs(v) for n in names for v in means[n][0])
    out = []
    for n in names:
        whole, first, second = means[n]
        drift = [b - a for a, b in zip(first, second)]
        spread = max(max(w) - min(w) for w in (whole, first, second))
        if spread <= ZERO * largest and max(map(abs, drift)) <= ZERO * largest:
            out.append(LoadBar(n, whole[0], spread, False, "changes below a millionth of the largest load", None, whole, drift))
            continue
        bar, order, why = triplet_bar(whole, h)
        rough = bool(why)
        if max(map(abs, drift)) > 0.5 * bar:
            out.append(LoadBar(n, whole[0], None, False, f"not settled, its averages over the two halves of the window differ by "
                               f"{max(map(abs, drift)):.2g}; run longer or average from a later time", order, whole, drift))
            continue
        for part in (first, second):
            wide, _, doubt = triplet_bar(part, h)
            bar = max(bar, abs(part[0] - whole[0]) + wide)
            if doubt and not rough:
                rough, why = True, "in one half of the window " + doubt
        out.append(LoadBar(n, whole[0], bar, rough, why, order, whole, drift))
    return out


# ----------------------------------------------------------------------------- from a finished run
def last_record(folder) -> Path:
    """The run record of a results folder, the one of the last resume if the run was resumed."""
    found = {}
    for d in Path(folder).glob("run_record*"):
        m = re.fullmatch(r"run_record(?:_from(\d+))?", d.name)
        if m and (d / "case.toml").is_file():
            found[int(m[1] or 0)] = d
    if not found:
        raise ValueError(f"{folder} has no run record: open the results folder of a finished run")
    return found[max(found)]


def smallest_width(points) -> float:
    """The smallest extent of a set of points (n, 2) or (n, 3) over all directions, to about 1 %."""
    points = np.asarray(points, float)
    if points.shape[1] == 2:
        a = np.linspace(0.0, np.pi, 361)[:-1]
        d = np.stack([np.cos(a), np.sin(a)])
    else:
        z = np.linspace(0.0, 1.0, 1500)
        a = np.arange(z.size) * np.pi * (3.0 - np.sqrt(5.0))
        d = np.hstack([np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]), np.eye(3)])
    return min(float(np.ptp(points @ v)) for v in d.T)


def coarser(record) -> tuple[list[dict], dict]:
    """(the two coarser meshes as overrides, finest cells {"length", "width"} of the body) of a run record."""
    try:
        import tomllib
    except ImportError:
        raise ValueError("reading a run record needs Python 3.11 or newer") from None
    case = tomllib.loads((Path(record) / "case.toml").read_text(encoding="utf-8"))
    mesh, ibm, amr = (case.get(k, {}) for k in ("mesh", "ibm", "amr"))
    if mesh.get("mesh_file"):
        raise ValueError("the mesh comes from a file: it cannot be coarsened here")
    if not ibm.get("use_ibm"):
        raise ValueError("the run has no immersed body")
    cells = {k: int(mesh.get(k, n)) for k, n in (("nx", 100), ("ny", 100), ("nz", 1))}   # a record leaves out the solver's defaults
    axes = [k for k, n in cells.items() if n > 1]
    if any(cells[k] % 4 for k in axes):
        near = " x ".join(str(4 * math.ceil(cells[k] / 4)) for k in axes)
        raise ValueError(f"the mesh ({' x '.join(str(cells[k]) for k in axes)}) cannot be halved twice: run it with numbers of cells "
                         f"that are multiples of 4, such as {near}")
    flat = {k: v for section in case.values() if isinstance(section, dict) for k, v in section.items()}
    if str(ibm.get("ibm_shape", "")).strip().lower() == "surface":
        points = geometry.body_triangles(flat, record).reshape(-1, 3)   # (ibm_chord is only what the coefficients refer to)
        length, width = float(np.ptp(points, axis=0).max()), smallest_width(points)
    else:
        body = geometry.body_from_params(flat, record)
        length, width = body.chord or 2.0 * body.radius, smallest_width(body.outline)
    levels = int(amr.get("amr_max_level", 2)) if amr.get("use_amr") else 0
    size = max(float(mesh.get("L" + k[1], 1.0)) / cells[k] for k in axes) / 2 ** levels
    across = {"length": length / size, "width": width / size}
    short = max(4 * MIN_CELLS / across["length"], 4 * MIN_THICKNESS / across["width"])
    if short > 1.0 + 1e-6:
        raise ValueError(f"the body is too coarse: {across['length']:.0f} cells long and {across['width']:.1f} thick here, a quarter of that on "
                         f"the coarsest mesh, where {MIN_CELLS} and {MIN_THICKNESS} are needed; refine the run {math.ceil(10 * short - 1e-6) / 10:g} times")
    return ([{k: cells[k] // f for k in axes} for f in (2, 4)], across)


class RunFailed(ValueError):
    """The solver refused or lost one of the coarser runs; the text is its own error."""


def _checked(runner):
    def go(*args, **kw):
        res = runner(*args, check=False, **kw)
        if res.returncode != 0:
            lines = ((res.stderr or "") + "\n" + (res.stdout or "")).splitlines()
            raise RunFailed(next((x.split("[ERROR]", 1)[1].strip() for x in lines if "[ERROR]" in x), f"exit code {res.returncode}"))
        return res
    return go


def error_bars(folder, start=None, threads=None, say=print, runner=run) -> dict:
    """Error bars of the loads of the finished run in `folder` (see the module's text). Runs the two coarser meshes, or reuses them,
    in `folder`/load_bars, and writes the result to `folder`/load_bars/load_bars.json."""
    folder = Path(folder)
    record = last_record(folder)
    points, across = coarser(record)
    try:
        fine = read_monitor(folder)
    except FileNotFoundError:
        raise ValueError("the run wrote no monitor file: set monitor_interval (the monitor of the solver node) and run it again") from None
    if fine.ndim == 0 or fine.size < 2 * MIN_ROWS or "Fx" not in fine.dtype.names:
        raise ValueError("the monitor file of the run has no usable load history: set monitor_interval and run it again")
    fine = fine[:-1]   # the last step is cut to end on time: its load is off the settled one
    t_end = float(fine["t"][-1])
    begin = 0.5 * t_end if start is None else float(start)
    if not fine["t"][0] <= begin < t_end:
        raise ValueError(f"the average must start between t = {fine['t'][0]:.4g} and {t_end:.4g}")
    every = max(1, int(np.median(np.diff(fine["step"])) // 4))
    base = [f"t_end={t_end * 1.001!r}", "max_steps=0", "resume=false", "save_interval=1000000000", f"monitor_interval={every}"]
    root = folder / "load_bars"
    histories = [fine]
    for i, point in enumerate(points):
        cells = " x ".join(str(v) for v in point.values())
        say(f"mesh {i + 2} of 3: {cells} cells")
        try:
            rec = run_sweep(record, [point], lambda d, _: {"ok": 1.0}, base=base, root=root, workers=1, threads=threads or os.cpu_count(),
                            runner=_checked(runner))[0]
        except RunFailed as exc:
            raise ValueError(f"the run with {cells} cells failed: {exc}") from None
        say(f"mesh {i + 2} of 3: " + ("taken from an earlier study" if rec["cached"] else f"done in {rec['wall']:.0f} s"))
        histories.append(read_monitor(next((root / rec["hash"]).glob("*/*_monitor.csv"))))
    bars = assess(histories, (1.0, 2.0, 4.0), begin, t_end)
    result = {"window": [begin, t_end], "cells_along_body": [across["length"] / f for f in (1, 2, 4)],
              "loads": [asdict(b) | {"text": b.text()} for b in bars]}
    tmp = root / "load_bars.json.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    tmp.replace(root / "load_bars.json")
    return result


def report(result) -> str:
    a, b = result["window"]
    lines = [f"Loads averaged from t = {a:.4g} to {b:.4g}, " + ", ".join(f"{c:.4g}" for c in result["cells_along_body"]) + " cells along the body"]
    return "\n".join(lines + ["  " + q["text"] for q in result["loads"]])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Error bars on the loads of a finished run, from two coarser runs of the same case.")
    ap.add_argument("folder", help="results folder of the run")
    ap.add_argument("--from", dest="start", type=float, help="time to average from (default: the middle of the run)")
    ap.add_argument("--threads", type=int, help="OpenMP threads of the coarser runs (default: all)")
    args = ap.parse_args(argv)
    try:
        print(report(error_bars(args.folder, args.start, args.threads, say=lambda s: print(s, flush=True))))
    except (ValueError, FileNotFoundError) as exc:
        print(f"not assessable: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
