"""Loading and sampling of fenice output for the viewer (no Qt: it can be tested without a display).

``Series`` lists the snapshots of a results folder (a ``.vtr`` of a uniform mesh, a ``.vtu`` / ``.pvtu`` of an adaptive one or of a
file mesh), found from the files themselves, because the ``.pvd`` index is only written when a run ends. ``Frame`` is one snapshot:
its scalar fields, for an adaptive mesh a rasterisation of the leaves onto the pixels of the view, and for a file mesh the polygons
of its cells. All reading goes through ``fenice.io``.
"""
from __future__ import annotations

import os
import re
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Path2D

import fenice
from fenice.msh import FACES

_SNAPSHOT = re.compile(r"^(?P<prefix>.+)_(?P<step>\d+)\.(?P<ext>vtr|vtu|pvtu)$")
_FIELD_ORDER = ("Density", "Pressure", "Temperature_nondim", "Mach", "|Velocity|", "Velocity_x", "Velocity_y", "Velocity_z",
                "EddyViscosityRatio", "TurbulentKineticEnergy", "SpecificDissipationRate", "SkinFrictionCoefficient", "WallShear", "FrictionVelocity",
                "MatchingYPlus", "AMR_Level", "MPI_Rank")
_KEY_SHIFT = 32   # leaf (i, j) at a level is packed as i << 32 | j
_VOLUME_TYPES = {10: 4, 12: 5, 13: 6, 14: 7}   # output cell type of a volume mesh -> element type


@dataclass(frozen=True)
class Snapshot:
    step: int
    path: Path
    time: float | None   # from the .pvd if there is one, else from the monitor at that step, else unknown
    stamp: tuple = ()    # (modification time, size) of the file: a snapshot a rerun overwrote is another snapshot


def _newest_prefix_files(entries) -> tuple[list[tuple[int, Path, tuple]], list[tuple[int, Path, tuple]]]:
    """(step, file, stamp) of the snapshots of the case written last among the directory `entries`; a .pvtu wins over a .vtu of the
    same step. The second list holds those that look like a previous run's: older than a snapshot of a lower step."""
    by_prefix: dict[str, dict[int, tuple[Path, tuple]]] = {}
    newest: dict[str, int] = {}
    for entry in entries:
        m = _SNAPSHOT.match(entry.name)
        if not m:
            continue
        try:
            st = entry.stat()   # on Windows it comes with the listing: the file itself is not opened
        except OSError:
            continue   # renamed or removed since the listing
        pre, step = m["prefix"], int(m["step"])
        slot = by_prefix.setdefault(pre, {})
        if step not in slot or (m["ext"] == "pvtu" and not slot[step][0].endswith(".pvtu")):
            slot[step] = (entry.path, (st.st_mtime_ns, st.st_size))
        newest[pre] = max(newest.get(pre, 0), st.st_mtime_ns)
    if not by_prefix:
        return [], []
    best = max(newest, key=newest.get)
    out, older, latest = [], [], 0
    for step, (p, stamp) in sorted(by_prefix[best].items()):
        (out if stamp[0] >= latest else older).append((step, Path(p), stamp))
        latest = max(latest, stamp[0])
    return out, older


class MonitorFile:
    """The monitor CSV of a run, read incrementally: each call parses only the bytes the solver has added since the previous one."""

    _MARK = 256   # bytes kept from the end of what was read: if they changed, another run has rewritten the file

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.reset()

    def reset(self) -> None:
        self.pos, self.rest, self.names, self.data, self._mark, self._table = 0, b"", None, None, b"", None

    def update(self) -> bool:
        """True if rows were added."""
        try:
            size = self.path.stat().st_size
            if size == self.pos and size > 0 and self._stamp == self.path.stat().st_mtime_ns:
                return False
            with open(self.path, "rb") as f:
                if self.pos:
                    f.seek(self.pos - len(self._mark))
                    if size < self.pos or f.read(len(self._mark)) != self._mark:   # the file was rewritten: start again
                        self.reset()
                        f.seek(0)
                self._stamp = self.path.stat().st_mtime_ns
                chunk = f.read()
        except OSError:
            return False
        if not chunk:
            return False
        self.pos += len(chunk)
        self._mark = (self._mark + chunk)[-self._MARK:]
        *lines, self.rest = (self.rest + chunk).split(b"\n")   # the last line may be half written: it waits for the next call
        lines = [text for text in (line.decode("ascii", "replace").strip() for line in lines) if text]
        if lines and self.names is None:
            self.names = [n.strip() for n in lines.pop(0).split(",")]
        if not lines:
            return False
        try:
            new = np.loadtxt(lines, delimiter=",", ndmin=2)
            if new.shape[1] != len(self.names):
                raise ValueError("columns")
        except ValueError:   # a damaged row: keep the good ones
            new = self._good_rows(lines)
            if new is None:
                return False
        self.data = new if self.data is None else np.vstack((self.data, new))
        self._table = None
        return True

    _stamp = 0

    def _good_rows(self, lines):
        rows = []
        for line in lines:
            try:
                row = [float(x) for x in line.split(",")]
            except ValueError:
                continue
            if len(row) == len(self.names):
                rows.append(row)
        return np.array(rows) if rows else None

    def table(self):
        """The rows as a structured array, one per distinct time as in `fenice.read_monitor`; None below two rows."""
        if self._table is None and self.data is not None and len(self.data) > 1 and "t" in self.names:
            _, keep = np.unique(self.data[:, self.names.index("t")], return_index=True)   # the last row may repeat the final time
            self._table = np.rec.fromarrays(list(self.data[np.sort(keep)].T), names=self.names)
        return self._table


class Series:
    """The snapshots of one results folder, refreshed from disk while a run is going."""

    CACHE_BYTES = 1 << 30   # snapshots kept in memory, up to this size (never fewer than three)

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.snapshots: list[Snapshot] = []
        self.show_older = False   # list also the snapshots that look like an earlier run's
        self.n_older = 0          # how many there are of them
        self._monitor_file: MonitorFile | None = None
        self._cache: OrderedDict[tuple, Frame] = OrderedDict()
        self._lock = threading.Lock()   # the cache is also filled by the viewer's loading thread
        self._pvd_stamp: tuple | None = None
        self._pvd_times: dict[str, float] = {}
        self._seen: tuple | None = None
        self.refresh()

    def refresh(self) -> bool:
        """Rescan the folder; True if the list of snapshots changed."""
        try:
            with os.scandir(self.folder) as listing:
                entries = list(listing)
        except OSError:
            entries = []
        files, older = _newest_prefix_files(entries)
        self.n_older = len(older)
        if self.show_older and older:
            files = sorted(files + older)
        pvd = self._pvd(next((e.path for e in entries if e.name.endswith(".pvd")), None))
        rows = self._read_monitor(next((e.path for e in entries if e.name.endswith("_monitor.csv")), None))
        seen = (files, self._pvd_stamp)
        if seen == self._seen and not (rows and any(s.time is None for s in self.snapshots)):
            return False   # nothing new: the times need no second look
        self._seen = seen
        snaps = [Snapshot(step, p, self._time_of(step, p.name, pvd), stamp) for step, p, stamp in files]
        changed = snaps != self.snapshots
        self.snapshots = snaps
        return changed

    def _read_monitor(self, path: str | None) -> bool:
        """Read what the monitor CSV has gained; True if it has new rows."""
        if path is None:
            self._monitor_file = None
            return False
        if self._monitor_file is None or self._monitor_file.path != Path(path):
            self._monitor_file = MonitorFile(path)
        return self._monitor_file.update()

    def _pvd(self, path: str | None) -> dict[str, float]:
        """The times of the .pvd index, read again only when the file changed (a file another process has open cannot be
        replaced on Windows, so it is not opened every second)."""
        try:
            st = os.stat(path) if path is not None else None
        except OSError:
            st = None
        if st is None:
            self._pvd_stamp, self._pvd_times = None, {}
        elif (st.st_mtime_ns, st.st_size) != self._pvd_stamp:
            try:
                self._pvd_times = {Path(f).name: t for t, f in fenice.read_pvd(path)}
                self._pvd_stamp = (st.st_mtime_ns, st.st_size)
            except (OSError, ValueError, SyntaxError):   # SyntaxError: a half-written XML file
                pass
        return self._pvd_times

    def _time_of(self, step: int, name: str, pvd: dict) -> float | None:
        if name in pvd:
            return pvd[name]
        m = self.monitor()
        if m is not None and m.size > 1 and "step" in m.dtype.names and m["step"][0] <= step <= m["step"][-1]:
            return float(np.interp(step, m["step"], m["t"]))
        return None

    def monitor(self):
        """The monitor CSV as a structured array, or None."""
        return self._monitor_file.table() if self._monitor_file is not None else None

    def is_loaded(self, index: int) -> bool:
        """True if the snapshot is in memory: `frame` returns it at once."""
        snap = self.snapshots[index]
        with self._lock:
            return (snap.path, snap.stamp) in self._cache

    def frame(self, index: int) -> "Frame":
        return self.load(self.snapshots[index])

    def load(self, snap: Snapshot) -> "Frame":
        """The snapshot, read from its file unless it is in memory (from any thread)."""
        key = (snap.path, snap.stamp)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            like = next(reversed(self._cache.values()), None)
        frame = Frame(snap.path, like)
        with self._lock:
            self._cache[key] = frame
            total = sum(f.nbytes for f in self._cache.values())
            while len(self._cache) > 3 and total > self.CACHE_BYTES:
                total -= self._cache.popitem(last=False)[1].nbytes
        return frame


def _polygons(raw: dict) -> tuple[list, np.ndarray, float | None]:
    """The cells of a file mesh as polygons in the x-y plane: (polygons, index of the cell of each, z of the plane or None).

    A planar mesh gives its cells. A volume mesh gives the section at mid-height, taken a hair off so that a plane of faces
    there cuts the cells of one side only."""
    points, conn, ends, types = raw["points"], raw["connectivity"], raw["offsets"], raw["types"]
    starts = np.concatenate([[0], ends[:-1]])
    if int(types[0]) not in _VOLUME_TYPES:
        return [points[conn[a:b], :2] for a, b in zip(starts, ends)], np.arange(len(ends)), None
    z = points[:, 2]
    lo, hi = float(z.min()), float(z.max())
    plane = lo + (0.5 + 1e-7) * (hi - lo)
    low, high = np.minimum.reduceat(z[conn], starts), np.maximum.reduceat(z[conn], starts)
    edges = {t: sorted({tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in FACES[e] for i in range(len(f))})
             for t, e in _VOLUME_TYPES.items()}
    polygons, cells = [], []
    for c in np.flatnonzero((low < plane) & (high > plane)):
        p = points[conn[starts[c]:ends[c]]]
        cut = [p[a] + (plane - p[a, 2]) / (p[b, 2] - p[a, 2]) * (p[b] - p[a])
               for a, b in edges[int(types[c])] if (p[a, 2] - plane) * (p[b, 2] - plane) < 0]
        if len(cut) < 3:
            continue
        q = np.array(cut)[:, :2]
        d = q - q.mean(axis=0)
        polygons.append(q[np.argsort(np.arctan2(d[:, 1], d[:, 0]))])   # a section of a convex cell is convex
        cells.append(c)
    return polygons, np.array(cells), 0.5 * (lo + hi)


class Frame:
    """One snapshot. `kind` is "grid" (uniform mesh; 2-D or 3-D), "cells" (file mesh) or "amr" (leaf list). A 3-D adaptive snapshot (an octree) is shown
    on its mid-plane z = Lz / 2: the leaves that the plane cuts, drawn like those of a 2-D mesh (`n_total` counts all of them).
    `like`: another snapshot, whose polygons are used again if it is on the same file mesh."""

    def __init__(self, path: str | Path, like: "Frame | None" = None):
        self.path = Path(path)
        self.kind = "grid" if self.path.suffix == ".vtr" else "amr"
        raw = fenice.read_vtr(self.path) if self.kind == "grid" else fenice.read_vtu(self.path, ranks=True)
        if self.kind == "amr" and "level" not in raw:
            self.kind = "cells"
        self.n_total = int(len(raw["level"])) if self.kind == "amr" else 0
        self.mid_plane_z: float | None = None
        if self.kind == "cells":
            self.n_total = int(len(raw["offsets"]))
            self._mesh = tuple(raw[k] for k in ("points", "connectivity", "offsets", "types"))
            if like is not None and like.kind == "cells" and all(np.array_equal(a, b) for a, b in zip(self._mesh, like._mesh)):
                for name in ("_mesh", "polygons", "_shown", "mid_plane_z", "_bounds", "_extent"):   # the same mesh: shared
                    setattr(self, name, getattr(like, name))
            else:
                self.polygons, self._shown, self.mid_plane_z = _polygons(raw)
                corners = np.concatenate(self.polygons)
                self._bounds = (np.array([p.min(axis=0) for p in self.polygons]), np.array([p.max(axis=0) for p in self.polygons]))
                self._extent = (float(corners[:, 0].min()), float(corners[:, 0].max()),
                                float(corners[:, 1].min()), float(corners[:, 1].max()))
            self.volume, shown = self.mid_plane_z is not None, self._shown
            raw = {k: raw[k][shown] for k in ("Density", "Pressure", "Temperature_nondim", "Mach", "Velocity") if k in raw}
        if self.kind == "amr" and "z0" in raw:
            self.mid_plane_z = zc = 0.5 * (float(raw["z0"].min()) + float(raw["z1"].max()))
            cut = (raw["z0"] <= zc) & (zc < raw["z1"])
            raw = {k: (v[cut] if isinstance(v, np.ndarray) and v.shape[:1] == (self.n_total,) else v) for k, v in raw.items()}
            raw.pop("z0"), raw.pop("z1")
        self.fields: dict[str, np.ndarray] = {}
        for k, v in raw.items():
            if k in ("Velocity",):
                self.fields["Velocity_x"], self.fields["Velocity_y"], self.fields["Velocity_z"] = (v[..., c] for c in range(3))
                self.fields["|Velocity|"] = np.sqrt(np.sum(v * v, axis=-1))
            elif k == "level":
                self.fields["AMR_Level"] = v.astype(float)
            elif k == "rank":
                self.fields["MPI_Rank"] = v.astype(float)   # only a .pvtu (an MPI run) has it
            elif k in _FIELD_ORDER:
                self.fields[k] = v
        if self.kind == "grid":
            self.x, self.y, self.z = raw["x"], raw["y"], raw["z"]
            self.nx, self.ny, self.nz = raw["nx"], raw["ny"], raw["nz"]
        else:
            self.nz = 1
        if not self.is_3d and not (self.kind == "cells" and self.volume):
            self.fields.pop("Velocity_z", None)
        if self.kind == "amr":
            self.x0, self.x1, self.y0, self.y1 = raw["x0"], raw["x1"], raw["y0"], raw["y1"]
            self.level = raw["level"]
            self._levels: dict[int, tuple[np.ndarray, np.ndarray, float, float]] | None = None
        self.nbytes = sum(v.nbytes for v in self.fields.values())   # what the cache counts
        if self.kind == "amr":
            self.nbytes += sum(v.nbytes for v in (self.x0, self.x1, self.y0, self.y1, self.level))

    # ---- what there is to show
    def names(self) -> list[str]:
        return [n for n in _FIELD_ORDER if n in self.fields]

    @property
    def is_3d(self) -> bool:
        return self.kind == "grid" and self.nz > 1

    def extent(self) -> tuple[float, float, float, float]:
        """xmin, xmax, ymin, ymax of the domain."""
        if self.kind == "grid":
            return float(self.x[0]), float(self.x[-1]), float(self.y[0]), float(self.y[-1])
        if self.kind == "cells":
            return self._extent
        return float(self.x0.min()), float(self.x1.max()), float(self.y0.min()), float(self.y1.max())

    def slice_count(self, axis: str) -> int:
        return {"z": self.nz, "y": self.ny, "x": self.nx}[axis] if self.kind == "grid" else 1

    def n_leaves(self) -> int:
        return self.nx * self.ny * self.nz if self.kind == "grid" else self.n_total

    def cell_at(self, x: float, y: float) -> int:
        """Index of the polygon of a file mesh that holds the point, -1 outside."""
        low, high = self._bounds
        for i in np.flatnonzero((low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 1] <= y) & (high[:, 1] >= y)):
            if Path2D(self.polygons[i]).contains_point((x, y)):
                return int(i)
        return -1

    # ---- uniform mesh
    def _slice(self, name: str, axis: str, index: int) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        a = self.fields[name]
        if self.nz == 1:
            return a, self.extent()
        index = int(np.clip(index, 0, self.slice_count(axis) - 1))
        if axis == "z":
            return a[index], (self.x[0], self.x[-1], self.y[0], self.y[-1])
        if axis == "y":
            return a[:, index, :], (self.x[0], self.x[-1], self.z[0], self.z[-1])
        return a[:, :, index], (self.y[0], self.y[-1], self.z[0], self.z[-1])

    def section(self, name: str, axis: str = "z", index: int = 0) -> tuple[np.ndarray, tuple[float, float, float, float]]:
        """Field values and plot bounds for the selected 2-D view of a snapshot."""
        if self.kind == "grid":
            return self._slice(name, axis, index)
        return self.fields[name], self.extent()

    # ---- adaptive mesh
    def _tables(self):
        """Per level: the sorted packed (i, j) keys of its leaves, the leaf index in that order, and the cell sizes."""
        if self._levels is None:
            X0, Y0 = self.x0.min(), self.y0.min()
            out = {}
            for l in np.unique(self.level):
                sel = np.flatnonzero(self.level == l)
                dx = float(np.min(self.x1[sel] - self.x0[sel]))
                dy = float(np.min(self.y1[sel] - self.y0[sel]))
                i = np.rint((self.x0[sel] - X0) / dx).astype(np.int64)
                j = np.rint((self.y0[sel] - Y0) / dy).astype(np.int64)
                key = (i << _KEY_SHIFT) | j
                order = np.argsort(key)
                out[int(l)] = (key[order], sel[order], dx, dy)
            self._levels = out
        return self._levels

    def _lookup(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Index of the leaf containing each point (xs[n], ys[n]), -1 outside the mesh."""
        X0, Y0 = self.x0.min(), self.y0.min()
        found = np.full(xs.shape, -1, dtype=np.int64)
        todo = np.arange(xs.size)
        for l, (keys, leaf, dx, dy) in sorted(self._tables().items(), key=lambda kv: -kv[1][0].size):
            if todo.size == 0:
                break
            i = np.floor((xs[todo] - X0) / dx).astype(np.int64)
            j = np.floor((ys[todo] - Y0) / dy).astype(np.int64)
            key = (i << _KEY_SHIFT) | j
            pos = np.minimum(np.searchsorted(keys, key), keys.size - 1)
            hit = (keys[pos] == key) & (i >= 0) & (j >= 0)
            found[todo[hit]] = leaf[pos[hit]]
            todo = todo[~hit]
        return found

    def raster(self, name: str, bounds: tuple[float, float, float, float], size: tuple[int, int]):
        """The field of an adaptive mesh on a `size` = (width, height) pixel grid over `bounds` (xmin, xmax, ymin, ymax):
        an image [height, width], row 0 at ymin, NaN where no leaf is."""
        w, h = size
        xmin, xmax, ymin, ymax = bounds
        key = (tuple(float(b) for b in bounds), (w, h))
        last = Frame._last_lookup
        if last is not None and last[0]() is self and last[1] == key:   # another field of the same view: the same leaves
            leaf = last[2]
        else:
            leaf = self._leaves_of_pixels(bounds, size)
            Frame._last_lookup = (weakref.ref(self), key, leaf)
        img = np.full(leaf.shape, np.nan)
        ok = leaf >= 0
        img[ok] = self.fields[name][leaf[ok]]
        return img.reshape(h, w)

    _last_lookup: tuple | None = None   # (frame, view, leaf of each pixel) of the last picture, for all frames together

    def _leaves_of_pixels(self, bounds, size) -> np.ndarray:
        w, h = size
        xmin, xmax, ymin, ymax = bounds
        xc = xmin + (np.arange(w) + 0.5) * (xmax - xmin) / w
        yc = ymin + (np.arange(h) + 0.5) * (ymax - ymin) / h
        gx, gy = np.meshgrid(xc, yc)
        return self._lookup(gx.ravel(), gy.ravel())

    def leaves_in(self, bounds, limit: int = 5000):
        """The leaf rectangles (x0, x1, y0, y1) that intersect `bounds`, or None if there are more than `limit`."""
        xmin, xmax, ymin, ymax = bounds
        sel = np.flatnonzero((self.x1 >= xmin) & (self.x0 <= xmax) & (self.y1 >= ymin) & (self.y0 <= ymax))
        if sel.size > limit:
            return None
        return self.x0[sel], self.x1[sel], self.y0[sel], self.y1[sel]

    # ---- one point
    def value_at(self, name: str, x: float, y: float, axis: str = "z", index: int = 0) -> float | None:
        """The field at the point (x, y) of the picture (of the slice for a 3-D mesh), None outside the domain."""
        if self.kind == "amr":
            leaf = self._lookup(np.array([x]), np.array([y]))[0]
            return None if leaf < 0 else float(self.fields[name][leaf])
        if self.kind == "cells":
            i = self.cell_at(x, y)
            return None if i < 0 else float(self.fields[name][i])
        a, (x0, x1, y0, y1) = self.section(name, axis, index)
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return None
        j = min(int((y - y0) / (y1 - y0) * a.shape[0]), a.shape[0] - 1)
        i = min(int((x - x0) / (x1 - x0) * a.shape[1]), a.shape[1] - 1)
        return float(a[j, i])

    def picture(self, name: str, axis: str, index: int, bounds=None, size=None):
        """(image, extent) of a field: the slice itself on a uniform mesh, the leaves rasterised on `size` pixels over `bounds`
        (the whole domain if None) on an adaptive one."""
        if self.kind == "grid":
            data, ext = self.section(name, axis, index)
            return data, tuple(float(e) for e in ext)
        b = bounds if bounds is not None else self.extent()
        return self.raster(name, b, size or (1200, 600)), b
