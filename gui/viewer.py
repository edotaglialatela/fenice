"""Fenice result viewer: the fields of a run, snapshot by snapshot, and its monitor curves.

    python gui/viewer.py [results/<case> | a snapshot file]
    python gui/viewer.py results/<case> --screenshot out.png [--field Mach] [--step 100] [--size 1100x700]

Reads the .vtr / .vtu / .pvtu snapshots of a results folder (found from the files, so a run in progress can be followed: the folder is
rescanned every second) and the monitor CSV. A uniform mesh is drawn as it is (a 3-D one as a slice); an adaptive mesh is drawn by
sampling its leaves on the pixels of the view, so zooming re-samples it at the finest cells in sight.
"""
from __future__ import annotations

import argparse
import copy
import functools
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PyQt6.QtCore import QObject, Qt, QTimer, QUrl, pyqtSignal  # noqa: E402
from PyQt6.QtGui import QDesktopServices, QKeySequence, QShortcut  # noqa: E402
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow,  # noqa: E402
                             QMenu, QMessageBox, QProgressDialog, QPushButton, QSlider, QTabWidget, QVBoxLayout, QWidget)

from gui.theme import COLORS, apply_theme, brand_icon, mark_invalid  # noqa: E402
from gui.viewer_data import Frame, Series  # noqa: E402

_COLORMAPS = ("viridis", "turbo", "coolwarm", "magma", "gray", "Spectral_r")
_PIXEL_CAP = 1_500_000   # largest raster of an adaptive mesh, in pixels
_LEAF_LIMIT = 4000       # draw the leaf outlines only when this few are in sight
_AXIS_LABELS = {"z": ("x", "y"), "y": ("x", "z"), "x": ("y", "z")}


def _style(fig: Figure) -> None:
    fig.set_facecolor(COLORS["bg_window"])


def _guarded(method):
    """A slot called by a timer or a signal must not raise: PyQt6 aborts the application on an exception in a slot. A snapshot that
    cannot be read yet (a file being replaced, a piece not on disk) is retried on the next tick; the last picture stays."""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:   # noqa: BLE001 - the whole point is to keep the viewer alive
            message = f"{type(exc).__name__}: {exc}"
            if message != getattr(self, "_last_error", None):   # a retry every second would repeat the same traceback
                traceback.print_exc()
            self._last_error = message
            self._failed(message)
    return run


MAX_PICTURES = 200   # of an animation: they are in memory until it is written


class FrameLoader(QObject):
    """Reads snapshots in a thread of its own, so a large file does not stop the window. The last request wins: what an earlier one
    asked for and is not read yet is dropped."""

    loaded = pyqtSignal(object, str)   # the snapshot, and why it could not be read ("" if it was)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot")
        self._lock = threading.Lock()
        self._jobs: list = []
        self._busy = self._closed = False

    def request(self, series: Series, snapshots) -> None:
        """Load these snapshots, the first one first."""
        with self._lock:
            self._jobs = [(series, snap) for snap in snapshots]
            if self._busy or self._closed or not self._jobs:
                return
            self._busy = True
        self._pool.submit(self._work)

    def _work(self) -> None:
        while True:
            with self._lock:
                if self._closed or not self._jobs:
                    self._busy = False
                    return
                series, snap = self._jobs.pop(0)
            why = ""
            try:
                series.load(snap)
            except Exception as exc:   # noqa: BLE001 - a file being replaced: the panel says so and tries again
                why = f"{type(exc).__name__}: {exc}"
            try:
                self.loaded.emit(snap, why)
            except RuntimeError:
                return   # the panel is gone

    def close(self) -> None:
        with self._lock:
            self._closed, self._jobs = True, []
        self._pool.shutdown(wait=False)


class FieldView(QWidget):
    """The picture of one field of one snapshot, with pan / zoom."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(8, 5))
        _style(self.fig)
        self._grid = self.fig.add_gridspec(1, 2, width_ratios=[40, 1], wspace=0.04)
        self.ax = self.fig.add_subplot(self._grid[0])
        self.cax = self.fig.add_subplot(self._grid[1])
        self._bar = None
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.readout = QLabel(" ")
        self.readout.setObjectName("note")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.readout)
        self.frame: Frame | None = None
        self.name, self.cmap, self.axis, self.index = "Density", "viridis", "z", 0
        self.lock, self.show_leaves = False, False
        self.limits: tuple[float | None, float | None] = (None, None)   # ends of the colour range set by hand
        self._im = None
        self._sig = None
        self._look: tuple[str, str] | None = None   # field and colour map of the picture on show
        self._clim: tuple[float, float] | None = None
        self._leaves = None
        self._busy = False
        self._timer = QTimer(self)   # re-sample an adaptive mesh once a zoom or a resize has settled
        self._timer.setSingleShot(True)
        self._timer.setInterval(90)
        self._timer.timeout.connect(self._resample)
        self.ax.callbacks.connect("xlim_changed", self._view_changed)
        self.ax.callbacks.connect("ylim_changed", self._view_changed)
        self.canvas.mpl_connect("resize_event", self._resized)
        self.canvas.mpl_connect("motion_notify_event", self._hover)
        self._margins()

    def _margins(self) -> None:
        """Room for the tick labels and the colour bar's label in pixels, so that neither is cut in a small window."""
        w, h = max(self.fig.bbox.width, 320.0), max(self.fig.bbox.height, 240.0)
        k = self.fig.dpi / 100.0
        self._grid.update(left=68 * k / w, right=1 - 104 * k / w, bottom=52 * k / h, top=1 - 18 * k / h)

    def _resized(self, _event) -> None:
        self._margins()
        self._timer.start()

    # ---- drawing
    def show_frame(self, frame: Frame, name: str, cmap: str, axis: str, index: int, lock: bool, leaves: bool,
                   limits: tuple[float | None, float | None] = (None, None)) -> None:
        self.frame, self.cmap, self.axis, self.index, self.lock, self.show_leaves = frame, cmap, axis, index, lock, leaves
        self.limits = limits
        if name != self.name:
            self._clim = None   # a new field has its own range
        self.name = name
        self._render()

    def clear(self, message: str) -> None:
        """Replace an old field with a clear waiting or empty state."""
        self.frame = None
        self._im = self._sig = self._leaves = self._bar = None
        self._clim = None
        self.ax.clear()
        self.cax.clear()
        self.ax.set_axis_off()
        self.cax.set_axis_off()
        self.ax.text(0.5, 0.5, message, ha="center", va="center", transform=self.ax.transAxes, color=COLORS["ink_muted"])
        self.readout.clear()
        self.canvas.draw_idle()

    def _signature(self):
        f = self.frame
        cells = id(f.polygons) if f.kind == "cells" else None   # another file mesh is another picture
        return (f.kind, f.extent(), self.axis if f.is_3d else "z", cells)

    def _pixels(self) -> tuple[int, int]:
        bb = self.ax.bbox
        w, h = max(int(bb.width), 64), max(int(bb.height), 64)
        scale = min(1.0, (_PIXEL_CAP / (w * h)) ** 0.5)
        return max(int(w * scale), 16), max(int(h * scale), 16)

    def _render(self) -> None:
        f = self.frame
        if f is None:
            return
        if self.name not in f.fields:
            self.name = f.names()[0]
        sig = self._signature()
        fresh = self._im is None or sig != self._sig
        bounds = None if fresh or f.kind != "amr" else (*self.ax.get_xlim(), *self.ax.get_ylim())
        if f.kind == "cells":
            img, ext = f.fields[self.name], f.extent()   # one value per polygon
        else:
            img, ext = f.picture(self.name, self.axis, self.index, bounds, self._pixels())
        data = f.fields[self.name]
        if not (self.lock and self._clim):
            lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
            self._clim = (lo, hi if hi > lo else lo + 1.0)
        self._busy = True
        try:
            if fresh:
                self._rebuild(img, ext, sig)
            elif f.kind == "cells":
                self._im.set_array(img)
            else:
                self._im.set_data(img)
                self._im.set_extent(ext)
            lo, hi = (own if hand is None else hand for own, hand in zip(self._clim, self.limits))
            self._im.set_clim(lo, hi if hi > lo else lo + 1.0)
            if self._look != (self.name, self.cmap):   # another field or colour map: the picture stays, with its zoom
                self._im.set_cmap(self._colours())
                self._bar.set_label(self.name)
                self._look = (self.name, self.cmap)
            self._leaf_outlines(bounds or ext)
        finally:
            self._busy = False
        self.canvas.draw_idle()

    def _colours(self):
        cmap = copy.copy(colormaps[self.cmap])
        cmap.set_bad(COLORS["bg_panel"])
        return cmap

    def _rebuild(self, img, ext, sig) -> None:
        f = self.frame
        self.ax.clear()
        self.cax.clear()
        self.ax.set_axis_on()
        self.cax.set_axis_on()
        cmap = self._colours()
        if f.kind == "cells":
            self._im = self.ax.add_collection(PolyCollection(f.polygons, array=img, cmap=cmap, edgecolors="face", linewidths=0.3))
            self.ax.set_aspect("equal")
        else:
            self._im = self.ax.imshow(img, origin="lower", extent=ext, cmap=cmap, interpolation="nearest", aspect="equal")
        self.ax.set_autoscale_on(False)
        full = f.extent() if f.kind != "grid" else ext
        self.ax.set_xlim(full[0], full[1])
        self.ax.set_ylim(full[2], full[3])
        lx, ly = _AXIS_LABELS[self.axis if f.is_3d else "z"]
        self.ax.set_xlabel(lx)
        self.ax.set_ylabel(ly)
        self._bar = self.fig.colorbar(self._im, cax=self.cax)
        self._bar.set_label(self.name)
        self._look = (self.name, self.cmap)
        self._sig = sig
        self._leaves = None
        self.toolbar.update()   # "home" is the whole domain
        if f.kind == "amr":
            self._timer.start()   # the first raster used the whole domain at the canvas size; do it for the settled box

    def _leaf_outlines(self, bounds) -> None:
        if self._leaves is not None:
            self._leaves.remove()
            self._leaves = None
        f = self.frame
        if f.kind == "cells":
            self._im.set_edgecolor("black" if self.show_leaves else "face")
            return
        if not self.show_leaves or f.kind != "amr":
            return
        lv = f.leaves_in(bounds, _LEAF_LIMIT)
        if lv is None:
            return
        x0, x1, y0, y1 = lv
        quads = np.stack([np.column_stack([x0, y0]), np.column_stack([x1, y0]), np.column_stack([x1, y1]),
                          np.column_stack([x0, y1])], axis=1)
        self._leaves = self.ax.add_collection(PolyCollection(quads, facecolors="none", edgecolors="black", linewidths=0.4))

    def _view_changed(self, ax) -> None:
        if not self._busy and self.frame is not None and self.frame.kind == "amr":
            self._timer.start()

    def _failed(self, message: str) -> None:
        self.readout.setText(message)

    @_guarded
    def _resample(self) -> None:
        if self.frame is not None and self.frame.kind == "amr":
            self._render()

    # ---- pointer readout
    @_guarded
    def _hover(self, event) -> None:
        f = self.frame
        if f is None or event.inaxes is not self.ax or event.xdata is None:
            return
        v = f.value_at(self.name, event.xdata, event.ydata, self.axis, self.index)
        if v is None:
            self.readout.setText(" ")
            return
        lx, ly = _AXIS_LABELS[self.axis if f.is_3d else "z"]
        text = f"{lx} = {event.xdata:.5g}   {ly} = {event.ydata:.5g}   {self.name} = {v:.6g}"
        if f.kind == "amr":
            leaf = f._lookup(np.array([event.xdata]), np.array([event.ydata]))[0]
            text += f"   level {int(f.level[leaf])}"
        self.readout.setText(text)


class MonitorView(QWidget):
    """A column of the monitor CSV against time, with the time of the snapshot on show."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(8, 4))
        _style(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.column = QComboBox()
        self.column.currentTextChanged.connect(lambda _: self.draw())
        row = QHBoxLayout()
        row.addWidget(QLabel("Column"))
        row.addWidget(self.column)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(row)
        lay.addWidget(self.canvas, 1)
        self.data = None
        self.now: float | None = None

    def set_data(self, data, now: float | None) -> None:
        self.data, self.now = data, now
        names = [n for n in (data.dtype.names if data is not None else ()) if n not in ("step", "t")]
        if names != [self.column.itemText(i) for i in range(self.column.count())]:
            keep = self.column.currentText()
            self.column.blockSignals(True)
            self.column.clear()
            self.column.addItems(names)
            if keep in names:
                self.column.setCurrentText(keep)
            self.column.blockSignals(False)
        self.draw()

    def draw(self) -> None:
        self.ax.clear()
        d, c = self.data, self.column.currentText()
        if d is None or not c:
            self.ax.text(0.5, 0.5, "no monitor file in this folder", ha="center", va="center", transform=self.ax.transAxes)
        else:
            self.ax.plot(d["t"], d[c], color=COLORS["route_results"], lw=1.4)
            if self.now is not None:
                self.ax.axvline(self.now, color=COLORS["ink_muted"], lw=1.0, ls="--")
            self.ax.set_xlabel("t")
            self.ax.set_ylabel(c)
            self.ax.grid(alpha=0.3)
        self.canvas.draw_idle()


class ViewerPanel(QWidget):
    """The viewer as a widget, to sit in its own window or in a workbench: everything it needs is
    its folder, and it tells the host its title through `title_changed`."""

    title_changed = pyqtSignal(str)

    def __init__(self, folder: str | None = None, step: int | None = None, parent=None):
        super().__init__(parent)
        self.series: Series | None = None
        self._retry = False
        self._stale = False   # something changed while the panel was hidden: drawn when it comes back
        self.loader = FrameLoader(self)
        self.loader.loaded.connect(self._frame_loaded)
        self.field = FieldView()
        self.monitor = MonitorView()

        self.btn_open = QPushButton("Open folder...")
        self.btn_open.setObjectName("secondaryButton")
        self.btn_open.clicked.connect(self._open_dialog)
        self.cb_field = QComboBox()
        self.cb_field.setMinimumWidth(170)
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(_COLORMAPS)
        self.cb_cmap.setMinimumWidth(130)
        self.btn_export = QPushButton("Export")
        self.btn_export.setObjectName("secondaryButton")
        menu = QMenu(self.btn_export)
        menu.addAction("Picture...").triggered.connect(lambda: self._export_picture())
        menu.addAction("Animation...").triggered.connect(lambda: self._export_animation_dialog())
        menu.addSeparator()
        menu.addAction("Show the results folder").triggered.connect(self._show_folder)
        self.btn_export.setMenu(menu)
        self.chk_lock = QCheckBox("Lock range")
        self.chk_lock.setToolTip("Keep the colour range of the snapshot on show while others are shown")
        self.edit_min, self.edit_max = QLineEdit(), QLineEdit()
        for edit, end in ((self.edit_min, "smallest"), (self.edit_max, "largest")):
            edit.setPlaceholderText("auto")
            edit.setFixedWidth(92)
            edit.setToolTip(f"The {end} value of the colour range; empty: that of the snapshot")
            edit.editingFinished.connect(self._limits_edited)
        self._limits_shown = ("", "")
        self.chk_older = QCheckBox("")
        self.chk_older.setToolTip("These snapshots are older than one of a lower step: left by an earlier run, or copied in another order")
        self.chk_older.toggled.connect(self._older_toggled)
        self.chk_older.hide()
        self.chk_leaves = QCheckBox("Leaf outlines")
        self.cb_axis = QComboBox()
        self.cb_axis.addItems(["z", "y", "x"])
        self.sl_slice = QSlider(Qt.Orientation.Horizontal)
        self.lbl_slice = QLabel("")
        self.btn_play = QPushButton("Play")
        self.btn_play.setObjectName("secondaryButton")
        self.btn_play.setCheckable(True)
        self.sl_step = QSlider(Qt.Orientation.Horizontal)
        self.lbl_step = QLabel("no snapshots")
        self.lbl_step.setMinimumWidth(190)
        self.cb_speed = QComboBox()
        for fps in (2, 5, 10, 20):
            self.cb_speed.addItem(f"{fps} / s", fps)
        self.cb_speed.setCurrentIndex(2)
        self.cb_speed.setToolTip("Snapshots per second when playing (fewer if they take longer to read)")
        self.chk_loop = QCheckBox("Loop")
        self.chk_follow = QCheckBox("Follow latest")
        self.chk_follow.setChecked(True)

        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(self.btn_open)
        top.addWidget(QLabel("Field"))
        top.addWidget(self.cb_field, 1)
        top.addWidget(QLabel("Colour map"))
        top.addWidget(self.cb_cmap)
        top.addWidget(self.btn_export)
        options = QHBoxLayout()
        options.addWidget(QLabel("Range"))
        options.addWidget(self.edit_min)
        options.addWidget(QLabel("to"))
        options.addWidget(self.edit_max)
        options.addWidget(self.chk_lock)
        options.addWidget(self.chk_leaves)
        options.addStretch(1)
        options.addWidget(self.chk_older)
        self.slice_row = QWidget()
        self.slice_row.setObjectName("viewerToolbar")
        sr = QHBoxLayout(self.slice_row)
        sr.setContentsMargins(0, 2, 0, 2)
        sr.setSpacing(10)
        for w in (QLabel("Slice normal to"), self.cb_axis):
            sr.addWidget(w)
        sr.addWidget(self.sl_slice, 1)
        sr.addWidget(self.lbl_slice)
        sr.addStretch(1)
        bottom = QHBoxLayout()
        for w, stretch in ((self.btn_play, 0), (self.cb_speed, 0), (self.chk_loop, 0), (self.sl_step, 1), (self.lbl_step, 0),
                          (self.chk_follow, 0)):
            bottom.addWidget(w, stretch)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.field, "Field")
        self.tabs.addTab(self.monitor, "Monitor")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        lay.addLayout(top)
        lay.addLayout(options)
        lay.addWidget(self.slice_row)
        lay.addWidget(self.tabs, 1)
        lay.addLayout(bottom)

        for sig in (self.cb_field.currentTextChanged, self.cb_cmap.currentTextChanged, self.cb_axis.currentTextChanged):
            sig.connect(lambda _: self._show())
        for chk in (self.chk_lock, self.chk_leaves):
            chk.toggled.connect(lambda _: self._show())
        self.sl_slice.valueChanged.connect(lambda _: self._show())
        self.sl_step.valueChanged.connect(lambda _: self._show(wait=False))
        for keys, slot in (("Left", lambda: self._step_by(-1)), ("Right", lambda: self._step_by(1)),
                           ("Home", lambda: self.sl_step.setValue(0)), ("End", lambda: self.sl_step.setValue(self.sl_step.maximum())),
                           ("Ctrl+Space", self.btn_play.toggle)):
            QShortcut(QKeySequence(keys), self, activated=slot, context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.sl_step.setToolTip("Snapshot (Left and Right arrows, Home, End; Ctrl+Space plays)")
        self.btn_play.toggled.connect(self._play_toggled)
        self._play = QTimer(self)
        self._play.setInterval(1000 // self.cb_speed.currentData())
        self.cb_speed.currentIndexChanged.connect(lambda _: self._play.setInterval(1000 // self.cb_speed.currentData()))
        self._play.timeout.connect(self._advance)
        self._live = QTimer(self)
        self._live.setInterval(1000)
        self._live.timeout.connect(self._refresh)
        self._live.start()

        if folder:
            self.open_path(folder, step)

    # ---- opening
    def _open_dialog(self) -> None:
        start = os.path.join(ROOT_DIR, "results")
        d = QFileDialog.getExistingDirectory(self, "Results folder", start if os.path.isdir(start) else ROOT_DIR)
        if d:
            self.open_path(d)

    def open_path(self, path: str, step: int | None = None) -> None:
        self.btn_play.setChecked(False)
        p = os.path.abspath(path)
        folder = p if os.path.isdir(p) else os.path.dirname(p)
        self.series = Series(folder)
        self.chk_older.blockSignals(True)
        self.chk_older.setChecked(False)
        self.chk_older.blockSignals(False)
        self.title_changed.emit(f"Fenice viewer - {os.path.basename(folder)}")
        n = len(self.series.snapshots)
        self.sl_step.blockSignals(True)
        self.sl_step.setRange(0, max(n - 1, 0))
        pick = n - 1
        if os.path.isfile(p):
            pick = next((i for i, s in enumerate(self.series.snapshots) if str(s.path) == p), pick)
        if step is not None:
            pick = min(range(n), key=lambda i: abs(self.series.snapshots[i].step - step)) if n else 0
        self.sl_step.setValue(max(pick, 0))
        self.sl_step.blockSignals(False)
        self.field._im = None
        self._show()

    def follow(self, folder: str) -> None:
        """Open the folder of a run that is about to write into it; while the panel is hidden nothing is read but the list."""
        if self.isVisible():
            self.open_path(folder)
            return
        self.series = Series(folder)
        self.title_changed.emit(f"Fenice viewer - {os.path.basename(os.path.abspath(folder))}")
        self._stale = True

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._stale:
            self._stale = False
            if self.series is not None and self.chk_follow.isChecked():
                self._set_range(to_last=True)
            self._show()

    def save_state(self) -> dict:
        """The current results selection and display options."""
        step = None
        if self.series is not None and self.series.snapshots and self.sl_step.value() < len(self.series.snapshots):
            step = self.series.snapshots[self.sl_step.value()].step
        return {
            "folder": str(self.series.folder) if self.series is not None else None, "step": step,
            "field": self.cb_field.currentText(), "colour_map": self.cb_cmap.currentText(),
            "lock_range": self.chk_lock.isChecked(), "leaf_outlines": self.chk_leaves.isChecked(),
            "range_min": self.edit_min.text(), "range_max": self.edit_max.text(),
            "older": self.chk_older.isChecked(), "speed": self.cb_speed.currentIndex(), "loop": self.chk_loop.isChecked(),
            "axis": self.cb_axis.currentText(), "slice": self.sl_slice.value(), "follow_latest": self.chk_follow.isChecked(),
            "tab": self.tabs.currentIndex(),
        }

    def restore_state(self, state: dict) -> None:
        if not isinstance(state, dict):
            return
        folder = state.get("folder")
        step = None if state.get("follow_latest", True) else state.get("step")
        if folder:
            self.open_path(str(folder), step)
        if self.series is None:
            return
        for key, combo in (("field", self.cb_field), ("colour_map", self.cb_cmap), ("axis", self.cb_axis)):
            if combo.findText(str(state.get(key, ""))) >= 0:
                combo.setCurrentText(str(state[key]))
        if state.get("older") and self.series.n_older:
            self.chk_older.setChecked(True)
            self._go_to(step)
        self.edit_min.setText(str(state.get("range_min", "")))
        self.edit_max.setText(str(state.get("range_max", "")))
        self._limits_shown = (self.edit_min.text(), self.edit_max.text())
        self.cb_speed.setCurrentIndex(max(0, min(int(state.get("speed", self.cb_speed.currentIndex())), self.cb_speed.count() - 1)))
        self.chk_loop.setChecked(bool(state.get("loop", False)))
        self.chk_lock.setChecked(bool(state.get("lock_range", self.chk_lock.isChecked())))
        self.chk_leaves.setChecked(bool(state.get("leaf_outlines", self.chk_leaves.isChecked())))
        self.sl_slice.setValue(int(state.get("slice", self.sl_slice.value())))
        self.chk_follow.setChecked(bool(state.get("follow_latest", True)))
        self.tabs.setCurrentIndex(max(0, min(int(state.get("tab", 0)), self.tabs.count() - 1)))
        self._show()

    def _failed(self, message: str) -> None:
        self._retry = True   # the next tick of the live timer shows the snapshot again
        self.lbl_step.setText(f"cannot read the snapshot yet ({message})")

    # ---- state -> picture
    def _limits(self) -> tuple[float | None, float | None]:
        """The ends of the colour range set by hand (None: the snapshot's own); a text that is not a number is marked."""
        out = []
        for edit in (self.edit_min, self.edit_max):
            try:
                value = float(edit.text()) if edit.text().strip() else None
                good = value is None or np.isfinite(value)
            except ValueError:
                value, good = None, False
            mark_invalid(edit, not good)
            out.append(value if good else None)
        return out[0], out[1]

    def _limits_edited(self) -> None:
        now = (self.edit_min.text(), self.edit_max.text())
        if now != self._limits_shown:   # leaving the field without a change draws nothing
            self._limits_shown = now
            self._show()

    def _older_toggled(self, on: bool) -> None:
        if self.series is None:
            return
        step = self.series.snapshots[self.sl_step.value()].step if self.series.snapshots else None
        self.series.show_older = on
        self.series.refresh()
        self._go_to(step)
        self._show()

    def _go_to(self, step: int | None) -> None:
        """Set the slider to the snapshots there are now, at the one nearest to `step` (None: the last)."""
        self._set_range(to_last=step is None)
        if step is not None and self.series.snapshots:
            snaps = self.series.snapshots
            self.sl_step.blockSignals(True)
            self.sl_step.setValue(min(range(len(snaps)), key=lambda i: abs(snaps[i].step - step)))
            self.sl_step.blockSignals(False)

    def _set_range(self, to_last: bool) -> None:
        last = max(len(self.series.snapshots) - 1, 0)
        self.sl_step.blockSignals(True)
        self.sl_step.setRange(0, last)
        if to_last:
            self.sl_step.setValue(last)
        self.sl_step.blockSignals(False)

    @_guarded
    def _frame_loaded(self, snap, why: str) -> None:
        s = self.series
        if s is None or not s.snapshots or s.snapshots[min(self.sl_step.value(), len(s.snapshots) - 1)] != snap:
            return   # read ahead, or no longer wanted
        if why:
            self._failed(why)
        else:
            self._show(wait=False)

    @_guarded
    def _show(self, wait: bool = True) -> None:
        """Draw the snapshot under the slider. With `wait` false one that is not in memory is read in the background: the picture on
        show stays until it is there."""
        self._retry = False
        s = self.series
        older = s.n_older if s is not None else 0
        self.chk_older.setVisible(older > 0)
        self.chk_older.setText(f"Show {older} older snapshot{'s' if older != 1 else ''}")
        if s is None or not s.snapshots:
            message = "No snapshots in this folder yet" if s is not None else "Waiting for the solver to create a results folder"
            self.lbl_step.setText(message)
            self.field.clear(message)
            self.cb_field.blockSignals(True)
            self.cb_field.clear()
            self.cb_field.blockSignals(False)
            self.cb_field.setEnabled(False)
            self.cb_cmap.setEnabled(False)
            self.chk_lock.setEnabled(False)
            self.chk_leaves.setEnabled(False)
            self.slice_row.setVisible(False)
            self.btn_play.setChecked(False)
            self.btn_play.setEnabled(False)
            self.sl_step.setEnabled(False)
            self.monitor.set_data(s.monitor() if s else None, None)
            return
        i = min(self.sl_step.value(), len(s.snapshots) - 1)
        snap = s.snapshots[i]
        if not wait and not s.is_loaded(i):
            self.loader.request(s, [snap])
            self.lbl_step.setText(f"snapshot {i + 1}/{len(s.snapshots)}   step {snap.step}   reading...")
            return
        frame = s.frame(i)
        if self._play.isActive():   # read ahead while this one is on show
            self.loader.request(s, [q for k, q in enumerate(s.snapshots[i + 1:i + 3], i + 1) if not s.is_loaded(k)])
        names = frame.names()
        if names != [self.cb_field.itemText(k) for k in range(self.cb_field.count())]:
            keep = self.cb_field.currentText()
            self.cb_field.blockSignals(True)
            self.cb_field.clear()
            self.cb_field.addItems(names)
            self.cb_field.setCurrentText(keep if keep in names else names[0])
            self.cb_field.blockSignals(False)
        self.cb_field.setEnabled(bool(names))
        self.cb_cmap.setEnabled(True)
        self.chk_lock.setEnabled(True)
        self.chk_leaves.setEnabled(frame.kind != "grid")
        self.chk_leaves.setText("Cell outlines" if frame.kind == "cells" else "Leaf outlines")
        self.sl_step.setEnabled(len(s.snapshots) > 1)
        self.btn_play.setEnabled(len(s.snapshots) > 1)
        self.slice_row.setVisible(frame.is_3d)
        axis = self.cb_axis.currentText() if frame.is_3d else "z"
        count = frame.slice_count(axis)
        if self.sl_slice.maximum() != count - 1:
            self.sl_slice.blockSignals(True)
            self.sl_slice.setRange(0, count - 1)
            self.sl_slice.setValue(count // 2)
            self.sl_slice.blockSignals(False)
        index = self.sl_slice.value()
        self.lbl_slice.setText(f"{axis} cell {index + 1} / {count}")
        self.field.show_frame(frame, self.cb_field.currentText(), self.cb_cmap.currentText(), axis, index,
                              self.chk_lock.isChecked(), self.chk_leaves.isChecked(), self._limits())
        when = f"t = {snap.time:.6g}" if snap.time is not None else "t unknown"
        extra = f"{frame.n_leaves():,} {'leaves' if frame.kind == 'amr' else 'cells'}" if frame.kind != "grid" else f"{frame.nx} x {frame.ny}" + (f" x {frame.nz}" if frame.nz > 1 else "")
        if frame.mid_plane_z is not None:
            extra += f", plane z = {frame.mid_plane_z:g}"
        self.lbl_step.setText(f"snapshot {i + 1}/{len(s.snapshots)}   step {snap.step}   {when}   {extra}")
        self.monitor.set_data(s.monitor(), snap.time)

    def wait_for_results(self) -> None:
        """Clear the previous run when its solver starts a new one."""
        self.series = None
        self._retry = False
        self.btn_play.setChecked(False)
        self.chk_follow.setChecked(True)
        self.sl_step.setRange(0, 0)
        self._show()

    # ---- playback and live refresh
    def _play_toggled(self, on: bool) -> None:
        self.btn_play.setText("Pause" if on else "Play")
        if on:
            self.chk_follow.setChecked(False)
            self._play.start()
        else:
            self._play.stop()

    @_guarded
    def _advance(self) -> None:
        v = self.sl_step.value()
        if self.series is None or not self.series.snapshots or not self.series.is_loaded(min(v, len(self.series.snapshots) - 1)):
            return   # still reading the one before: the next tick tries again
        if v < self.sl_step.maximum():
            self.sl_step.setValue(v + 1)
        elif self.chk_loop.isChecked():
            self.sl_step.setValue(0)
        else:
            self.btn_play.setChecked(False)

    def _step_by(self, n: int) -> None:
        if self.sl_step.isEnabled():
            self.chk_follow.setChecked(False)
            self.sl_step.setValue(self.sl_step.value() + n)

    @_guarded
    def _refresh(self) -> None:
        if self.series is None:
            return
        rows = self.series.monitor()
        changed = self.series.refresh()
        if not self.isVisible():   # the list is kept (the node on the canvas counts it); nothing is read or drawn
            self._stale = self._stale or changed
            return
        if changed:
            self._set_range(to_last=self.chk_follow.isChecked())
            self._show(wait=False)
        elif self._retry:
            self._show(wait=False)
        elif self.tabs.currentWidget() is self.monitor and self.series.monitor() is not rows and self.series.snapshots:
            self.monitor.set_data(self.series.monitor(), self.monitor.now)

    # ---- export
    def _export_picture(self) -> None:
        if self.series is None or self.field.frame is None:
            return
        name = "".join(c if c.isalnum() else "_" for c in self.cb_field.currentText()).strip("_")
        path, _ = QFileDialog.getSaveFileName(self, "Export the picture", str(self.series.folder / f"{name}.png"),
                                              "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            try:
                self.field.fig.savefig(path, dpi=200)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(self, "Export", str(exc))

    def _export_animation_dialog(self) -> None:
        if self.series is None or len(self.series.snapshots) < 2:
            QMessageBox.information(self, "Export", "An animation needs at least two snapshots.")
            return
        name = "".join(c if c.isalnum() else "_" for c in self.cb_field.currentText()).strip("_")
        path, _ = QFileDialog.getSaveFileName(self, "Export an animation", str(self.series.folder / f"{name}.webp"),
                                              "WebP animation (*.webp);;GIF animation (*.gif)")
        if not path:
            return
        chosen = self.animation_steps()
        some = f" (one in {chosen[1] - chosen[0]} of {len(self.series.snapshots)})" if len(chosen) < len(self.series.snapshots) else ""
        progress = QProgressDialog(f"Drawing {len(chosen)} snapshots{some}...", "Cancel", 0, len(chosen), self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)

        def step(i: int) -> bool:
            progress.setValue(i)
            QApplication.processEvents()
            return not progress.wasCanceled()

        try:
            self.export_animation(path, step)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Export", str(exc))
        finally:
            progress.close()

    def animation_steps(self) -> list[int]:
        """The snapshots an animation shows: all of them, or evenly spaced ones if there are more than MAX_PICTURES."""
        n = len(self.series.snapshots)
        return list(range(0, n, -(-n // MAX_PICTURES))) if n else []

    def export_animation(self, path: str, step=lambda i: True) -> bool:
        """Write the snapshots of `animation_steps`, drawn as the one on show (field, zoom, colour range), to a .webp or .gif file at the playback speed.
        `step(i)` is called before each one; if it returns False nothing is written."""
        from PIL import Image

        self.btn_play.setChecked(False)
        back, locked, follow = self.sl_step.value(), self.chk_lock.isChecked(), self.chk_follow.isChecked()
        live = self._live.isActive()
        self._live.stop()   # the list of snapshots must not change under the loop
        gif = str(path).lower().endswith(".gif")
        pictures = []
        self.chk_lock.setChecked(True)   # one colour range for all of them: that of the snapshot on show
        try:
            for done, i in enumerate(self.animation_steps()):
                if not step(done):
                    return False
                self.sl_step.blockSignals(True)
                self.sl_step.setValue(i)
                self.sl_step.blockSignals(False)
                self._show()
                if self._retry:
                    raise OSError(f"snapshot {i + 1}: {self.lbl_step.text()}")
                self.field.canvas.draw()
                picture = Image.fromarray(np.asarray(self.field.canvas.buffer_rgba())).convert("RGB")
                pictures.append(picture.quantize(256) if gif else picture)
            options = {} if gif else {"quality": 85}
            pictures[0].save(path, save_all=True, append_images=pictures[1:], duration=1000 // self.cb_speed.currentData(), loop=0, **options)
        finally:
            self.chk_lock.setChecked(locked)
            self.chk_follow.setChecked(follow)
            self.sl_step.setValue(back)
            self._show()
            if live:
                self._live.start()
        return True

    def _show_folder(self) -> None:
        if self.series is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.series.folder)))

    def shutdown(self) -> None:
        """Stop the timers (the host calls this before it drops the panel)."""
        self._play.stop()
        self._live.stop()
        self.loader.close()


class ViewerWindow(QMainWindow):
    """A window around one ViewerPanel (`python gui/viewer.py`)."""

    def __init__(self, folder: str | None = None, step: int | None = None):
        super().__init__()
        self.setWindowTitle("Fenice results")
        self.setWindowIcon(brand_icon())
        self.panel = ViewerPanel(folder, step)
        self.panel.title_changed.connect(self.setWindowTitle)
        self.setCentralWidget(self.panel)
        self.resize(1200, 780)

    def closeEvent(self, event) -> None:
        self.panel.shutdown()
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fenice result viewer")
    ap.add_argument("path", nargs="?", help="a results folder or one of its snapshot files")
    ap.add_argument("--screenshot", metavar="PNG", help="save the window to PNG and exit")
    ap.add_argument("--field", help="field to show first")
    ap.add_argument("--step", type=int, help="snapshot (nearest step) to show first; default the last")
    ap.add_argument("--size", default="1200x780", help="window size WxH (default 1200x780)")
    ap.add_argument("--tab", choices=("field", "monitor"), default="field")
    ap.add_argument("--zoom", metavar="X0,X1,Y0,Y1", help="view window of the field picture")
    ap.add_argument("--leaves", action="store_true", help="draw the leaf outlines")
    args = ap.parse_args(argv)
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    win = ViewerWindow(args.path, args.step)
    pan = win.panel
    w, h = (int(v) for v in args.size.lower().split("x"))
    win.resize(w, h)
    if args.field and args.field in [pan.cb_field.itemText(i) for i in range(pan.cb_field.count())]:
        pan.cb_field.setCurrentText(args.field)
    if args.leaves:
        pan.chk_leaves.setChecked(True)
    if args.tab == "monitor":
        pan.tabs.setCurrentWidget(pan.monitor)
    win.show()
    if args.zoom:
        x0, x1, y0, y1 = (float(v) for v in args.zoom.split(","))
        pan.field.ax.set_xlim(x0, x1)
        pan.field.ax.set_ylim(y0, y1)
    if args.path is None:
        QTimer.singleShot(0, pan._open_dialog)
    if args.screenshot:
        for _ in range(8):   # let the layout settle and the adaptive mesh re-sample at the final size
            app.processEvents()
            QTimer.singleShot(150, lambda: None)
            pan.field.canvas.draw()
        app.processEvents()
        win.grab().save(args.screenshot)
        return 0
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
