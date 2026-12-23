"""Load error bars page of the Analysis Tools module: one button runs `python -m fenice.loads` on the open results folder and shows what
it found. The meshes, the averages and the index are the package's (fenice/loads.py); nothing is computed here."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from gui.runner import SolverRun
from gui.solver import ROOT_DIR, SolverNotFound, solver_exe
from gui.theme import COLORS


class LoadBarsTab(QWidget):
    """Drag, lift and moment of a finished run with the part of them that is the mesh."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.folder: Path | None = None
        self.result: dict | None = None
        self._run: SolverRun | None = None
        self._stopped = False
        self._busy = False   # the linked solver is running: its history is not complete
        note = QLabel("How much of the drag, lift and moment is the mesh? The run in this folder is the finest of three: the same case runs again with "
                      "half and a quarter of the cells along each axis, and each load gets an error bar, marked as a rough estimate where the three values do not converge.")
        note.setObjectName("note")
        note.setWordWrap(True)
        self.btn_run = QPushButton("Find error bars")
        self.btn_run.setObjectName("primaryButton")
        self.btn_run.clicked.connect(self.start)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setObjectName("secondaryButton")
        self.btn_stop.clicked.connect(self.stop)
        self.chk_from = QCheckBox("Average from t =")
        self.chk_from.setToolTip("Off: the loads are averaged over the last half of the run")
        self.t_from = QDoubleSpinBox()
        self.t_from.setDecimals(6)
        self.t_from.setRange(0.0, 1e9)
        self.t_from.setEnabled(False)
        self.chk_from.toggled.connect(self.t_from.setEnabled)
        row = QHBoxLayout()
        for w in (self.btn_run, self.btn_stop, self.chk_from, self.t_from):
            row.addWidget(w)
        row.addStretch(1)
        self.figure = Figure(figsize=(8, 3))
        self.figure.set_facecolor(COLORS["bg_window"])
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(170)
        self.report.setPlaceholderText("The loads with their error bars appear here.")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(note)
        layout.addLayout(row)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.report)
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self.set_folder(None)

    @property
    def running(self) -> bool:
        return self._run is not None

    def set_folder(self, folder: str | None) -> None:
        """Another results folder: a study of the old one stops, an earlier result of the new one is shown."""
        folder = Path(folder) if folder else None
        if folder == self.folder and folder is not None:
            return
        self.shutdown()
        self.folder = folder
        self.report.clear()
        self._show(self._earlier())
        self._buttons()

    def _earlier(self) -> dict | None:
        """The result kept in the folder, None if there is none or the run was made again since."""
        if self.folder is None:
            return None
        try:
            path = self.folder / "load_bars" / "load_bars.json"
            if any(m.stat().st_mtime > path.stat().st_mtime for m in self.folder.glob("*_monitor.csv")):
                return None
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _buttons(self) -> None:
        self.btn_run.setEnabled(self.folder is not None and not self.running and not self._busy)
        self.btn_run.setToolTip("The run is still going: wait for its end" if self._busy else "")
        self.btn_stop.setEnabled(self.running)

    def set_busy(self, busy: bool) -> None:
        """The solver this page is linked to runs (or ended): a study needs the finished run."""
        self._busy = busy
        self._buttons()

    def start(self) -> None:
        if self.folder is None or self.running or self._busy:
            return
        try:
            env = dict(os.environ, FENICE_EXE=solver_exe(), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        except SolverNotFound as exc:
            self.report.setPlainText(str(exc))
            return
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(Path(ROOT_DIR) / "python"), env.get("PYTHONPATH", "")) if p)
        argv = [sys.executable, "-m", "fenice.loads", str(self.folder)]
        if self.chk_from.isChecked():
            argv += ["--from", repr(self.t_from.value())]
        self.report.clear()
        self._show(None)
        self._stopped = False
        self._run = SolverRun(argv, cwd=str(ROOT_DIR), env=env)
        self._run.start()
        self._timer.start()
        self._buttons()

    def stop(self) -> None:
        if self._run is not None:
            self._stopped = True
            self._run.kill()

    def _poll(self) -> None:
        run = self._run
        if run is None:
            return
        over = not run.running
        for line in run.drain():
            self.report.appendPlainText(line)
        if over:
            self._timer.stop()
            self._run = None
            if self._stopped:
                self.report.appendPlainText("stopped: a finished mesh is kept for the next time")
            elif run.returncode == 0:
                self._show(self._earlier())
            self._buttons()

    def _show(self, result: dict | None) -> None:
        self.result = result
        self.figure.clear()
        if result:
            if not self.report.toPlainText():
                self.report.setPlainText("\n".join(q["text"] for q in result["loads"]))
            axes = self.figure.subplots(1, len(result["loads"]), squeeze=False)[0]
            for ax, q in zip(axes, result["loads"]):
                size = [1.0 / c for c in result["cells_along_body"]]
                ax.plot(size, q["values"], "o-", color=COLORS["route_results"], linewidth=1.3)
                if q["bar"] is not None:
                    lines = ax.errorbar(size[0], q["value"], yerr=q["bar"], color=COLORS["action"], capsize=5, linewidth=1.6)
                    if q.get("rough"):
                        lines[2][0].set_linestyle("--")
                kind = ": not assessable" if q["bar"] is None else ": rough estimate" if q.get("rough") else ""
                ax.set_title(q["name"] + kind, color=COLORS["ink"], fontsize=10)
                ax.set_xlabel("cell size / body length", color=COLORS["ink"], fontsize=9)
                ax.set_xlim(0.0, 1.1 * size[-1])
                ax.set_facecolor(COLORS["bg_surface"])
                ax.tick_params(colors=COLORS["ink_soft"], labelsize=8)
                ax.grid(color=COLORS["grid"], linewidth=0.8)
            self.figure.tight_layout()
        self.canvas.draw_idle()

    def save_state(self) -> dict:
        return {"from": self.t_from.value() if self.chk_from.isChecked() else None}

    def restore_state(self, state: dict) -> None:
        if isinstance(state, dict) and state.get("from") is not None:
            self.chk_from.setChecked(True)
            self.t_from.setValue(float(state["from"]))

    def shutdown(self) -> None:
        """No solver is left running when the page or the folder goes."""
        self._timer.stop()
        if self._run is not None:
            self._run.kill()
            self._run = None
