"""Mesh file module: an unstructured mesh (an MSH 4.1 file) as the geometry of the linked solvers, made in Gmsh.

The node takes a .msh file, or the .geo file it is made from (the mesh is then the .msh of the same name). "Open in Gmsh" starts Gmsh
on that file in its own process (it is never imported); each save of the mesh is read again. The node lists the named boundaries of the mesh, one
condition each, and writes mesh_file and those conditions into every linked Solver page, in place of the Geometry node's Cartesian
mesh, immersed body and refinement.
"""
from __future__ import annotations

import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

from gui.modules import ModuleSpec, Port

# The conditions a boundary of a file mesh can take (the solver's names); the labels are the setup page's.
CONDITIONS = ("wall", "no_slip", "moving_wall", "vel_inlet", "total_inlet", "outlet", "transmissive")


def guess_condition(name: str) -> str:
    """The first choice for a boundary, from its name; the table shows it and it can be changed."""
    low = name.lower()
    for part, condition in (("inlet", "vel_inlet"), ("outlet", "outlet"), ("farfield", "transmissive"), ("far_field", "transmissive")):
        if part in low:
            return condition
    return "wall"


def editor_command():
    """(argv, environment) that starts Gmsh, or None where it is not installed: the one of the Python package, with its
    library folder on PATH, else the program on PATH (the package's own launcher there may not find the library)."""
    env = dict(os.environ)
    try:
        files = importlib.metadata.files("gmsh") or []
    except importlib.metadata.PackageNotFoundError:
        files = []
    script = next((f for f in files if f.name == "gmsh"), None)
    if script is not None:
        for f in files:
            if f.suffix in (".dll", ".so", ".dylib") and f.name.lower().startswith(("gmsh", "libgmsh")):
                env["PATH"] = str(Path(f.locate()).resolve().parent) + os.pathsep + env.get("PATH", "")
                break
        return [sys.executable, str(Path(script.locate()).resolve())], env
    program = shutil.which("gmsh")
    return ([program], env) if program else None


def _make(project):
    import numpy as np
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from PyQt6.QtCore import QTimer, pyqtSignal
    from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                                 QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

    from fenice import msh
    from gui.setup_dialog import SetupDialog
    from gui.solver import ROOT_DIR
    from gui.theme import COLORS

    labels = {value: text for text, value in SetupDialog._BC_LABELS.items()}
    labels["total_inlet"] = "Reservoir Inlet"
    colours = ("#B64E40", "#1B5361", "#C08A2E", "#5B7F3B", "#7A4E8C", "#2E6FB0", "#8A8A80")

    class MeshPanel(QWidget):
        changed = pyqtSignal()

        def __init__(self):
            super().__init__()
            self.projects: list = []
            self.conditions: dict[str, str] = {}   # chosen per boundary name, kept across reloads
            self.info: dict | None = None
            self.problem = "No mesh yet."
            self._stamp = None

            lay = QVBoxLayout(self)
            row = QHBoxLayout()
            self.input_path = QLineEdit()
            self.input_path.setPlaceholderText("a .msh file, or the .geo file it is made from")
            self.input_path.editingFinished.connect(self._check_file)
            browse = QPushButton("Open…")
            browse.clicked.connect(self._browse)
            row.addWidget(self.input_path, 1)
            row.addWidget(browse)
            lay.addLayout(row)
            row = QHBoxLayout()
            self.btn_editor = QPushButton("Open in Gmsh")
            self.btn_editor.setToolTip("Edit the geometry or the mesh in Gmsh; saving the mesh (MSH 4.1) updates this node")
            self.btn_editor.clicked.connect(self.open_in_editor)
            reload_button = QPushButton("Reload")
            reload_button.clicked.connect(lambda: self._check_file(force=True))
            row.addWidget(self.btn_editor)
            row.addWidget(reload_button)
            row.addStretch(1)
            lay.addLayout(row)
            self.status = QLabel()
            self.status.setWordWrap(True)
            lay.addWidget(self.status)
            self.table = QTableWidget(0, 2)
            self.table.setHorizontalHeaderLabels(["Boundary", "Condition"])
            self.table.verticalHeader().setVisible(False)
            self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            lay.addWidget(self.table, 1)
            self.figure = Figure(figsize=(4, 3), layout="constrained")
            self.figure.set_facecolor(COLORS["bg_panel"])
            self.canvas = FigureCanvasQTAgg(self.figure)
            self.canvas.setMinimumHeight(220)
            lay.addWidget(self.canvas, 2)

            self._timer = QTimer(self)   # Gmsh saves in its own process: watch the file
            self._timer.setInterval(1000)
            self._timer.timeout.connect(self._check_file)
            self._timer.start()
            self._show()

        # ---- the file
        def mesh_path(self) -> Path | None:
            """The mesh the solver reads: the chosen file, or the .msh beside a chosen .geo."""
            text = self.input_path.text().strip()
            if not text:
                return None
            path = Path(text)
            if not path.is_absolute():
                path = Path(ROOT_DIR) / path
            return path.with_suffix(".msh") if path.suffix.lower() == ".geo" else path

        def set_path(self, text: str) -> None:
            self.input_path.setText(str(text))
            self._check_file()

        def _browse(self) -> None:
            chosen, _ = QFileDialog.getOpenFileName(self, "Mesh or geometry file", str(self.mesh_path() or ROOT_DIR),
                                                    "Mesh or geometry (*.msh *.geo);;All files (*)")
            if chosen:
                self.set_path(chosen)

        def _check_file(self, force: bool = False) -> None:
            """Read the mesh again if the chosen path, or the file there, changed."""
            path = self.mesh_path()
            try:
                st = path.stat() if path else None
            except OSError:
                st = None
            stamp = (str(path), st.st_mtime_ns, st.st_size) if st else (str(path),)
            if stamp == self._stamp and not force:
                return
            self._stamp = stamp
            self.info = None
            if path is None:
                self.problem = "No mesh yet."
            elif st is None:
                self.problem = f"{path.name} does not exist yet: mesh the geometry in Gmsh and save it."
            else:
                try:
                    self.info, self.problem = msh.boundaries(path), ""
                except (OSError, ValueError) as exc:
                    self.problem = f"{path.name}: {exc}."
            self._show()
            self._apply_to_projects()

        def open_in_editor(self) -> None:
            command = editor_command()
            if command is None:
                self.status.setText("Gmsh was not found: pip install gmsh, or put its program on PATH.")
                return
            argv, env = command
            text = self.input_path.text().strip()
            if text:
                path = Path(text) if Path(text).is_absolute() else Path(ROOT_DIR) / text
                argv = argv + [str(path)]
            try:
                subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as exc:
                self.status.setText(f"Gmsh did not start: {exc}")

        # ---- what is shown
        def _show(self) -> None:
            names = self.info["names"] if self.info else []
            self.table.setRowCount(len(names))
            for row, name in enumerate(names):
                item = QTableWidgetItem(name)
                self.table.setItem(row, 0, item)
                combo = QComboBox()
                for value in CONDITIONS:
                    combo.addItem(labels.get(value, value), value)
                combo.setCurrentIndex(CONDITIONS.index(self.conditions.get(name, guess_condition(name))))
                combo.currentIndexChanged.connect(lambda _, n=name, c=combo: self._choose(n, c.currentData()))
                self.table.setCellWidget(row, 1, combo)
            if self.info:
                kind = "planar" if self.info["dim"] == 2 else "volume"
                text = f"{self.mesh_path().name}: {kind} mesh, {self.info['cells']:,} cells, {len(names)} boundaries."
            else:
                text = self.problem
            self.status.setText(text)
            self.status.setStyleSheet("" if self.info else f"color: {COLORS['error']};")
            self._draw()

        def _draw(self) -> None:
            self.figure.clear()
            edges = self.info["edges"] if self.info else {}
            self.canvas.setVisible(bool(edges))   # a volume mesh has no outline to draw
            if not edges:
                return
            ax = self.figure.add_subplot()
            for row, name in enumerate(self.info["names"]):
                colour = colours[row % len(colours)]
                ax.add_collection(LineCollection(np.asarray(edges[name]), colors=colour, linewidths=1.6, label=name))
                self.table.item(row, 0).setForeground(_brush(colour))
            ax.autoscale_view()
            ax.set_aspect("equal")
            ax.tick_params(labelsize=7)
            self.canvas.draw_idle()

        def _choose(self, name: str, condition: str) -> None:
            self.conditions[name] = condition
            self._apply_to_projects()

        def summary(self) -> str:
            return f"{self.info['cells']:,} cells · {len(self.info['names'])} boundaries" if self.info else "no mesh"

        # ---- the linked solvers
        def mesh_params(self) -> dict:
            """What the linked solver pages run with: the file and one condition per boundary, or why there is none."""
            if not self.info:
                return {"problem": f"The Mesh file node has no usable mesh. {self.problem}"}
            return {"mesh_file": self.mesh_path().resolve().as_posix(),
                    "patches": {n: self.conditions.get(n, guess_condition(n)) for n in self.info["names"]}}

        def attach(self, new) -> None:
            new = list(new) if isinstance(new, (list, tuple)) else ([new] if new is not None else [])
            for old in self.projects:
                if old not in new and old.editor is not None:
                    old.editor.set_file_mesh(None)
            self.projects = new
            self._apply_to_projects()

        def _apply_to_projects(self) -> None:
            for p in self.projects:
                if p.editor is not None:
                    p.editor.set_file_mesh(self.mesh_params())
            self.changed.emit()

        def save_state(self) -> dict:
            return {"path": self.input_path.text(), "conditions": dict(self.conditions)}

        def restore_state(self, state: dict) -> None:
            self.conditions = {str(k): v for k, v in dict(state.get("conditions", {})).items() if v in CONDITIONS}
            self.input_path.setText(str(state.get("path", "")))
            self._check_file(force=True)

        def shutdown(self) -> None:
            self._timer.stop()

    def _brush(colour):
        from PyQt6.QtGui import QBrush, QColor
        return QBrush(QColor(colour))

    return MeshPanel()


MODULE = ModuleSpec("mesh", "Mesh file", _make, order=11, standalone=True, requires=("PyQt6", "matplotlib", "numpy"),
                    outputs=(Port("geometry", "geometry", multi=True, label="mesh"),),
                    summary="Unstructured mesh, Gmsh",
                    description="An unstructured mesh file and the condition of each named boundary; opens Gmsh.")
