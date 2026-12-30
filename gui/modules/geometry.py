"""Geometry module: the domain, the immersed body, the Cartesian mesh, the side conditions and the solid cells they make.

The node owns its geometry (a parameter set of its own, from a case's defaults at first); linked to one or more solvers it writes the
shared geometry into their setup fields, which each run reads."""
from __future__ import annotations

from gui.modules import ModuleSpec, Port

_MAX_CELLS = 40_000_000   # the largest level whose solid cells are computed


def _make(project=None):
    import logging

    import numpy as np
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from PyQt6.QtCore import QEvent, Qt, QTimer
    from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                                 QPushButton, QScrollArea, QSplitter, QStackedWidget, QVBoxLayout, QWidget)

    import fenice
    from fenice import geometry
    from gui.setup_dialog import SetupDialog
    from gui.solver import BODY_KEYS, BODY_MOTION_KEYS, BODY_SHAPE_KEYS, available_cases, case_defaults, force_box, shape_key_shown
    from gui.theme import COLORS
    from gui.view3d import DomainView

    logging.getLogger("matplotlib.axes._base").setLevel(logging.ERROR)   # "ignoring fixed limits" with the equal aspect

    def flag(p: dict, key: str, default: str = "false") -> bool:
        return str(p.get(key, default)).strip().lower() in ("1", "true", "yes", "on")

    OPPOSITE = {'xmin': 'xmax', 'xmax': 'xmin', 'ymin': 'ymax', 'ymax': 'ymin', 'zmin': 'zmax', 'zmax': 'zmin'}

    class GeometryPanel(QWidget):
        def __init__(self):
            super().__init__()
            self.fig = Figure(figsize=(8, 5))
            self.fig.set_facecolor(COLORS["bg_window"])
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.btn_refresh = QPushButton("Refresh from Setup")
            self.btn_refresh.setObjectName("secondaryButton")
            self.btn_zoom = QPushButton("Zoom to body")
            self.btn_zoom.setObjectName("secondaryButton")
            self.cb_level = QComboBox()
            self.chk_grid = QCheckBox("Grid")
            self.chk_grid.setChecked(True)
            self.chk_solid = QCheckBox("Solid cells")
            self.chk_solid.setChecked(True)
            self.cb_view = QComboBox()
            self.cb_view.addItems(["Section", "3-D"])
            self.cb_view.setToolTip("The x-y plane, or the whole domain of a 3-D mesh (drag: turn, right button: move, wheel: zoom, double click: all)")
            self.chk_gpu = QCheckBox("Draw on the card")
            self.chk_gpu.setToolTip("Draw the body of the 3-D view on the graphics card (off: on the processor)")
            self.view3d = DomainView()
            self.tri = None   # the body's triangles on a 3-D mesh
            self.info = QLabel("")
            self.info.setWordWrap(True)
            self.info.setObjectName("note")
            self.warn = QLabel("")
            self.warn.setStyleSheet(f"color: {COLORS['error']};")
            self.warn.setWordWrap(True)
            self.edit_nx, self.edit_ny = QLineEdit(), QLineEdit()
            for e in (self.edit_nx, self.edit_ny):
                e.setMinimumWidth(86)
                e.setMaximumWidth(120)
                e.editingFinished.connect(self._mesh_typed)
            self.btn_apply = QPushButton("Apply mesh")
            self.btn_apply.setToolTip("Set nx and ny of the base mesh in Setup")
            self.btn_half = QPushButton("\u00bd\u00d7")
            self.btn_half.setToolTip("Halve nx and ny (and nz in 3-D): a quarter of the cells in 2-D, an eighth in 3-D")
            self.btn_double = QPushButton("2\u00d7")
            self.btn_double.setToolTip("Double nx and ny (and nz in 3-D): four times the cells in 2-D, eight times in 3-D (the usual step of a grid study)")
            self.fields: dict[str, QLineEdit] = {}   # solver key -> edit: the domain and the body
            for key in ("Lx", "Ly", "Lz", "nz", "ibm_radius", "ibm_cx", "ibm_cy", "ibm_cz") + tuple(k for k, *_ in BODY_KEYS):
                self.fields[key] = e = QLineEdit()
                e.setMinimumWidth(86)
                e.setMaximumWidth(120)
                e.editingFinished.connect(lambda k=key: self._push({k: self.fields[k].text()}))
            self.amr_fields: dict[str, QLineEdit] = {}   # solver key -> edit: the adaptive mesh
            for key in ("amr_max_level", "amr_init_levels", "amr_criterion", "amr_refine_threshold", "amr_derefine_threshold",
                        "amr_diffusion", "amr_refine_every", "amr_force_box"):
                self.amr_fields[key] = e = QLineEdit()
                e.setMinimumWidth(86)
                e.setMaximumWidth(240 if key == "amr_force_box" else 120)
                e.editingFinished.connect(lambda k=key: self._push({k: self.amr_fields[k].text()}))
            self.chk_amr = QCheckBox("AMR")
            self.chk_amr.setToolTip("Adaptive mesh refinement (quadtree in 2-D, octree in 3-D): leaves are refined where a chosen variable jumps across a face")
            self.chk_amr.toggled.connect(lambda on: self._push({"use_amr": on}))
            self.amr_ind: dict[str, QCheckBox] = {}
            for key, text in (("density", "\u03c1"), ("velocity", "|u|"), ("pressure", "p")):
                self.amr_ind[key] = b = QCheckBox(text)
                b.setToolTip(f"Refine where the {key} varies across a face by more than the criterion")
                b.toggled.connect(lambda _on: self._push({"amr_indicator": self._indicator_text()}))
            amr_tips = {"amr_max_level": "Finest refinement level", "amr_init_levels": "Uniform levels at the start, before the indicator acts",
                        "amr_criterion": "Relative variation across a face that counts as 1 in the indicator",
                        "amr_refine_threshold": "Refine a leaf where the indicator reaches this value",
                        "amr_derefine_threshold": "Join four siblings when their parent's indicator is below this value (not above the refine threshold)",
                        "amr_diffusion": "Smoothing iterations of the refinement flags",
                        "amr_refine_every": "Remesh every N steps",
                        "amr_force_box": "x0 x1 y0 y1, in 3-D also z0 z1 (four values span every z): the leaves in this box stay at the finest level, "
                                         "for example round a body and its wake. Empty: none"}
            for key, tip in amr_tips.items():
                self.amr_fields[key].setToolTip(tip)
            self.domain_labels_amr: dict[str, QLabel] = {}
            for key, text in (("amr_max_level", "Maximum level"), ("amr_init_levels", "Initial levels"),
                              ("amr_criterion", "Variation criterion"), ("amr_refine_threshold", "Refine at"),
                              ("amr_derefine_threshold", "Join below"), ("amr_diffusion", "Smoothing passes"),
                              ("amr_refine_every", "Remesh every (steps)"), ("amr_force_box", "Always refined box")):
                self.domain_labels_amr[key] = QLabel(text)
            self.domain_labels_amr["indicator"] = QLabel("Refine on")
            self.chk_body = QCheckBox("Immersed body")
            self.cb_shape = QComboBox()
            self.cb_shape.setEditable(True)   # any "NACA dddd"; Airfoil and Surface read a file
            self.cb_shape.addItems(["Cylinder", "Sphere", "NACA 0012", "Airfoil", "Surface"])
            self.cb_shape.setMinimumWidth(150)
            self.cb_shape.setMaximumWidth(240)
            self.chk_body.toggled.connect(lambda on: self._push({"use_ibm": on}))
            self.cb_shape.activated.connect(lambda _: self._push({"ibm_shape": self.cb_shape.currentText()}))
            self.cb_shape.lineEdit().editingFinished.connect(lambda: self._push({"ibm_shape": self.cb_shape.currentText()}))
            self.edit_file = QLineEdit()
            self.edit_file.setToolTip("Airfoil: a coordinate file or any closed polygon, one x y per line; Surface: an STL file. "
                                      "A name without a folder is looked for beside the case")
            self.edit_file.editingFinished.connect(self._file_typed)
            self.btn_file = QPushButton("Browse\u2026")
            self.btn_file.setObjectName("secondaryButton")
            self.btn_file.clicked.connect(self._browse_file)
            self.file_row = QWidget()
            file_layout = QHBoxLayout(self.file_row)
            file_layout.setContentsMargins(0, 0, 0, 0)
            file_layout.addWidget(self.edit_file, 1)
            file_layout.addWidget(self.btn_file)
            self.label_file = QLabel("File")
            self.domain_labels: dict[str, QLabel] = {}
            domain_form = QFormLayout()
            for key, text in (("Lx", "Width Lx"), ("Ly", "Height Ly"), ("Lz", "Depth Lz")):
                self.domain_labels[key] = QLabel(text)
                domain_form.addRow(self.domain_labels[key], self.fields[key])
            body_form = QFormLayout()
            body_form.addRow("", self.chk_body)
            body_form.addRow("Shape", self.cb_shape)
            body_form.addRow(self.label_file, self.file_row)
            for key, text in (("ibm_radius", "Radius"), ("ibm_cx", "Center x"), ("ibm_cy", "Center y"), ("ibm_cz", "Center z")):
                self.domain_labels[key] = QLabel(text)
                body_form.addRow(self.domain_labels[key], self.fields[key])
            for key, text, tip, _three_d, _optional in BODY_KEYS:   # the airfoil's chord and angle; the motion (empty: the solver's default)
                self.domain_labels[key] = QLabel(text)
                for w in (self.domain_labels[key], self.fields[key]):
                    w.setToolTip(tip)
            for key, *_ in BODY_SHAPE_KEYS:
                body_form.addRow(self.domain_labels[key], self.fields[key])
            motion_form = QFormLayout()
            for key, *_ in BODY_MOTION_KEYS:
                motion_form.addRow(self.domain_labels[key], self.fields[key])
            self.bc_combos: dict[str, QComboBox] = {}
            bc_form = QFormLayout()
            for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
                cb = QComboBox()
                self.bc_combos[side] = cb
                lbl = QLabel(side[0] + " " + side[1:])
                cb._label = lbl
                cb.setToolTip("A 3-D body at rest may be cut by this side: a slip wall is its plane of symmetry (half a body gives the whole flow)"
                              + (", or a road the body stands on; a moving wall is a road that moves with the stream" if side[0] == "y" else "")
                              if side[0] != "x" else "")
                bc_form.addRow(lbl, cb)

            domain_group = QGroupBox("Domain")
            domain_group.setLayout(domain_form)
            mesh_group = QGroupBox("Base mesh")
            mesh_layout = QVBoxLayout(mesh_group)
            mesh_form = QFormLayout()
            mesh_form.addRow("Cells in x (nx)", self.edit_nx)
            mesh_form.addRow("Cells in y (ny)", self.edit_ny)
            self.fields["nz"].setToolTip("1: a 2-D run; 2 or more: a 3-D run")
            mesh_form.addRow("Cells in z (nz)", self.fields["nz"])
            mesh_layout.addLayout(mesh_form)
            self.btn_apply.setObjectName("primaryButton")
            mesh_actions = QHBoxLayout()
            mesh_actions.addWidget(self.btn_apply, 1)
            mesh_actions.addWidget(self.btn_half)
            mesh_actions.addWidget(self.btn_double)
            mesh_layout.addLayout(mesh_actions)

            body_group = QGroupBox("Immersed body")
            body_group.setLayout(body_form)
            self.motion_group = QGroupBox("Body motion")
            self.motion_group.setToolTip("Prescribed velocities, or a body driven by the flow (a mass and / or an inertia, springs, dampers)")
            self.motion_group.setLayout(motion_form)
            amr_group = QGroupBox("Adaptive mesh refinement")
            amr_layout = QVBoxLayout(amr_group)
            amr_layout.addWidget(self.chk_amr)
            indicator_row = QHBoxLayout()
            indicator_row.addWidget(self.domain_labels_amr["indicator"])
            for checkbox in self.amr_ind.values():
                indicator_row.addWidget(checkbox)
            indicator_row.addStretch(1)
            amr_layout.addLayout(indicator_row)
            amr_form = QFormLayout()
            for key in ("amr_max_level", "amr_init_levels", "amr_criterion", "amr_refine_threshold",
                        "amr_derefine_threshold", "amr_diffusion", "amr_refine_every", "amr_force_box"):
                amr_form.addRow(self.domain_labels_amr[key], self.amr_fields[key])
            amr_layout.addLayout(amr_form)
            bc_group = QGroupBox("Boundary conditions")
            bc_group.setLayout(bc_form)

            controls = QWidget()
            controls_layout = QVBoxLayout(controls)
            controls_layout.setContentsMargins(8, 8, 8, 8)
            controls_layout.setSpacing(12)
            for group in (domain_group, mesh_group, body_group, self.motion_group, amr_group, bc_group):
                controls_layout.addWidget(group)
            controls_layout.addStretch(1)
            controls_scroll = QScrollArea()
            controls_scroll.setWidgetResizable(True)
            controls_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            controls_scroll.setWidget(controls)
            width = controls.sizeHint().width() + controls_scroll.verticalScrollBar().sizeHint().width() + 8   # nothing cut at the side
            controls_scroll.setMinimumWidth(width)
            controls_scroll.setMaximumWidth(width + 80)

            preview = QWidget()
            preview_layout = QVBoxLayout(preview)
            preview_layout.setContentsMargins(4, 4, 4, 4)
            preview_layout.setSpacing(8)
            toolbar_row = QHBoxLayout()
            toolbar_row.addWidget(self.btn_refresh)
            toolbar_row.addWidget(self.cb_view)
            toolbar_row.addWidget(QLabel("Mesh level"))
            self.cb_level.setMinimumWidth(112)
            toolbar_row.addWidget(self.cb_level)
            toolbar_row.addWidget(self.chk_grid)
            toolbar_row.addWidget(self.chk_solid)
            toolbar_row.addWidget(self.chk_gpu)
            toolbar_row.addStretch(1)
            toolbar_row.addWidget(self.btn_zoom)
            preview_layout.addLayout(toolbar_row)
            preview_layout.addWidget(self.warn)
            section = QWidget()
            section_layout = QVBoxLayout(section)
            section_layout.setContentsMargins(0, 0, 0, 0)
            section_layout.addWidget(self.toolbar)
            section_layout.addWidget(self.canvas, 1)
            self.pages = QStackedWidget()
            self.pages.addWidget(section)
            self.pages.addWidget(self.view3d)
            preview_layout.addWidget(self.pages, 1)
            preview_layout.addWidget(self.info)

            splitter = QSplitter()
            splitter.setChildrenCollapsible(False)
            splitter.addWidget(controls_scroll)
            splitter.addWidget(preview)
            splitter.setStretchFactor(0, 0)
            splitter.setStretchFactor(1, 1)
            splitter.setSizes([340, 820])
            lay = QHBoxLayout(self)
            lay.setContentsMargins(12, 12, 12, 12)
            lay.setSpacing(12)
            lay.addWidget(splitter)
            self.p: dict | None = None
            self.body = None
            self._grid = None
            self._bc_texts: list = []
            self._busy = False
            self._last_case = None
            self._timer = QTimer(self)   # redraw the grid lines once a zoom or a resize has settled
            self._timer.setSingleShot(True)
            self._timer.setInterval(90)
            self._timer.timeout.connect(self._draw_grid)
            self.btn_refresh.clicked.connect(self.refresh)
            self.project = None
            self.projects = []
            self._project_slots = []
            self._touched = False   # the user has edited this geometry: it wins over the solver's when they are linked
            self.btn_zoom.clicked.connect(self._zoom_to_body)
            self.btn_apply.clicked.connect(lambda: self._set_mesh(self.edit_nx.text(), self.edit_ny.text()))
            self.btn_half.clicked.connect(lambda: self._scale_mesh(0.5))
            self.btn_double.clicked.connect(lambda: self._scale_mesh(2.0))
            self.edit_nx.returnPressed.connect(self.btn_apply.click)
            self.edit_ny.returnPressed.connect(self.btn_apply.click)
            for side, cb in self.bc_combos.items():
                cb.activated.connect(lambda _, s=side: self._set_bc(s))
            self.cb_level.currentIndexChanged.connect(lambda _: self._draw())
            self.chk_grid.toggled.connect(lambda _: self._draw())
            self.chk_solid.toggled.connect(lambda _: self._draw())
            self.cb_view.currentIndexChanged.connect(lambda _: self._draw())
            self.chk_gpu.toggled.connect(self._set_gpu)
            self.view3d.gpu_failed = self._gpu_failed
            self._grid_view = None
            self.canvas.mpl_connect("draw_event", self._view_changed)   # refresh cell-line density when the axes box changes
            self.canvas.mpl_connect("resize_event", lambda e: self._timer.start())
            self._drag = None
            self.canvas.mpl_connect("scroll_event", self._on_scroll)
            self.canvas.mpl_connect("button_press_event", self._on_press)
            self.canvas.mpl_connect("motion_notify_event", self._on_motion)
            self.canvas.mpl_connect("button_release_event", self._on_release)

        def _on_setup_changed(self, source=None) -> None:
            source = self.project if source is None else source
            if source is None or source not in self.projects or source.editor is None:
                self.refresh(reset_view=True)
                return
            p = self._from_solver(source.editor, source)
            if p is None:
                return
            self.p = p
            self._after_load(p, reset_view=True)
            self._apply_to_projects()

        def attach(self, new) -> None:
            """Bind to linked solver projects: adopt the first one if untouched, then share geometry edits across every link."""
            projects = list(new) if isinstance(new, (list, tuple)) else ([new] if new is not None else [])
            if projects == self.projects:
                return
            had_projects = bool(self.projects)
            for old, slot in self._project_slots:
                try:
                    old.setup_changed.disconnect(slot)
                except (TypeError, RuntimeError):
                    pass
            self.projects = projects
            self.project = projects[0] if projects else None
            self._project_slots = []
            for project in projects:
                slot = lambda p=project: self._on_setup_changed(p)
                project.setup_changed.connect(slot)   # a case change makes that solver's geometry the shared geometry
                self._project_slots.append((project, slot))
            if not projects:
                self.refresh(reset_view=True)
                return
            if not had_projects and not self._touched:
                self.refresh(reset_view=True)   # the first linked solver supplies the initial geometry
            self._apply_to_projects()           # new linked solvers inherit the shared geometry
            self.refresh(reset_view=True)

        def _apply_to_projects(self) -> None:
            if self.p is None:
                return
            values = {key: self.p[key] for key in _GEOMETRY_KEYS + tuple(k for k, *_ in BODY_KEYS) if key in self.p}
            for key in ("use_ibm", "use_amr"):
                if key in values:
                    values[key] = flag(self.p, key)
            for project in self.projects:
                if project.editor is not None:
                    try:
                        project.editor.apply_geometry(dict(values, **self._file_for(project)))
                    except ValueError:
                        pass

        def _file_for(self, project) -> dict:
            """The body's file for a linked solver. Another case than the one it belongs to gets the whole path: it looks beside its own."""
            name = str(self.p.get("ibm_file", "")).strip()
            if not name or project.editor.geometry_values().get("ibm_file", "") == name:
                return {}
            path = geometry.find_airfoil_file(name, fenice.ROOT)
            return {"ibm_file": str(path.resolve()) if path is not None else name}

        def _file_typed(self) -> None:
            if self.p is not None and self.edit_file.text().strip() != str(self.p.get("ibm_file", "")).strip():
                self._push({"ibm_file": self.edit_file.text().strip()})

        def _browse_file(self) -> None:
            kind = "STL files (*.stl)" if self.cb_shape.currentText().strip().lower() == "surface" else "Section files (*.dat *.txt *.csv)"
            path, _ = QFileDialog.getOpenFileName(self, "Body file", str(fenice.ROOT), kind + ";;All files (*)")
            if path:
                self._push({"ibm_file": path})

        def _indicator_text(self) -> str:
            return "+".join(k for k, b in self.amr_ind.items() if b.isChecked())

        def _choices(self) -> dict:
            ed = self.project.editor if self.project is not None else None
            return ed.bc_choices() if ed is not None else dict(SetupDialog._BC_LABELS)

        def _load_defaults(self) -> None:
            try:
                cases = available_cases()
                name = "Sod Shock Tube" if "Sod Shock Tube" in cases else cases[0]
                p = dict(case_defaults(name))
                p["test_case"] = name
            except Exception:   # noqa: BLE001 - the solver is not built: an empty domain is shown
                p = {"Lx": "1.0", "Ly": "1.0", "nx": "100", "ny": "100", "nz": "1", "Lz": "1.0"}
            self.p = p

        def showEvent(self, event):
            super().showEvent(event)
            self.refresh()   # the page shows what Setup holds when it comes up

        # ---- the parameters
        def refresh(self, reset_view: bool = True) -> None:
            ed = self.project.editor if self.project is not None else None
            if ed is None:   # not linked: the geometry of its own
                if self.p is None:
                    self._load_defaults()
                p = self.p
            else:
                p = self._from_solver(ed)
                if p is None:
                    return
                self.p = p
            self._after_load(p, reset_view)

        def save_state(self) -> dict:
            """Geometry inputs and the current plot view, excluding its live project bindings."""
            return {
                "parameters": dict(self.p or {}), "touched": self._touched,
                "level": self.cb_level.currentIndex(), "grid": self.chk_grid.isChecked(),
                "solid": self.chk_solid.isChecked(), "view": [list(self.ax.get_xlim()), list(self.ax.get_ylim())],
                "view_3d": self.cb_view.currentIndex() == 1, "camera": self.view3d.camera(), "gpu": self.chk_gpu.isChecked(),
            }

        def restore_state(self, state: dict) -> None:
            if not isinstance(state, dict) or not isinstance(state.get("parameters"), dict):
                return
            self.p = dict(state["parameters"])
            self._touched = bool(state.get("touched", False))
            self._after_load(self.p, reset_view=True)
            self.chk_grid.setChecked(bool(state.get("grid", self.chk_grid.isChecked())))
            self.chk_solid.setChecked(bool(state.get("solid", self.chk_solid.isChecked())))
            self.cb_level.setCurrentIndex(max(0, min(int(state.get("level", self.cb_level.currentIndex())), self.cb_level.count() - 1)))
            self.cb_view.setCurrentIndex(int(bool(state.get("view_3d", self.cb_view.currentIndex() == 1)) and self.cb_view.isEnabled()))
            if isinstance(state.get("camera"), list):
                try:
                    self.view3d.set_camera(state["camera"])
                except (TypeError, ValueError):
                    pass
            self.chk_gpu.setChecked(bool(state.get("gpu", False)))
            view = state.get("view")
            if isinstance(view, list) and len(view) == 2 and all(isinstance(pair, list) and len(pair) == 2 for pair in view):
                self.ax.set_xlim(*map(float, view[0]))
                self.ax.set_ylim(*map(float, view[1]))
                self._draw()

        def _from_solver(self, ed, project=None):
            project = self.project if project is None else project
            case = ed.combo_testcase.currentText()
            try:
                p = dict(case_defaults(case))   # what the case sets besides the geometry fields: chord, angle, file, AMR
            except Exception:   # noqa: BLE001 - the solver is not built or the case is unknown: the live values alone will do
                p = {}
            cur = project.current_params()
            if cur is not None:
                p.update({k: str(v) for k, v in cur.items()})
            p.update({k: str(v) for k, v in ed.geometry_values().items()})   # the geometry fields as they stand, valid or not
            p["test_case"] = case
            try:
                float(p["Lx"]), float(p["Ly"]), float(p["Lz"]), int(p["nx"]), int(p["ny"]), int(p["nz"])
            except (KeyError, ValueError):
                self.info.setText("A domain or mesh field is not a valid number: correct it above.")
                return None
            return p

        def _after_load(self, p: dict, reset_view: bool) -> None:
            try:
                self.body = geometry.body_from_params(p, fenice.ROOT)
            except (ValueError, OSError):
                self.body = None
            self.tri, self._body_error = None, ""
            solid_3d = int(p["nz"]) > 1
            if solid_3d:
                try:
                    self.tri = self._triangles(p)
                except (ValueError, OSError) as exc:
                    self._body_error = str(exc)
            levels = int(p.get("amr_max_level", "0")) if flag(p, "use_amr") else 0
            keep = self.cb_level.currentIndex()
            if (p.get("test_case"), levels) != self._last_case:   # a new case or level count: show the finest mesh, where the body is resolved most
                keep = levels
                if self._last_case is None or self._last_case[0] != p.get("test_case"):   # a 3-D case opens in 3-D
                    self._select_view(solid_3d)
                self._last_case = (p.get("test_case"), levels)
            self.cb_view.setEnabled(solid_3d)
            if not solid_3d:
                self._select_view(False)
            nx, ny, nz = int(p["nx"]), int(p["ny"]), int(p["nz"])
            self.cb_level.blockSignals(True)
            self.cb_level.clear()
            self.cb_level.addItems([f"{l}: {nx << l} x {ny << l}" + (f" x {nz << l}" if nz > 1 else "") for l in range(levels + 1)])
            self.cb_level.setCurrentIndex(min(max(keep, 0), levels))
            self.cb_level.blockSignals(False)
            self._fill_controls(p)
            self._draw(reset_view=reset_view)

        # ---- editing: the changes go to every linked Setup page, which keeps the values its run reads
        def _fill_controls(self, p: dict) -> None:
            choices = self._choices()
            by_name = {v: k for k, v in choices.items()}
            nz = int(p.get("nz", "1"))
            enabled = True
            self.btn_zoom.setEnabled(self.body is not None or self.tri is not None)
            for e, key in ((self.edit_nx, "nx"), (self.edit_ny, "ny")):
                e.setText(str(int(p[key])))
            for key, e in self.fields.items():
                if not e.hasFocus():
                    e.setText(str(p.get(key, "")))
            for key in ("Lz", "ibm_cz"):
                self.fields[key].setVisible(nz > 1 and (key == "Lz" or flag(p, "use_ibm")))
                self.domain_labels[key].setVisible(self.fields[key].isVisible())
            shape_keys = {k for k, *_ in BODY_SHAPE_KEYS}
            for key, _text, _tip, only_3d, _optional in BODY_KEYS:
                self.fields[key].setVisible(flag(p, "use_ibm") and (nz > 1 or not only_3d)
                                            and (key not in shape_keys or shape_key_shown(key, p.get("ibm_shape", ""))))
                self.domain_labels[key].setVisible(self.fields[key].isVisible())
            if not self.edit_file.hasFocus():
                self.edit_file.setText(str(p.get("ibm_file", "")))
            for w in (self.label_file, self.file_row):
                w.setVisible(flag(p, "use_ibm") and str(p.get("ibm_shape", "")).strip().lower() in ("airfoil", "surface"))
            self.motion_group.setVisible(flag(p, "use_ibm"))
            amr = flag(p, "use_amr")
            self.chk_amr.blockSignals(True)
            self.chk_amr.setChecked(amr)
            self.chk_amr.blockSignals(False)
            self.chk_amr.setEnabled(enabled)
            for key, e in self.amr_fields.items():
                if not e.hasFocus():
                    e.setText(str(p.get(key, "")))
                e.setEnabled(amr)
            tokens = [t.strip() for t in str(p.get("amr_indicator", "")).split("+")]
            for key, b in self.amr_ind.items():
                b.blockSignals(True)
                b.setChecked(key in tokens)
                b.blockSignals(False)
                b.setEnabled(amr)
            self.chk_body.blockSignals(True)
            self.chk_body.setChecked(flag(p, "use_ibm"))
            self.chk_body.blockSignals(False)
            self.cb_shape.blockSignals(True)
            self.cb_shape.setCurrentText(p.get("ibm_shape", ""))
            self.cb_shape.blockSignals(False)
            for key in ("ibm_radius", "ibm_cx", "ibm_cy") + tuple(k for k, *_ in BODY_KEYS):
                self.fields[key].setEnabled(flag(p, "use_ibm") and enabled)
            self.cb_shape.setEnabled(flag(p, "use_ibm") and enabled)
            for w in (self.fields["Lx"], self.fields["Ly"], self.fields["Lz"], self.fields["nz"], self.chk_body):
                w.setEnabled(enabled)
            for w in (self.edit_nx, self.edit_ny, self.btn_apply, self.btn_half, self.btn_double):
                w.setEnabled(enabled)
            for side, cb in self.bc_combos.items():
                shown = side in ("xmin", "xmax", "ymin", "ymax") or nz > 1
                cb.setVisible(shown)
                cb._label.setVisible(shown)
                cb.blockSignals(True)
                cb.clear()
                cb.addItems(list(choices))
                cb.setEnabled(enabled)
                i = cb.findText(by_name.get(p.get(f"bc_{side}", ""), ""))
                cb.setCurrentIndex(max(i, 0) if choices else -1)
                cb.blockSignals(False)
            self._show_warnings()

        def _push(self, values: dict) -> None:
            self._touched = True
            try:
                if self.projects:
                    for project in self.projects:
                        if project.editor is not None:
                            project.editor.apply_geometry(values)
                else:
                    if self.p is None:   # never shown yet: its own geometry starts from the defaults
                        self._load_defaults()
                    new = {k: ("true" if v is True else "false" if v is False else str(v)) for k, v in values.items()}
                    for key in ("Lx", "Ly", "Lz", "ibm_radius", "ibm_cx", "ibm_cy", "ibm_cz"):
                        if key in new:
                            float(new[key])
                    for key, *_ in BODY_KEYS:   # empty: the solver's default
                        if new.get(key, "").strip():
                            float(new[key])
                    for key in ("nx", "ny", "nz", "amr_max_level", "amr_init_levels", "amr_diffusion", "amr_refine_every"):
                        if key in new:
                            new[key] = str(int(new[key]))
                    for key in ("amr_criterion", "amr_refine_threshold", "amr_derefine_threshold"):
                        if key in new:
                            float(new[key])
                    if "amr_force_box" in new:
                        force_box(new["amr_force_box"], int(self.p.get("nz", "1")) > 1)
                    self.p.update(new)
            except ValueError:
                self.warn.setText("A value cannot be read.")
                return
            self.refresh(reset_view=False)

        def _set_mesh(self, nx_text: str, ny_text: str, nz: int | None = None) -> None:
            try:
                nx, ny = int(nx_text), int(ny_text)
            except ValueError:
                self.warn.setText("nx and ny must be whole numbers.")
                return
            if nx < 1 or ny < 1:
                self.warn.setText("nx and ny must be at least 1.")
                return
            self._push({"nx": nx, "ny": ny} | ({} if nz is None else {"nz": nz}))

        def _mesh_typed(self) -> None:
            """nx or ny typed and left without the button: a run must not go on with the old mesh."""
            typed = (self.edit_nx.text().strip(), self.edit_ny.text().strip())
            if self.p is not None and typed != (str(self.p["nx"]), str(self.p["ny"])):
                self._set_mesh(*typed)

        def _scale_mesh(self, factor: float) -> None:
            if self.p is None:
                return
            nx, ny = int(self.p["nx"]), int(self.p["ny"])
            nz = int(self.p.get("nz", "1"))   # one layer is a 2-D run: it stays one, and a 3-D run keeps at least two
            self._set_mesh(str(max(1, round(nx * factor))), str(max(1, round(ny * factor))), max(2, round(nz * factor)) if nz > 1 else None)

        def _set_bc(self, side: str) -> None:
            name = self._choices()[self.bc_combos[side].currentText()]
            values = {f"bc_{side}": name}
            if name == "periodic":   # periodic is a pair: the opposite side follows
                values["bc_" + OPPOSITE[side]] = name
            self._push(values)

        # ---- drawing
        def _triangles(self, p: dict):
            """The body's triangles; the same object while its parameters stay, so that a mesh edit does not send them again."""
            keys = ("use_ibm", "ibm_shape", "ibm_file", "ibm_radius", "ibm_cx", "ibm_cy", "ibm_cz", "ibm_chord", "ibm_aoa", "ibm_scale", "Lz")
            key = tuple(str(p.get(k, "")) for k in keys)
            tri = geometry.body_triangles({k: v for k, v in p.items() if str(v).strip()}, fenice.ROOT)
            held = getattr(self, "_held", None)
            if held is not None and held[0] == key and tri is not None and held[1].shape == tri.shape and np.array_equal(held[1], tri):
                return held[1]
            self._held = (key, tri) if tri is not None else None
            return tri

        def _select_view(self, on: bool) -> None:
            self.cb_view.blockSignals(True)
            self.cb_view.setCurrentIndex(int(on))
            self.cb_view.blockSignals(False)

        def _set_gpu(self, on: bool) -> None:
            try:
                name = self.view3d.set_gpu(on)
                self.chk_gpu.setToolTip(f"Drawn on {name}" if on else "Draw the body of the 3-D view on the graphics card (off: on the processor)")
            except Exception as exc:   # noqa: BLE001 - whatever a driver raises, the processor draws
                self.view3d.set_gpu(False)
                self._gpu_failed(str(exc))

        def _gpu_failed(self, text: str) -> None:
            self.chk_gpu.blockSignals(True)
            self.chk_gpu.setChecked(False)
            self.chk_gpu.blockSignals(False)
            self.chk_gpu.setEnabled(False)
            self.chk_gpu.setToolTip(f"No graphics card to draw with ({text}): the processor draws")

        def _show_warnings(self) -> None:
            """What the solver would refuse, by the geometry here and the physics as it now stands in the linked solvers."""
            p = self.p
            nz = int(p.get("nz", "1"))
            tokens = [t.strip() for t in str(p.get("amr_indicator", "")).split("+")]
            pairs = [("xmin", "xmax"), ("ymin", "ymax")] + ([("zmin", "zmax")] if nz > 1 else [])
            bad = [f"{a} / {b}" for a, b in pairs if (str(p.get(f"bc_{a}")) == "periodic") != (str(p.get(f"bc_{b}")) == "periodic")]
            msgs = ["Periodic must be set on both sides of a pair (" + ", ".join(bad) + "): the solver will refuse the run until it is."] if bad else []
            if flag(p, "use_amr"):
                if not any(t in self.amr_ind for t in tokens):
                    msgs.append("Tick at least one AMR indicator variable.")
                try:
                    force_box(p.get("amr_force_box", ""), nz > 1)
                except ValueError as exc:
                    msgs.append(f"The always refined box must be {exc}.")
                try:
                    if float(p["amr_derefine_threshold"]) > float(p["amr_refine_threshold"]):
                        msgs.append("The join threshold must not exceed the refine threshold.")
                except (KeyError, ValueError):
                    pass
            if self.tri is not None and self.body is None:   # (an extruded body meets the z sides, a surface must stay inside)
                flows = [self._from_solver(project.editor, project) for project in self.projects if project.editor is not None and project.current_params()]
                shared = {key: p[key] for key in _GEOMETRY_KEYS + tuple(k for k, *_ in BODY_KEYS) if key in p}
                crossed = {side for flow in flows or [p] if flow for side in geometry.open_sides_crossed({**flow, **shared}, self.tri)}
                if crossed:
                    msgs.append(f"The body's surface reaches the side {', '.join(sorted(crossed))}: the solver will refuse the run. A body at rest may be cut by one y and one z "
                                "side of type slip wall, its planes of symmetry; along y also by a moving wall, a road (viscous, v_in = 0, without the SST model).")
            self.warn.setText("  ".join(msgs))

        def event(self, e):
            if e.type() == QEvent.Type.WindowActivate and self.p is not None and not self.warn.isHidden():
                self._show_warnings()   # the physics may have been changed in a solver's window meanwhile
            return super().event(e)

        def _force_box(self) -> list | None:
            """The box that stays at the finest level, None if there is none (or it cannot be read)."""
            try:
                return force_box(self.p.get("amr_force_box", ""), int(self.p.get("nz", "1")) > 1) if flag(self.p, "use_amr") else None
            except ValueError:
                return None

        def _draw_3d(self) -> None:
            p, level = self.p, max(self.cb_level.currentIndex(), 0)
            size = [float(p[k]) for k in ("Lx", "Ly", "Lz")]
            box = None
            if held := self._force_box():
                box = held + [0.0, size[2]] if len(held) == 4 else held
            shape = str(p.get("ibm_shape", "")).strip().lower()
            self.view3d.set_scene(size, [int(p[k]) << level for k in ("nx", "ny", "nz")], {s: p.get(f"bc_{s}", "") for s in OPPOSITE}, self.tri,
                                  self.body.outline if self.body is not None and shape != "sphere" else None, box, self.chk_grid.isChecked())
            self._describe(level, "")

        def _draw(self, reset_view: bool = False) -> None:
            p = self.p
            if p is None:
                return
            in_3d = self.cb_view.currentIndex() == 1
            self.pages.setCurrentIndex(int(in_3d))
            self.chk_solid.setVisible(not in_3d)
            self.chk_gpu.setVisible(in_3d)
            if in_3d:
                self._draw_3d()
                return
            ax = self.ax
            Lx, Ly, nx, ny = float(p["Lx"]), float(p["Ly"]), int(p["nx"]), int(p["ny"])
            level = max(self.cb_level.currentIndex(), 0)
            view = None if reset_view else (ax.get_xlim(), ax.get_ylim())
            solid = "-"
            self._busy = True
            try:
                ax.clear()
                self._grid = None
                self._bc_texts = []
                ax.set_aspect("equal", adjustable="box")   # preserve the exact simulation-domain limits
                ax.fill([0, Lx, Lx, 0], [0, 0, Ly, Ly], facecolor=COLORS["bg_surface"], edgecolor=COLORS["ink"], lw=1.2, zorder=0)
                if self.body is not None:
                    if (nx << level) * (ny << level) <= _MAX_CELLS:
                        window, (i0, i1, j0, j1) = geometry.solid_window(self.body, Lx, Ly, nx << level, ny << level)
                        solid = f"{int(window.sum()):,}"
                        if self.chk_solid.isChecked() and window.size:
                            dx, dy = Lx / (nx << level), Ly / (ny << level)
                            ax.imshow(np.ma.masked_where(~window, window), origin="lower", extent=(i0 * dx, i1 * dx, j0 * dy, j1 * dy),
                                      cmap="Greys", vmin=0, vmax=1.6, interpolation="nearest", zorder=1, aspect="equal")
                    else:
                        solid = "too many cells to count at this level"
                    o = np.vstack([self.body.outline, self.body.outline[:1]])
                    ax.plot(o[:, 0], o[:, 1], color=COLORS["route_geometry"], lw=1.6, zorder=3)
                if box := self._force_box():
                    ax.plot([box[0], box[1], box[1], box[0], box[0]], [box[2], box[2], box[3], box[3], box[2]], "--", color=COLORS["primary"], lw=1.2, zorder=3)
                if view is None:
                    ax.set_xlim(0.0, Lx)
                    ax.set_ylim(0.0, Ly)
                else:
                    ax.set_xlim(*view[0])
                    ax.set_ylim(*view[1])
                ax.set_autoscale_on(False)
            finally:
                self._busy = False
            self._describe(level, solid)
            self._draw_grid()
            self.toolbar.update()
            self.toolbar.push_current()   # the toolbar's Home returns to this view

        def _draw_grid(self) -> None:
            if self._busy or self.p is None:
                return
            p, ax = self.p, self.ax
            self._grid_view = self._view_key()
            if self._grid is not None:
                self._grid.remove()
                self._grid = None
            self._draw_bc()
            if self.chk_grid.isChecked():
                Lx, Ly = float(p["Lx"]), float(p["Ly"])
                level = max(self.cb_level.currentIndex(), 0)
                dx, dy = Lx / (int(p["nx"]) << level), Ly / (int(p["ny"]) << level)
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                xa, xb, ya, yb = max(x0, 0.0), min(x1, Lx), max(y0, 0.0), min(y1, Ly)
                pixels_per_unit = ax.bbox.width / max(x1 - x0, 1e-300)
                if xb > xa and yb > ya and dx * pixels_per_unit >= 4.0:   # only when a cell is a few pixels wide
                    xs = np.arange(int(np.ceil(xa / dx)), int(np.floor(xb / dx)) + 1) * dx
                    ys = np.arange(int(np.ceil(ya / dy)), int(np.floor(yb / dy)) + 1) * dy
                    segs = [((x, ya), (x, yb)) for x in xs] + [((xa, y), (xb, y)) for y in ys]
                    self._grid = ax.add_collection(LineCollection(segs, colors=COLORS["border_strong"], linewidths=0.4, zorder=2))
            self.canvas.draw_idle()

        def _draw_bc(self) -> None:
            """The boundary condition of each side, written beside the domain edge while that edge is in view."""
            for t in self._bc_texts:
                t.remove()
            self._bc_texts = []
            p, ax = self.p, self.ax
            Lx, Ly = float(p["Lx"]), float(p["Ly"])
            (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
            # inside the edge, a few points off it: outside, the numbers of the axes are in the way
            for side, (x, y, rot, ha, va, off) in {"xmin": (0.0, Ly / 2, 90, "left", "center", (5, 0)),
                                                   "xmax": (Lx, Ly / 2, 90, "right", "center", (-5, 0)),
                                                   "ymin": (Lx / 2, 0.0, 0, "center", "bottom", (0, 5)),
                                                   "ymax": (Lx / 2, Ly, 0, "center", "top", (0, -5))}.items():
                if xa <= x <= xb and ya <= y <= yb:
                    self._bc_texts.append(ax.annotate(p.get(f"bc_{side}", ""), (x, y), xytext=off, textcoords="offset points", rotation=rot,
                                                      ha=ha, va=va, fontsize=9, color=COLORS["ink_soft"], zorder=4,
                                                      bbox={"boxstyle": "round,pad=0.2", "fc": COLORS["bg_surface"], "ec": "none", "alpha": 0.85}))

        # ---- the view: wheel zooms about the pointer, a drag pans (when the toolbar has no tool on), a double click shows the domain
        def _on_scroll(self, event) -> None:
            if event.inaxes is not self.ax or event.xdata is None:
                return
            k = 1 / 1.3 if event.step > 0 else 1.3
            (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
            self.ax.set_xlim(event.xdata - (event.xdata - x0) * k, event.xdata + (x1 - event.xdata) * k)
            self.ax.set_ylim(event.ydata - (event.ydata - y0) * k, event.ydata + (y1 - event.ydata) * k)
            self.canvas.draw_idle()

        def _on_press(self, event) -> None:
            if event.inaxes is not self.ax or self.toolbar.mode:
                return
            if event.dblclick:
                self._show_domain()
            elif event.button == 1:
                self._drag = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim())

        def _on_motion(self, event) -> None:
            if self._drag is None or event.x is None:
                return
            x, y, (x0, x1), (y0, y1) = self._drag
            bb = self.ax.bbox
            dx = (event.x - x) * (x1 - x0) / bb.width
            dy = (event.y - y) * (y1 - y0) / bb.height
            self.ax.set_xlim(x0 - dx, x1 - dx)
            self.ax.set_ylim(y0 - dy, y1 - dy)
            self.canvas.draw_idle()

        def _on_release(self, event) -> None:
            self._drag = None

        def _show_domain(self) -> None:
            if self.p is None:
                return
            Lx, Ly = float(self.p["Lx"]), float(self.p["Ly"])
            self.ax.set_xlim(0.0, Lx)
            self.ax.set_ylim(0.0, Ly)
            self.canvas.draw_idle()

        def _view_changed(self, event=None) -> None:
            if not self._busy and self._grid_view != self._view_key():
                self._timer.start()

        def _view_key(self):
            return (self.ax.get_xlim(), self.ax.get_ylim(), self.ax.bbox.bounds)

        def _zoom_to_body(self) -> None:
            if self.cb_view.currentIndex() == 1:
                self.view3d.show_body()
                return
            if self.body is None:
                return
            xs, ys = self.body.outline[:, 0], self.body.outline[:, 1]
            m = 0.25 * max(xs.max() - xs.min(), ys.max() - ys.min(), 1e-9)
            self.ax.set_xlim(xs.min() - m, xs.max() + m)
            self.ax.set_ylim(ys.min() - m, ys.max() + m)
            self.canvas.draw_idle()

        def _describe(self, level: int, solid: str) -> None:
            p = self.p
            Lx, Ly, nx, ny = float(p["Lx"]), float(p["Ly"]), int(p["nx"]), int(p["ny"])
            nz = int(p.get("nz", "1"))
            dx, dy = Lx / nx, Ly / ny
            lines = [f"Domain {Lx:g} x {Ly:g}" + (f" x {float(p['Lz']):g}" if nz > 1 else "") + f", base mesh {nx} x {ny}"
                     + (f" x {nz}" if nz > 1 else "") + f", cells {dx:.5g} x {dy:.5g}."]
            if nz > 1 and self.cb_view.currentIndex() == 0:
                lines.append("3-D: the picture is the x-y plane (an airfoil or cylinder is extruded along z; a sphere is cut through its centre).")
            fine = dx / (1 << level)
            if self.body is None and self.tri is not None:
                points = self.tri.reshape(-1, 3)
                size = np.ptp(points, axis=0)
                lines.append(f"Body: {len(self.tri):,} triangles, {size[0]:.4g} x {size[1]:.4g} x {size[2]:.4g}, volume {geometry.mesh_volume(self.tri):.4g}; "
                             f"at mesh level {level} (cells {fine:.5g}) {size.max() / fine:.1f} cells along it, {size.min() / fine:.1f} across.")
            elif self.body is None:
                lines.append(f"The body cannot be drawn: {self._body_error or 'check its shape and file'}." if flag(p, "use_ibm") else "No immersed body.")
            else:
                size = 2.0 * self.body.radius if self.body.kind == "circle" else self.body.chord
                lines.append(f"Body: {self.body.description}.")
                lines.append(f"At mesh level {level} (cells {fine:.5g}): {size / fine:.1f} cells across the "
                             f"{'diameter' if self.body.kind == 'circle' else 'chord'}" + (f", {solid} solid cells (cell centre inside the body)." if solid else "."))
            if flag(p, "use_amr"):
                L = int(p.get("amr_max_level", "0"))
                tail = (f"; the leaves that touch the body and the band the wall reads stay at level {L}."
                        if self.body is not None else ".")
                lines.append(f"AMR: {L} levels above the base mesh, finest cell {dx / (1 << L):.5g}{tail}")
            self.info.setText("   ".join(lines))

    return GeometryPanel()


_GEOMETRY_KEYS = ("Lx", "Ly", "Lz", "nx", "ny", "nz", "use_ibm", "ibm_shape", "ibm_radius", "ibm_cx", "ibm_cy", "ibm_cz",
                  "bc_xmin", "bc_xmax", "bc_ymin", "bc_ymax", "bc_zmin", "bc_zmax", "use_amr", "amr_indicator", "amr_max_level",
                  "amr_init_levels", "amr_criterion", "amr_refine_threshold", "amr_derefine_threshold", "amr_diffusion", "amr_refine_every", "amr_force_box")

MODULE = ModuleSpec("geometry", "Geometry", _make, order=10, standalone=True, requires=("PyQt6", "matplotlib", "numpy"),
                    outputs=(Port("geometry", "geometry", multi=True, label="geometry"),),
                    summary="Domain, body, mesh and sides",
                    description="The domain, the immersed body, the Cartesian mesh and the solid cells it makes, as set up.")
