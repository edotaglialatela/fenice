"""Simulation setup dialog (PyQt6).

Collects every simulation parameter in four tabs and validates them; the result
(:attr:`SetupDialog.sim_params`) is written as a config file for the C++ solver
by :mod:`gui.run`.

* **Configuration** - mesh, thermodynamics, BCs, sources, numerical schemes, output, processor or graphics card, MPI.
* **Immersed Boundaries** - IBM cylinder / sphere geometry.
* **Solution Mapping** - hot start from a checkpoint ``.npz`` (grid metadata is
  read from the file; legacy files without it ask for the source Nx / Ny).
* **AMR** - adaptive mesh refinement (leaf cells, refined where a variable varies sharply across a face).

The test-case list and each case's defaults come from the solver itself
(:func:`gui.solver.case_defaults`).
"""
import os
import threading

import numpy as np
from fenice import air
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame,
                             QInputDialog,
                             QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea,
                             QSpinBox, QStackedWidget, QTabWidget, QVBoxLayout, QWidget)

from gui.names import RENAMED_CASES, NamedCombo
from gui.solver import (OPTIONAL_KEYS, BODY_KEYS, BODY_MOTION_KEYS, BODY_SHAPE_KEYS, ROOT_DIR, SOURCE_KEYS, TABLE_KEYS, available_cases,
                        available_templates, baseline_defaults, case_defaults, check_run, force_box, save_case, shape_key_shown, solver_exe)
from gui.theme import COLORS, brand_icon, mark_invalid

_BOOL_KEYS = {"use_viscous", "use_les", "use_channel_wall_model", "use_bodyforce", "resume", "use_mpi", "use_ibm", "use_hot_start", "use_amr"}


def _gui_values(params):
    """Solver config strings -> values the dialog setters expect (bools, BC labels)."""
    labels = {v: k for k, v in SetupDialog._BC_LABELS.items()}
    out = {}
    for key, value in params.items():
        if key in _BOOL_KEYS:
            out[key] = str(value).strip().lower() in ("1", "true", "yes", "on")   # a saved state holds real bools
        elif key.startswith("bc_"):
            out[key] = labels.get(value, value)
        else:
            out[key] = value
    return out


def _number_or_expression(text):
    """A number, or the text itself when it is an expression of the other parameters (``0.3*sqrt(gamma*p_out/rho_in)``)."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        if text:
            return text
        raise


def show_field(widget, editor) -> None:
    """Bring a field of an editor to the front: its tabs, its place in the scroll area, the keyboard focus."""
    up = widget.parentWidget()
    while up is not None and up is not editor:
        tabs = up.parentWidget().parentWidget() if isinstance(up.parentWidget(), QStackedWidget) else None
        if isinstance(tabs, QTabWidget):
            tabs.setCurrentWidget(up)
        if isinstance(up, QScrollArea):
            QTimer.singleShot(0, lambda area=up: area.ensureWidgetVisible(widget, 0, 60))
        up = up.parentWidget()
    widget.setFocus()


class IndicatorBox(QWidget):
    """The variables of the AMR indicator as check boxes; text() / setText() use the solver's string ('density+velocity', in this order)."""
    VARIABLES = (("density", "Density"), ("velocity", "Velocity (speed)"), ("pressure", "Pressure"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.boxes = {key: QCheckBox(label) for key, label in self.VARIABLES}
        self.warning = QLabel("")
        self.warning.setStyleSheet(f"color: {COLORS['error']};")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for b in self.boxes.values():
            lay.addWidget(b)
        lay.addWidget(self.warning)
        self.warning.hide()
        self._unknown: list[str] = []

    def setText(self, text: str) -> None:
        tokens = [t.strip() for t in str(text).split("+") if t.strip()]
        self._unknown = [t for t in tokens if t not in self.boxes]
        for key, b in self.boxes.items():
            b.setChecked(key in tokens)
        self.warning.setText(f"The case names an unknown variable: {', '.join(self._unknown)}" if self._unknown else "")
        self.warning.setVisible(bool(self._unknown))

    def text(self) -> str:
        """The string for the solver; an unknown variable of the case is kept, so that the solver rejects it, not the dialog."""
        return "+".join([k for k, b in self.boxes.items() if b.isChecked()] + self._unknown)


class AirDialog(QDialog):
    """Asks for a flow of air in everyday units; `flow` holds the answer of `fenice.air.flow` (None while the fields cannot be read)."""
    SPEEDS = {"m/s": 1.0, "km/h": 1.0 / 3.6, "Mach": None}

    def __init__(self, length: float = 0.0, cell: float = 0.0, parent=None, notes=()):
        super().__init__(parent)
        self.setWindowTitle("Air in SI units")
        self.flow, self._cell, self._notes = None, cell, list(notes)
        self.input_altitude = QLineEdit("0")
        self.input_celsius, self.input_pressure = QLineEdit(), QLineEdit()
        self.input_speed, self.combo_speed = QLineEdit("50"), QComboBox()
        self.combo_speed.addItems(self.SPEEDS)
        self.input_length = QLineEdit(f"{length:.6g}" if length > 0 else "1")
        self.keep_time = QCheckBox("Scale the times and the body's speeds with the flow")
        self.keep_time.setChecked(True)
        self.keep_time.setToolTip("The run then covers as many body lengths of flow as before, and a moving body keeps its speed relative to the "
                                  "flow (end time, snapshot time, largest time step, body velocities and rotation)")
        speed = QHBoxLayout()
        speed.addWidget(self.input_speed); speed.addWidget(self.combo_speed)
        form = QFormLayout()
        form.addRow("Altitude [m]:", self.input_altitude)
        form.addRow("Temperature [°C]:", self.input_celsius)
        form.addRow("Pressure [Pa]:", self.input_pressure)
        form.addRow("Speed:", speed)
        form.addRow("Body length [m]:", self.input_length)
        self.input_length.setReadOnly(length > 0)
        self.input_length.setToolTip("The diameter or chord of the immersed body, from the form" if length > 0 else
                                     "The length the Reynolds number is made with; the run does not use it")
        self.label_flow, self.label_remarks = QLabel(), QLabel()
        for label in (self.label_flow, self.label_remarks):
            label.setWordWrap(True)
            label.setMinimumWidth(380)
        self.label_remarks.setStyleSheet(f"color: {COLORS['error']};")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Fill in the form")
        self.buttons.accepted.connect(self.accept); self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        for w in (self.keep_time, self.label_flow, self.label_remarks, self.buttons):
            lay.addWidget(w)
        self.input_altitude.textChanged.connect(self._from_altitude)
        for field in (self.input_celsius, self.input_pressure, self.input_speed, self.input_length):
            field.textChanged.connect(self._update)
        self.combo_speed.currentTextChanged.connect(self._update)
        self._from_altitude()

    def _from_altitude(self, *_):
        """The temperature and pressure of the standard atmosphere; both can be changed afterwards."""
        try:
            kelvin, pressure = air.standard_atmosphere(float(self.input_altitude.text()))
        except ValueError:
            kelvin = pressure = None
        mark_invalid(self.input_altitude, kelvin is None)
        if kelvin is not None:
            self.input_celsius.setText(f"{kelvin - 273.15:.6g}")
            self.input_pressure.setText(f"{pressure:.7g}")

    def _update(self, *_):
        try:
            speed, unit = float(self.input_speed.text()), self.SPEEDS[self.combo_speed.currentText()]
            length = float(self.input_length.text())
            self.flow = f = air.flow(**({"mach": speed} if unit is None else {"speed": speed * unit}), length=length,
                                     temperature=float(self.input_celsius.text()) + 273.15, pressure=float(self.input_pressure.text()))
        except ValueError as problem:
            self.flow = None
            text = str(problem)
            self.label_flow.setText("Every field needs a number." if text.startswith("could not convert") else text[0].upper() + text[1:] + ".")
            self.label_remarks.setText("")
        else:
            self.label_flow.setText(f"Mach {f['mach']:.3g}, Reynolds {f['reynolds']:.3g}\nDensity {f['density']:.4g} kg/m³, viscosity "
                                    f"{f['viscosity']:.4g} Pa s\nOne body length of flow takes {f['time']:.3g} s")
            self.label_remarks.setText("\n".join(air.remarks(f, length, self._cell) + self._notes))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(self.flow is not None)


class SetupDialog(QDialog):
    _card_answer = pyqtSignal(int, str)   # question number, what the solver says of a run on the graphics card ("": it can take it)
    file_mesh_changed = pyqtSignal()   # a file mesh was linked, changed or unlinked (set_file_mesh)

    """PyQt6 dialog for configuring a simulation run.

    Presents a three-tab form:

    * **Configuration** — mesh dimensions, thermodynamics (ideal/stiffened gas),
      diffusive physics (Navier-Stokes), body forces, boundary conditions,
      numerical schemes (MUSCL, Riemann solver, time integration), output
      settings, and MPI parallelism.
    * **Immersed Boundaries** — enable/configure the IBM cylinder or sphere.
    * **Solution Mapping** — enable hot-start from a coarse ``.npz`` checkpoint;
      auto-detects source grid dimensions from file metadata or falls back to
      manual Nx/Ny entry for legacy files.

    On acceptance, :attr:`sim_params` is populated with validated, typed values
    ready to pass to :meth:`Run._setup_from_params`.

    Attributes
    ----------
    sim_params : dict
        Populated by :meth:`validate_and_accept`; empty until the dialog is
        accepted.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fenice — Run setup")
        self.setWindowIcon(brand_icon())
        self.resize(1120, 820)
        self.setMinimumWidth(960)
        self.setMinimumHeight(660)

        master_layout = QHBoxLayout(self)
        master_layout.setContentsMargins(16, 16, 16, 14)
        master_layout.setSpacing(14)

        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.TabPosition.West)
        self.tabs.setDocumentMode(True)
        self.config_tab   = QWidget()
        self.ibm_tab      = QWidget()
        self.hotstart_tab = QWidget()
        self.amr_tab      = QWidget()
        self.tabs.addTab(self.config_tab,   "Configuration")
        self.tabs.addTab(self.ibm_tab,      "Immersed body")
        self.tabs.addTab(self.hotstart_tab, "Hot start")
        self.tabs.addTab(self.amr_tab,      "Adaptive mesh")

        self._setup_config_tab()
        self._setup_ibm_tab()
        self._setup_solution_mapping_tab()
        self._setup_amr_tab()

        main_right_layout = QVBoxLayout()
        main_right_layout.setSpacing(12)
        main_right_layout.addWidget(self._build_header())
        main_right_layout.addWidget(self.tabs, stretch=1)
        self.label_changes = QLabel("")   # what differs from the case, with a way back
        self.label_changes.setObjectName("note")
        self.label_changes.setWordWrap(True)
        self.btn_reset = QPushButton("Back to the case")
        self.btn_reset.setObjectName("secondaryButton")
        self.btn_reset.setToolTip("Give every marked setting the value of the selected case")
        self.btn_reset.clicked.connect(self.reset_changes)
        changes_row = QHBoxLayout()
        changes_row.addWidget(self.label_changes, 1)
        changes_row.addWidget(self.btn_reset)
        main_right_layout.addLayout(changes_row)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok_btn.setText("Run simulation")
        ok_btn.setObjectName("actionButton")
        cancel_btn = self.buttons.button(QDialogButtonBox.StandardButton.Cancel)
        cancel_btn.setObjectName("secondaryButton")
        save_case_btn = self.buttons.addButton("Save case…", QDialogButtonBox.ButtonRole.ActionRole)
        save_case_btn.setObjectName("secondaryButton")
        save_case_btn.setToolTip("Save this configuration as a new test case under cases/")
        save_case_btn.clicked.connect(self._save_as_case)
        check_btn = self.buttons.addButton("Check case", QDialogButtonBox.ButtonRole.ActionRole)
        check_btn.setObjectName("secondaryButton")
        check_btn.setToolTip("List what is probably wrong with this configuration (an inlet at rest, a body across the edge, ...)")
        check_btn.clicked.connect(lambda: self._check_case(report_ok=True))
        self.buttons.accepted.connect(self.validate_and_accept)
        self.buttons.rejected.connect(self.reject)
        main_right_layout.addWidget(self.buttons)

        master_layout.addLayout(main_right_layout, stretch=1)

        self.sim_params = {}
        self._accepted_findings: list = []
        self._case_values: dict = {}   # attribute name -> value of the selected case (changes())
        self._case_follows_recon = False
        self._review_timer = QTimer(self)   # marks invalid and changed fields once the signals of an edit are through
        self._review_timer.setSingleShot(True)
        self._review_timer.setInterval(0)
        self._review_timer.timeout.connect(self._review)
        self.file_mesh: dict | None = None   # an unstructured mesh in place of the Cartesian one (set_file_mesh)
        self._case_has_blend = True   # the loaded case leaves the shock-face dissipation on
        self._mesh_saved: list = []   # (restore function) of each setting a file mesh changed or greyed

        # Connect signals after all widgets have been created
        self.bc_xmin.currentTextChanged.connect(self._update_bc_inputs)
        self.bc_xmax.currentTextChanged.connect(self._update_bc_inputs)
        self.bc_ymin.currentTextChanged.connect(self._update_bc_inputs)
        self.bc_ymax.currentTextChanged.connect(self._update_bc_inputs)
        self.bc_zmin.currentTextChanged.connect(self._update_bc_inputs)
        self.bc_zmax.currentTextChanged.connect(self._update_bc_inputs)
        self.input_nz.textChanged.connect(self._update_dim_inputs)
        self.input_nz.textChanged.connect(self._update_hot_start_target_info)
        
        self.check_viscous.toggled.connect(self._toggle_viscous_inputs)
        self.check_bodyforce.toggled.connect(self._toggle_bodyforce_inputs)
        self.check_mpi.toggled.connect(self._toggle_mpi_inputs)
        self.combo_device.currentTextChanged.connect(self._update_device_inputs)
        self.check_source.toggled.connect(self._update_source_inputs)
        self.check_tables.toggled.connect(self._update_bc_inputs)
        self._card_timer = QTimer(self)   # asks the solver whether the card can take the run, once the edits have settled
        self._card_timer.setSingleShot(True)
        self._card_timer.setInterval(500)
        self._card_timer.timeout.connect(self._ask_card)
        self._card_asked = 0
        self._card_answer.connect(self._show_card_answer)
        self.check_ibm.toggled.connect(self._toggle_ibm_inputs)
        
        self.eos_combo.currentTextChanged.connect(self._update_eos_ui)
        self.combo_testcase.currentTextChanged.connect(lambda _: self._apply_test_case_defaults(self.combo_testcase.currentText()))

        self.combo_recon.currentTextChanged.connect(self._reconstruction_changed)
        self.combo_bo.currentTextChanged.connect(self._update_scheme_warning)
        self.combo_time.currentTextChanged.connect(self._update_scheme_warning)
        self.combo_time.activated.connect(lambda _: setattr(self, "_time_follows_recon", False))   # the user's own choice stays
        self.check_amr.toggled.connect(self._update_scheme_warning)
        self.check_mpi.toggled.connect(self._update_scheme_warning)
        self.check_ibm.toggled.connect(self._update_scheme_warning)
        self.combo_shape.currentTextChanged.connect(self._update_dim_inputs)
        self.combo_quadrature.currentTextChanged.connect(self._update_scheme_warning)
        self.check_positivity.toggled.connect(self._update_scheme_warning)

        self.check_hot_start.toggled.connect(self._toggle_hot_start_inputs)
        self.btn_hot_start_browse.clicked.connect(self._browse_hot_start_file)
        self.input_nx.textChanged.connect(self._update_hot_start_target_info)
        self.input_ny.textChanged.connect(self._update_hot_start_target_info)

        self.check_amr.toggled.connect(self._toggle_amr_inputs)

        self._apply_initial_defaults()
        for widget in vars(self).values():
            if isinstance(widget, QLineEdit):
                widget.textChanged.connect(lambda _: self._review_timer.start())
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(lambda _: self._review_timer.start())
            elif isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(lambda _: self._review_timer.start())
            elif isinstance(widget, QSpinBox):
                widget.valueChanged.connect(lambda _: self._review_timer.start())
        self._review()

    # ---- marks: what cannot be read, and what is not the case's
    def _number_fields(self):
        """(field, whole number, may be empty) of every number the run needs as the form stands."""
        for name in ("Lx", "Ly", "Lz", "gx", "gy", "gz", "gamma", "mu", "pr", "reynolds", "intensity", "viscosity_ratio", "rho_in", "p_out", "cfl", "t_end", "radius",
                     "cx", "cy", "cz", "amr_criterion", "amr_refine_thr", "amr_derefine_thr"):
            yield getattr(self, f"input_{name}"), False, False
        for name in ("nx", "ny", "nz", "save_interval", "amr_max_level", "amr_refine_every", "amr_init_levels", "amr_diffusion"):
            yield getattr(self, f"input_{name}"), True, False
        yield self.input_p_inf, False, self.eos_combo.currentText() != "Stiffened Gas"
        reservoir = "total_inlet" in ((self.file_mesh or {}).get("patches") or {}).values()
        for field in (self.input_p0_in, self.input_T0_in):
            yield field, False, not reservoir
        for field in (self.input_src_nx, self.input_src_ny):
            yield field, True, True
        for rows in (self._body_rows, self._optional_rows):
            for key, (_label, field) in rows.items():
                yield field, key == "max_steps", True

    def invalid_fields(self) -> list:
        """[(field, what is wrong)] of the inputs that cannot be read as they stand."""
        bad = []
        for field, whole, optional in self._number_fields():
            text = field.text().strip()
            if not text and optional:
                continue
            try:
                (int if whole else float)(text)
            except ValueError:
                what = "is empty" if not text else f"'{text}' is not a {'whole ' if whole else ''}number"
                bad.append((field, f"{self.label_of(field)}: {what}"))
        if not self.input_u_in.text().strip():   # a number or an expression
            bad.append((self.input_u_in, f"{self.label_of(self.input_u_in)}: is empty"))
        try:
            force_box(self.input_amr_force_box.text(), self._is_3d())
        except ValueError as exc:
            bad.append((self.input_amr_force_box, f"{self.label_of(self.input_amr_force_box)}: {exc}"))
        return bad

    def label_of(self, widget) -> str:
        """The text beside a field of the form."""
        if isinstance(widget, QCheckBox):
            return widget.text()
        for form in self.findChildren(QFormLayout):
            for field in (widget, widget.parentWidget()):   # (a field with a button beside it stands in a widget of its own)
                label = form.labelForField(field) if field is not None else None
                if label is not None and hasattr(label, "text") and label.text():
                    return label.text().rstrip(":")
        return "A field"

    def _follows_case(self, name: str) -> bool:
        """True for the settings that are compared with the case (the case list, the hot start and the folder are not the case's)."""
        return not name.startswith(("combo_testcase", "check_hot", "input_hot", "input_src", "input_output"))

    def _setting(self, widget):
        """The value of a setting for comparisons and for `_put`; None if the widget is not one."""
        if isinstance(widget, (QLineEdit, IndicatorBox)):
            return widget.text()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        if isinstance(widget, QComboBox):
            return widget.currentText()
        return widget.value() if isinstance(widget, QSpinBox) else None

    def _remember_case(self) -> None:
        """The form has just loaded a case: what it shows is the case's."""
        self._case_values = {name: self._setting(w) for name, w in vars(self).items()
                             if self._setting(w) is not None and self._follows_case(name)}
        self._case_follows_recon = self._time_follows_recon
        self._review_timer.start()

    def changes(self) -> dict:
        """{attribute name: value of the case} of the settings that differ from the selected case (greyed ones are not counted)."""
        def same(a, b):
            try:
                return a == b or float(a) == float(b)
            except (TypeError, ValueError):
                return False
        return {name: old for name, old in self._case_values.items()
                if getattr(self, name).isEnabled() and not same(self._setting(getattr(self, name)), old)}

    def reset_changes(self) -> None:
        """Every changed setting back to the value of the case."""
        for _ in range(2):   # a choice can enable or change another one
            for name, old in self.changes().items():
                widget = getattr(self, name)
                if isinstance(widget, (QLineEdit, IndicatorBox)):
                    widget.setText(old)
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(old)
                elif isinstance(widget, QSpinBox):
                    widget.setValue(old)
                elif widget.findText(old) >= 0:
                    widget.setCurrentIndex(widget.findText(old))
                elif widget.isEditable():
                    widget.setEditText(old)
        self._time_follows_recon = self._case_follows_recon
        self._review()

    def _review(self) -> None:
        bad = {id(field) for field, _ in self.invalid_fields()}
        for field, *_ in self._number_fields():
            mark_invalid(field, id(field) in bad)
        for field in (self.input_u_in, self.input_amr_force_box):
            mark_invalid(field, id(field) in bad)
        if self.combo_device.currentText() == "gpu":
            self._ask_card_soon()
        changes = self.changes()
        for name in self._case_values:
            widget = getattr(self, name)
            if bool(widget.property("changed")) != (name in changes):
                widget.setProperty("changed", name in changes)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
        names = [self.label_of(getattr(self, name)) for name in changes]
        more = f" and {len(names) - 6} more" if len(names) > 6 else ""
        self.label_changes.setText(f"Changed from the case: {', '.join(names[:6])}{more}" if names else "")
        self.btn_reset.setVisible(bool(names))

    def _fill_case_combo(self):
        """The cases, then the starter templates (written as ``template:<name>``) below a separator."""
        self.combo_testcase.addItems(available_cases())
        templates = available_templates()
        if templates:
            self.combo_testcase.insertSeparator(self.combo_testcase.count())
            for name, description in templates:
                self.combo_testcase.addItem(f"template:{name}")
                self.combo_testcase.setItemData(self.combo_testcase.count() - 1, description, Qt.ItemDataRole.ToolTipRole)

    def _build_header(self):
        """Title block above the tab strip (app name + one-line purpose)."""
        header = QWidget()
        header.setObjectName("appHeader")
        h = QVBoxLayout(header)
        h.setContentsMargins(2, 0, 2, 2)
        h.setSpacing(2)
        title = QLabel("Run setup")
        title.setObjectName("appTitle")
        subtitle = QLabel("Choose a case, review its settings, then start the solver.")
        subtitle.setObjectName("appSubtitle")
        h.addWidget(title)
        h.addWidget(subtitle)
        return header

    def _setup_config_tab(self):
        layout = QVBoxLayout(self.config_tab)
        self.config_sections = QTabWidget()
        self.config_sections.setDocumentMode(True)
        self.config_sections.setTabPosition(QTabWidget.TabPosition.North)
        self.geometry_section_index = 1
        section_layouts = {}
        for title in ("Case and physics", "Domain and boundaries", "Numerics and output"):
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setFrameShape(QFrame.Shape.NoFrame)
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(8, 8, 8, 8)
            page_layout.setSpacing(12)
            page_layout.addStretch(1)
            area.setWidget(page)
            self.config_sections.addTab(area, title)
            section_layouts[title] = page_layout

        # Insert each group before its section's stretch spacer.
        def add_group(section, group):
            section_layout = section_layouts[section]
            section_layout.insertWidget(section_layout.count() - 1, group)

        # 0. Test case
        g0 = QGroupBox("Initial problem")
        f0 = QFormLayout()
        self.combo_testcase = NamedCombo()
        self._fill_case_combo()
        f0.addRow("Test case:", self.combo_testcase)
        g0.setLayout(f0)
        add_group("Case and physics", g0)

        # 1. Mesh
        g1 = QGroupBox("Spatial domain")
        f1 = QFormLayout()
        self.input_Lx = QLineEdit("1.0");  self.input_Ly = QLineEdit("1.0")
        self.input_nx = QLineEdit("100");  self.input_ny = QLineEdit("100")
        self.input_Lz = QLineEdit("1.0");  self.input_nz = QLineEdit("1")
        f1.addRow("Lx [m]:", self.input_Lx);  f1.addRow("Ly [m]:", self.input_Ly)
        f1.addRow("Nx:",     self.input_nx);  f1.addRow("Ny:",     self.input_ny)
        f1.addRow("Nz (1 = 2-D):", self.input_nz)
        self.label_Lz = QLabel("Lz [m]:")
        f1.addRow(self.label_Lz, self.input_Lz)
        g1.setLayout(f1)
        add_group("Domain and boundaries", g1)
        self.group_domain = g1   # the workbench hides it: the geometry node edits the domain

        # 2. Thermodynamics
        g2 = QGroupBox("Thermodynamics")
        f2 = QFormLayout()
        self.eos_combo = QComboBox()
        self.eos_combo.addItems(["Ideal Gas", "Stiffened Gas"])
        self.input_gamma = QLineEdit("1.4")
        self.input_p_inf = QLineEdit("0.0")
        self.label_p_inf = QLabel("p_inf [Pa]:")
        f2.addRow("EOS model:", self.eos_combo)
        f2.addRow("Gamma:",     self.input_gamma)
        f2.addRow(self.label_p_inf, self.input_p_inf)
        self.btn_air = QPushButton("Air in SI units...")
        self.btn_air.setToolTip("Fill in the density, pressure, speed and viscosity of real air from an altitude, a speed and a length")
        self.btn_air.clicked.connect(self._set_air)
        f2.addRow("", self.btn_air)
        g2.setLayout(f2)
        add_group("Case and physics", g2)

        # 3. Diffusive Physics
        g2b = QGroupBox("Diffusive physics")
        f2b = QFormLayout()
        self.check_viscous = QCheckBox("Enable Viscous Fluxes (Navier-Stokes)")
        self.check_les = QCheckBox("LES (3-D ideal gas)")
        self.combo_les = NamedCombo()
        self.combo_les.addItems(["smagorinsky", "wale", "dmm1"])
        self.check_les.toggled.connect(self.combo_les.setEnabled)
        self.combo_les.setEnabled(False)
        self.check_channel_wall = QCheckBox("Equilibrium shear on periodic channel walls")
        self.check_les.toggled.connect(self.check_channel_wall.setEnabled)
        self.check_channel_wall.setEnabled(False)
        self.combo_wall_model = NamedCombo()
        self.combo_wall_model.addItems(["resolved", "equilibrium"])
        self.check_les.toggled.connect(self.combo_wall_model.setEnabled)
        self.combo_wall_model.setEnabled(False)
        self.input_mu = QLineEdit("1e-3")
        self.input_pr = QLineEdit("0.72")
        self.input_reynolds = QLineEdit("0")
        self.input_reynolds.setToolTip("On the diameter or the chord of the immersed body. Above 0 it sets the viscosity, from the inlet's "
                                       "density and speed; 0 uses the viscosity below")
        self.label_reynolds = QLabel("Reynolds number (0: use mu):")
        self.input_reynolds.textChanged.connect(self._update_viscosity_inputs)
        self.label_mu = QLabel("Dynamic viscosity (mu) [Pa s]:")
        self.label_pr = QLabel("Prandtl number (Pr):")
        f2b.addRow("", self.check_viscous)
        f2b.addRow(self.label_reynolds, self.input_reynolds)
        f2b.addRow(self.label_mu, self.input_mu)
        f2b.addRow(self.label_pr, self.input_pr)
        self.label_gradient = QLabel("Viscous gradients:")
        self.combo_gradient = NamedCombo()
        self.combo_gradient.addItems(["linear", "quadratic"])
        self.combo_gradient.setPlaceholderText("file meshes only")
        self.combo_gradient.setToolTip("File meshes: linear fits each cell to its face neighbours; quadratic fits two rings, with a "
                                       "linear fallback, and takes more memory and time per cell")
        self._gradient_choice = 0   # kept while the list is greyed (no file mesh)
        f2b.addRow(self.label_gradient, self.combo_gradient)
        self.label_turbulence = QLabel("Turbulence model (mean flow):")
        self.combo_turbulence = NamedCombo()
        self.combo_turbulence.addItems(["none", "sst"])
        self.combo_turbulence.setToolTip("sst: the k-omega SST model, for the steady or unsteady mean flow, with a wall law at no-slip sides and at a body. "
                                         "It excludes LES. A moving wall on a y side is a road. In 3-D a body must be fixed and may not stand on a moving road")
        self.label_intensity = QLabel("Turbulence intensity of the stream:")
        self.input_intensity = QLineEdit("0.00052")
        self.input_intensity.setToolTip("Fluctuations over the speed of the incoming stream (0.001 is 0.1 %)")
        self.label_viscosity_ratio = QLabel("Eddy viscosity ratio of the stream:")
        self.input_viscosity_ratio = QLineEdit("0.009")
        self.input_viscosity_ratio.setToolTip("Eddy viscosity over the molecular one in the incoming stream")
        self.combo_turbulence.currentTextChanged.connect(self._update_turbulence_inputs)
        self.check_les.toggled.connect(self._update_turbulence_inputs)
        f2b.addRow(self.label_turbulence, self.combo_turbulence)
        f2b.addRow(self.label_intensity, self.input_intensity)
        f2b.addRow(self.label_viscosity_ratio, self.input_viscosity_ratio)
        f2b.addRow(self.check_les, self.combo_les)
        self.label_wall_model = QLabel("IBM wall shear")
        f2b.addRow(self.label_wall_model, self.combo_wall_model)
        f2b.addRow("", self.check_channel_wall)
        g2b.setLayout(f2b)
        add_group("Case and physics", g2b)

        # 4. Body Forces
        self.group_bodyforce = g2c = QGroupBox("Body forces")
        f2c = QFormLayout()
        self.check_bodyforce = QCheckBox("Enable Body Forces (e.g. Gravity)")
        self.input_gx = QLineEdit("0.0")
        self.input_gy = QLineEdit("-9.81")
        self.input_gz = QLineEdit("0.0")
        self.label_gx = QLabel("Acceleration X (gx) [m/s²]:")
        self.label_gy = QLabel("Acceleration Y (gy) [m/s²]:")
        self.label_gz = QLabel("Acceleration Z (gz) [m/s²]:")
        f2c.addRow("", self.check_bodyforce)
        f2c.addRow(self.label_gx, self.input_gx)
        f2c.addRow(self.label_gy, self.input_gy)
        f2c.addRow(self.label_gz, self.input_gz)
        g2c.setLayout(f2c)
        add_group("Case and physics", g2c)

        self.group_source = g2d = QGroupBox("Source terms")
        f2d = QFormLayout()
        self.check_source = QCheckBox("Add source terms")
        self.check_source.setToolTip("Added to the balance of every cell. Numbers or expressions of x, y, z, t and the numbers of the case, "
                                     "e.g. 0.1*sin(2*pi*x/Lx); an empty field is 0")
        f2d.addRow("", self.check_source)
        self._source_rows = {}
        for key, text, _three_d in SOURCE_KEYS:
            edit, label = QLineEdit(), QLabel(text + ":")
            edit.setMaxLength(1_000_000)   # a manufactured solution's source is long
            edit.setToolTip(f"{key}: a number or an expression of x, y, z, t and the numbers of the case")
            setattr(self, f"input_{key}", edit)
            self._source_rows[key] = (label, edit)
            f2d.addRow(label, edit)
        g2d.setLayout(f2d)
        add_group("Case and physics", g2d)

        # 5. Boundary Conditions
        g3 = QGroupBox("Boundary conditions")
        f3 = QFormLayout()
        bc_opts = ["Inviscid Wall (Slip)", "Viscous Wall (No-Slip)", "Moving Wall",
                   "Velocity Inlet", "Mass Flow Inlet", "Pressure Outlet",
                   "Transmissive", "Non-Reflecting Outlet", "Periodic"]
        self.bc_xmin = QComboBox(); self.bc_xmin.addItems(bc_opts)
        self.bc_xmax = QComboBox(); self.bc_xmax.addItems(bc_opts)
        self.bc_ymin = QComboBox(); self.bc_ymin.addItems(bc_opts)
        self.bc_ymax = QComboBox(); self.bc_ymax.addItems(bc_opts)
        f3.addRow("x min (left):", self.bc_xmin); f3.addRow("x max (right):", self.bc_xmax)
        f3.addRow("y min (bottom):", self.bc_ymin); f3.addRow("y max (top):", self.bc_ymax)
        self.bc_zmin = QComboBox(); self.bc_zmin.addItems(bc_opts)
        self.bc_zmax = QComboBox(); self.bc_zmax.addItems(bc_opts)
        self.label_bc_zmin = QLabel("z min (front):"); self.label_bc_zmax = QLabel("z max (back):")
        f3.addRow(self.label_bc_zmin, self.bc_zmin); f3.addRow(self.label_bc_zmax, self.bc_zmax)
        self.label_u_in = QLabel("Velocity x of the stream or moving wall (u_in) [m/s]:"); self.input_u_in = QLineEdit("0.0")
        self.label_v_in = QLabel("Velocity y of the stream or moving wall (v_in) [m/s]:"); self.input_v_in = QLineEdit("0.0")
        self.label_rho_in = QLabel("Density of the stream (rho_in) [kg/m³]:"); self.input_rho_in = QLineEdit("1.0")
        self.label_p_out = QLabel("Pressure at the start and outlet (p_out) [Pa]:"); self.input_p_out = QLineEdit("1.0")
        for field in (self.input_u_in, self.input_v_in):
            field.setToolTip("At a velocity inlet, a moving wall and a body's reference stream. A number, or an expression that may use the time t")
        f3.addRow(self.label_u_in, self.input_u_in); f3.addRow(self.label_v_in, self.input_v_in); f3.addRow(self.label_rho_in, self.input_rho_in)
        self.input_p0_in = QLineEdit("1.0")
        self.input_T0_in = QLineEdit("1.0")
        f3.addRow("Stagnation pressure (p0_in)", self.input_p0_in)
        f3.addRow("Stagnation temperature (T0_in, p/rho)", self.input_T0_in)
        self.reservoir_form = f3
        f3.addRow(self.label_p_out, self.input_p_out)
        self._optional_rows = {}
        for key, text, tip in OPTIONAL_KEYS:
            edit, label = QLineEdit(), QLabel(text + ":")
            edit.setToolTip(tip)
            label.setToolTip(tip)
            setattr(self, f"input_{key}", edit)
            self._optional_rows[key] = (label, edit)
        f3.addRow(*self._optional_rows["nrbc_sigma"])
        f3.addRow(*self._optional_rows["nrbc_beta"])
        self.check_tables = QCheckBox("Values that change in time, from files")
        self.check_tables.setToolTip("A CSV file with the columns t,value takes the place of the number above it: linear between the rows, the "
                                     "first and the last value held outside them. A name without a folder is looked for beside the case")
        f3.addRow("", self.check_tables)
        self._table_rows = {}
        for key, text in TABLE_KEYS:
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            edit, browse, label = QLineEdit(), QPushButton("Browse…"), QLabel(text + ":")
            edit.setToolTip(self.check_tables.toolTip())
            browse.clicked.connect(lambda _, e=edit: self._browse_table(e))
            line.addWidget(edit, 1)
            line.addWidget(browse)
            setattr(self, f"input_{key}", edit)
            self._table_rows[key] = (label, edit, row)
            f3.addRow(label, row)
        self._case_text = {}   # key -> what the selected case puts into a source or a table field: such a field is sent only when it differs
        g3.setLayout(f3)
        add_group("Domain and boundaries", g3)
        self.form_bc = f3   # rows of the sides: the workbench hides them (the geometry node sets the sides)

        # 6. Numerical Schemes
        g4 = QGroupBox("Numerical schemes")
        f4 = QFormLayout()
        self.combo_riemann = QComboBox()
        self.combo_riemann.addItems(["HLLC", "HLLC (Low-Mach Thornber)"])
        self.combo_time = QComboBox()
        self.combo_time.addItems(["Explicit Euler", "SSP Runge-Kutta 2", "SSP Runge-Kutta 3"])
        self.input_cfl = QLineEdit("0.5")
        self.combo_limiter = QComboBox()
        self.combo_limiter.addItems(["Auto", "Van Leer", "MC", "Koren", "Minmod", "Superbee"])
        for i, tip in enumerate(("Van Leer on a Cartesian mesh, MC on a file mesh",
                                 "General use: sharp shocks, smooth extrema kept",
                                 "Sharpest of the symmetric limiters: smooth or unsteady flow; on tetrahedra the only one "
                                 "that stays second order",
                                 "Third-order upwind-biased slopes (Cartesian meshes only)",
                                 "Most dissipative: holds a steady normal shock still, e.g. a 2-D nozzle run to a steady state",
                                 "Most compressive (Cartesian meshes only)")):
            self.combo_limiter.setItemData(i, tip, Qt.ItemDataRole.ToolTipRole)
        self.label_limiter = QLabel("Slope Limiter:")
        self.combo_recon = QComboBox()
        self.combo_recon.addItems(list(self._RECON_LABELS))
        self.label_recon = QLabel("Spatial reconstruction:")
        self.label_scheme_warning = QLabel("")
        self.label_scheme_warning.setWordWrap(True)
        self.label_scheme_warning.setStyleSheet(f"color: {COLORS['warning']};")
        self.label_scheme_warning.setVisible(False)
        self.combo_bo = QComboBox()
        self.combo_bo.addItems(["2nd order (ghost layers, default)", "1st order"])
        self.combo_bo.setToolTip("Faces on a physical boundary (walls, inlets, outlets): first-order ghost state, or reconstructed "
                                 "through ghost layers.")
        self.label_bo = QLabel("Boundary faces:")
        self.combo_quadrature = NamedCombo()
        self.combo_quadrature.addItems(["midpoint", "fourth"])
        self.combo_quadrature.setToolTip("Flux of a face: midpoint (the Riemann flux of the face-averaged states) or "
                                         "fourth (WENO5-Z on uniform and adaptive meshes, including MPI, without immersed bodies)")
        self.label_quadrature = QLabel("Face flux:")
        self.check_positivity = QCheckBox("Positivity fallback (experimental)")
        self.check_positivity.setToolTip("WENO only: a stage that leaves a cell without density or pressure is repeated with first-order "
                                         "faces on that cell (not with a body driven by the flow)")
        self.check_blend = QCheckBox("Shock-face dissipation")
        self.check_blend.setChecked(True)
        self.check_blend.setToolTip("Faces with a large pressure jump (shocks) blend the HLLC flux toward HLL, which cures odd-even "
                                    "decoupling of shocks and helps strong-shock problems. The threshold is the case's, else 0.1 for MUSCL on a file "
                                    "mesh and 0.2 otherwise. Untick to switch it off "
                                    "(shock_blend = 0): sharper contacts on smooth flow, no cure for the instability.")
        f4.addRow(self.label_recon, self.combo_recon)
        f4.addRow(self.label_bo, self.combo_bo)
        f4.addRow("", self.check_blend)
        f4.addRow(self.label_quadrature, self.combo_quadrature)
        f4.addRow("", self.check_positivity)
        f4.addRow(self.label_limiter, self.combo_limiter)
        f4.addRow("Riemann solver:", self.combo_riemann)
        f4.addRow("Time integration:", self.combo_time)
        f4.addRow("", self.label_scheme_warning)
        f4.addRow("CFL number:", self.input_cfl)
        f4.addRow(*self._optional_rows["weno_epsilon"])
        f4.addRow(*self._optional_rows["dt_max"])
        g4.setLayout(f4)
        add_group("Numerics and output", g4)

        # 7. Simulation & Output
        g5 = QGroupBox("Simulation && output")
        f5 = QFormLayout()
        self.input_t_end = QLineEdit("0.005"); self.input_save_interval = QLineEdit("1")
        self.input_output_root = QLineEdit()
        self.input_output_root.setPlaceholderText("results")
        self.input_output_root.setToolTip("Parent of the run's folder (output_root), which is named after the case. Empty: results/ of the "
                                          "repository, where a new run of a case replaces its last one. A relative path starts there too.")
        self.btn_output_root = QPushButton("...")
        self.btn_output_root.setToolTip("Choose the folder")
        self.btn_output_root.clicked.connect(self._browse_output_root)
        self.check_resume = QCheckBox("Resume from Checkpoint (.npz)")
        f5.addRow("End time [s]:", self.input_t_end)
        f5.addRow("Save every N steps:", self.input_save_interval)
        f5.addRow(*self._optional_rows["write_interval_time"])
        f5.addRow(*self._optional_rows["max_steps"])
        self.combo_vtk = NamedCombo()
        self.combo_vtk.addItems(["binary", "ascii"])
        self.combo_vtk.setToolTip("Numbers in the snapshot files: binary is about half the size and faster to write; text can be read by eye")
        f5.addRow("Snapshot files:", self.combo_vtk)
        folder_row = QHBoxLayout()
        folder_row.addWidget(self.input_output_root, 1)
        folder_row.addWidget(self.btn_output_root)
        f5.addRow("Results folder:", folder_row)
        f5.addRow("", self.check_resume)
        g5.setLayout(f5)
        add_group("Numerics and output", g5)

        # 8. Where the time steps run: the processor, alone or as several MPI processes, or the graphics card
        g6 = QGroupBox("Processor or graphics card")
        f6 = QFormLayout()
        self.combo_device = NamedCombo()
        self.combo_device.addItems(["cpu", "gpu"])
        self.combo_device.setToolTip("Where the time steps run. The graphics card needs a solver built for it (cpp/build.ps1 -Gpu) and an NVIDIA card. It takes "
                                     "runs in one process, on uniform and refined meshes, with bodies at rest; the solver says below what it does not take")
        self.combo_precision = NamedCombo()
        self.combo_precision.addItems(["mixed", "double"])
        self.combo_precision.setToolTip("Mixed: the fluxes in single precision, the state and its update in double. Double: everything in double, with the "
                                        "processor's results, several times slower on most cards; for slow flows (Mach below 0.03) and to check a mixed run")
        self.label_precision = QLabel("Precision on the card:")
        self.label_card = QLabel("")
        self.label_card.setWordWrap(True)
        f6.addRow("Time steps run on:", self.combo_device)
        f6.addRow(self.label_precision, self.combo_precision)
        f6.addRow(self.label_card)
        self.check_mpi = QCheckBox("Several processes (MPI)")
        self.label_ncpus = QLabel("Number of processes:")
        self.spin_ncpus = QSpinBox(); self.spin_ncpus.setRange(2, 512); self.spin_ncpus.setValue(2)
        f6.addRow("", self.check_mpi)
        f6.addRow(self.label_ncpus, self.spin_ncpus)
        g6.setLayout(f6)
        add_group("Numerics and output", g6)

        layout.addWidget(self.config_sections)

    def _setup_ibm_tab(self):
        # scrolls: the body's motion rows are taller than the window, and a fixed page squeezes them on top of each other
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        outer = QVBoxLayout(self.ibm_tab)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(area)
        page = QWidget()
        layout = QVBoxLayout(page)
        g_ibm = QGroupBox("Immersed Boundary Parameters")
        f_ibm = QFormLayout()
        
        self.check_ibm = QCheckBox("Enable Immersed Boundary Method")
        self.combo_shape = QComboBox(); self.combo_shape.addItems(["Cylinder", "Sphere", "NACA 0012", "Airfoil", "Surface"])
        self.combo_shape.setEditable(True)   # any "NACA dddd"; Airfoil and Surface read ibm_file
        self.input_radius = QLineEdit("0.1"); self.input_cx = QLineEdit("0.5"); self.input_cy = QLineEdit("0.5")
        self.input_cz = QLineEdit("0.5"); self.l_cz = QLabel("CZ (3-D):")
        
        self.l_shape = QLabel("Shape:"); self.l_rad = QLabel("Radius:"); self.l_cx = QLabel("CX:"); self.l_cy = QLabel("CY:")
        
        f_ibm.addRow("", self.check_ibm)
        f_ibm.addRow(self.l_shape, self.combo_shape)
        f_ibm.addRow(self.l_rad, self.input_radius)
        f_ibm.addRow(self.l_cx, self.input_cx)
        f_ibm.addRow(self.l_cy, self.input_cy)
        f_ibm.addRow(self.l_cz, self.input_cz)
        # the airfoil's chord and angle, and the body's motion (prescribed, or driven by the flow): one edit per solver key, an
        # attribute input_<key> / label l_<key> each (save_ui_state reads the attributes)
        self._body_rows = {}
        for key, text, tip, _three_d, _optional in BODY_KEYS:
            edit, label = QLineEdit(), QLabel(text + ":")
            edit.setToolTip(tip)
            label.setToolTip(tip)
            setattr(self, f"input_{key}", edit)
            setattr(self, f"l_{key}", label)
            self._body_rows[key] = (label, edit)
        for key, *_ in BODY_SHAPE_KEYS:
            f_ibm.addRow(*self._body_rows[key])
        # the polygon or airfoil file of the shape "Airfoil": a closed polygon, one "x y" per line (parameters.md, ibm_file); a relative name
        # belongs to the case that sets it, so the field is sent only when the user changes it
        self.input_ibm_file = QLineEdit()
        self.input_ibm_file.setToolTip("Airfoil coordinate file (Selig or Lednicer) or any closed polygon, one x y per line, scaled to the chord; Surface (3-D): an STL file, scaled by ibm_scale")
        self.btn_ibm_file = QPushButton("Browse…")
        self.btn_ibm_file.clicked.connect(self._browse_ibm_file)
        self.l_ibm_file = QLabel("Body file:")
        self._ibm_file_row = QWidget()
        row = QHBoxLayout(self._ibm_file_row); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.input_ibm_file); row.addWidget(self.btn_ibm_file)
        f_ibm.addRow(self.l_ibm_file, self._ibm_file_row)
        self._ibm_file_case = ""   # the file of the selected case
        g_ibm.setLayout(f_ibm)
        layout.addWidget(g_ibm)
        self.g_motion = QGroupBox("Body motion (prescribed; driven by the flow with a mass or an inertia)")
        f_motion = QFormLayout()
        for key, *_ in BODY_MOTION_KEYS:
            f_motion.addRow(*self._body_rows[key])
        self.g_motion.setLayout(f_motion)
        layout.addWidget(self.g_motion)
        layout.addStretch()
        area.setWidget(page)

    def _setup_solution_mapping_tab(self):
        layout = QVBoxLayout(self.hotstart_tab)
        g = QGroupBox("Hot Start / Solution Mapping")
        g_layout = QVBoxLayout()

        self.check_hot_start = QCheckBox("Enable Solution Mapping (Hot Start)")
        g_layout.addWidget(self.check_hot_start)

        sep = QFrame()
        sep.setObjectName("hsep")
        sep.setFixedHeight(1)
        g_layout.addWidget(sep)

        # File picker row
        file_row = QHBoxLayout()
        self.input_hot_start_file = QLineEdit()
        self.input_hot_start_file.setReadOnly(True)
        self.input_hot_start_file.setPlaceholderText("Select a checkpoint .npz file…")
        self.btn_hot_start_browse = QPushButton("Browse…")
        file_row.addWidget(QLabel("Source checkpoint (.npz):"))
        file_row.addWidget(self.input_hot_start_file, stretch=1)
        file_row.addWidget(self.btn_hot_start_browse)
        g_layout.addLayout(file_row)

        self.lbl_hot_start_source_info = QLabel("Source info:   —")
        self.lbl_hot_start_source_info.setObjectName("fieldNote")
        self.lbl_hot_start_target_info = QLabel("Target mesh:   —")
        self.lbl_hot_start_target_info.setObjectName("fieldNote")
        g_layout.addWidget(self.lbl_hot_start_source_info)
        g_layout.addWidget(self.lbl_hot_start_target_info)

        # Fallback fields shown only when the file has no embedded metadata
        fallback_row = QHBoxLayout()
        self.lbl_src_nx = QLabel("Source Nx:")
        self.lbl_src_ny = QLabel("Ny:")
        self.input_src_nx = QLineEdit(); self.input_src_nx.setFixedWidth(70)
        self.input_src_ny = QLineEdit(); self.input_src_ny.setFixedWidth(70)
        fallback_row.addWidget(self.lbl_src_nx)
        fallback_row.addWidget(self.input_src_nx)
        fallback_row.addWidget(self.lbl_src_ny)
        fallback_row.addWidget(self.input_src_ny)
        fallback_row.addStretch()
        g_layout.addLayout(fallback_row)
        self._fallback_widgets = [
            self.lbl_src_nx, self.input_src_nx, self.lbl_src_ny, self.input_src_ny]
        for w in self._fallback_widgets:
            w.setVisible(False)

        note = QLabel(
            "ℹ  Lx / Ly of source and target must match.\n"
            "   The immersed body is re-applied on the fine grid after interpolation."
        )
        note.setObjectName("fieldNote")
        note.setWordWrap(True)
        g_layout.addWidget(note)

        g.setLayout(g_layout)
        layout.addWidget(g)
        layout.addStretch()

        # Store references to sub-widgets for toggling
        self._hot_start_sub_widgets = [
            self.input_hot_start_file, self.btn_hot_start_browse,
            self.lbl_hot_start_source_info, self.lbl_hot_start_target_info,
        ]

    def _setup_amr_tab(self):
        layout = QVBoxLayout(self.amr_tab)
        g = QGroupBox("Adaptive Mesh Refinement (AMR)")
        f = QFormLayout()

        self.check_amr = QCheckBox("Enable AMR")
        f.addRow("", self.check_amr)

        self.input_amr_max_level     = QLineEdit("2")
        self.input_amr_indicator     = IndicatorBox()
        self.input_amr_indicator.setText("density+velocity")
        self.input_amr_criterion     = QLineEdit("0.1")
        self.input_amr_refine_thr    = QLineEdit("0.15")
        self.input_amr_derefine_thr  = QLineEdit("0.1")
        self.input_amr_diffusion     = QLineEdit("2")
        self.input_amr_refine_every  = QLineEdit("3")
        self.input_amr_init_levels   = QLineEdit("0")
        self.input_amr_force_box     = QLineEdit()
        self.input_amr_force_box.setToolTip("x0 x1 y0 y1, in 3-D also z0 z1 (four values span every z): the leaves in this box stay at the finest level, "
                                            "for example round a body and its wake. Empty: none")
        self.input_amr_indicator.setToolTip("Refine where the variation across a face of any ticked variable exceeds the criterion")

        self.lbl_amr_max_level    = QLabel("Max refinement levels:")
        self.lbl_amr_indicator    = QLabel("Indicator variables:")
        self.lbl_amr_criterion    = QLabel("Relative variation across a face:")
        self.lbl_amr_refine_thr   = QLabel("Refine at indicator ≥")
        self.lbl_amr_derefine_thr = QLabel("Join siblings below:")
        self.lbl_amr_diffusion    = QLabel("Smoothing iterations:")
        self.lbl_amr_refine_every = QLabel("Remesh every N coarse steps:")
        self.lbl_amr_init_levels  = QLabel("Initial uniform levels:")
        self.lbl_amr_force_box    = QLabel("Always refined box:")

        self._amr_rows = [
            (self.lbl_amr_max_level,     self.input_amr_max_level),
            (self.lbl_amr_indicator,     self.input_amr_indicator),
            (self.lbl_amr_criterion,     self.input_amr_criterion),
            (self.lbl_amr_refine_thr,    self.input_amr_refine_thr),
            (self.lbl_amr_derefine_thr,  self.input_amr_derefine_thr),
            (self.lbl_amr_diffusion,     self.input_amr_diffusion),
            (self.lbl_amr_refine_every,  self.input_amr_refine_every),
            (self.lbl_amr_init_levels,   self.input_amr_init_levels),
            (self.lbl_amr_force_box,     self.input_amr_force_box),
        ]
        for lbl, widget in self._amr_rows:
            f.addRow(lbl, widget)

        note = QLabel(
            "ℹ  A leaf is refined where a chosen variable jumps by more than the given\n"
            "   fraction between neighbouring cells (the flag is smoothed by the iterations).\n"
            "   Any Nx, Ny is allowed. Subcycling: each level takes twice the steps of the one above."
        )
        note.setObjectName("fieldNote")
        note.setWordWrap(True)
        f.addRow(note)

        g.setLayout(f)
        layout.addWidget(g)
        layout.addStretch()

        self._amr_sub_widgets = [w for row in self._amr_rows for w in row]

    def _toggle_amr_inputs(self, checked):
        for w in self._amr_sub_widgets:
            w.setEnabled(checked)

    def _update_bc_inputs(self, *args):
        bcs = [self.bc_xmin.currentText(), self.bc_xmax.currentText(),
               self.bc_ymin.currentText(), self.bc_ymax.currentText()]
        if self._is_3d():
            bcs += [self.bc_zmin.currentText(), self.bc_zmax.currentText()]
        patches = (getattr(self, "file_mesh", None) or {}).get("patches")
        if patches is not None:   # a file mesh: the values its named boundaries need, not those of the Cartesian sides
            labels = {value: text for text, value in self._BC_LABELS.items()}
            bcs = [labels.get(condition, condition) for condition in patches.values()]
        for field in (self.input_p0_in, self.input_T0_in):
            self.reservoir_form.setRowVisible(field, "total_inlet" in bcs)
        # a body and the mean-flow turbulence model read the stream too, whatever the sides are (the loads' coefficients, k and omega)
        stream = self.check_ibm.isChecked() or (self.check_viscous.isChecked() and self.combo_turbulence.currentText() == "sst")
        needs_vin   = stream or ("Velocity Inlet" in bcs) or ("Moving Wall" in bcs)
        needs_uin   = needs_vin or ("Mass Flow Inlet" in bcs)
        needs_rhoin = stream or ("Mass Flow Inlet" in bcs) or ("Velocity Inlet" in bcs)
        needs_pout  = (stream or ("Pressure Outlet" in bcs) or ("Non-Reflecting Outlet" in bcs)
                       or ("Velocity Inlet" in bcs))   # with an inlet it is the pressure the run starts from
        shown = {"u_in_table": needs_uin, "v_in_table": needs_vin, "rho_in_table": needs_rhoin, "p_out_table": needs_pout}
        self.check_tables.setVisible(any(shown.values()))
        for key, (label, _edit, row) in self._table_rows.items():
            for w in (label, row):
                w.setVisible(shown[key] and self.check_tables.isChecked())
        for key in ("nrbc_sigma", "nrbc_beta"):
            for w in self._optional_rows[key]:
                w.setVisible("Non-Reflecting Outlet" in bcs)
        self.label_v_in.setVisible(needs_vin); self.input_v_in.setVisible(needs_vin)
        self.label_u_in.setVisible(needs_uin); self.input_u_in.setVisible(needs_uin)
        self.label_rho_in.setVisible(needs_rhoin); self.input_rho_in.setVisible(needs_rhoin)
        self.label_p_out.setVisible(needs_pout); self.input_p_out.setVisible(needs_pout)
        self._update_scheme_warning()

    def _is_3d(self):
        try:
            return int(self.input_nz.text()) > 1
        except ValueError:
            return False

    def _update_dim_inputs(self, *args):
        """Show the z-direction inputs (Lz, front/back BCs, gz, IBM cz) only for 3-D meshes."""
        three_d = self._is_3d()
        for w in (self.label_Lz, self.input_Lz, self.label_bc_zmin, self.bc_zmin,
                  self.label_bc_zmax, self.bc_zmax):
            w.setVisible(three_d)
        body = three_d and self.check_bodyforce.isChecked()
        self.label_gz.setVisible(body); self.input_gz.setVisible(body)
        self._update_source_inputs()
        ibm = three_d and self.check_ibm.isChecked()
        self.l_cz.setVisible(ibm); self.input_cz.setVisible(ibm)
        from_file = self.check_ibm.isChecked() and self.combo_shape.currentText().strip().lower() in ("airfoil", "surface")
        for w in (self.l_ibm_file, self._ibm_file_row):
            w.setVisible(from_file)
        shape_keys = {k for k, *_ in BODY_SHAPE_KEYS}
        for key, _text, _tip, only_3d, _optional in BODY_KEYS:
            shown = self.check_ibm.isChecked() and (three_d or not only_3d) and (key not in shape_keys or shape_key_shown(key, self.combo_shape.currentText()))
            for w in self._body_rows[key]:
                w.setVisible(shown)
        self._update_bc_inputs()

    def _toggle_viscous_inputs(self, checked):
        self.label_mu.setVisible(checked); self.input_mu.setVisible(checked)
        self.check_les.setVisible(checked)
        self.combo_les.setVisible(checked)
        self.check_channel_wall.setVisible(checked)
        self.label_wall_model.setVisible(checked)
        self.combo_wall_model.setVisible(checked)
        self.label_pr.setVisible(checked); self.input_pr.setVisible(checked)
        self.label_gradient.setVisible(checked); self.combo_gradient.setVisible(checked)

        self._update_viscosity_inputs()
        self._update_turbulence_inputs()

    def _update_turbulence_inputs(self, *_):
        """The mean-flow model and LES exclude each other: the one that is on greys the other. The stream's values are shown with the model only."""
        viscous, on, les = self.check_viscous.isChecked(), self.combo_turbulence.currentText() == "sst", self.check_les.isChecked()
        self.label_turbulence.setVisible(viscous); self.combo_turbulence.setVisible(viscous)
        for w in (self.label_intensity, self.input_intensity, self.label_viscosity_ratio, self.input_viscosity_ratio):
            w.setVisible(viscous and on)
        if self.file_mesh is None:
            self.combo_turbulence.setEnabled(on or not les)
            self.check_les.setEnabled(not on)
        self._update_bc_inputs()   # the model reads the stream's values

    def _update_source_inputs(self, *_):
        for key, _text, only_3d in SOURCE_KEYS:
            for w in self._source_rows[key]:
                w.setVisible(self.check_source.isChecked() and (self._is_3d() or not only_3d))

    def _update_device_inputs(self, *_):
        """The graphics card and MPI exclude each other: the one that is on greys the other. The precision is a choice on the card only."""
        card, mpi = self.combo_device.currentText() == "gpu", self.check_mpi.isChecked()
        for w in (self.label_precision, self.combo_precision, self.label_card):
            w.setVisible(card)
        if self.file_mesh is None:
            self.combo_device.setEnabled(card or not mpi)
        self.check_mpi.setEnabled(mpi or not card)
        if card:
            self._ask_card_soon()

    def _ask_card_soon(self) -> None:
        self._card_asked += 1   # an answer still under way is about the set-up before this change
        self._say_card("Asking the solver whether the card can take this run...", "ink_soft")
        self._card_timer.start()

    def _say_card(self, text: str, colour: str) -> None:
        self.label_card.setText(text)
        self.label_card.setStyleSheet(f"color: {COLORS[colour]};")

    def _ask_card(self) -> None:
        """The solver's own look at the run (``--check-case``), beside the form: it knows the card, its own build and what the card covers."""
        if self.combo_device.currentText() != "gpu":
            return
        self._card_asked += 1
        params, number = self.peek_params(), self._card_asked
        if params is None:
            self._say_card("Whether the card can take this run is known once every value can be read.", "warning")
            return

        def ask():
            try:
                solver_exe()
                errors = [message for level, message in check_run(params) if level == "error"]
                answer = next((m for m in errors if m.startswith("device = gpu")), f"?{errors[0]}" if errors else "")
            except Exception as exc:   # noqa: BLE001 - whatever stops the question, the form goes on
                answer = f"?{exc}"
            try:
                self._card_answer.emit(number, answer)
            except RuntimeError:   # the form was closed meanwhile
                pass
        threading.Thread(target=ask, daemon=True).start()

    def _show_card_answer(self, number: int, answer: str) -> None:
        if number != self._card_asked or self.combo_device.currentText() != "gpu":
            return   # an older question
        if not answer:
            self._say_card("The card can take this run. Snapshots and recorded rows are made by the processor: record every 100 steps rather than every 10.", "success")
        elif answer.startswith("?"):
            self._say_card(f"Not known yet, the solver refuses the setup: {answer[1:]}", "warning")
        else:
            self._say_card("The card cannot take this run: " + answer.removeprefix("device = gpu").lstrip(": ").strip().replace(": run it with device = cpu", ". Choose Processor, or change that."), "error")

    def _update_viscosity_inputs(self, *_):
        """The Reynolds number is asked with a body (its length); above 0 it sets the viscosity, whose field is then greyed."""
        shown = self.check_viscous.isChecked() and self.check_ibm.isChecked()
        self.label_reynolds.setVisible(shown); self.input_reynolds.setVisible(shown)
        self.input_mu.setEnabled(not (shown and self._reynolds() > 0.0))

    def _reynolds(self) -> float:
        try:
            return float(self.input_reynolds.text())
        except ValueError:
            return 0.0

    def _body_length(self) -> float:
        """The length of the body the Reynolds number is made with (diameter or chord), or 0 without a body."""
        shape = self.combo_shape.currentText().strip().lower()
        try:
            if not self.check_ibm.isChecked() or shape == "surface":
                return 0.0
            if shape == "airfoil" or shape.startswith("naca"):
                return float(self._body_rows["ibm_chord"][1].text() or 1.0)
            return 2.0 * float(self.input_radius.text())
        except ValueError:
            return 0.0

    def _finest_cell(self) -> float:
        """The size of the finest cells [m], or 0 if the mesh fields cannot be read."""
        try:
            h = float(self.input_Lx.text()) / int(self.input_nx.text())
            return h / 2 ** int(self.input_amr_max_level.text()) if self.check_amr.isChecked() else h
        except (ValueError, ZeroDivisionError):
            return 0.0

    def _set_air(self) -> None:
        """Ask for the flow of air and write it into the form."""
        dialog = AirDialog(self._body_length(), self._finest_cell(), self, self._air_notes())
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.flow is not None:
            self.apply_air(dialog.flow, dialog.keep_time.isChecked())

    def _air_notes(self) -> list:
        """What the air's values leave as it is in this run, as sentences."""
        out = []
        sides = [getattr(self, f"bc_{side}").currentText() for side in ("xmin", "xmax", "ymin", "ymax")]
        if self.file_mesh is None and not {"Velocity Inlet", "Mass Flow Inlet"} & set(sides):
            out.append("This case has no inlet: its start state keeps the density, pressure and speed of the case file.")
        kept = [self._body_rows[key][0].text().rstrip(":") for key, *_ in BODY_MOTION_KEYS
                if key.startswith(("ibm_mass", "ibm_inertia", "ibm_density", "ibm_stiff", "ibm_damp")) and self._value_of(self._body_rows[key][1])]
        if self.check_ibm.isChecked() and kept:
            out.append(f"Not changed, give them in SI yourself: {', '.join(kept)}.")
        return out

    @staticmethod
    def _value_of(field) -> float:
        """The number in a field, 0 if there is none."""
        try:
            return float(field.text())
        except ValueError:
            return 0.0

    def apply_air(self, flow: dict, keep_time: bool = True) -> None:
        """Write a flow of `fenice.air.flow` into the form. keep_time: times and the body's speeds keep their size relative to the flow
        (a run covers as many body lengths as before)."""
        params = flow["params"]
        faster = params["u_in"] / self._value_of(self.input_u_in) if self._value_of(self.input_u_in) > 0.0 else 0.0
        if keep_time and faster:
            times = [self.input_t_end, self._optional_rows["dt_max"][1], self._optional_rows["write_interval_time"][1],
                     self._body_rows["ibm_omega_from"][1], self._body_rows["ibm_omega_until"][1]]
            speeds = [self._body_rows[key][1] for key in ("ibm_vx", "ibm_vy", "ibm_vz", "ibm_omega", "ibm_omega_x", "ibm_omega_y")]
            for fields, factor in ((times, 1.0 / faster), (speeds, faster)):
                for field in fields:
                    if self._value_of(field):
                        field.setText(f"{self._value_of(field) * factor:.12g}")
        self.eos_combo.setCurrentText(params["eos_type"])
        for key, field in (("gamma", self.input_gamma), ("pr", self.input_pr), ("rho_in", self.input_rho_in), ("p_out", self.input_p_out),
                           ("u_in", self.input_u_in), ("mu", self.input_mu), ("reynolds", self.input_reynolds)):
            field.setText(f"{params[key]:.8g}")

    def _toggle_bodyforce_inputs(self, checked):
        self.label_gx.setVisible(checked); self.input_gx.setVisible(checked)
        self.label_gy.setVisible(checked); self.input_gy.setVisible(checked)
        self._update_dim_inputs()

    def _toggle_mpi_inputs(self, checked):
        self.label_ncpus.setVisible(checked); self.spin_ncpus.setVisible(checked)
        self._update_device_inputs()

    def _toggle_ibm_inputs(self, checked):
        self.l_shape.setVisible(checked); self.combo_shape.setVisible(checked)
        self.l_rad.setVisible(checked); self.input_radius.setVisible(checked)
        self.l_cx.setVisible(checked); self.input_cx.setVisible(checked)
        self.l_cy.setVisible(checked); self.input_cy.setVisible(checked)
        self.g_motion.setVisible(checked)
        self._update_viscosity_inputs()
        self._update_dim_inputs()

    # reconstruction choices (label -> value of the `reconstruction` key) and the rules the solver enforces (Params.cpp)
    _RECON_LABELS = {"1st order (Godunov)": "none", "MUSCL (limited, 2nd order)": "muscl",
                     "WENO5-Z (5th order)": "weno5"}
    _TIME_FOR = {"none": "Explicit Euler", "muscl": "SSP Runge-Kutta 2", "weno5": "SSP Runge-Kutta 3"}

    def _recon_value(self):
        """none | muscl | weno5: the value of the `reconstruction` key"""
        return self._RECON_LABELS.get(self.combo_recon.currentText(), "muscl")

    def _set_recon(self, reconstruction):
        """Select the drop-down entry of the solver's `reconstruction` value."""
        value = str(reconstruction).lower()
        label = next((k for k, v in self._RECON_LABELS.items() if v == value), None)
        if label is not None:
            self.combo_recon.setCurrentText(label)

    def _boundary_order(self):
        """1 or 2; the option exists only with a reconstruction."""
        return 2 if self._recon_value() != "none" and self.combo_bo.currentIndex() == 0 else 1

    def _scheme_problems(self):
        """(errors, warnings) of the chosen reconstruction / time integration / AMR / MPI combination, as the solver sees it."""
        recon, time = self._recon_value(), self.combo_time.currentText()
        errors, warnings = [], []
        if self.combo_quadrature.currentText() == "fourth":
            if recon != "weno5":
                errors.append("The fourth-order face flux needs WENO5-Z.")
            if self.check_ibm.isChecked():
                errors.append("The fourth-order face flux is unavailable with an immersed body. Use the midpoint flux.")
            if self.check_mpi.isChecked():
                sides = (self.bc_xmin, self.bc_xmax, self.bc_ymin, self.bc_ymax, self.bc_zmin, self.bc_zmax)
                if any(bc.currentText() in ("Mass Flow Inlet", "Non-Reflecting Outlet") for bc in sides):
                    errors.append("The fourth-order face flux under MPI excludes mass-flow inlets and non-reflecting outlets.")
        if self.check_positivity.isChecked():
            if recon != "weno5":
                errors.append("The positivity fallback needs WENO5-Z.")
            if self.combo_quadrature.currentText() != "midpoint":
                errors.append("The positivity fallback needs the midpoint face flux.")
        if recon == "weno5":
            name = self.combo_recon.currentText().split(" (")[0]
            if time == "SSP Runge-Kutta 2":
                errors.append(f"{name} cannot run with SSP Runge-Kutta 2 (rejected by the solver): use SSP Runge-Kutta 3.")
            elif time == "Explicit Euler":
                warnings.append(f"{name} with Explicit Euler is unstable at normal CFL (smoke test only): use SSP Runge-Kutta 3.")
        return errors, warnings

    def _bad_time_schemes(self):
        """The time integrators that do not suit the chosen reconstruction (shown in colour in the list)."""
        recon = self._recon_value()
        bad = set()
        if recon == "weno5":
            bad |= {"Explicit Euler", "SSP Runge-Kutta 2"}
        return bad

    def _update_scheme_warning(self, *_):
        errors, warnings = self._scheme_problems()
        bad = self._bad_time_schemes()
        from PyQt6.QtGui import QBrush, QColor
        for i in range(self.combo_time.count()):
            name = self.combo_time.itemText(i)
            self.combo_time.setItemData(i, QBrush(QColor("#b45309")) if name in bad else None, Qt.ItemDataRole.ForegroundRole)
            self.combo_time.setItemData(i, "Does not suit the selected reconstruction" if name in bad else "", Qt.ItemDataRole.ToolTipRole)
        text = "\n".join(("Not allowed: " + e) for e in errors) + ("\n" if errors and warnings else "") + "\n".join("Warning: " + w for w in warnings)
        self.label_scheme_warning.setText(text)
        self.label_scheme_warning.setVisible(bool(text))

    def _reconstruction_changed(self, *_):
        """Switch the time integrator to the default of the new reconstruction when the current one does not suit it, or when
        the case leaves it to the solver (time_scheme = auto)."""
        recon = self._recon_value()
        if getattr(self, "_time_follows_recon", False):
            self.combo_time.setCurrentText(self._TIME_FOR[recon])
        time = self.combo_time.currentText()
        weno = recon == "weno5"
        if weno and time in self._bad_time_schemes():
            self.combo_time.setCurrentText(self._TIME_FOR[recon])
            self._time_auto_set = True
        elif not weno and getattr(self, "_time_auto_set", False):
            if time == "SSP Runge-Kutta 3":
                self.combo_time.setCurrentText(self._TIME_FOR[recon])
            self._time_auto_set = False
        self.label_limiter.setVisible(recon == "muscl")
        self.combo_limiter.setVisible(recon == "muscl")
        self.label_bo.setVisible(recon != "none")
        self.combo_bo.setVisible(recon != "none")
        for w in self._optional_rows["weno_epsilon"]:
            w.setVisible(recon == "weno5")
        self._update_scheme_warning()

    def _browse_ibm_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Body file", str(ROOT_DIR), "Body files (*.dat *.txt *.csv *.stl);;All files (*)")
        if path:
            self.input_ibm_file.setText(path)

    def _browse_table(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "Values in time (columns t,value)", str(ROOT_DIR), "Tables (*.csv);;All files (*)")
        if path:
            edit.setText(path)

    def _browse_output_root(self):
        path = QFileDialog.getExistingDirectory(self, "Results folder", self.input_output_root.text() or os.path.join(ROOT_DIR, "results"))
        if path:
            self.input_output_root.setText(path)

    def _toggle_hot_start_inputs(self, checked):
        for w in self._hot_start_sub_widgets:
            w.setEnabled(checked)

    def _browse_hot_start_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select source checkpoint", "", "NumPy archives (*.npz)")
        if not path:
            return
        self.input_hot_start_file.setText(path)
        # Probe the file for grid metadata
        try:
            data = np.load(path, allow_pickle=False)
            has_meta = 'nx' in data and 'ny' in data and 'Lx' in data and 'Ly' in data
            if has_meta:
                nx_s = int(data['nx']); ny_s = int(data['ny'])
                Lx_s = float(data['Lx']); Ly_s = float(data['Ly'])
                self.lbl_hot_start_source_info.setText(
                    f"Source info:   {nx_s} × {ny_s},  Lx = {Lx_s},  Ly = {Ly_s}")
                self.lbl_hot_start_source_info.setStyleSheet(f"color: {COLORS['success']};")
                self.input_src_nx.setText(str(nx_s))
                self.input_src_ny.setText(str(ny_s))
            else:
                n_cells = data['U'].shape[0]
                self.lbl_hot_start_source_info.setText(
                    f"⚠  No metadata — enter source Nx / Ny below  "
                    f"(file has {n_cells} cells total).")
                self.lbl_hot_start_source_info.setStyleSheet(f"color: {COLORS['warning']};")
            for w in self._fallback_widgets:
                w.setVisible(not has_meta)
        except Exception as e:
            self.lbl_hot_start_source_info.setText(f"⚠  Could not read file: {e}")
            self.lbl_hot_start_source_info.setStyleSheet(f"color: {COLORS['error']};")

    def _update_hot_start_target_info(self):
        try:
            nx = int(self.input_nx.text())
            ny = int(self.input_ny.text())
            nz = int(self.input_nz.text() or 1)
            dims = f"{nx} × {ny}" + (f" × {nz}" if nz > 1 else "")
            self.lbl_hot_start_target_info.setText(f"Target mesh:   {dims}")
        except ValueError:
            self.lbl_hot_start_target_info.setText("Target mesh:   —")

    def _update_eos_ui(self, text):
        visible = (text == "Stiffened Gas")
        self.label_p_inf.setVisible(visible); self.input_p_inf.setVisible(visible)

    _BC_LABELS = {
        "Inviscid Wall (Slip)": "wall", "Viscous Wall (No-Slip)": "no_slip", "Moving Wall": "moving_wall", 
        "Velocity Inlet": "vel_inlet", "Mass Flow Inlet": "massflow_inlet", 
        "Pressure Outlet": "outlet",
        "Transmissive": "transmissive", 
        "Non-Reflecting Outlet": "nonreflecting",
        "Periodic": "periodic",
    }

    def _apply_test_case_defaults(self, name):
        defaults = _gui_values(case_defaults(name))
        self._case_has_blend = float(defaults.get("shock_blend", 0.2)) > 0
        self._release_mesh_limits()   # the case loads into the free settings; the limits go back on below
        self._time_follows_recon = False
        def set_combo(combo, text):
            idx = combo.findText(str(text))
            if idx >= 0: combo.setCurrentIndex(idx)
            elif combo.isEditable(): combo.setEditText(str(text))
        setters = {
            'Lx': lambda v: self.input_Lx.setText(str(v)), 'Ly': lambda v: self.input_Ly.setText(str(v)),
            'nx': lambda v: self.input_nx.setText(str(v)), 'ny': lambda v: self.input_ny.setText(str(v)),
            'nz': lambda v: self.input_nz.setText(str(v)), 'Lz': lambda v: self.input_Lz.setText(str(v)),
            'bc_zmin': lambda v: set_combo(self.bc_zmin, v), 'bc_zmax': lambda v: set_combo(self.bc_zmax, v),
            'gz': lambda v: self.input_gz.setText(str(v)), 'ibm_cz': lambda v: self.input_cz.setText(str(v)),
            'eos_type': lambda v: set_combo(self.eos_combo, v), 'p_inf': lambda v: self.input_p_inf.setText(str(v)),
            'gamma': lambda v: self.input_gamma.setText(str(v)), 'mu': lambda v: self.input_mu.setText(str(v)),
            'pr': lambda v: self.input_pr.setText(str(v)), 'reynolds': lambda v: self.input_reynolds.setText(str(v)), 'cfl': lambda v: self.input_cfl.setText(str(v)),
            't_end': lambda v: self.input_t_end.setText(str(v)), 'save_interval': lambda v: self.input_save_interval.setText(str(v)),
            'use_channel_wall_model': lambda v: self.check_channel_wall.setChecked(bool(v)),
            'use_les': lambda v: self.check_les.setChecked(bool(v)),
            'use_viscous': lambda v: self.check_viscous.setChecked(bool(v)), 'bc_xmin': lambda v: set_combo(self.bc_xmin, v),
            'bc_xmax': lambda v: set_combo(self.bc_xmax, v), 'bc_ymin': lambda v: set_combo(self.bc_ymin, v),
            'bc_ymax': lambda v: set_combo(self.bc_ymax, v), 'riemann_solver': lambda v: set_combo(self.combo_riemann, v),
            'time_scheme': lambda v: set_combo(self.combo_time, v), 'u_in': lambda v: self.input_u_in.setText(str(v)),
            'p0_in': lambda v: self.input_p0_in.setText(str(v)),
            'T0_in': lambda v: self.input_T0_in.setText(str(v)),
            'rho_in': lambda v: self.input_rho_in.setText(str(v)), 'p_out': lambda v: self.input_p_out.setText(str(v)),
            'use_bodyforce': lambda v: self.check_bodyforce.setChecked(bool(v)), 'gx': lambda v: self.input_gx.setText(str(v)),
            'gy': lambda v: self.input_gy.setText(str(v)), 'resume': lambda v: self.check_resume.setChecked(bool(v)),
            'use_mpi': lambda v: self.check_mpi.setChecked(bool(v)), 'n_cpus': lambda v: self.spin_ncpus.setValue(int(v)),
            'use_ibm': lambda v: self.check_ibm.setChecked(bool(v)), 'ibm_shape': lambda v: set_combo(self.combo_shape, v),
            'ibm_radius': lambda v: self.input_radius.setText(str(v)), 'ibm_cx': lambda v: self.input_cx.setText(str(v)),
            'ibm_cy': lambda v: self.input_cy.setText(str(v)),
            'ibm_wall_model': lambda v: set_combo(self.combo_wall_model, v),
            'les_model': lambda v: set_combo(self.combo_les, v),
            'turbulence_model': lambda v: set_combo(self.combo_turbulence, v),
            'turbulence_intensity': lambda v: self.input_intensity.setText(str(v)),
            'turbulence_viscosity_ratio': lambda v: self.input_viscosity_ratio.setText(str(v)),
            'muscl_limiter': lambda v: set_combo(self.combo_limiter, self._limiter_label(v)),
            'boundary_order': lambda v: self.combo_bo.setCurrentIndex(0 if int(v) == 2 else 1),
            'shock_blend': lambda v: self.check_blend.setChecked(float(v) > 0),
            'viscous_gradient': lambda v: set_combo(self.combo_gradient, v),
            'use_amr':                lambda v: self.check_amr.setChecked(bool(v)),
            'amr_max_level':          lambda v: self.input_amr_max_level.setText(str(v)),
            'amr_indicator':          lambda v: self.input_amr_indicator.setText(str(v)),
            'amr_criterion':          lambda v: self.input_amr_criterion.setText(str(v)),
            'amr_refine_threshold':   lambda v: self.input_amr_refine_thr.setText(str(v)),
            'amr_derefine_threshold': lambda v: self.input_amr_derefine_thr.setText(str(v)),
            'amr_refine_every':       lambda v: self.input_amr_refine_every.setText(str(v)),
            'amr_init_levels':        lambda v: self.input_amr_init_levels.setText(str(v)),
            'amr_diffusion':          lambda v: self.input_amr_diffusion.setText(str(v)),
        }
        setters['flux_quadrature'] = lambda v: set_combo(self.combo_quadrature, str(v).lower())
        setters['positivity_fallback'] = lambda v: self.check_positivity.setChecked(str(v).strip().lower() in ("1", "true", "yes", "on"))
        for key, value in defaults.items():
            if key in setters: setters[key](value)
        for key, *_ in BODY_KEYS:   # every case resets them (the solver's default when the case has none)
            self._body_rows[key][1].setText(str(defaults.get(key, "")))
        for key, *_ in OPTIONAL_KEYS:
            self._optional_rows[key][1].setText(str(defaults.get(key, "")))
        self._ibm_file_case = str(defaults.get("ibm_file", ""))
        self.input_ibm_file.setText(self._ibm_file_case)
        self.input_v_in.setText(str(defaults.get("v_in", "0.0")))
        self.input_amr_force_box.setText(str(defaults.get("amr_force_box", "")))
        for key, combo, value in (("device", self.combo_device, "cpu"), ("gpu_precision", self.combo_precision, "mixed"), ("vtk_format", self.combo_vtk, "binary")):
            combo.setCurrentText(str(defaults.get(key, value)).lower())
        for key, edit in self._text_edits():
            edit.setText(str(defaults.get(key, "")))
            self._case_text[key] = edit.text()
        self.check_source.setChecked(any(self._case_text[key].strip() not in ("", "0", "0.0") for key, *_ in SOURCE_KEYS))
        self.check_tables.setChecked(any(self._case_text[key].strip() for key, _ in TABLE_KEYS))
        if 'reconstruction' in defaults:   # one drop-down: none is the 1st-order choice
            self._set_recon(defaults['reconstruction'])
        # the list has no "auto": show the integrator it stands for, not the one of the case selected before
        if str(defaults.get("time_scheme", "")).lower() == "auto":
            self._time_follows_recon = True
            self.combo_time.setCurrentText(self._TIME_FOR[self._recon_value()])
        self._remember_case()
        self._limit_to_file_mesh()

    def _apply_initial_defaults(self):
        self._apply_test_case_defaults(self.combo_testcase.currentText())
        self._toggle_viscous_inputs(self.check_viscous.isChecked())
        self._toggle_bodyforce_inputs(self.check_bodyforce.isChecked())
        self._toggle_mpi_inputs(self.check_mpi.isChecked())
        self._toggle_ibm_inputs(self.check_ibm.isChecked())
        self._update_bc_inputs()
        self._update_eos_ui(self.eos_combo.currentText())
        self._reconstruction_changed()
        self._update_scheme_warning()
        self._toggle_hot_start_inputs(self.check_hot_start.isChecked())
        self._update_hot_start_target_info()
        self._toggle_amr_inputs(self.check_amr.isChecked())
        self._update_dim_inputs()

    def restore_params(self, params: dict) -> None:
        """Restore the setup controls from a workbench state without starting a run."""
        if not isinstance(params, dict):
            return
        values = _gui_values(params)
        case = str(values.get("test_case", self.combo_testcase.currentText()))
        case = RENAMED_CASES.get(case, case)
        if self.combo_testcase.findText(case) >= 0:
            self.combo_testcase.setCurrentText(case)  # load that case's defaults before its saved overrides

        text_fields = {
            "Lx": self.input_Lx, "Ly": self.input_Ly, "Lz": self.input_Lz, "nx": self.input_nx, "ny": self.input_ny,
            "nz": self.input_nz, "gamma": self.input_gamma, "p_inf": self.input_p_inf, "mu": self.input_mu, "pr": self.input_pr,
            "reynolds": self.input_reynolds,
            "gx": self.input_gx, "gy": self.input_gy, "gz": self.input_gz, "u_in": self.input_u_in, "rho_in": self.input_rho_in,
            "p0_in": self.input_p0_in, "T0_in": self.input_T0_in,
            "p_out": self.input_p_out, "cfl": self.input_cfl, "t_end": self.input_t_end, "save_interval": self.input_save_interval,
            "ibm_radius": self.input_radius, "ibm_cx": self.input_cx, "ibm_cy": self.input_cy, "ibm_cz": self.input_cz,
            "amr_max_level": self.input_amr_max_level, "amr_criterion": self.input_amr_criterion,
            "amr_refine_threshold": self.input_amr_refine_thr, "amr_derefine_threshold": self.input_amr_derefine_thr,
            "amr_refine_every": self.input_amr_refine_every, "amr_init_levels": self.input_amr_init_levels,
            "amr_diffusion": self.input_amr_diffusion, "hot_start_file": self.input_hot_start_file,
            "hot_start_src_nx": self.input_src_nx, "hot_start_src_ny": self.input_src_ny,
            "turbulence_intensity": self.input_intensity, "turbulence_viscosity_ratio": self.input_viscosity_ratio,
        }
        text_fields.update(self._body_edits() + self._optional_edits() + self._text_edits())
        text_fields.update({"v_in": self.input_v_in, "amr_force_box": self.input_amr_force_box})
        for key, widget in text_fields.items():
            if key in values:
                widget.setText(str(values[key]))

        bool_fields = {"use_channel_wall_model": self.check_channel_wall, "use_les": self.check_les, "use_viscous": self.check_viscous, "use_bodyforce": self.check_bodyforce, "resume": self.check_resume,
                       "use_mpi": self.check_mpi, "use_ibm": self.check_ibm, "use_hot_start": self.check_hot_start,
                       "use_amr": self.check_amr}
        for key, widget in bool_fields.items():
            if key in values:
                value = values[key]
                widget.setChecked(value.strip().lower() in ("1", "true", "yes", "on") if isinstance(value, str) else bool(value))

        combo_fields = {"eos_type": self.eos_combo, "bc_xmin": self.bc_xmin, "bc_xmax": self.bc_xmax, "bc_ymin": self.bc_ymin,
                        "bc_ymax": self.bc_ymax, "bc_zmin": self.bc_zmin, "bc_zmax": self.bc_zmax,
                        "riemann_solver": self.combo_riemann, "time_scheme": self.combo_time, "muscl_limiter": self.combo_limiter, "les_model": self.combo_les,
                        "turbulence_model": self.combo_turbulence, "ibm_wall_model": self.combo_wall_model, "viscous_gradient": self.combo_gradient,
                        "device": self.combo_device, "gpu_precision": self.combo_precision, "vtk_format": self.combo_vtk,
                        "ibm_shape": self.combo_shape}
        for key, combo in combo_fields.items():
            if key in values:
                value = str(values[key])
                index = combo.findText(value)
                if index >= 0:
                    combo.setCurrentIndex(index)
                    if key == "time_scheme":
                        self._time_follows_recon = False
                elif combo.isEditable():
                    combo.setEditText(value)
        if "reconstruction" in values:
            self._set_recon(values["reconstruction"])
        if "boundary_order" in values:
            self.combo_bo.setCurrentIndex(0 if int(values["boundary_order"]) == 2 else 1)
        if "shock_blend" in values:
            text = str(values["shock_blend"])
            self.check_blend.setChecked(text == "auto" or float(text) > 0)
        if "flux_quadrature" in values:
            self.combo_quadrature.setCurrentText(str(values["flux_quadrature"]).lower())
        if "positivity_fallback" in values:
            value = values["positivity_fallback"]
            self.check_positivity.setChecked(value.strip().lower() in ("1", "true", "yes", "on") if isinstance(value, str) else bool(value))
        if "amr_indicator" in values:
            self.input_amr_indicator.setText(str(values["amr_indicator"]))
        if values.get("output_root"):
            self.input_output_root.setText(str(values["output_root"]))
        if any(key in values for key, *_ in SOURCE_KEYS):
            self.check_source.setChecked(any(str(values.get(key, "0")).strip() not in ("", "0", "0.0") for key, *_ in SOURCE_KEYS))
        if any(key in values for key, _ in TABLE_KEYS):
            self.check_tables.setChecked(any(str(values.get(key, "")).strip() for key, _ in TABLE_KEYS))
        if "n_cpus" in values:
            self.spin_ncpus.setValue(int(values["n_cpus"]))
        self._toggle_viscous_inputs(self.check_viscous.isChecked())
        self._toggle_bodyforce_inputs(self.check_bodyforce.isChecked())
        self._toggle_mpi_inputs(self.check_mpi.isChecked())
        self._toggle_ibm_inputs(self.check_ibm.isChecked())
        self._toggle_hot_start_inputs(self.check_hot_start.isChecked())
        self._toggle_amr_inputs(self.check_amr.isChecked())
        self._update_dim_inputs()
        self._reconstruction_changed()
        self._limit_to_file_mesh()

    def save_ui_state(self) -> dict:
        """Capture raw setup controls as well as typed parameters, including fields currently being edited."""
        controls = {}
        for name, widget in vars(self).items():
            if isinstance(widget, IndicatorBox):
                controls[name] = widget.text()
            elif isinstance(widget, QLineEdit):
                controls[name] = widget.text()
            elif isinstance(widget, QCheckBox):
                controls[name] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                controls[name] = widget.currentText()
            elif isinstance(widget, QSpinBox):
                controls[name] = widget.value()
        return controls

    def restore_ui_state(self, controls: dict) -> None:
        """Restore raw control contents without validating or launching the solver."""
        if not isinstance(controls, dict):
            return
        case = str(controls.get("combo_testcase", ""))
        case = RENAMED_CASES.get(case, case)
        if self.combo_testcase.findText(case) >= 0:
            self.combo_testcase.setCurrentText(case)
        for name, value in controls.items():
            if name == "combo_testcase":
                continue
            widget = getattr(self, name, None)
            if isinstance(widget, IndicatorBox):
                widget.setText(str(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                index = widget.findText(str(value))
                if index >= 0:
                    widget.setCurrentIndex(index)
                    if name == "combo_time":
                        self._time_follows_recon = False
                elif widget.isEditable():
                    widget.setEditText(str(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
        self._toggle_viscous_inputs(self.check_viscous.isChecked())
        self._toggle_bodyforce_inputs(self.check_bodyforce.isChecked())
        self._toggle_mpi_inputs(self.check_mpi.isChecked())
        self._toggle_ibm_inputs(self.check_ibm.isChecked())
        self._toggle_hot_start_inputs(self.check_hot_start.isChecked())
        self._toggle_amr_inputs(self.check_amr.isChecked())
        self._update_dim_inputs()
        self._reconstruction_changed()
        self._limit_to_file_mesh()

    def _error(self, title, text):
        """A message box for a rejected input, unless the dialog is only being read (peek_params)."""
        if not getattr(self, "_quiet", False):
            QMessageBox.critical(self, title, text)

    def set_file_mesh(self, mesh: dict | None) -> None:
        """An unstructured mesh in place of the Cartesian one: {"mesh_file": path, "patches": {boundary: condition}},
        {"problem": why} while there is none to run on, or None for the mesh of this form."""
        self.file_mesh = dict(mesh) if mesh is not None else None
        self._release_mesh_limits()
        self._limit_to_file_mesh()
        self._update_bc_inputs()
        self.file_mesh_changed.emit()

    def _limiter_label(self, value) -> str:
        """The limiter list's entry for a solver value, which is case-insensitive and may be written vanleer."""
        text = "Van Leer" if str(value).lower().replace(" ", "") == "vanleer" else str(value)
        idx = self.combo_limiter.findText(text, Qt.MatchFlag.MatchFixedString)
        return self.combo_limiter.itemText(idx) if idx >= 0 else text

    def _limit_to_file_mesh(self) -> None:
        """With a file mesh, the settings the solver refuses or does not read on it show what will run, greyed."""
        self._update_gradient_choice()
        if self.file_mesh is None:
            return
        def note(widget):
            enabled, tip = widget.isEnabled(), widget.toolTip()
            self._mesh_saved.append(lambda: (widget.setEnabled(enabled), widget.setToolTip(tip)))
            widget.setEnabled(False)
            widget.setToolTip("Not available on a file mesh")
        def put(getter, setter, value):
            old = getter()
            if old != value:
                self._mesh_saved.append(lambda: setter(old))
                setter(value)
        # AMR and the immersed body belong to the Geometry node's mesh (their tabs are hidden in the workbench)
        for box in (self.check_amr, self.check_ibm, self.check_les, self.check_bodyforce, self.check_hot_start,
                    self.check_positivity, self.check_source):
            put(box.isChecked, box.setChecked, False)
        put(self.combo_turbulence.currentText, self.combo_turbulence.setCurrentText, "none")
        put(self.combo_quadrature.currentText, self.combo_quadrature.setCurrentText, "midpoint")
        put(self.combo_device.currentText, self.combo_device.setCurrentText, "cpu")
        # A file mesh runs the symmetric limiters only (one coefficient per cell and variable)
        for name in ("Koren", "Superbee"):
            item = self.combo_limiter.model().item(self.combo_limiter.findText(name))
            item.setEnabled(False)
            self._mesh_saved.insert(0, lambda item=item: item.setEnabled(True))
        if self.combo_limiter.currentText() in ("Koren", "Superbee"):
            put(self.combo_limiter.currentText, self.combo_limiter.setCurrentText, "Auto")
        texts = {value: text for text, value in self._RECON_LABELS.items()}
        if self._recon_value() == "weno5":
            put(self.combo_recon.currentText, self.combo_recon.setCurrentText, texts["muscl"])
        item = self.combo_recon.model().item(self.combo_recon.findText(texts["weno5"]))
        item.setEnabled(False)
        self._mesh_saved.insert(0, lambda: item.setEnabled(True))   # before the choice that needs it comes back
        for widget in (self.check_les, self.combo_turbulence, self.group_bodyforce, self.group_source, self.check_positivity, self.combo_quadrature,
                       self.combo_device):
            note(widget)
        hot = self.tabs.indexOf(self.hotstart_tab)
        self.tabs.setTabEnabled(hot, False)
        self._mesh_saved.append(lambda: self.tabs.setTabEnabled(hot, True))
        self._update_scheme_warning()

    def _update_gradient_choice(self) -> None:
        """The viscous gradients are a choice on a file mesh only: without one the list is greyed and says so."""
        on, combo = self.file_mesh is not None, self.combo_gradient
        if not on and combo.currentIndex() >= 0:
            self._gradient_choice = combo.currentIndex()
            combo.setCurrentIndex(-1)
        elif on and combo.currentIndex() < 0:
            combo.setCurrentIndex(self._gradient_choice)
        combo.setEnabled(on)

    def _release_mesh_limits(self) -> None:
        """Give back what _limit_to_file_mesh changed: the settings and their enabled state."""
        saved, self._mesh_saved = self._mesh_saved, []
        for restore in saved:
            restore()

    def apply_geometry(self, values: dict) -> None:
        """Set the mesh size and the boundary conditions from another page: keys nx, ny, bc_xmin / right / bottom / top / front / back
        (solver names, e.g. 'wall'); the fields are the only copy, so what is set here is what the run uses."""
        labels = {v: k for k, v in self._BC_LABELS.items()}
        for key, edit in (("nx", self.input_nx), ("ny", self.input_ny), ("nz", self.input_nz)):
            if key in values:
                edit.setText(str(int(values[key])))
        for key, edit in (("Lx", self.input_Lx), ("Ly", self.input_Ly), ("Lz", self.input_Lz), ("ibm_radius", self.input_radius),
                          ("ibm_cx", self.input_cx), ("ibm_cy", self.input_cy), ("ibm_cz", self.input_cz), ("ibm_file", self.input_ibm_file)
                          ) + self._amr_edits() + self._body_edits() + self._optional_edits():
            if key in values:
                edit.setText(str(values[key]))
        if "use_amr" in values:
            self.check_amr.setChecked(str(values["use_amr"]).lower() in ("1", "true", "yes", "on"))
        if "amr_indicator" in values:
            self.input_amr_indicator.setText(str(values["amr_indicator"]))
        if "use_ibm" in values:
            self.check_ibm.setChecked(bool(values["use_ibm"]))
        if "ibm_shape" in values:
            self.combo_shape.setCurrentText(str(values["ibm_shape"]))
        for side in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
            if f"bc_{side}" in values:
                combo = getattr(self, f"bc_{side}")
                i = combo.findText(labels.get(values[f"bc_{side}"], values[f"bc_{side}"]))
                if i >= 0:
                    combo.setCurrentIndex(i)

    def _body_edits(self) -> tuple:
        return tuple((key, self._body_rows[key][1]) for key, *_ in BODY_KEYS)

    def _text_edits(self) -> tuple:
        """The sources and the time tables: the fields sent only when they differ from the case (a relative file name belongs to the case)."""
        return tuple((key, self._source_rows[key][1]) for key, *_ in SOURCE_KEYS) + tuple((key, self._table_rows[key][1]) for key, _ in TABLE_KEYS)

    def _optional_edits(self) -> tuple:
        return tuple((key, self._optional_rows[key][1]) for key, *_ in OPTIONAL_KEYS)

    def _amr_edits(self) -> tuple:
        return (("amr_max_level", self.input_amr_max_level), ("amr_init_levels", self.input_amr_init_levels),
                ("amr_criterion", self.input_amr_criterion), ("amr_refine_threshold", self.input_amr_refine_thr),
                ("amr_derefine_threshold", self.input_amr_derefine_thr), ("amr_diffusion", self.input_amr_diffusion),
                ("amr_refine_every", self.input_amr_refine_every), ("amr_force_box", self.input_amr_force_box))

    def bc_values(self) -> dict:
        """The boundary conditions as the fields hold them now (solver names), valid or not."""
        return {f"bc_{s}": self._BC_LABELS[getattr(self, f"bc_{s}").currentText()] for s in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")}

    def geometry_values(self) -> dict:
        """The geometry fields as strings, as they stand (valid or not): domain, mesh, body and the sides."""
        v = {"Lx": self.input_Lx.text(), "Ly": self.input_Ly.text(), "Lz": self.input_Lz.text(), "nx": self.input_nx.text(),
             "ny": self.input_ny.text(), "nz": self.input_nz.text(), "use_ibm": str(self.check_ibm.isChecked()).lower(),
             "ibm_shape": self.combo_shape.currentText(), "ibm_radius": self.input_radius.text(), "ibm_cx": self.input_cx.text(),
             "ibm_cy": self.input_cy.text(), "ibm_cz": self.input_cz.text()}
        v.update(self.bc_values())
        v["use_amr"] = str(self.check_amr.isChecked()).lower()
        v["amr_indicator"] = self.input_amr_indicator.text()
        v.update({key: edit.text() for key, edit in self._amr_edits()})
        v.update({key: edit.text() for key, edit in self._body_edits() + self._optional_edits()})
        v["ibm_file"] = self.input_ibm_file.text()
        return v

    def bc_choices(self) -> dict:
        """{label shown: solver name} of the boundary conditions."""
        return dict(self._BC_LABELS)

    def peek_params(self):
        """The parameters as they stand, or None if some input is invalid, without any message box (for previews)."""
        self._quiet = True
        try:
            return dict(self.sim_params) if self._collect_params() else None
        finally:
            self._quiet = False

    def _collect_params(self):
        """Read every field into ``self.sim_params``; show an error and return False if invalid."""
        if self.check_amr.isChecked() and not self.input_amr_indicator.text():
            self._error("Input Error", "Tick at least one variable of the AMR indicator.")
            return False
        try:
            self.sim_params = {
                'test_case': self.combo_testcase.currentText(),
                'Lx': float(self.input_Lx.text()), 'Ly': float(self.input_Ly.text()),
                'nx': int(self.input_nx.text()), 'ny': int(self.input_ny.text()),
                'nz': int(self.input_nz.text()), 'Lz': float(self.input_Lz.text()),
                'bc_zmin': self._BC_LABELS[self.bc_zmin.currentText()],
                'bc_zmax': self._BC_LABELS[self.bc_zmax.currentText()],
                'gz': float(self.input_gz.text()), 'ibm_cz': float(self.input_cz.text()),
                'eos_type': self.eos_combo.currentText(), 'gamma': float(self.input_gamma.text()),
                'p_inf': float(self.input_p_inf.text()) if self.eos_combo.currentText() == "Stiffened Gas" else 0.0,
                'bc_xmin': self._BC_LABELS[self.bc_xmin.currentText()],
                'bc_xmax': self._BC_LABELS[self.bc_xmax.currentText()],
                'bc_ymin': self._BC_LABELS[self.bc_ymin.currentText()],
                'bc_ymax': self._BC_LABELS[self.bc_ymax.currentText()],
                'riemann_solver': self.combo_riemann.currentText(),
                'time_scheme': self.combo_time.currentText(),
                'cfl': float(self.input_cfl.text()), 't_end': float(self.input_t_end.text()),
                'save_interval': int(self.input_save_interval.text()),
                'use_channel_wall_model': (self.check_viscous.isChecked() and self.check_les.isChecked()
                                           and self.check_channel_wall.isChecked()),
                'use_les': self.check_viscous.isChecked() and self.check_les.isChecked(),
                'use_viscous': self.check_viscous.isChecked(), 'mu': float(self.input_mu.text()),
                'reynolds': (float(self.input_reynolds.text())
                             if self.check_viscous.isChecked() and self.check_ibm.isChecked() and self.file_mesh is None else 0.0),
                'pr': float(self.input_pr.text()), 'u_in': _number_or_expression(self.input_u_in.text()),
                'rho_in': float(self.input_rho_in.text()), 'p_out': float(self.input_p_out.text()),
                'use_bodyforce': self.check_bodyforce.isChecked(), 'gx': float(self.input_gx.text()),
                'gy': float(self.input_gy.text()), 'resume': self.check_resume.isChecked(),
                'use_mpi': self.check_mpi.isChecked(), 'n_cpus': self.spin_ncpus.value(),
                'use_ibm': self.check_ibm.isChecked(), 'ibm_shape': self.combo_shape.currentText(),
                'ibm_radius': float(self.input_radius.text()), 'ibm_cx': float(self.input_cx.text()),
                'ibm_cy': float(self.input_cy.text()),
                'muscl_limiter': self.combo_limiter.currentText(),
                'les_model': self.combo_les.currentText(),
                'turbulence_model': self.combo_turbulence.currentText() if self.check_viscous.isChecked() else 'none',
                'turbulence_intensity': float(self.input_intensity.text()),
                'turbulence_viscosity_ratio': float(self.input_viscosity_ratio.text()),
                'ibm_wall_model': (self.combo_wall_model.currentText() if self.check_viscous.isChecked()
                                   and self.check_les.isChecked() and self.check_ibm.isChecked() else 'resolved'),
                'reconstruction': self._recon_value(),
                'boundary_order': self._boundary_order(),
                'use_hot_start': self.check_hot_start.isChecked(),
                'hot_start_file': self.input_hot_start_file.text(),
                'hot_start_src_nx': int(self.input_src_nx.text()) if self.input_src_nx.text() else 0,
                'hot_start_src_ny': int(self.input_src_ny.text()) if self.input_src_ny.text() else 0,
                'use_amr':                self.check_amr.isChecked(),
                'amr_max_level':          int(self.input_amr_max_level.text()),
                'amr_indicator':          self.input_amr_indicator.text().strip(),
                'amr_criterion':          float(self.input_amr_criterion.text()),
                'amr_refine_threshold':   float(self.input_amr_refine_thr.text()),
                'amr_derefine_threshold': float(self.input_amr_derefine_thr.text()),
                'amr_refine_every':       int(self.input_amr_refine_every.text()),
                'amr_init_levels':        int(self.input_amr_init_levels.text()),
                'amr_diffusion':          int(self.input_amr_diffusion.text()),
                'flux_quadrature':        self.combo_quadrature.currentText(),
                'positivity_fallback':    self.check_positivity.isChecked(),
                'amr_force_box':          self.input_amr_force_box.text().strip(),
                'v_in':                   _number_or_expression(self.input_v_in.text().strip() or "0"),
                'device':                 self.combo_device.currentText(),
                'gpu_precision':          self.combo_precision.currentText(),
                'vtk_format':             self.combo_vtk.currentText(),
            }
            force_box(self.sim_params['amr_force_box'], self._is_3d())
            # Ticked, the threshold is the case's or the solver's "auto" (it depends on the mesh and the reconstruction).
            if not self.check_blend.isChecked():
                self.sim_params['shock_blend'] = 0.0
            elif not self._case_has_blend:
                self.sim_params['shock_blend'] = "auto"
            if self.sim_params['reynolds'] > 0.0:   # it sets the viscosity: the solver remarks on a mu beside it
                del self.sim_params['mu']
            # an empty field stands for the solver's default, which is sent only where the case sets another value
            case = case_defaults(self.sim_params["test_case"])
            for key, edit in self._body_edits() + self._optional_edits():
                text, default = edit.text().strip(), baseline_defaults().get(key, "")
                if text and not (key == "weno_epsilon" and self._recon_value() != "weno5"):
                    self.sim_params[key] = int(text) if key == "max_steps" else float(text)
                elif not text and case.get(key, default) != default:
                    self.sim_params[key] = default
            tables = {key for key, _ in TABLE_KEYS}
            for key, edit in self._text_edits():
                on = self.check_tables if key in tables else self.check_source
                none = "" if key in tables else "0"
                text = edit.text().strip() if on.isChecked() else none
                if (text or none) != (self._case_text.get(key, "").strip() or none):
                    self.sim_params[key] = text or none
            if self.input_output_root.text().strip():
                self.sim_params["output_root"] = self.input_output_root.text().strip()
            file_name = self.input_ibm_file.text().strip()
            if (self.check_ibm.isChecked() and self.combo_shape.currentText().strip().lower() in ("airfoil", "surface")
                    and file_name and file_name != self._ibm_file_case):
                self.sim_params['ibm_file'] = file_name
            if self.file_mesh is not None:
                if "problem" in self.file_mesh:
                    self._error("Config Error", self.file_mesh["problem"])
                    return False
                # The file holds the mesh and its dimension, and takes no immersed body and no refinement; the solver
                # refuses what else it cannot run on it.
                if "total_inlet" in self.file_mesh["patches"].values():
                    self.sim_params.update(p0_in=float(self.input_p0_in.text()), T0_in=float(self.input_T0_in.text()))
                self.sim_params.update(mesh_file=self.file_mesh["mesh_file"], nz=1, use_ibm=False, use_amr=False)
                self.sim_params.pop("ibm_file", None)
                self.sim_params["viscous_gradient"] = (self.combo_gradient.currentText() if self.check_viscous.isChecked()
                                                       else "linear")
                self.sim_params.update({f"patch.{name}": bc for name, bc in self.file_mesh["patches"].items()})
            if self.sim_params['nz'] < 1:
                self._error( "Config Error", "Nz must be at least 1 (1 = 2-D).")
                return False
            scheme_errors, _ = self._scheme_problems()
            if scheme_errors and self.file_mesh is None:
                self._error("Config Error", "\n".join(scheme_errors))
                return False
            for a, b in (('bc_xmin', 'bc_xmax'), ('bc_ymin', 'bc_ymax'), ('bc_zmin', 'bc_zmax')):
                if (self.sim_params[a] == 'periodic') != (self.sim_params[b] == 'periodic'):
                    self._error( "Config Error",
                                         f"{a} / {b}: periodic must be set on both sides or neither.")
                    return False
            if self.sim_params['use_hot_start']:
                hs_path = self.sim_params['hot_start_file']
                if not hs_path or not os.path.isfile(hs_path):
                    self._error( "Config Error",
                                         "Solution Mapping is enabled but no valid .npz file was selected.")
                    return False
                if any(w.isVisible() for w in self._fallback_widgets):
                    nx_ov = self.sim_params['hot_start_src_nx']
                    ny_ov = self.sim_params['hot_start_src_ny']
                    if nx_ov <= 0 or ny_ov <= 0:
                        self._error( "Config Error",
                                             "Source Nx and Ny must be positive integers.")
                        return False
            return True
        except ValueError:
            bad = self.invalid_fields()
            self._error("Input Error", "\n".join(text for _, text in bad) or "Please check all fields.")
            if bad and not getattr(self, "_quiet", False):
                show_field(bad[0][0], self)
            return False


    def _check_case(self, report_ok=False):
        """Run ``fenice --check-case`` on the form: an error stops it, warnings are asked about once. Returns False if the user stops at the findings."""
        if not self._collect_params():
            return False
        found = check_run(self.sim_params)
        errors = [message for level, message in found if level == "error"]
        if errors and not report_ok:   # the solver would refuse it
            QMessageBox.information(self, "Fenice", "\n".join(errors))
            return False
        if not found or (not report_ok and found == self._accepted_findings):
            if report_ok:
                QMessageBox.information(self, "Check case", "Nothing found.")
            return True
        text = "\n".join(f"- {message}" for _, message in found)
        if report_ok:
            QMessageBox.warning(self, "Check case", text)
            return True
        box = QMessageBox(QMessageBox.Icon.Warning, "Check case", text + "\n\nRun anyway?", parent=self)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return False
        self._accepted_findings = found   # the same ones are not asked about again
        return True

    def validate_and_accept(self):
        if self._collect_params() and self._check_case():
            self.accept()

    def _save_as_case(self):
        """Save the configured run as a new case folder (cases/<name>/case.toml)."""
        if not self._collect_params():
            return
        name, ok = QInputDialog.getText(self, "Save as case",
                                        "Name of the new case (it is written to cases/<name>/case.toml):",
                                        text=f"{self.combo_testcase.currentText()} (copy)")
        name = name.strip()
        if not ok or not name:
            return
        try:
            path = save_case(self.sim_params, name)
        except RuntimeError as exc:
            QMessageBox.critical(self, "Save as case", str(exc))
            return
        self._reload_case_list(select=name)
        QMessageBox.information(self, "Save as case",
                                f"Saved the case '{name}' to\n{path}\n\nEdit the file to change its initial "
                                "conditions; it now appears in the test-case list.")

    def _reload_case_list(self, select=None):
        current = select or self.combo_testcase.currentText()
        self.combo_testcase.blockSignals(True)
        self.combo_testcase.clear()
        self._fill_case_combo()
        self.combo_testcase.blockSignals(False)
        idx = self.combo_testcase.findText(current)
        self.combo_testcase.setCurrentIndex(max(idx, 0))
        self._apply_test_case_defaults(self.combo_testcase.currentText())
