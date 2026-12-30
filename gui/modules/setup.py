"""Solver module: the setup dialog (case, physics, numerics, output, processor or graphics card, MPI) as the editor of a solver node.

The geometry (domain, mesh, immersed body, the boundary condition of each side) is not edited here: it belongs to the Geometry node,
which writes into the hidden fields of each connected Solver page, or to the Mesh file node, which gives it an unstructured mesh. A shared Geometry node can write the same geometry into several
Solver pages; each page keeps the parameter values its run reads. The node's face carries Run / Stop, the Low-Mach switch and the
monitor interval.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (QDialogButtonBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QSlider, QSpinBox, QVBoxLayout,
                             QWidget)

from gui.modules import ModuleSpec, Port
from gui.project import IDLE, RUNNING
from gui.solver import force_box
from gui.theme import COLORS

LOW_MACH, PLAIN = "HLLC (Low-Mach Thornber)", "HLLC"


class Switch(QSlider):
    """A two-position slider (inactive / active): a click anywhere, or the space bar, moves it to the other end."""

    toggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setRange(0, 1)
        self.setFixedSize(40, 22)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(f"QSlider::groove:horizontal {{ height: 10px; border-radius: 5px; background: {COLORS['border_strong']}; }}"
                           f"QSlider::sub-page:horizontal {{ border-radius: 5px; background: {COLORS['primary']}; }}"
                           f"QSlider::handle:horizontal {{ width: 18px; margin: -5px 0; border-radius: 9px; background: {COLORS['bg_surface']};"
                           f" border: 1px solid {COLORS['primary']}; }}"
                           f"QSlider:disabled::sub-page:horizontal {{ background: {COLORS['disabled_bg']}; }}")
        self.valueChanged.connect(lambda v: self.toggled.emit(bool(v)))

    def isChecked(self) -> bool:
        return self.value() == 1

    def setChecked(self, on: bool) -> None:
        self.setValue(1 if on else 0)

    def mousePressEvent(self, event) -> None:
        if self.isEnabled() and event.button() == Qt.MouseButton.LeftButton:
            self.setChecked(not self.isChecked())
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.setChecked(not self.isChecked())
        else:
            super().keyPressEvent(event)


def _make(project):
    from gui.setup_dialog import SetupDialog

    class EmbeddedSetup(SetupDialog):
        """The dialog as a page: Run Simulation hands the validated parameters to the project instead of closing."""

        def __init__(self):
            super().__init__()
            self.setWindowFlags(Qt.WindowType.Widget)
            self.setMinimumSize(0, 0)
            self.buttons.button(QDialogButtonBox.StandardButton.Cancel).hide()
            ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
            ok.setAutoDefault(False)   # Enter in a field must not start a run
            ok.setDefault(False)
            self._hide_geometry()
            self.combo_testcase.currentTextChanged.connect(lambda _: project.setup_changed.emit())   # after the defaults are applied

        def _follows_case(self, name: str) -> bool:
            """The geometry is the geometry node's: only this page's own settings are compared with the case and reset to it."""
            return (super()._follows_case(name) and not name.startswith(("bc_", "input_amr_", "input_ibm_"))
                    and name not in ("input_Lx", "input_Ly", "input_Lz", "input_nx", "input_ny", "input_nz", "input_radius", "input_cx",
                                     "input_cy", "input_cz", "combo_shape", "check_ibm", "check_amr"))

        def _hide_geometry(self) -> None:
            """The domain, the body and the sides are the geometry node's: hidden here, but still the fields that hold the values."""
            self.group_domain.hide()
            self._show_side_values()
            self.tabs.setTabVisible(self.tabs.indexOf(self.ibm_tab), False)
            self.tabs.setTabVisible(self.tabs.indexOf(self.amr_tab), False)   # the refinement is the geometry node's too
            self._side_widgets = [self.bc_xmin, self.bc_xmax, self.bc_ymin, self.bc_ymax, self.bc_zmin, self.bc_zmax]
            for w in self._side_widgets:
                w.hide()
                label = self.form_bc.labelForField(w)
                if label is not None:
                    label.hide()
                    self._side_widgets.append(label)

        def _update_dim_inputs(self, *args):
            super()._update_dim_inputs(*args)
            for w in getattr(self, "_side_widgets", []):
                w.setVisible(False)

        def _update_bc_inputs(self, *args):
            """The sides are chosen on the geometry node; the values they need (inlet, moving wall, outlet) are set here."""
            super()._update_bc_inputs(*args)
            self._show_side_values()

        def _show_side_values(self) -> None:
            fields = (self.input_u_in, self.input_rho_in, self.input_p_out, self.input_p0_in, self.input_T0_in)
            self.config_sections.setTabText(self.geometry_section_index, "Inlet and outlet values")
            self.config_sections.setTabVisible(self.geometry_section_index, any(not field.isHidden() for field in fields))

        def _geometry_problem(self) -> str | None:
            """The first geometry field (held here, edited in the geometry node) that is not a number, as a message."""
            v = self.geometry_values()
            for key, kind in (("Lx", float), ("Ly", float), ("Lz", float), ("ibm_radius", float), ("ibm_cx", float), ("ibm_cy", float),
                              ("ibm_cz", float), ("nx", int), ("ny", int), ("nz", int),
                              ("amr_max_level", int), ("amr_init_levels", int), ("amr_diffusion", int), ("amr_refine_every", int),
                              ("amr_criterion", float), ("amr_refine_threshold", float), ("amr_derefine_threshold", float)):
                try:
                    kind(v[key])
                except ValueError:
                    return f"The geometry has an invalid value: {key} = '{v[key]}'. Correct it in the Geometry node."
            try:
                force_box(v["amr_force_box"], self._is_3d())
            except ValueError as exc:
                return f"The always refined box '{v['amr_force_box']}' is not {exc}. Correct it in the Geometry node."
            return None

        def validate_and_accept(self):
            problem = self._geometry_problem() if self.file_mesh is None else None
            if problem:
                QMessageBox.information(self, "Fenice", problem)
                return
            if self._check_case():   # the fields, then the solver's own look at the run
                try:
                    project.start_run(self.sim_params)
                except RuntimeError as exc:
                    QMessageBox.information(self, "Fenice", str(exc))

        def reject(self):
            pass   # Escape does not close a page

    page = EmbeddedSetup()
    project.provider = page.peek_params
    project.editor = page
    return page


def _face(project, page):
    """The solver node's face: Run / Stop, the Low-Mach switch (the Riemann solver of the page) and the monitor interval."""
    face = QWidget()
    lay = QVBoxLayout(face)
    lay.setContentsMargins(6, 2, 6, 4)
    lay.setSpacing(3)
    row = QHBoxLayout()
    run, stop = QPushButton("▶ Run"), QPushButton("■ Stop")
    run.setToolTip("Run the solver with the setup and the linked geometry")
    stop.setToolTip("Stop cleanly: the solver saves its checkpoint and index, then exits")
    row.addWidget(run)
    row.addWidget(stop)
    lay.addLayout(row)
    low = Switch()
    low_text = QLabel("inactive")
    lowrow = QHBoxLayout()
    lowrow.addWidget(QLabel("Low-Mach"))
    lowrow.addStretch(1)
    lowrow.addWidget(low_text)
    lowrow.addWidget(low)
    lay.addLayout(lowrow)
    rec = QHBoxLayout()
    rec.addWidget(QLabel("Record every"))
    spin = QSpinBox()
    spin.setRange(0, 1_000_000)
    spin.setValue(project.monitor_every)
    spin.setSpecialValueText("case")
    spin.setFixedWidth(78)
    spin.setToolTip("Write the monitor file (residuals, averages, loads) every N steps in the next run; 'case' keeps the case's own "
                    "monitor_interval. Each record costs one extra residual evaluation, on the processor also when the "
                    "steps run on the graphics card: record less often there.")
    rec.addWidget(spin)
    rec.addWidget(QLabel("steps"))
    rec.addStretch(1)
    lay.addLayout(rec)
    place = QLabel()
    place.setToolTip("Where the time steps run: Setup, Numerics and output, Processor or graphics card")
    lay.addWidget(place)

    def show_place(*_):
        card, mpi = page.combo_device.currentText() == "gpu", page.check_mpi.isChecked()
        place.setText("Runs on: " + (f"graphics card ({page.combo_precision.currentText()})" if card
                                     else f"{page.spin_ncpus.value()} processes (MPI)" if mpi else "processor"))

    for signal in (page.combo_device.currentTextChanged, page.combo_precision.currentTextChanged, page.check_mpi.toggled, page.spin_ncpus.valueChanged):
        signal.connect(show_place)
    show_place()

    combo = page.combo_riemann
    syncing = [False]

    def from_combo(*_):
        text = combo.currentText()
        syncing[0] = True
        low.setChecked(text == LOW_MACH)
        low_text.setText("active" if text == LOW_MACH else "inactive")
        low.setEnabled(text in (PLAIN, LOW_MACH) and project.state == IDLE)
        low.setToolTip("Scales the numerical dissipation of the HLLC solver at low Mach number (Thornber)." if text in (PLAIN, LOW_MACH)
                       else f"The Riemann solver is '{text}', set in the Setup editor: the switch leaves it alone.")
        syncing[0] = False

    def to_combo(on):
        if syncing[0]:
            return
        if combo.currentText() not in (PLAIN, LOW_MACH):   # another Riemann solver: not for the switch to overwrite
            from_combo()
            return
        i = combo.findText(LOW_MACH if on else PLAIN)
        if i >= 0:
            combo.setCurrentIndex(i)

    every_tip = spin.toolTip()

    def state(s):
        run.setEnabled(s == IDLE)
        stop.setEnabled(s == RUNNING)
        spin.setEnabled(s == IDLE and page.file_mesh is None)
        spin.setToolTip(every_tip if page.file_mesh is None else "Not available on a file mesh: the run writes no monitor file")
        from_combo()

    combo.currentTextChanged.connect(from_combo)
    low.toggled.connect(to_combo)
    low.toggled.connect(lambda on: low_text.setText("active" if on else "inactive"))
    spin.valueChanged.connect(lambda v: setattr(project, "monitor_every", v))
    run.clicked.connect(page.validate_and_accept)
    stop.clicked.connect(project.stop)
    project.state_changed.connect(state)
    page.file_mesh_changed.connect(lambda: state(project.state))
    state(project.state)
    return face


MODULE = ModuleSpec("solver", "Solver", _make, order=20, requires=("PyQt6",), owns_project=True, face=_face,
                    inputs=(Port("geometry", "geometry", label="geometry"),),
                    outputs=(Port("run", "run", multi=True, label="run"), Port("results", "results", multi=True, label="results")),
                    summary="Case, physics and numerics",
                    description="Case, physics, numerics, output, processor or graphics card, MPI; Run, Stop and the Low-Mach switch. Needs a linked geometry.")
