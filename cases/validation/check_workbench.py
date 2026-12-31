"""Checks of the workbench canvas, driven with the mouse (QTest, offscreen): dragging a node, linking ports, refused links, the Delete key,
the editors bound to a solver, the Low-Mach switch, the geometry edits reaching the solver's fields, the ready-made workflow, the viewer,
undo, the last session and short runs that finish, are stopped and fail.

    python cases/validation/check_workbench.py        # exit 0 if every check passes; needs PyQt6, matplotlib and a built solver
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLabel, QSpinBox  # noqa: E402

from gui.theme import apply_theme  # noqa: E402
from gui.modules.setup import Switch  # noqa: E402
from gui.workbench import Workbench  # noqa: E402
from gui.workbench_state import read_state, write_state  # noqa: E402

app = QApplication([])
apply_theme(app)
w = Workbench(default_graph=True)
w.resize(1360, 900)
w.show()
failures = []


def pump(s):
    t = time.time()
    while time.time() - t < s:
        app.processEvents()
        time.sleep(0.02)


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


vp=w.view.viewport()
def vpos(scene_pt): return w.view.mapFromScene(scene_pt)
def drag(a, b, steps=6):
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a); pump(0.05)
    for i in range(1,steps+1):
        p=QPoint(a.x()+(b.x()-a.x())*i//steps, a.y()+(b.y()-a.y())*i//steps)
        QTest.mouseMove(vp, p); pump(0.02)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b); pump(0.15)
geo, sol = w.items[1], w.items[2]
# 1 drag a node by its header
before=geo.scenePos(); before_v=vpos(geo.scenePos()); h=vpos(geo.mapToScene(QPointF(60,10)))
drag(h, h+QPoint(0,60)); ok(abs(geo.scenePos().y()-before.y())>20 or abs(vpos(geo.scenePos()).y()-before_v.y())>20, f'node dragged ({before.y():.0f} -> {geo.scenePos().y():.0f})')
# link line follows
ok(w.items[1].out_ports['geometry'].links[0].path().boundingRect().height()>0, 'link follows')
# 2 add a monitor from the palette (double click) and a post node
pal={w.palette.item(i).text().split(chr(10))[0]:w.palette.item(i) for i in range(w.palette.count())}   # the name, then its description
w._palette_add(pal['Monitor']); w._palette_add(pal['Postprocessing']); pump(0.3)
mon=w.items[3]; post=w.items[4]
mon.setPos(sol.scenePos()+QPointF(330,-60)); post.setPos(sol.scenePos()+QPointF(330,120)); w.fit_graph(); pump(0.3)
# incompatible: geometry output -> monitor run input
a=vpos(geo.out_ports['geometry'].scene_pos()); b=vpos(mon.in_ports['run'].scene_pos())
n=len(w.graph.links); drag(a,b); ok(len(w.graph.links)==n, 'incompatible link (geometry -> monitor) refused')
# run -> monitor, results -> post
drag(vpos(sol.out_ports['run'].scene_pos()), vpos(mon.in_ports['run'].scene_pos())); ok(len(w.graph.links)==n+1, 'solver run -> monitor linked by mouse')
drag(vpos(sol.out_ports['results'].scene_pos()), vpos(post.in_ports['results'].scene_pos())); ok(len(w.graph.links)==n+2, 'solver results -> postprocessing linked')
# a second link into the same input is refused
w._palette_add(pal['Solver']); pump(0.3); sol2=w.items[5]; sol2.setPos(sol.scenePos()+QPointF(0,260)); w.fit_graph(); pump(0.3)
drag(vpos(sol2.out_ports['run'].scene_pos()), vpos(mon.in_ports['run'].scene_pos())); ok(len(w.graph.links)==n+2, 'second link into a taken input refused')
# solver 2 without geometry cannot run
try: w.projects[5].start_run({'x':1}); ok(False,'run without geometry refused')
except RuntimeError as e: ok('Geometry' in str(e), 'run without a geometry refused: '+str(e)[:50])
w.fit_graph(); pump(0.3); w.grab().save('C:/fgold/shots/wb1.png')
# delete a link with the Delete key
w.scene.clearSelection(); li=sol.out_ports['results'].links[0]; li.setSelected(True); w.scene.setFocus(); QTest.keyClick(vp, Qt.Key.Key_Delete); pump(0.2)
ok(len(w.graph.links)==n+1 and not sol.out_ports['results'].links, 'link deleted with the Delete key')
ok(w.editors[4].findChild(object) is not None and 4 in w._placeholders, 'postprocessing back to a placeholder when unlinked')
drag(vpos(sol.out_ports['results'].scene_pos()), vpos(post.in_ports['results'].scene_pos())); ok(4 not in w._placeholders, 'relinked: viewer rebuilt')
# delete node solver 2 and the post node via selection
sol2.setSelected(True); QTest.keyClick(vp, Qt.Key.Key_Delete); pump(0.2); ok(5 not in w.items and 5 not in w.projects, 'solver node deleted')
print('links', [(l.src,l.src_port,l.dst,l.dst_port) for l in w.graph.links])

# ---- the Low-Mach switch and the geometry edits (the solver page is node 2, a geometry node 1)
page, geo = w.editors[2], w.editors[1]
face = w.items[2].face.widget()
low = face.findChild(Switch)
for case, want in (("Sod Shock Tube", False), ("IBM Airfoil AMR", True)):
    page.combo_testcase.setCurrentText(case)
    pump(0.3)
    ok(low.isChecked() == want and low.isEnabled(), f"{case}: Low-Mach switch follows the case ({page.combo_riemann.currentText()})")
low.setChecked(False)
ok(page.combo_riemann.currentText() == "HLLC", "the switch sets the Riemann solver")
low.setChecked(True)
ok(page.combo_riemann.currentText() == "HLLC (Low-Mach Thornber)", "the switch sets the Low-Mach solver")
ok(w.tabs.count() == 1 and w.tabs.widget(0) is w.monitor_pages[3], "the bottom half holds the monitors only")
mon_panel = w.editors[3]
page_mon = w.monitor_pages[3]
ok(page_mon.count() == 2 and page_mon.widget(1) is mon_panel.console and page_mon.tabText(1) == "Console", "a monitor's page holds its plots and, in a second tab, its console")
ok(not w.windows[1].isVisible(), "an editor is not open until its node is opened")
w.open_editor(1)
ok(w.windows[1].isVisible() and w.windows[1].isWindow() and w.editors[1].window() is w.windows[1], "a module opens in a subwindow of its own")
pump(0.5)
page.combo_riemann.setCurrentText("HLLC")
pump(0.1)
QTest.mouseClick(low, Qt.MouseButton.LeftButton)
ok(low.isChecked() and page.combo_riemann.currentText() == "HLLC (Low-Mach Thornber)", "a click on the Low-Mach slider moves it to active")
QTest.mouseClick(low, Qt.MouseButton.LeftButton)
ok(not low.isChecked() and page.combo_riemann.currentText() == "HLLC", "and back to inactive")
geo.fields["Lx"].setText("2.5")
geo.fields["Lx"].editingFinished.emit()
ok(page.input_Lx.text() == "2.5", "a domain edit reaches the solver's field")
page.combo_testcase.setCurrentText("IBM Flow over Cylinder")
pump(0.5)
ok(geo.chk_body.isChecked() and geo.fields["Lx"].text() != "2.5", "a new case on the solver reloads the geometry node")
ok(not page.group_domain.isVisibleTo(page) and not page.bc_xmin.isVisibleTo(page), "the solver page shows no domain or side fields")

# ---- keys typed in a node's own widget are that widget's: Backspace in the face's spin box must not delete the selected node
from PyQt6.QtWidgets import QSpinBox  # noqa: E402

w.scene.clearSelection()
w.items[1].setSelected(True)
spin = w.items[2].face.widget().findChild(QSpinBox)
w.items[2].face.setFocus()
spin.setFocus()
pump(0.1)
n_nodes, before = len(w.graph.nodes), spin.value()
QTest.keyClick(spin, Qt.Key.Key_Backspace)
pump(0.1)
ok(len(w.graph.nodes) == n_nodes and 1 in w.items, "Backspace in the face's box does not delete the selected node")

# ---- a drop from the palette (the drag and drop events, as QDrag.exec cannot run offscreen)
from PyQt6.QtCore import QMimeData  # noqa: E402
from PyQt6.QtGui import QDragEnterEvent, QDropEvent  # noqa: E402
from gui.canvas import MIME  # noqa: E402

mime = QMimeData()
mime.setData(MIME, b"monitor")
at = QPoint(300, 200)
n_nodes = len(w.graph.nodes)
enter = QDragEnterEvent(at, Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
QApplication.sendEvent(w.view.viewport(), enter)
drop = QDropEvent(QPointF(at), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
QApplication.sendEvent(w.view.viewport(), drop)
pump(0.2)
new = [i for nid, i in w.items.items() if w.graph.nodes[nid].spec.name == "monitor" and nid not in (3,)]
near = bool(new) and (w.view.mapFromScene(new[-1].scenePos()) - at).manhattanLength() < 5
ok(len(w.graph.nodes) == n_nodes + 1 and near, "a module dropped from the palette appears where it was dropped")

# ---- two solvers on the same case into the same folder: the second run is refused
g2, s2 = w.add_node("geometry"), w.add_node("solver")
w.connect_nodes(g2.node_id, "geometry", s2.node_id, "geometry")
w.editors[s2.node_id].combo_testcase.setCurrentText("Sod Shock Tube")
page.combo_testcase.setCurrentText("Sod Shock Tube")
pump(0.3)
a = page.peek_params()
a.update({"nx": "20000", "t_end": "0.2", "output_root": str(Path(__file__).resolve().parents[2] / "results" / "check_workbench")})
w.projects[2].start_run(a)
pump(0.3)
try:
    w.projects[s2.node_id].start_run(dict(a))
    ok(False, "the same case into the same folder is refused")
except RuntimeError as exc:
    ok("same results folder" in str(exc), "the same case into the same folder is refused")
w.projects[2].kill()
t0 = time.time()
while w.projects[2].running and time.time() - t0 < 30:
    pump(0.2)
# ---- the geometry node owns its geometry: edited unlinked, it is written into the solver it is then linked to
g3, s3 = w.add_node("geometry"), w.add_node("solver")
geo3 = w.editors[g3.node_id]
geo3.fields["Lx"].setText("7.5")
geo3.fields["Lx"].editingFinished.emit()
geo3._set_mesh("123", "45")
pump(0.2)
ok(geo3.p["Lx"] == "7.5" and geo3.p["nx"] == "123" and geo3.project is None, "an unlinked geometry node can be edited")
geo3._scale_mesh(2.0)
flat = [str(geo3.p[k]) for k in ("nx", "ny", "nz")]
geo3.fields["nz"].setText("12")
geo3.fields["nz"].editingFinished.emit()
geo3._scale_mesh(0.5)
ok(flat == ["246", "90", "1"] and [str(geo3.p[k]) for k in ("nx", "ny", "nz")] == ["123", "45", "6"],
   "halving and doubling the mesh scale nz in 3-D and leave a 2-D mesh one layer deep")
geo3.fields["nz"].setText("1")
geo3.fields["nz"].editingFinished.emit()
w.connect_nodes(g3.node_id, "geometry", s3.node_id, "geometry")
pump(0.3)
page3 = w.editors[s3.node_id]
ok(page3.input_Lx.text() == "7.5" and page3.input_nx.text() == "123", "an edited geometry is written into the solver it is linked to")
ok(page3._geometry_problem() is None, "valid geometry: no problem reported")
page3.input_Lx.setText("abc")
ok("Lx" in (page3._geometry_problem() or ""), "an invalid geometry value is named, with where to correct it")
page3.input_Lx.setText("7.5")
link = next(l for l in w.graph.links if l.src == g3.node_id)
w._remove_link(link)
pump(0.2)
ok(w.editors[g3.node_id] is geo3 and geo3.project is None and geo3.p["nx"] == "123", "unlinking keeps the geometry")
# ---- the adaptive mesh belongs to the geometry node: its starting values, and its edits reaching the solver
from gui.solver import case_defaults  # noqa: E402
own = case_defaults("Sod Shock Tube")
ok({k for k, b in geo3.amr_ind.items() if b.isChecked()} == set(own["amr_indicator"].split("+"))
   and all(float(geo3.amr_fields[k].text()) == float(own[k]) for k in ("amr_refine_threshold", "amr_derefine_threshold", "amr_refine_every")),
   "the AMR fields of a new geometry node are the solver's values")
w.connect_nodes(g3.node_id, "geometry", s3.node_id, "geometry")
pump(0.3)
geo3.chk_amr.setChecked(True)
geo3.amr_fields["amr_max_level"].setText("3")
geo3.amr_fields["amr_max_level"].editingFinished.emit()
geo3.amr_ind["pressure"].setChecked(False)
pump(0.2)
ok(page3.check_amr.isChecked() and page3.input_amr_max_level.text() == "3" and page3.input_amr_indicator.text() == "density+velocity",
   "the AMR edits of the geometry node reach the solver's fields")
ok(not page3.tabs.isTabVisible(page3.tabs.indexOf(page3.amr_tab)), "the solver page has no AMR tab")
page3.combo_testcase.setCurrentText("Lid Driven Cavity")
pump(0.3)
own = case_defaults("Lid Driven Cavity")
ok(page3.input_amr_indicator.text() == own["amr_indicator"] and float(page3.input_amr_refine_every.text()) == float(own["amr_refine_every"]),
   "a case that sets no AMR value shows the solver's")
page3.combo_testcase.setCurrentText("IBM Airfoil AMR")
pump(0.3)
ok(page3.input_amr_refine_every.text() == "5" and geo3.amr_fields["amr_refine_every"].text() == "5", "a case that sets its own AMR value keeps it")

# ---- air in SI units, and the Reynolds number
from gui.setup_dialog import AirDialog  # noqa: E402

page3.combo_testcase.setCurrentText("IBM Flow over Cylinder")
pump(0.2)
page3.input_t_end.setText("10")
page3.input_u_in.setText("1.0")
dialog = AirDialog(page3._body_length(), page3._finest_cell(), page3)
ok(float(dialog.input_length.text()) == 2 * float(page3.input_radius.text()), "the air dialog takes the length from the body")
dialog.input_altitude.setText("11000")
ok(abs(float(dialog.input_celsius.text()) + 56.5) < 1e-3 and abs(float(dialog.input_pressure.text()) - 22632) < 1, "an altitude gives the air's state")
dialog.input_speed.setText("180")
dialog.combo_speed.setCurrentText("km/h")
ok(abs(dialog.flow["speed"] - 50) < 1e-12 and "Mach 0.169" in dialog.label_flow.text(), "a speed in km/h")
ok("boundary layer" in dialog.label_remarks.text(), "a boundary layer thinner than the cells is reported")
dialog.input_speed.setText("fast")
ok(dialog.flow is None and "needs a number" in dialog.label_flow.text(), "a speed that is no number leaves nothing to fill in")
dialog.input_speed.setText("180")
page3.apply_air(dialog.flow)
got = page3.peek_params()
ok(abs(got["u_in"] - 50) < 1e-9 and got["p_out"] == float(f"{dialog.flow['params']['p_out']:.8g}") and got["reynolds"] == 0
   and abs(got["t_end"] - 0.2) < 1e-9, "the flow of air reaches the run, its end time scaled with the speed")
page3.combo_testcase.setCurrentText("IBM Airfoil Pitch")
pump(0.2)
before = {k: float(page3.peek_params()[k]) for k in ("ibm_omega", "ibm_omega_from", "ibm_omega_until", "t_end")}
page3._body_rows["ibm_mass"][1].setText("2")
page3._optional_rows["write_interval_time"][1].setText("0.5")
ok(len(page3._air_notes()) == 1 and "Mass" in page3._air_notes()[0], "a mass is named as left to the user")
page3._body_rows["ibm_mass"][1].setText("")
page3.apply_air(dialog.flow)
got = page3.peek_params()
ok(all(abs(got[k] / before[k] - f) < 1e-9 for k, f in (("ibm_omega", 50), ("ibm_omega_from", 0.02), ("ibm_omega_until", 0.02), ("t_end", 0.02)))
   and abs(got["write_interval_time"] - 0.01) < 1e-12, "a pitching body keeps its reduced frequency in air")
page3.combo_testcase.setCurrentText("Lid Driven Cavity")
pump(0.2)
ok("no inlet" in " ".join(page3._air_notes()), "a case without an inlet says that its start is not changed")
page3.combo_testcase.setCurrentText("IBM Flow over Cylinder")
pump(0.2)
page3.input_reynolds.setText("100")
ok(not page3.input_mu.isEnabled() and page3.peek_params()["reynolds"] == 100, "a Reynolds number replaces the viscosity")
page3.input_reynolds.setText("0")
ok(page3.input_mu.isEnabled(), "without it the viscosity counts")
dialog.close()

# ---- the 3-D view of the geometry node
import numpy as np  # noqa: E402
import fenice  # noqa: E402
from fenice import geometry  # noqa: E402


def body_pixels(view):
    """The pixels the body covers in the 3-D view, as a mask."""
    image = view.body_picture()
    if image is None:
        return np.zeros((1, 1), bool)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    return np.frombuffer(bits, np.uint8).reshape(image.height(), image.width(), 4)[..., 3] > 0


g5 = w.add_node("geometry", QPointF(150, 800))
geo5 = w.editors[g5.node_id]
base = dict(case_defaults("IBM Flow over Cylinder"), test_case="IBM Flow over Cylinder")
geo5.restore_state({"parameters": base})
ok(geo5.cb_view.currentIndex() == 0 and not geo5.cb_view.isEnabled(), "a 2-D mesh has the section only")
base.update(nz="24", Lz="1.0", bc_zmin="wall", bc_zmax="wall", ibm_radius="0.3", ibm_cz="0.5")
view = geo5.view3d
with tempfile.TemporaryDirectory() as tmp:
    stl = Path(tmp) / "ball.stl"
    ball = geometry.sphere((0.0, 0.0, 0.0), 300.0, 12)
    stl.write_text("".join(f"vertex {x} {y} {z}\n" for x, y, z in ball.reshape(-1, 3).tolist()))
    seen = {}
    for name, extra in (("cylinder", {}), ("sphere", {"ibm_shape": "Sphere"}), ("section", {"ibm_shape": "NACA 4412"}),
                        ("surface", {"ibm_shape": "Surface", "ibm_file": str(stl), "ibm_scale": "0.001"})):
        geo5.restore_state({"parameters": dict(base, **extra), "view_3d": True})
        view.resize(640, 420)
        seen[name] = int(body_pixels(view).sum())
    ok(geo5.cb_view.currentIndex() == 1 and all(n > 500 for n in seen.values()), f"the 3-D view draws every kind of body ({seen})")
    ok(abs(seen["surface"] / seen["sphere"] - 1) < 0.03, "a ball from a file in millimetres covers what the built-in sphere covers")
    view.set_camera([10.0, 40.0, 1.5, 0.0, 0.0, 0.0])
    held, before = view.camera(), body_pixels(view)
    geo5._push({"ibm_cx": "1.4"})
    ok(view.camera() == held and (body_pixels(view) != before).any(), "an edit moves the body and keeps the camera")
    state = geo5.save_state()
    view.show_domain()
    geo5.restore_state(state)
    ok(view.camera() == held, "the camera is saved with the node")
    geo5._push({"ibm_shape": "Surface", "ibm_cx": "0.1"})
    ok("reaches the side xmin" in geo5.warn.text(), "a surface that leaves the domain is reported")
    geo5._push({"ibm_cx": "1.0", "ibm_cz": "0.0", "bc_zmin": "wall", "bc_zmax": "wall"})
    ok("reaches" not in geo5.warn.text(), "a surface cut by its plane of symmetry is not")
    geo5._push({"bc_zmin": "transmissive"})
    ok("reaches the side zmin" in geo5.warn.text(), "... and is, where that side is open")
geo5.restore_state({"parameters": dict(base, ibm_shape="Surface", ibm_file="missing.stl"), "view_3d": True})
ok(view.body_picture() is None and "missing.stl" in geo5.info.text(), "a missing surface file is named")
geo5.restore_state({"parameters": dict(base, ibm_shape="Sphere"), "view_3d": True, "touched": True})


class LostCard:
    name = "lost"

    def render(self, *_):
        raise RuntimeError("the card is gone")


view.gpu = LostCard()
ok(int(body_pixels(view).sum()) > 500, "the processor draws on when the graphics card fails")
pump(0.1)
ok(view.gpu is None and not geo5.chk_gpu.isEnabled() and "gone" in geo5.chk_gpu.toolTip(), "the lost card is reported and switched off")
geo5.chk_gpu.setEnabled(True)
geo5.chk_gpu.setChecked(True)
ok(int(body_pixels(view).sum()) > 500, f"the GPU box gives a picture with a graphics card or without ({'card' if view.gpu else 'none here'})")
geo5.chk_gpu.setChecked(False)
s5 = w.add_node("solver", QPointF(500, 800))
page5 = w.editors[s5.node_id]
page5.combo_testcase.setCurrentText("IBM Flow over Cylinder")
w.connect_nodes(g5.node_id, "geometry", s5.node_id, "geometry")
pump(0.2)
ok(geo5.p["nz"] == "24" and geo5.cb_view.isEnabled(), "a linked 3-D geometry keeps its 3-D view")
s6 = w.add_node("solver", QPointF(500, 900))
page6 = w.editors[s6.node_id]
page6.combo_testcase.setCurrentText("Sod Shock Tube")
w.connect_nodes(g5.node_id, "geometry", s6.node_id, "geometry")
with tempfile.TemporaryDirectory() as tmp:
    pictures = []
    for name, stretch in (("one.stl", 1.0), ("two.stl", 1.8)):
        path = Path(tmp) / name
        points = (geometry.sphere((0.0, 0.0, 0.0), 0.2, 12) * [stretch, 1.0, 1.0]).reshape(-1, 3)
        path.write_text("".join(f"vertex {x!r} {y!r} {z!r}\n" for x, y, z in points.tolist()))
        geo5._push({"ibm_shape": "Surface"})
        geo5.edit_file.setText(str(path))
        geo5.edit_file.editingFinished.emit()
        pump(0.1)
        got = [(q or {}).get("ibm_file") for q in (page5.peek_params(), page6.peek_params())]
        ok(got == [str(path)] * 2 and not geo5.file_row.isHidden(), f"the body's file chosen in the geometry node reaches both solvers ({name})")
        pictures.append(int(body_pixels(view).sum()))
    ok(pictures[1] > 1.4 * pictures[0] > 0, "another file changes the picture")
page5.input_ibm_file.setText("later.stl")
geo5.refresh()
ok("later.stl" in geo5.info.text(), "a file changed on the solver's page is read by the geometry node")
page5.input_Lz.setText("deep")
geo5.refresh()
ok("not a valid number" in geo5.info.text(), "a depth that is no number is reported")
w._delete([w.items[s6.node_id]], [])
w._delete([w.items[g5.node_id], w.items[s5.node_id]], [])
pump(0.1)

# ---- the Mesh file node: an unstructured mesh in place of the Geometry node
from gui.solver import check_run, solver_exe, write_config  # noqa: E402

s4 = w.add_node("solver", QPointF(500, 520))
m4 = w.add_node("mesh", QPointF(150, 520))
page4, mesh4 = w.editors[s4.node_id], w.editors[m4.node_id]
w.connect_nodes(m4.node_id, "geometry", s4.node_id, "geometry")
pump(0.2)
ok(page4.peek_params() is None, "a Mesh file node with no mesh gives no run (not the Cartesian mesh)")
fixture = Path(__file__).resolve().parents[2] / "cpp" / "tests" / "tri.msh"
mesh4.set_path(fixture)
pump(0.2)
names = [mesh4.table.item(r, 0).text() for r in range(mesh4.table.rowCount())]
ok(sorted(names) == ["bottom", "left", "right", "top"], f"the named boundaries of the mesh are listed ({names})")
left_patch = mesh4.table.cellWidget(names.index("left"), 1)
left_patch.setCurrentIndex(left_patch.findData("total_inlet"))
page4.input_p0_in.setText("1.2")
page4.input_T0_in.setText("1.1")
reservoir = page4.peek_params() or {}
ok(reservoir.get("patch.left") == "total_inlet" and reservoir.get("p0_in") == 1.2
   and reservoir.get("T0_in") == 1.1, "reservoir conditions reach the file mesh")
left_patch.setCurrentIndex(left_patch.findData("transmissive"))
p4 = page4.peek_params() or {}
ok(p4.get("mesh_file") == fixture.as_posix() and p4.get("patch.left") == "transmissive" and p4.get("patch.top") == "wall"
   and p4.get("nz") == 1 and p4.get("use_amr") is False and p4.get("use_ibm") is False, "the mesh and its conditions reach the run's parameters")
ok(not [m for level, m in check_run(p4) if level == "error"], "the solver accepts the run on the mesh")
ok("4 boundaries" in mesh4.summary(), f"the node shows its mesh ({mesh4.summary()})")
found = [m for level, m in check_run(dict(p4, reconstruction="weno5", time_scheme="SSP Runge-Kutta 3")) if level == "error"]
ok(any("mesh_file supports" in m for m in found), f"a reconstruction the mesh cannot take is refused ({found[:1]})")
found = [m for level, m in check_run(dict(p4, test_case="LES Compressible HIT")) if level == "error"]
ok(any("initial state" in m for m in found), f"a case the mesh cannot start is refused before the run ({found[:1]})")


def resolved(params):
    """What the solver makes of the parameters the GUI sends (--print-config)."""
    fd, cfg = tempfile.mkstemp(suffix=".cfg")
    os.close(fd)
    write_config(params, cfg)
    out = subprocess.run([solver_exe(), "--config", cfg, "--print-config", "--no-logo"], capture_output=True, text=True).stdout
    os.remove(cfg)
    return dict(line.split(" = ", 1) for line in out.splitlines() if " = " in line)


texts4 = {v: t for t, v in page4._RECON_LABELS.items()}
first = resolved(page4.peek_params())
page4.combo_recon.setCurrentText(texts4["muscl"])
second = resolved(page4.peek_params())
page4.check_blend.setChecked(False)
off = resolved(page4.peek_params())
page4.check_blend.setChecked(True)
ok((float(first["shock_blend"]), float(second["shock_blend"]), float(off["shock_blend"])) == (0.2, 0.1, 0.0),
   "the shock-face threshold is the solver's on a file mesh: 0.2 first order, 0.1 MUSCL, 0 when unticked "
   f"({first['shock_blend']}, {second['shock_blend']}, {off['shock_blend']})")
ok(page4.combo_gradient.isEnabled() and page4.combo_gradient.currentText() == "linear", "a file mesh offers the viscous gradients")
page4.check_viscous.setChecked(True)
page4.combo_gradient.setCurrentText("quadratic")
quad = page4.peek_params()
ok(quad.get("viscous_gradient") == "quadratic" and not [m for level, m in check_run(quad) if level == "error"],
   "quadratic viscous gradients reach the run and the solver accepts them")
page4.check_viscous.setChecked(False)
ok(page4.peek_params().get("viscous_gradient") == "linear", "without viscous fluxes the run asks for no quadratic fit")
page4.combo_gradient.setCurrentText("linear")

# the settings a file mesh cannot use are greyed, show what will run, and come back when it is unlinked
link4 = next(l for l in w.graph.links if l.src == m4.node_id)
w._remove_link(link4)
ok(not page4.combo_gradient.isEnabled() and page4.combo_gradient.currentIndex() == -1
   and page4.peek_params().get("viscous_gradient") is None, "without a mesh the viscous gradients are greyed and not sent")
weno_item = page4.combo_recon.model().item(page4.combo_recon.findText(texts4["weno5"]))
page4.check_viscous.setChecked(True)
page4.combo_recon.setCurrentText(texts4["weno5"])
page4.check_les.setChecked(True)
page4.check_bodyforce.setChecked(True)
page4.check_positivity.setChecked(True)
page4.combo_quadrature.setCurrentText("fourth")
page4.combo_limiter.setCurrentText("Superbee")
w.connect_nodes(m4.node_id, "geometry", s4.node_id, "geometry")
pump(0.2)
hot = page4.tabs.indexOf(page4.hotstart_tab)


def greyed():
    return (not any(x.isEnabled() for x in (page4.check_les, page4.combo_les, page4.check_channel_wall, page4.group_bodyforce,
                                            page4.check_positivity, page4.combo_quadrature, weno_item))
            and not page4.tabs.isTabEnabled(hot)
            and not any(x.isChecked() for x in (page4.check_les, page4.check_bodyforce, page4.check_positivity))
            and page4.combo_quadrature.currentText() == "midpoint" and page4._recon_value() != "weno5")


ok(greyed(), "what a file mesh cannot use is greyed and shows what will run")
every = s4.face.widget().findChild(QSpinBox)
ok(not every.isEnabled(), "the node's Record every is greyed too (a mesh run writes no monitor file)")
limits = page4.combo_limiter.model()
ok(page4.combo_limiter.isEnabled() and page4.combo_limiter.currentText() == "Auto"
   and not any(limits.item(page4.combo_limiter.findText(n)).isEnabled() for n in ("Koren", "Superbee"))
   and page4.peek_params().get("muscl_limiter") == "Auto",
   "the limiter stays a choice, Koren and Superbee are greyed, and the choice is sent")
ok(page4.check_viscous.isEnabled() and page4.check_viscous.isChecked() and page4.check_mpi.isEnabled()
   and page4.combo_recon.isEnabled(), "viscous terms, MPI and the reconstruction stay free")
page4.combo_testcase.setCurrentText("LES Turbulent Channel")
pump(0.3)
ok(greyed(), "loading an LES case keeps the settings greyed")
page4.combo_testcase.setCurrentText("Sod Shock Tube")
pump(0.3)
page4.check_viscous.setChecked(True)
w._remove_link(next(l for l in w.graph.links if l.src == m4.node_id))
page4.combo_recon.setCurrentText(texts4["weno5"])
page4.check_les.setChecked(True)
page4.check_bodyforce.setChecked(True)
page4.combo_quadrature.setCurrentText("fourth")
page4.combo_limiter.setCurrentText("Superbee")
w.connect_nodes(m4.node_id, "geometry", s4.node_id, "geometry")
pump(0.2)
w._remove_link(next(l for l in w.graph.links if l.src == m4.node_id))
pump(0.2)
ok(page4.check_les.isChecked() and page4.check_les.isEnabled() and page4.combo_les.isEnabled() and page4.check_bodyforce.isChecked()
   and page4.group_bodyforce.isEnabled() and page4._recon_value() == "weno5" and weno_item.isEnabled()
   and page4.combo_quadrature.currentText() == "fourth" and page4.tabs.isTabEnabled(hot) and page4.combo_limiter.currentText() == "Superbee"
   and limits.item(page4.combo_limiter.findText("Superbee")).isEnabled(),
   "unlinking gives the settings back")
ok(every.isEnabled(), "and Record every with them")
page4.check_les.setChecked(False)
page4.check_bodyforce.setChecked(False)
page4.combo_quadrature.setCurrentText("midpoint")
page4.combo_recon.setCurrentText(texts4["muscl"])
w.connect_nodes(m4.node_id, "geometry", s4.node_id, "geometry")
pump(0.2)
saved = mesh4.save_state()
mesh4.conditions.clear()
mesh4.restore_state(saved)
ok((page4.file_mesh or {}).get("patches", {}).get("left") == "transmissive", "the node's file and conditions are restored")
combos = [mesh4.table.cellWidget(names.index(n), 1) for n in ("left", "right", "top")]
for combo, condition in zip(combos, ("vel_inlet", "outlet", "moving_wall")):
    combo.setCurrentIndex(combo.findData(condition))
ok(not page4.input_u_in.isHidden() and not page4.input_p_out.isHidden(),
   "the inlet, moving-wall and outlet values of the mesh's conditions can be set on the solver page")
for combo in combos:
    combo.setCurrentIndex(combo.findData("wall"))
ok(page4.input_u_in.isHidden() and page4.input_p_out.isHidden(), "walls all round ask for no inlet or outlet value")
combos[0].setCurrentIndex(combos[0].findData("transmissive"))

# the whole workbench saved and restored
with tempfile.TemporaryDirectory() as folder:
    state_file = Path(folder) / "mesh.fenice.json"
    write_state(state_file, w._capture_state())
    other = Workbench()
    other._apply_state(read_state(state_file, other.specs))
    pump(0.3)
    nid = next((i for i, n in other.graph.nodes.items() if n.spec.name == "mesh"
                and any(l.src == i and (other.editors[l.dst].file_mesh or {}).get("patches", {}).get("left") == "transmissive"
                        for l in other.graph.links)), None)
    ok(nid is not None and other.editors[nid].mesh_params()["mesh_file"] == fixture.as_posix(),
       "a saved workbench restores the mesh node, its link and its conditions")
    restored = next((other.editors[l.dst] for l in other.graph.links if l.src == nid), None)
    ok(restored is not None and not restored.check_les.isEnabled() and not restored.tabs.isTabEnabled(hot),
       "a restored workbench keeps the settings greyed")
    other.close()

w._remove_link(next(l for l in w.graph.links if l.src == m4.node_id))
pump(0.2)
ok(page4.file_mesh is None and "mesh_file" not in (page4.peek_params() or {"mesh_file": 1}), "unlinking gives the Cartesian mesh back")

# the turbulence model: sent with its stream values, excludes LES, greyed on a file mesh and back after it
page4.check_viscous.setChecked(True)
page4.input_mu.setText("1e-4")
page4.input_u_in.setText("0.5")
ok(page4.input_intensity.isHidden() and page4.peek_params().get("turbulence_model") == "none", "no turbulence model unless chosen")
page4.combo_turbulence.setCurrentText("sst")
page4.input_intensity.setText("0.02")
page4.input_viscosity_ratio.setText("5")
sst = page4.peek_params()
ok((sst.get("turbulence_model"), sst.get("turbulence_intensity"), sst.get("turbulence_viscosity_ratio")) == ("sst", 0.02, 5.0)
   and not page4.input_intensity.isHidden() and not page4.check_les.isEnabled()
   and not [m for level, m in check_run(sst) if level == "error"], "k-omega SST and the stream's turbulence reach the run and the solver accepts them")
w.connect_nodes(m4.node_id, "geometry", s4.node_id, "geometry")
pump(0.2)
ok(not page4.combo_turbulence.isEnabled() and page4.peek_params().get("turbulence_model") == "none", "a file mesh greys the turbulence model")
w._remove_link(next(l for l in w.graph.links if l.src == m4.node_id))
pump(0.2)
ok(page4.combo_turbulence.isEnabled() and page4.combo_turbulence.currentText() == "sst" and not page4.check_les.isEnabled(), "unlinking gives it back")
with tempfile.TemporaryDirectory() as folder:
    write_state(Path(folder) / "sst.fenice.json", w._capture_state())
    other = Workbench()
    other._apply_state(read_state(Path(folder) / "sst.fenice.json", other.specs))
    pump(0.3)
    keys = ("turbulence_model", "turbulence_intensity", "turbulence_viscosity_ratio")
    pages = [e for e in other.editors.values() if hasattr(e, "peek_params")]
    ok([v for v in (tuple((e.peek_params() or {}).get(k) for k in keys) for e in pages) if v[0] == "sst"] == [("sst", 0.02, 5.0)], "a saved workbench keeps the turbulence model")
    other.close()
page4.input_intensity.setText("low")
ok([text for field, text in page4.invalid_fields() if field is page4.input_intensity] == ["Turbulence intensity of the stream: 'low' is not a number"],
   "a wrong turbulence intensity is named")
page4.input_intensity.setText("0.02")
page4.combo_turbulence.setCurrentText("none")
page4.check_les.setChecked(True)
ok(not page4.combo_turbulence.isEnabled(), "LES greys the turbulence model")
page4.check_les.setChecked(False)
page4.check_viscous.setChecked(False)

# ---- every parameter of the solver can be set in the form, or is named here with its reason
from gui.setup_dialog import SetupDialog  # noqa: E402
from gui.solver import baseline_defaults  # noqa: E402

form = SetupDialog()
form.combo_testcase.setCurrentText("Example STL Wind Tunnel")
case = form.peek_params()
for box in (form.check_source, form.check_tables, form.check_viscous, form.check_ibm):
    box.setChecked(True)
form.check_blend.setChecked(False)
form._set_recon("weno5")
form.input_output_root.setText("elsewhere")
form.input_ibm_file.setText("other.stl")
for _key, edit in form._text_edits():
    edit.setText("0.5*x")
for edit in (form.input_ibm_cm_x, form.input_ibm_cm_y):
    edit.setText("0.1")
sent = set(form.peek_params() or {})
without = {"mesh_file": "the Mesh file node", "p0_in": "the Mesh file node", "T0_in": "the Mesh file node", "viscous_gradient": "the Mesh file node",
           "monitor_interval": "the node's face", "dump_state": "regression tests only", "use_muscl": "retired", "ibm_method": "retired",
           "ibm_curvature": "retired", "ibm_wall": "retired", "amr_refine_ibm": "retired"}
ok(set(baseline_defaults()) - sent == set(without), f"every parameter has its field ({sorted(set(baseline_defaults()) - sent ^ set(without)) or 'none missing'})")
form.reset_changes()
ok(dict(form.peek_params(), output_root="") == dict(case, output_root=""), "reset gives the case's parameters back")

# an emptied field is the solver's default, not silently the case's value; a case's sources and tables stay unless they are changed
form.combo_testcase.setCurrentText("LES Turbulent Channel")
ok(form.check_source.isChecked() and not {k for k in form.peek_params() if k.startswith("source_")}, "a case's source terms are shown and left as they are")
form.check_source.setChecked(False)
ok({v for k, v in form.peek_params().items() if k.startswith("source_")} == {"0"}, "unticked, they are off")
form.combo_testcase.setCurrentText("Example Turbulent Airfoil")
form.input_max_steps.setText("7")
ok(form.peek_params()["max_steps"] == 7, "a step limit is sent")
form.input_amr_force_box.setText("0 1 2")
ok(form.peek_params() is None and "Always refined box" in form.invalid_fields()[0][1], "a box that is not one is named")
form.input_amr_force_box.setText("0, 1, 0, 1")
ok(form.peek_params()["amr_force_box"] == "0, 1, 0, 1" and not [m for level, m in check_run(form.peek_params()) if level == "error"], "the solver accepts the refined box")

for name, key, edit in (("IBM Sphere", "write_interval_time", form.input_write_interval_time), ("IBM Airfoil Pitch", "ibm_omega", form.input_ibm_omega)):
    form.combo_testcase.setCurrentText(name)
    had = form.peek_params()[key]
    edit.setText("")
    ok(float(had) != 0.0 and str(form.peek_params().get(key)) == baseline_defaults()[key], f"{key} emptied is the solver's default, not the case's {had}")
with tempfile.TemporaryDirectory() as tmp:   # a case of one's own with a time table and a box
    text = (fenice.ROOT / "cases" / "example_turbulent_airfoil" / "case.toml").read_text(encoding="utf-8")
    text = text.replace("Example Turbulent Airfoil", "My Table").replace("[amr]", '[amr]\namr_force_box = "0 1 0 1"').replace("[boundaries]", '[boundaries]\np_out_table = "p.csv"')
    (Path(tmp) / "case.toml").write_text(text, encoding="utf-8")
    (Path(tmp) / "p.csv").write_text("t,value\n0,1\n1,1\n")
    form.combo_testcase.addItem(tmp)
    form.combo_testcase.setCurrentText(tmp)
    mine = form.peek_params()
    ok(form.check_tables.isChecked() and form.input_p_out_table.text().endswith("p.csv") and "p_out_table" not in mine and mine["amr_force_box"] == "0 1 0 1", "a case's own table and box are shown")
    form.input_p_out_table.setText("")
    form.input_amr_force_box.setText("")
    mine = form.peek_params()
    ok(mine["p_out_table"] == "" and mine["amr_force_box"] == "", "emptied, they are off")
    form.combo_testcase.setCurrentText("Sod Shock Tube")

# the graphics card: the solver says before the run what it does not take
form.combo_testcase.setCurrentText("Sod Shock Tube")
ok(form.label_card.isHidden() and form.combo_precision.isHidden(), "the precision is asked for on the card only")
form.check_mpi.setChecked(True)
ok(not form.combo_device.isEnabled(), "several processes grey the card")
form.check_mpi.setChecked(False)
form.combo_device.setCurrentText("gpu")
ok(not form.check_mpi.isEnabled() and not form.label_card.isHidden(), "the card greys the several processes")


def card_says():
    t = time.time()
    while ("Asking" in form.label_card.text() or not form.label_card.text()) and time.time() - t < 20:
        pump(0.05)
    return form.label_card.text()


card = card_says()
ok("can take this run" in card or "cannot take this run: this program" in card or "cannot take this run: " in card, f"the solver's word on the card is shown ({card[:70]})")
form.combo_testcase.setCurrentText("Taylor-Green Vortex 3D")
form.combo_device.setCurrentText("gpu")
pump(0.1)
first = card_says()
form.check_les.setChecked(True)
pump(0.1)
ok("Asking" in form.label_card.text() and "Asking" not in first, "a change takes the last answer away")
ok("use_les" in card_says(), f"LES is refused with the card already chosen ({form.label_card.text()[:70]})")
form.check_les.setChecked(False)
form._set_recon("weno5")
form.combo_quadrature.setCurrentText("fourth")
pump(0.1)
ok("flux_quadrature" in card_says(), f"... and the fourth-order flux ({form.label_card.text()[:70]})")
form.combo_testcase.setCurrentText("IBM Airfoil Pitch")
form.combo_device.setCurrentText("gpu")
pump(0.1)
ok("a moving body" in card_says(), f"a moving body is refused before the run ({form.label_card.text()[:90]})")
ok(any("a moving body" in m for level, m in check_run(form.peek_params()) if level == "error"), "... and by Run")
old = {k: v for k, v in form.save_ui_state().items() if not k.startswith(("combo_device", "combo_precision", "combo_vtk", "input_source", "input_v_in", "input_nrbc", "check_source",
                                                                         "check_tables", "input_max_steps", "input_amr_force", "input_u_in_t", "input_rho_in_t", "input_p_out_t"))}
older = SetupDialog()
older.restore_ui_state(old)
ok(older.peek_params() == dict(form.peek_params(), device="cpu"), "a workflow saved before these fields opens with the case's values")
older.close()
form.combo_precision.setCurrentText("double")
form.input_v_in.setText("0.1*sin(t)")
state = form.save_ui_state()
other_form = SetupDialog()
other_form.restore_ui_state(state)
ok(other_form.peek_params() == form.peek_params() and other_form.peek_params()["v_in"] == "0.1*sin(t)", "a saved workflow keeps them")
other_form.close()
form.close()

# ---- the plots redraw when the monitor file is denser than the progress lines (an exception in a slot would end the program)
import numpy as np  # noqa: E402

panel = w.editors[3]
panel.project.progress_history = [(500, 0.5, 4.6e-3, 6.7, 0, "1.0s")]
panel.monitor = np.array([(i * 10, i * 0.046, 0.0039, 1.0, 1.0, 1.0, 1.0, 1.0) for i in range(1, 30)],
                         dtype=[("step", "f8"), ("t", "f8"), ("mass", "f8"), ("kinetic_energy", "f8"), ("total_energy", "f8"),
                                ("res_rho", "f8"), ("res_mom", "f8"), ("res_E", "f8")])
panel._fill_choices()
panel._redraw()
ok(len(panel.ax_dt.lines) == 1 and len(panel.ax_dt.lines[0].get_xdata()) == 28 and len(panel.ax_s.lines) == 1, "dt is drawn at the pace of the monitor file, S_max from the progress lines")

# ---- colour of the plain console lines
from gui import ansi  # noqa: E402

sp = ansi.colorize("Step 00500 | t = 2.32 s | dt = 4.6e-03 s | S_max = 6.7 m/s | leaves = 21,873 | Checkpoint saved")
ok(len({st.get("color") for _, st in sp} - {None}) >= 4 and "".join(t for t, _ in sp).startswith("Step 00500"), "a step line gets several colours and keeps its text")
ok(any(st.get("color") == "#ff6b6b" for _, st in ansi.colorize("ERROR: negative pressure")), "an error line is red")
w.close()

# ---- the ready-made workflow, the run and how it ended (short runs into a temporary folder)
from PyQt6.QtWidgets import QMessageBox  # noqa: E402

from gui import setup_dialog  # noqa: E402
from gui.command_palette import CommandPalette, match  # noqa: E402
from gui.viewer import ViewerPanel  # noqa: E402
from gui.viewer_data import MonitorFile, Series  # noqa: E402


def wait_for(condition, seconds=60):
    t = time.time()
    while not condition() and time.time() - t < seconds:
        pump(0.05)
    return bool(condition())


# a surface on a side: the geometry's warning follows the physics as it stands in the linked solver
bench = Workbench()
ids2 = bench.build_workflow("Example STL Wind Tunnel")
tunnel, geo = bench.editors[ids2["solver"]], bench.editors[ids2["geometry"]]
geo.refresh()

def warns(viscous, model, **push):
    tunnel.check_viscous.setChecked(viscous)
    tunnel.combo_turbulence.setCurrentText(model)
    geo._push({k: str(v) for k, v in push.items()}) if push else QApplication.sendEvent(geo, QEvent(QEvent.Type.WindowActivate))
    return "reaches the side" in geo.warn.text()

ok(not warns(False, "none"), "a model in the middle of the tunnel is no trouble")
ok(warns(False, "none", ibm_cy=0.0, bc_ymin="moving_wall", bc_ymax="wall"), "a model on a moving road needs viscosity")
ok(not warns(True, "none"), "... with it the road is accepted")
ok(not warns(True, "sst"), "... also with the mean-flow model")
tunnel.combo_turbulence.setCurrentText("none")
geo._push({"amr_force_box": "0.1 0.3 0.1 0.3 0.1 0.3"})
ok(tunnel.peek_params()["amr_force_box"] == "0.1 0.3 0.1 0.3 0.1 0.3", "the box typed in the geometry reaches the solver")
verdict = [m for level, m in check_run(tunnel.peek_params()) if level == "error"]
ok(not verdict, f"the solver accepts that set-up ({verdict})")
tunnel.combo_device.setCurrentText("gpu")
ok(wait_for(lambda: "can" in tunnel.label_card.text() and "Asking" not in tunnel.label_card.text(), 20), "the solver answers for the linked solver")
geo._push({"ibm_vx": "1.0"})
ok(wait_for(lambda: "a moving body" in tunnel.label_card.text(), 20), "a body set in motion in the geometry changes the answer")
tunnel.combo_device.setCurrentText("cpu")
bench.close()

asked = []
QMessageBox.information = staticmethod(lambda _parent, _title, text, *a: asked.append(text))
QMessageBox.warning = staticmethod(lambda _parent, _title, text, *a: asked.append(text))
QMessageBox.critical = staticmethod(lambda _parent, _title, text, *a: asked.append(text))

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
    # error bars on the loads: one button from a finished run to a result kept with it
    import fenice  # noqa: E402
    from gui.analysis import AnalysisPanel  # noqa: E402
    fenice.run("IBM Flow over Cylinder", "Lx=2", "Ly=1", "nx=160", "ny=80", "ibm_cx=0.7", "ibm_cy=0.5", "ibm_radius=0.2", "t_end=0.2",
               "monitor_interval=1", "save_interval=1000000", out_root=folder)
    body = next(Path(folder).glob("*/run_record")).parent
    page = AnalysisPanel(str(body))
    ok(page.bars.btn_run.isEnabled() and not page.bars.btn_stop.isEnabled(), "a results folder can be asked for its error bars")
    page.bars.btn_run.click()
    ok(page.bars.running and wait_for(lambda: not page.bars.running), "the two coarser runs end")
    text = page.bars.report.toPlainText()
    ok(page.bars.result is not None and [q["name"] for q in page.bars.result["loads"]] == ["Cd", "Cl", "Cm"] and "Cd = " in text
       and len(page.bars.figure.axes) == 3, "every load is shown with its bar, a rough one or the reason why it has none")
    again = AnalysisPanel(str(body))
    ok(again.bars.result == page.bars.result, "the result is there when the folder is opened again")
    again.bars.btn_run.click()
    again.bars.stop()
    ok(wait_for(lambda: not again.bars.running) and "stopped" in again.bars.report.toPlainText(), "the study stops when asked")
    for panel in (page, again):
        panel.shutdown()
        panel.close()

    # the fields of the turbulence model can be chosen and drawn, on an adaptive and on a uniform mesh
    from gui.viewer_data import Frame  # noqa: E402
    model = ["turbulence_model=sst", "use_viscous=true", "reynolds=0", "mu=1e-5", "save_interval=1000000", "max_steps=4"]
    for tag, sets in (("adaptive", ["Lx=4", "Ly=2", "nx=40", "ny=20", "ibm_cx=1.4", "ibm_cy=1", "ibm_radius=0.3", "use_amr=true", "amr_max_level=2"]),
                      ("uniform", ["Lx=4", "Ly=2", "nx=80", "ny=40", "ibm_cx=1.4", "ibm_cy=1", "ibm_radius=0.3"])):
        fenice.run("IBM Flow over Cylinder", *model, *sets, out_root=Path(folder) / tag)
        series = Series(next((Path(folder) / tag).glob("*/run_record")).parent)
        series.refresh()
        panel = ViewerPanel(str(series.folder))
        panel.show()
        pump(0.3)
        for name in ("EddyViscosityRatio", "TurbulentKineticEnergy", "SkinFrictionCoefficient"):
            panel.cb_field.setCurrentText(name)
            pump(0.1)
            image = panel.field._im
            shown = image.get_array() if image is not None else np.zeros(1)
            ok(panel.cb_field.currentText() == name and panel.field.name == name and float(np.nanmax(shown)) > 0.0, f"{tag} mesh: {name} is drawn")
        panel.close()

    session = Path(folder) / "app" / "last-session.fenice.json"
    b = Workbench(session_path=session)
    b.resize(1360, 900)
    b.show()
    pump(0.2)
    middle = b.empty_overlay.geometry().center() - b.view.viewport().rect().center()
    ok(b.empty_overlay.isVisible() and middle.manhattanLength() < 4, "the start card is in the middle of the empty canvas")
    ok(not b.session_button.isVisible(), "no last session: no button for it")
    ids = b.build_workflow("Sod Shock Tube")
    pump(0.2)
    ok({(l.src, l.dst) for l in b.graph.links} == {(ids["geometry"], ids["solver"]), (ids["solver"], ids["monitor"]),
                                                  (ids["solver"], ids["results"]), (ids["solver"], ids["analysis"])}
       and not b.empty_overlay.isVisible(), "the start card builds a linked workflow")
    sid = ids["solver"]
    form, project, node = b.editors[sid], b.projects[sid], b.items[sid]
    ok(node.status.endswith("Sod Shock Tube"), "the solver node names its case")

    # the graphics card, if this solver and this machine have one: a run started from the node
    card = dict(form.peek_params(), device="gpu", max_steps=20, output_root=str(Path(folder) / "card"))
    place = lambda: next(t.text() for t in node.face.widget().findChildren(QLabel) if t.text().startswith("Runs on"))   # noqa: E731
    form.combo_device.setCurrentText("gpu")
    ok(place() == "Runs on: graphics card (mixed)", "the node says where the run goes")
    form.combo_device.setCurrentText("cpu")
    refused = [m for level, m in check_run(card) if level == "error"]
    if refused:
        print("no card to run on:", refused[0])
    else:
        project.start_run(card)
        ok(wait_for(lambda: project.outcome != "") and project.outcome == "finished" and any("[GPU] Time steps on" in line for line in project.log_history), "a run on the card")
        project.outcome = ""

    # settings: errors by name, changes from the case, reset
    ok(form.changes() == {} and form.btn_reset.isHidden(), "a freshly chosen case has no changes")
    cfl = form.input_cfl.text()
    form.input_cfl.setText("fast")
    pump(0.05)
    ok(form.input_cfl.property("invalid") is True and [t for _, t in form.invalid_fields()] == ["CFL number: 'fast' is not a number"],
       "a value that cannot be read is marked and named")
    form.validate_and_accept()
    ok(bool(asked) and "CFL number" in asked[-1] and not project.running, "a run with such a value does not start and says why")
    form.input_cfl.setText("0.25")
    pump(0.05)
    ok(set(form.changes()) == {"input_cfl"} and form.input_cfl.property("changed") is True and "CFL number" in form.label_changes.text(),
       "a setting that differs from the case is marked")
    form.reset_changes()
    ok(form.input_cfl.text() == cfl and form.changes() == {} and not form.input_cfl.property("invalid"), "the settings go back to the case")

    # the values of the sides can be reached
    sections = form.config_sections
    ok(not sections.isTabVisible(form.geometry_section_index), "walls and open sides alone need no inlet or outlet values")
    form.combo_testcase.setCurrentText("Lid Driven Cavity")
    pump(0.05)
    ok(sections.isTabVisible(form.geometry_section_index) and not form.input_u_in.isHidden(),
       "the speed of the moving wall can be set on the solver page")
    form.combo_testcase.setCurrentText("Sod Shock Tube")
    pump(0.05)

    # finished
    form.input_output_root.setText(folder)
    form.input_nx.setText("200")
    form.input_save_interval.setText("20")
    bars = b.editors[ids["analysis"]].bars if ids["analysis"] in b.editors else None
    if bars is None:
        b.open_editor(ids["analysis"])
        bars = b.editors[ids["analysis"]].bars
    b.run_solver()
    ok(project.running and wait_for(lambda: bars.folder is not None or not project.running) and (not project.running or not bars.btn_run.isEnabled()),
       "no error bars can be asked for while the run goes")
    ok(wait_for(lambda: project.outcome != ""), "the run ends")
    ok(bars.btn_run.isEnabled(), "... and they can when it has ended")
    ok(project.outcome == "finished" and node.tone == "ok" and node.status.startswith("finished"), "a finished run is shown on its node")
    results = project.results_dir
    ok(results is not None and Path(folder).resolve() in results.resolve().parents, "the results go to the folder of the form")

    # the postprocessing page: the hidden page keeps the list only; the open one draws
    panel = b.editors[ids["results"]]
    panel._refresh()
    ok(len(panel.series.snapshots) >= 3 and panel.field.frame is None, "a hidden results page lists the snapshots and draws none")
    b.open_editor(ids["results"])
    ok(wait_for(lambda: panel.field.frame is not None and panel.field._im is not None, 10), "opened, it draws the last one")
    image = panel.field._im
    panel.cb_field.setCurrentIndex(1)
    ok(all("_" not in panel.cb_cmap.itemText(i) for i in range(panel.cb_cmap.count())) and "Spectral_r" in panel.cb_cmap.values()
       and panel.cb_cmap.currentText() in panel.cb_cmap.values(), "a list shows readable names and gives the solver's values")
    panel.cb_cmap.setCurrentIndex((panel.cb_cmap.currentIndex() + 1) % panel.cb_cmap.count())
    pump(0.1)
    ok(panel.field._im is image and panel.field.cax.get_ylabel() == panel.cb_field.currentText(),
       "another field or colour map is drawn into the same picture")
    panel.edit_min.setText("-1")
    panel.edit_max.setText("2.5")
    panel._limits_edited()
    ok(image.get_clim() == (-1.0, 2.5), "the colour range can be set by hand")
    panel.edit_max.setText("x")
    panel._limits_edited()
    ok(panel.edit_max.property("invalid") is True and image.get_clim()[0] == -1.0, "an end that is not a number is marked and not used")
    panel.edit_min.clear()
    panel.edit_max.clear()
    panel._limits_edited()
    fresh = ViewerPanel(str(results))
    fresh.show()
    fresh.sl_step.setValue(0)   # not in memory: read in the background
    ok(wait_for(lambda: fresh.series.is_loaded(0) and "reading" not in fresh.lbl_step.text(), 10)
       and "snapshot 1/" in fresh.lbl_step.text(), "a snapshot read in the background is shown when it is there")
    fresh._step_by(1)
    ok(fresh.sl_step.value() == 1 and not fresh.chk_follow.isChecked(), "the step keys move by one snapshot and stop following")
    from PIL import Image  # noqa: E402
    for name in ("a.gif", "a.webp"):
        done = fresh.export_animation(str(Path(folder) / name))
        with Image.open(Path(folder) / name) as animation:
            ok(done and animation.n_frames == len(fresh.series.snapshots), f"an animation has every snapshot ({name[2:]})")
    ok(not fresh.export_animation(str(Path(folder) / "b.gif"), lambda i: i < 1) and not (Path(folder) / "b.gif").exists()
       and fresh.sl_step.value() == 1, "a cancelled animation writes nothing and the view comes back")
    fresh.shutdown()
    fresh.close()

    import gui.viewer as viewer_module  # noqa: E402
    viewer_module.MAX_PICTURES = 2
    steps = fresh.animation_steps()
    viewer_module.MAX_PICTURES = 200
    ok(len(steps) == 2 and len(fresh.animation_steps()) == len(fresh.series.snapshots), "a long animation takes evenly spaced snapshots")

    # the viewer's monitor curves grow between two snapshots
    panel.tabs.setCurrentWidget(panel.monitor)
    pump(0.1)
    curve = len(panel.monitor.data)
    rows = next(results.glob("*_monitor.csv"))
    last = rows.read_text().strip().splitlines()[-1].split(",")
    with open(rows, "a") as f:
        f.write(",".join([str(int(float(last[0])) + 10), str(float(last[1]) + 0.01)] + last[2:]) + "\n")
    panel._refresh()
    ok(len(panel.monitor.data) == curve + 1, "the viewer's monitor curves grow without a new snapshot")
    panel.tabs.setCurrentIndex(0)

    # snapshots an earlier run left behind
    names = sorted(results.glob("*.vtr"), key=lambda p: int("".join(c for c in p.stem.rsplit("_", 1)[-1] if c.isdigit()) or 0))
    now = time.time()
    for i, path in enumerate(names):
        os.utime(path, (now - 100 + i, now - 100 + i))
    os.utime(names[-1], (now - 1000, now - 1000))
    series = Series(str(results))
    hidden = series.n_older
    series.show_older = True
    series.refresh()
    ok(hidden == 1 and len(series.snapshots) == len(names), "snapshots of an older run are counted and can be shown")

    # the monitor file is read as it grows
    csv = Path(folder) / "m.csv"
    csv.write_text("step,t,mass\n1,0.1,1\n2,0.2,1\n")
    tail = MonitorFile(csv)
    tail.update()
    with open(csv, "a") as f:
        f.write("3,0.3,1\n4,0.")   # the last line is being written
    tail.update()
    part = len(tail.table())
    with open(csv, "a") as f:
        f.write("4,1\n")
    tail.update()
    ok(part == 3 and list(tail.table()["t"]) == [0.1, 0.2, 0.3, 0.4], "the monitor file is read line by line as it grows")
    csv.write_text("step,t,mass\n1,0.5,2\n2,0.6,2\n")
    tail.update()
    ok(list(tail.table()["t"]) == [0.5, 0.6], "a monitor file written anew is read anew")

    # typed, and run by key while the cursor is still in the field
    b.open_editor(ids["geometry"])
    geometry = b.editors[ids["geometry"]]
    b.windows[ids["geometry"]].activateWindow()
    pump(0.1)
    for field, text in ((geometry.fields["Lx"], "1.5"), (geometry.edit_nx, "150")):
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, text)
        b.run_solver()
        wait_for(lambda: not project.running and project.outcome != "")
    ok(float(project.params["Lx"]) == 1.5 and str(project.params["nx"]) == "150", "a run by key uses what is still being typed")
    geometry._set_mesh("200", geometry.edit_ny.text())
    pump(0.1)

    # stopped, and two runs side by side
    b._select([sid])
    copy = b.duplicate_selected()[0]
    ok(b.editors[copy].input_nx.text() == "200" and any(l.dst == copy and l.dst_port == "geometry" for l in b.graph.links)
       and b.editors[copy].input_output_root.text() != form.input_output_root.text(),
       "a copied solver has the settings, the geometry and a results folder of its own")
    form.input_nx.setText("20000")
    b._select([sid])
    b.run_solver()
    ok(wait_for(lambda: project.t_now > 0 or project.outcome != "", 60) and project.running, "a long run is going")
    params = dict(project.params)
    ok(b._gate(copy, params) is not None and b._gate(copy, {**params, "output_root": folder + "/other"}) is None,
       "a second run of the case needs a folder of its own")
    b.stop_solver()
    ok(wait_for(lambda: project.outcome != "") and project.outcome == "stopped" and node.status.startswith("stopped"),
       "a stopped run is shown on its node")

    project.start_run(dict(params))
    pump(0.3)
    project.kill()
    ok(wait_for(lambda: project.outcome != "") and project.outcome == "stopped" and node.tone != "bad", "a killed run is not shown as a failure")

    # failed; the solver's own look at a run before it starts
    project.start_run({**params, "nx": "50", "reconstruction": "nonsense"})
    ok(wait_for(lambda: project.outcome != "") and project.outcome == "failed" and node.tone == "bad" and project.error in node.status
       and project.error != "", "a failed run shows the solver's message on its node")
    real_check, seen = setup_dialog.check_run, []
    setup_dialog.check_run = lambda params: [("error", "not like this")]
    form.validate_and_accept()
    ok(not project.running and asked[-1] == "not like this", "an error found by the solver's check stops the run before it starts")
    setup_dialog.check_run = lambda params: [("warning", "are you sure")]
    form._accepted_findings = [("warning", "are you sure")]
    form.input_nx.setText("50")
    form.validate_and_accept()
    ok(project.running or project.outcome == "finished", "a warning accepted once is not asked about again")
    setup_dialog.check_run = real_check
    wait_for(lambda: not project.running)

    # delete, undo
    form.input_cfl.setText("0.31")
    b.rename_node(sid, "Reference")
    n_nodes, n_links = len(b.graph.nodes), len(b.graph.links)
    b._delete([b.items[sid]], [])
    fewer = len(b.graph.nodes) == n_nodes - 1 and len(b.graph.links) < n_links
    b.undo_delete()
    back = next((i for i, n in b.graph.nodes.items() if n.title == "Reference"), None)
    ok(fewer and back is not None and b.editors[back].input_cfl.text() == "0.31" and len(b.graph.links) == n_links,
       "a deleted module comes back with its name, settings and links")

    # the command palette
    entries = b.palette_entries()
    ok(any(e[0] == "CFL number" for e in match(entries, "cfl")) and match(entries, "fit view")[0][0] == "Fit view"
       and any(e[0] == "Riemann solver" for e in match(entries, "low-mach"))
       and any(e[0] == "Lid Driven Cavity" for e in match(entries, "cavity lid")), "actions, cases and settings are found by a part of the name")
    palette = CommandPalette(entries, b)
    palette.edit.setText("CFL number")
    palette.run_current()
    pump(0.1)
    ok(any(win.isVisible() for win in b.windows.values()), "a setting found in the palette opens its editor")

    # without a solver
    import gui.workbench as shell  # noqa: E402

    def missing():
        raise shell.SolverNotFound("not built")
    real_cases, shell.available_cases = shell.available_cases, missing
    ok(any(e[0] == "Fit view" for e in b.palette_entries()), "the palette opens when the solver is not built")
    shell.available_cases = real_cases

    # the last session
    b.close()
    ok(session.is_file(), "closing keeps the session")
    c = Workbench(session_path=session)
    c.show()
    pump(0.1)
    ok(c.session_button.isVisible(), "the start card offers the last session")
    c.restore_session()
    ok(len(c.graph.nodes) == n_nodes and len(c.graph.links) == n_links and any(n.title == "Reference" for n in c.graph.nodes.values()),
       "the last session comes back")
    c._delete(list(c.items.values()), [])
    c.close()
    ok(len(read_state(session, c.specs)["nodes"]) == n_nodes, "an empty canvas does not replace the last session")

print("ALL PASSED" if not failures else f"{len(failures)} FAILED")
sys.exit(1 if failures else 0)
