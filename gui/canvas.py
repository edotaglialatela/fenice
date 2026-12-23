"""The canvas of the workbench: nodes to drag about, ports to drag a link from, links that follow the nodes.

Drawing and mouse handling only; what a link means, and what a node holds, is the business of ``gui.graph`` and ``gui.workbench``.
The scene asks the workbench through callbacks (``can_link``, ``on_link``, ``on_drop``, ``on_delete``, ``on_open``) so that it can be
driven the same way by a mouse and by a test.
"""
from __future__ import annotations

from PyQt6.QtCore import QMimeData, QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QDrag, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (QGraphicsItem, QGraphicsPathItem, QGraphicsProxyWidget, QGraphicsScene, QGraphicsView, QListWidget,
                             QStyleOptionGraphicsItem)

from gui.theme import COLORS

MIME = "application/x-fenice-module"
NODE_W, HEADER, STATUS, ROW, PORT_R = 248, 32, 24, 24, 6.5
_MODULE_COLOR = {
    "geometry": "route_geometry",
    "mesh": "route_geometry",
    "solver": "module_solver",
    "monitor": "module_monitor",
    "results": "module_results",
    "analysis": "module_results",
}


def type_color(kind: str) -> QColor:
    return QColor(COLORS.get(f"route_{kind}", COLORS["ink_soft"]))


class PortItem(QGraphicsItem):
    """A circle on the edge of a node; press on it and drag to another node's port to link them."""

    def __init__(self, node: "NodeItem", port, output: bool):
        super().__init__(node)
        self.node, self.port, self.output = node, port, output
        self.links: list["LinkItem"] = []
        self.hot = False   # a compatible target while a link is being dragged
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._hover = False
        self.setToolTip(f"{'Output' if output else 'Input'} · {port.label or port.name} ({port.type})")

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_R - 3, -PORT_R - 3, 2 * PORT_R + 6, 2 * PORT_R + 6)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        colour = type_color(self.port.type)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(COLORS["ink"]) if (self._hover or self.hot) else colour.darker(130), 2 if self.hot else 1.2))
        painter.setBrush(QBrush(colour if (self.links or self.hot) else QColor(COLORS["bg_surface"])))
        painter.drawEllipse(QPointF(0, 0), PORT_R, PORT_R)

    def scene_pos(self) -> QPointF:
        return self.mapToScene(QPointF(0, 0))

    def hoverEnterEvent(self, event) -> None:
        self._hover = True
        self.update()

    def hoverLeaveEvent(self, event) -> None:
        self._hover = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.scene().begin_link(self, event.scenePos())
            event.accept()
        else:
            super().mousePressEvent(event)


class LinkItem(QGraphicsPathItem):
    def __init__(self, a: PortItem, b: PortItem | None = None):
        super().__init__()
        self.a, self.b = a, b          # a is the first port pressed; b the port it ends on (None while dragging)
        self.end = a.scene_pos()
        self._focus: bool | None = None
        self.setZValue(-1)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, b is not None)
        self.update_path()

    def ports(self):
        """(output port, input port)."""
        return (self.a, self.b) if self.a.output else (self.b, self.a)

    def update_path(self) -> None:
        p0 = self.a.scene_pos()
        p1 = self.b.scene_pos() if self.b is not None else self.end
        src, dst = (p0, p1) if self.a.output else (p1, p0)   # the curve leaves an output to the right and enters an input from the left
        dx = max(60.0, abs(dst.x() - src.x()) * 0.5)
        path = QPainterPath(src)
        path.cubicTo(QPointF(src.x() + dx, src.y()), QPointF(dst.x() - dx, dst.y()), dst)
        self.setPath(path)

    def set_focus(self, focused: bool | None) -> None:
        if focused != self._focus:
            self._focus = focused
            self.update()

    def paint(self, painter: QPainter, option: QStyleOptionGraphicsItem, widget=None) -> None:
        colour = type_color(self.a.port.type)
        if self._focus is False:
            colour.setAlpha(140)
        else:
            colour.setAlpha(225 if self._focus is True else 180)
        pen = QPen(colour, 3.0 if self.isSelected() else (2.5 if self._focus is True else 1.8))
        if self.b is None:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())

    def shape(self) -> QPainterPath:   # a wider target than the line itself
        from PyQt6.QtGui import QPainterPathStroker
        stroker = QPainterPathStroker()
        stroker.setWidth(12)
        return stroker.createStroke(self.path())


class NodeItem(QGraphicsItem):
    def __init__(self, node_id: int, spec, title: str):
        super().__init__()
        self.node_id, self.spec, self.title = node_id, spec, title
        self.status = ""
        self.tone = ""          # "", "run", "ok" or "bad": the colour of the status line
        self.progress = 0.0     # 0 to 1: the bar under the status line of a running solver
        self.face: QGraphicsProxyWidget | None = None
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
                      | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.in_ports = {p.name: PortItem(self, p, False) for p in spec.inputs}
        self.out_ports = {p.name: PortItem(self, p, True) for p in spec.outputs}
        self._port_rows = max(len(spec.inputs), len(spec.outputs), 1)
        self._face_h = 0.0
        self._type_colour = QColor(COLORS.get(_MODULE_COLOR.get(spec.name, "primary"), COLORS["primary"]))
        self._layout()

    def set_face(self, widget) -> None:
        self.face = QGraphicsProxyWidget(self)
        widget.setStyleSheet("QWidget { background: transparent; }")
        self.face.setWidget(widget)
        self._face_h = float(widget.sizeHint().height())
        self.face.resize(NODE_W - 12, self._face_h)
        self._layout()

    def set_status(self, text: str, tone: str = "", progress: float = 0.0) -> None:
        if (text, tone, progress) != (self.status, self.tone, self.progress):
            self.status, self.tone, self.progress = text, tone, progress
            self.setToolTip(text if tone == "bad" else "")   # what went wrong is longer than the node
            self.update()

    def set_title(self, title: str) -> None:
        self.title = title
        self.update()

    def height(self) -> float:
        return HEADER + STATUS + self._port_rows * ROW + self._face_h + 8

    def _layout(self) -> None:
        self.prepareGeometryChange()
        y0 = HEADER + STATUS
        for i, p in enumerate(self.in_ports.values()):
            p.setPos(0, y0 + ROW * (i + 0.5))
        for i, p in enumerate(self.out_ports.values()):
            p.setPos(NODE_W, y0 + ROW * (i + 0.5))
        if self.face is not None:
            self.face.setPos(6, y0 + self._port_rows * ROW)

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, NODE_W + 4, self.height() + 4)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0, 0, NODE_W, self.height())
        selected = self.isSelected()
        painter.setPen(QPen(QColor(COLORS["primary"]) if selected else QColor(COLORS["border_strong"]), 2 if selected else 1))
        painter.setBrush(QColor(COLORS["bg_surface"]))
        painter.drawRoundedRect(rect, 8, 8)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._type_colour)
        painter.drawRoundedRect(QRectF(1, 1, NODE_W - 2, 4), 2, 2)
        bold = QFont(painter.font())
        bold.setBold(True)
        painter.setFont(bold)
        painter.setPen(QColor(COLORS["ink"]))
        painter.drawText(QRectF(12, 5, NODE_W - 24, HEADER - 4), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.title)
        small = QFont(painter.font())
        small.setBold(False)
        small.setPointSizeF(max(small.pointSizeF() - 1, 8))
        painter.setFont(small)
        tone = {"run": COLORS["route_run"], "ok": COLORS["success"], "bad": COLORS["error"]}.get(self.tone)
        left = 12
        if tone is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(tone))
            painter.drawEllipse(QPointF(16, HEADER + STATUS / 2), 4, 4)
            left = 25
        painter.setPen(QColor(tone or COLORS["ink_muted"]))
        painter.drawText(QRectF(left, HEADER, NODE_W - 12 - left, STATUS), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         painter.fontMetrics().elidedText(self.status, Qt.TextElideMode.ElideRight, NODE_W - 12 - left))
        if self.progress > 0:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(COLORS["bg_panel"]))
            painter.drawRoundedRect(QRectF(12, HEADER + STATUS - 1, NODE_W - 24, 4), 2, 2)
            painter.setBrush(QColor(COLORS["route_run"]))
            painter.drawRoundedRect(QRectF(12, HEADER + STATUS - 1, max((NODE_W - 24) * self.progress, 4), 4), 2, 2)
        painter.setPen(QColor(COLORS["ink_soft"]))
        y0 = HEADER + STATUS
        for i, p in enumerate(self.in_ports.values()):
            painter.drawText(QRectF(12, y0 + ROW * i, NODE_W / 2 - 14, ROW), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                             p.port.label or p.port.name)
        for i, p in enumerate(self.out_ports.values()):
            painter.drawText(QRectF(NODE_W / 2, y0 + ROW * i, NODE_W / 2 - 12, ROW),
                             Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, p.port.label or p.port.name)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for port in list(self.in_ports.values()) + list(self.out_ports.values()):
                for link in port.links:
                    link.update_path()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, event) -> None:
        self.scene().on_open(self)
        event.accept()


class GraphScene(QGraphicsScene):
    """Callbacks, set by the workbench: can_link(out_port, in_port) -> reason or None; on_link(out_port, in_port); on_drop(name, pos);
    on_delete(nodes, links); on_open(node)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.can_link = lambda out, inp: None
        self.on_link = lambda out, inp: None
        self.on_drop = lambda name, pos: None
        self.on_delete = lambda nodes, links: None
        self.on_open = lambda node: None
        self._drag: LinkItem | None = None
        self.setSceneRect(-2000, -2000, 4000, 4000)

    # ---- links
    def ports(self):
        return [i for i in self.items() if isinstance(i, PortItem)]

    def begin_link(self, port: PortItem, pos: QPointF) -> None:
        self._drag = LinkItem(port)
        self._drag.end = pos
        self.addItem(self._drag)
        self._drag.update_path()
        for other in self.ports():   # light up what the link can end on
            other.hot = other is not port and other.output != port.output and self._reason(port, other) is None
            other.update()

    def _reason(self, a: PortItem, b: PortItem) -> str | None:
        out, inp = (a, b) if a.output else (b, a)
        return self.can_link(out, inp)

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self._drag.end = event.scenePos()
            self._drag.update_path()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is not None:
            drag, self._drag = self._drag, None
            target = next((i for i in self.items(event.scenePos()) if isinstance(i, PortItem) and i is not drag.a), None)
            self.removeItem(drag)
            for other in self.ports():
                other.hot = False
                other.update()
            if target is not None and target.output != drag.a.output and self._reason(drag.a, target) is None:
                out, inp = (drag.a, target) if drag.a.output else (target, drag.a)
                self.on_link(out, inp)
            grabber = self.mouseGrabberItem()
            if grabber is not None:   # the port that took the press keeps the mouse until it is told the button is up
                grabber.ungrabMouse()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def add_link(self, out: PortItem, inp: PortItem) -> LinkItem:
        link = LinkItem(out, inp)
        out.links.append(link)
        inp.links.append(link)
        self.addItem(link)
        out.update()
        inp.update()
        return link

    def remove_link(self, link: LinkItem) -> None:
        for port in (link.a, link.b):
            if link in port.links:
                port.links.remove(link)
            port.update()
        self.removeItem(link)

    # ---- keys and drops
    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not isinstance(self.focusItem(), QGraphicsProxyWidget):
            sel = self.selectedItems()   # (a key typed in a node's own widget is that widget's)
            self.on_delete([i for i in sel if isinstance(i, NodeItem)], [i for i in sel if isinstance(i, LinkItem)])
            event.accept()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasFormat(MIME):
            event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasFormat(MIME):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        if event.mimeData().hasFormat(MIME):
            self.on_drop(bytes(event.mimeData().data(MIME)).decode(), event.scenePos())
            event.acceptProposedAction()


class GraphView(QGraphicsView):
    def __init__(self, scene: GraphScene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(COLORS["bg_window"]))
        self.setAcceptDrops(True)
        self._pan = None

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        super().drawBackground(painter, rect)
        painter.setPen(QPen(QColor(COLORS["grid"]), 1))
        step = 48
        x0, y0 = int(rect.left() // step) * step, int(rect.top() // step) * step
        pts = [QPointF(x, y) for x in range(x0, int(rect.right()) + step, step) for y in range(y0, int(rect.bottom()) + step, step)]
        painter.drawPoints(pts)

    def wheelEvent(self, event) -> None:
        k = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(k, k)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton:   # the middle button pans
            self._pan = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            d = event.position() - self._pan
            self._pan = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - d.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - d.y()))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.MiddleButton and self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        super().mouseReleaseEvent(event)


class Palette(QListWidget):
    """The modules that can be added; drag one onto the canvas, or double-click it."""

    def startDrag(self, actions) -> None:
        item = self.currentItem()
        if item is None or not (item.flags() & Qt.ItemFlag.ItemIsEnabled):
            return
        mime = QMimeData()
        mime.setData(MIME, str(item.data(Qt.ItemDataRole.UserRole)).encode())
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)
