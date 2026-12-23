"""The 3-D view of the domain in the geometry node: the box and its sides, the base mesh on the far ones, the immersed body.

The view is parallel, so what lies behind and in front of the body is known without a depth test: Qt draws the far sides, then the picture
of the body, then the near edges. Only the body has two renderers, which give the same picture: NumPy on the processor (the default) and
OpenGL on the graphics card (`GpuRenderer`, if there is one). No physics and no solver call here: the triangles come from fenice.geometry."""
from __future__ import annotations

import math

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QImage, QMatrix4x4, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from gui.theme import COLORS

HOME = (-32.0, 22.0)          # turn about the vertical axis y and tilt towards the viewer [deg]
_LIGHT = np.array([-0.35, 0.5, 0.79])
_SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "gdi generic", "basic render", "software")


def view_matrix(turn: float, tilt: float) -> np.ndarray:
    """Rows: the directions to the right, up and towards the viewer, for a turn about y and a tilt [deg]."""
    a, b = math.radians(turn), math.radians(tilt)
    ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    return np.array([[ca, 0.0, sa], [sa * sb, cb, -ca * sb], [-sa * cb, sb, ca * cb]])


def shades(normals: np.ndarray) -> np.ndarray:
    """Brightness of faces with the given unit normals in view directions."""
    return 0.42 + 0.58 * np.clip(normals @ (_LIGHT / np.linalg.norm(_LIGHT)), 0.0, 1.0)


def unit_normals(tri: np.ndarray) -> np.ndarray:
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def render_cpu(tri: np.ndarray, normals: np.ndarray, m: np.ndarray, offset, w: int, h: int, color) -> QImage:
    """The triangles seen along the third row of `m` (3 x 3, pixels per metre) on a transparent picture of w x h pixels; `offset`: the pixel of
    the world's origin. Every triangle is cut into rows of pixels, the nearest pixel wins."""
    out = np.zeros((h, w, 4), np.uint8)   # (blue, green, red, alpha)
    unit = m / np.linalg.norm(m, axis=1, keepdims=True)
    seen = normals @ unit[2] > 1e-9
    v = tri[seen] @ m.T
    x, y, z = v[..., 0] + offset[0], offset[1] - v[..., 1], v[..., 2]
    on = (x.max(1) > 0) & (x.min(1) < w) & (y.max(1) > 0) & (y.min(1) < h) if len(v) else np.zeros(0, bool)
    x, y, z = x[on], y[on], z[on]
    level = np.clip(shades(normals[seen][on] @ unit.T)[:, None] * np.asarray(color, float), 0, 255).astype(np.uint8)
    top = np.clip(np.ceil(y.min(1) - 0.5), 0, h).astype(np.int64) if len(x) else np.zeros(0, np.int64)
    rows = np.maximum(np.clip(np.ceil(y.max(1) - 0.5), 0, h).astype(np.int64) - top, 0) if len(x) else top
    if rows.sum():
        t = np.repeat(np.arange(len(rows)), rows)
        r = np.arange(len(t)) - np.repeat(np.cumsum(rows) - rows, rows) + top[t]
        yc = r + 0.5
        left, right = np.full(len(t), np.inf), np.full(len(t), -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            ya, yb = y[t, a], y[t, b]
            cross = (ya <= yc) != (yb <= yc)
            xc = x[t, a] + (yc - ya) * (x[t, b] - x[t, a]) / np.where(cross, yb - ya, 1.0)
            left = np.where(cross, np.minimum(left, xc), left)
            right = np.where(cross, np.maximum(right, xc), right)
        hit = right > left
        t, r, left, right = t[hit], r[hit], left[hit], right[hit]
        i0 = np.clip(np.ceil(left - 0.5), 0, w).astype(np.int64)
        n = np.maximum(np.clip(np.ceil(right - 0.5), 0, w).astype(np.int64) - i0, 0)
        k = np.repeat(np.arange(len(n)), n)
        i = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + i0[k]
        # the plane of each triangle: depth = z0 + p (x - x0) + q (y - y0)
        e1, e2 = (np.stack([x[:, a] - x[:, 0], y[:, a] - y[:, 0], z[:, a] - z[:, 0]], 1) for a in (1, 2))
        c = np.cross(e1, e2)
        d = np.where(np.abs(c[:, 2]) > 1e-12, c[:, 2], 1e-12)
        tk = t[k]
        depth = z[tk, 0] - (c[tk, 0] * (i + 0.5 - x[tk, 0]) + c[tk, 1] * (r[k] + 0.5 - y[tk, 0])) / d[tk]
        depth = np.clip(depth, z.min(1)[tk], z.max(1)[tk])
        pixel = r[k] * w + i
        near = np.full(w * h, -np.inf)
        np.maximum.at(near, pixel, depth)
        first = depth == near[pixel]
        flat = out.reshape(-1, 4)
        flat[pixel[first], :3] = level[tk[first]][:, ::-1]
        flat[pixel[first], 3] = 255
    return QImage(out.tobytes(), w, h, 4 * w, QImage.Format.Format_ARGB32_Premultiplied).copy()


class GpuRenderer:
    """The same picture from the graphics card, drawn off screen. Raises RuntimeError if there is no hardware OpenGL 2.1."""

    _VERTEX = """#version 120
attribute vec3 point; attribute vec3 normal; varying float shade;
uniform mat4 place; uniform mat4 turn; uniform vec3 light;
void main() { gl_Position = place * vec4(point, 1.0); shade = 0.42 + 0.58 * clamp(dot((turn * vec4(normal, 0.0)).xyz, light), 0.0, 1.0); }"""
    _FRAGMENT = """#version 120
varying float shade; uniform vec3 color;
void main() { gl_FragColor = vec4(min(color * shade, vec3(1.0)), 1.0); }"""

    def __init__(self):
        from PyQt6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
        from PyQt6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setDepthBufferSize(24)
        self.context = QOpenGLContext()
        self.context.setFormat(fmt)
        if not self.context.create():
            raise RuntimeError("no OpenGL context")
        self.surface = QOffscreenSurface()
        self.surface.setFormat(self.context.format())
        self.surface.create()
        if not self.surface.isValid() or not self.context.makeCurrent(self.surface):
            raise RuntimeError("no off-screen OpenGL surface")
        try:
            profile = QOpenGLVersionProfile()
            profile.setVersion(2, 1)
            self.gl = QOpenGLVersionFunctionsFactory.get(profile, self.context)
            if self.gl is None:
                raise RuntimeError("no OpenGL 2.1")
            self.name = str(self.gl.glGetString(0x1F01) or "unknown")   # GL_RENDERER
            if any(s in self.name.lower() for s in _SOFTWARE):
                raise RuntimeError(f"OpenGL runs in software ({self.name})")
            self.program = QOpenGLShaderProgram()
            if not (self.program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, self._VERTEX)
                    and self.program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, self._FRAGMENT) and self.program.link()):
                raise RuntimeError("the OpenGL shader does not compile: " + self.program.log())
        finally:
            self.context.doneCurrent()
        self.buffer = None
        self.count = 0
        self._held = None   # the triangles on the card

    def close(self) -> None:
        """Gives back what is held on the card, while its context is current."""
        if self.context.makeCurrent(self.surface):
            if self.buffer is not None:
                self.buffer.destroy()
            self.program.removeAllShaders()
            self.buffer = self.program = self._held = None
            self.context.doneCurrent()

    def render(self, tri, normals, m, offset, w: int, h: int, color) -> QImage:
        from PyQt6.QtCore import QSize
        from PyQt6.QtGui import QVector3D
        from PyQt6.QtOpenGL import QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
        if not self.context.makeCurrent(self.surface):
            raise RuntimeError("the OpenGL context is lost")
        gl = self.gl
        fbo = None
        try:
            if self._held is not tri:
                middle = tri.reshape(-1, 3).mean(0)   # (single precision on the card: coordinates about the middle)
                data = np.empty((len(tri), 3, 6), np.float32)
                data[..., :3], data[..., 3:] = tri - middle, normals[:, None]
                if self.buffer is not None:
                    self.buffer.destroy()
                self.buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                if not self.buffer.create():
                    raise RuntimeError("no memory for the body on the graphics card")
                self.buffer.bind()
                raw = data.tobytes()
                self.buffer.allocate(raw, len(raw))
                self.buffer.release()
                self.count, self._held, self._middle = 3 * len(tri), tri, middle
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
            fmt.setSamples(4)
            fbo = QOpenGLFramebufferObject(QSize(w, h), fmt)
            if not fbo.isValid() or not fbo.bind():
                raise RuntimeError("no OpenGL picture of this size")
            gl.glViewport(0, 0, w, h)
            gl.glClearColor(0.0, 0.0, 0.0, 0.0)
            gl.glClear(0x4000 | 0x0100)   # colour and depth
            gl.glEnable(0x0B71)           # GL_DEPTH_TEST
            unit = m / np.linalg.norm(m, axis=1, keepdims=True)
            at = m @ self._middle
            far = np.linalg.norm(m[2]) * np.linalg.norm(np.ptp(tri.reshape(-1, 3), axis=0)) + 1.0
            place = np.vstack([np.append(m[0], at[0] + offset[0] - w / 2) * 2 / w, np.append(m[1], at[1] - offset[1] + h / 2) * 2 / h,
                               np.append(-m[2], 0.0) / far, [0, 0, 0, 1]])
            turn = np.eye(4)
            turn[:3, :3] = unit
            p, light = self.program, _LIGHT / np.linalg.norm(_LIGHT)
            p.bind()
            p.setUniformValue(p.uniformLocation("place"), QMatrix4x4(*map(float, place.ravel())))
            p.setUniformValue(p.uniformLocation("turn"), QMatrix4x4(*map(float, turn.ravel())))
            p.setUniformValue(p.uniformLocation("light"), QVector3D(*map(float, light)))
            p.setUniformValue(p.uniformLocation("color"), QVector3D(*(float(c) / 255.0 for c in color)))
            self.buffer.bind()
            for name, start in (("point", 0), ("normal", 12)):
                where = p.attributeLocation(name)
                p.enableAttributeArray(where)
                p.setAttributeBuffer(where, 0x1406, start, 3, 24)   # GL_FLOAT
            gl.glDrawArrays(0x0004, 0, self.count)                  # GL_TRIANGLES
            self.buffer.release()
            p.release()
            fbo.release()
            return fbo.toImage().convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
        finally:
            del fbo
            self.context.doneCurrent()


class DomainView(QWidget):
    """The domain in 3-D. A drag turns it, a drag with the right or middle button moves it, the wheel zooms, a double click shows it whole."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAccessibleName("3-D view of the domain")
        self.size3 = np.array([1.0, 1.0, 1.0])
        self.cells = (1, 1, 1)
        self.sides: dict[str, str] = {}
        self.tri = self.normals = self.ends = self.box = None
        self.grid = True
        self.turn, self.tilt = HOME
        self.zoom, self.at = 1.0, np.zeros(3)   # `at`: the point in the middle of the view, from the domain's centre in units of its diagonal
        self.gpu: GpuRenderer | None = None
        self.gpu_failed = None                  # called with a message when the graphics card stops answering
        self._press = None
        self._coarse = False                    # while the view moves the processor draws fewer pixels
        self._picture = None                    # (what it shows, the picture of the body)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(160)
        self._timer.timeout.connect(self._settle)

    # ---- what is shown
    def set_scene(self, size, cells, sides, tri=None, ends=None, box=None, grid=True) -> None:
        """size: Lx, Ly, Lz; cells: of the shown mesh level; sides: name -> condition; tri: the body; ends: the contour closing an extruded body
        at both z sides; box: a refined region (x0, x1, y0, y1, z0, z1). The camera stays."""
        self.size3 = np.maximum(np.asarray(size, float), 1e-300)
        self.cells, self.sides, self.ends, self.box, self.grid = tuple(cells), dict(sides), ends, box, grid
        if tri is not self.tri:
            self.tri, self.normals = tri, None if tri is None else unit_normals(tri)
            self._picture = None
        self.update()

    def set_gpu(self, on: bool) -> str:
        """Switches the renderer; the name of the graphics card, or "" with the processor. Raises RuntimeError without one."""
        if isinstance(self.gpu, GpuRenderer):
            self.gpu.close()
        self.gpu = None
        if on:
            self.gpu = GpuRenderer()
        self._picture = None
        self.update()
        return self.gpu.name if self.gpu else ""

    def camera(self) -> list[float]:
        return [self.turn, self.tilt, self.zoom, *map(float, self.at)]

    def set_camera(self, values) -> None:
        values = [float(v) for v in values]
        if len(values) == 6 and all(map(math.isfinite, values)) and values[2] > 0.0:
            self.turn, self.tilt, self.zoom, self.at = values[0], values[1], values[2], np.array(values[3:])
            self.update()

    def show_domain(self) -> None:
        self.turn, self.tilt = HOME
        self.zoom, self.at = 1.0, np.zeros(3)
        self.update()

    def show_body(self) -> None:
        if self.tri is None:
            return
        p = self.tri.reshape(-1, 3)
        lo, hi = p.min(0), p.max(0)
        self.at = (0.5 * (lo + hi) - 0.5 * self.size3) / np.linalg.norm(self.size3)
        self.zoom = 1.0
        m, _ = self._transform()
        span = np.ptp((p @ m.T)[:, :2], axis=0)
        self.zoom = float(np.clip(0.7 * min(self.width() / max(span[0], 1e-9), self.height() / max(span[1], 1e-9)), 0.05, 500.0))
        self.update()

    # ---- the projection
    def _transform(self):
        """(3 x 3 matrix in pixels per metre, the pixel of the world's origin)."""
        corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) * self.size3
        span = np.ptp(corners @ view_matrix(*HOME).T, axis=0)
        scale = self.zoom * min(0.82 * self.width() / span[0], 0.8 * self.height() / span[1])
        m = scale * view_matrix(self.turn, self.tilt)
        c = m @ (0.5 * self.size3 + self.at * np.linalg.norm(self.size3))
        return m, np.array([0.5 * self.width() - c[0], 0.5 * self.height() + c[1]])

    def _points(self, p, m, o) -> list[QPointF]:
        v = np.asarray(p, float) @ m.T
        return [QPointF(o[0] + a, o[1] - b) for a, b in v[:, :2]]

    def body_picture(self) -> QImage | None:
        """The body alone on a transparent picture (the last one if nothing has changed)."""
        if self.tri is None or not len(self.tri):
            return None
        ratio = self.devicePixelRatioF()
        f = ratio if self.gpu else (1.0 if self._coarse else 2.0 * max(1.0, round(ratio)))   # (the processor smooths edges by drawing twice as fine)
        w, h = max(int(self.width() * f), 1), max(int(self.height() * f), 1)
        m, o = self._transform()
        key = (w, h, m.tobytes(), o.tobytes(), self.gpu is None)
        if self._picture is None or self._picture[0] != key:
            c = QColor(COLORS["route_geometry"])
            args = (self.tri, self.normals, m * f, o * f, w, h, (c.red(), c.green(), c.blue()))
            image = None
            if self.gpu is not None:
                try:
                    image = self.gpu.render(*args)
                except RuntimeError as exc:
                    self.gpu = None
                    if self.gpu_failed:
                        QTimer.singleShot(0, lambda text=str(exc): self.gpu_failed(text))
                    key = key[:4] + (True,)
            self._picture = (key, image if image is not None else render_cpu(*args))
        return self._picture[1]

    # ---- drawing
    def paintEvent(self, event) -> None:
        q = QPainter(self)
        q.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        q.fillRect(self.rect(), QColor(COLORS["bg_window"]))
        m, o = self._transform()
        near = {}
        for d, axis in enumerate("xyz"):
            for s, end in enumerate(("min", "max")):
                near[axis + end] = (1 if s else -1) * m[2, d] > 1e-9 * abs(m).max()
        for side, front in near.items():
            if not front:
                self._draw_side(q, side, m, o)
        self._draw_edges(q, m, o, near, False)
        if self.box is not None:
            self._draw_box(q, m, o)
        image = self.body_picture()
        if image is not None:
            q.drawImage(QRectF(self.rect()), image)
        if self.ends is not None:
            for side, z in (("zmin", 0.0), ("zmax", self.size3[2])):
                if near[side]:   # (this end lies in front of the whole body)
                    path = QPainterPath()
                    path.addPolygon(QPolygonF(self._points(np.column_stack([self.ends, np.full(len(self.ends), z)]), m, o)))
                    path.closeSubpath()
                    c = QColor(COLORS["route_geometry"])
                    q.fillPath(path, c.darker(108))
                    q.strokePath(path, QPen(c.darker(135), 1.0))
        self._draw_edges(q, m, o, near, True)
        self._draw_labels(q, m, o, near)
        self._draw_axes(q)

    def _corner(self, side: str):
        d = "xyz".index(side[0])
        return d, (self.size3[d] if side.endswith("max") else 0.0), [k for k in range(3) if k != d]

    def _draw_side(self, q, side, m, o) -> None:
        d, at, (a, b) = self._corner(side)
        p = np.zeros((4, 3))
        p[:, d] = at
        p[1:3, a], p[2:, b] = self.size3[a], self.size3[b]
        q.setPen(Qt.PenStyle.NoPen)
        q.setBrush(QColor(COLORS["bg_surface"]))
        q.drawPolygon(QPolygonF(self._points(p, m, o)))
        if not self.grid:
            return
        q.setPen(QPen(QColor(COLORS["border"]), 0.6))
        for u, v in ((a, b), (b, a)):   # lines u = const of the mesh, if their gap on the screen is a few pixels and the side is not seen edge on
            n = self.cells[u]
            across = np.linalg.norm(m[:2, v])
            gap = abs(np.linalg.det(m[:2][:, [u, v]])) / max(across, 1e-300) * self.size3[u] / n
            if gap < 4.0 or n > 4000:
                continue
            ends = np.zeros((2 * (n - 1), 3))
            ends[:, d] = at
            ends[:, u] = np.repeat(np.arange(1, n) * self.size3[u] / n, 2)
            ends[1::2, v] = self.size3[v]
            pts = self._points(ends, m, o)
            for k in range(0, len(pts), 2):
                q.drawLine(pts[k], pts[k + 1])

    def _edges(self, lo, hi):
        """The twelve edges of a box: (end, end, the two sides that meet there)."""
        for d in range(3):
            a, b = [k for k in range(3) if k != d]
            for i in (0, 1):
                for j in (0, 1):
                    p = np.array(lo, float)
                    p[a], p[b] = (hi if i else lo)[a], (hi if j else lo)[b]
                    e = p.copy()
                    e[d] = hi[d]
                    yield p, e, ("xyz"[a] + ("max" if i else "min"), "xyz"[b] + ("max" if j else "min"))

    def _draw_edges(self, q, m, o, near, front: bool) -> None:
        q.setPen(QPen(QColor(COLORS["ink"] if front else COLORS["border_strong"]), 1.3 if front else 1.0))
        for p, e, sides in self._edges(np.zeros(3), self.size3):
            if any(near[s] for s in sides) == front:
                q.drawLine(*self._points([p, e], m, o))

    def _draw_box(self, q, m, o) -> None:
        x0, x1, y0, y1, z0, z1 = self.box
        lo, hi = np.clip([x0, y0, z0], 0.0, self.size3), np.clip([x1, y1, z1], 0.0, self.size3)
        q.setPen(QPen(QColor(COLORS["action"]), 1.2, Qt.PenStyle.DashLine))
        for p, e, _ in self._edges(lo, hi):
            q.drawLine(*self._points([p, e], m, o))

    def _draw_labels(self, q, m, o, near) -> None:
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        q.setFont(font)
        metrics = q.fontMetrics()
        taken: list[QRectF] = []
        for side in sorted(near, key=lambda s: not near[s]):   # the near sides first: a far one gives way
            d, at, (a, b) = self._corner(side)
            c = 0.5 * self.size3
            c[d] = at
            if near[side] and d != 1:
                c[1] = 0.07 * self.size3[1]   # (low on a near side: the middle would cover the body)
            p = self._points([c], m, o)[0]
            text = f"{side[0]} {side[1:]}: {self.sides.get(side, '')}"
            r = QRectF(metrics.boundingRect(text)).adjusted(-5, -2, 5, 2)
            r.moveCenter(p)
            if any(r.intersects(t) for t in taken):
                continue
            taken.append(r)
            back = QColor(COLORS["bg_surface"])
            back.setAlphaF(0.85 if near[side] else 0.6)
            q.setPen(Qt.PenStyle.NoPen)
            q.setBrush(back)
            q.drawRoundedRect(r, 3, 3)
            q.setPen(QColor(COLORS["ink"] if near[side] else COLORS["ink_muted"]))
            q.drawText(r, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_axes(self, q) -> None:
        r, o = view_matrix(self.turn, self.tilt), QPointF(44.0, self.height() - 44.0)
        for d in np.argsort(r[2]):   # the axis pointing at the viewer last
            tip = o + QPointF(28.0 * r[0, d], -28.0 * r[1, d])
            q.setPen(QPen(QColor(COLORS["ink_soft"]), 1.6))
            q.drawLine(o, tip)
            q.drawText(QRectF(tip.x() + 7 * r[0, d] - 8, tip.y() - 7 * r[1, d] - 8, 16, 16), Qt.AlignmentFlag.AlignCenter, "xyz"[d])

    # ---- the mouse
    def _moved(self) -> None:
        self._coarse = self.gpu is None
        self._timer.start()
        self.update()

    def _settle(self) -> None:
        if self._press is None:
            self._coarse = False
            self.update()

    def mousePressEvent(self, e) -> None:
        self._press = (e.position(), self.turn, self.tilt, self.at.copy())
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, e) -> None:
        if self._press is None:
            return
        p, turn, tilt, at = self._press
        dx, dy = e.position().x() - p.x(), e.position().y() - p.y()
        if e.buttons() & Qt.MouseButton.LeftButton:
            self.turn = (turn + 0.4 * dx + 180.0) % 360.0 - 180.0
            self.tilt = float(np.clip(tilt + 0.4 * dy, -90.0, 90.0))
        else:
            m, _ = self._transform()
            s2 = (m[0] ** 2).sum() * np.linalg.norm(self.size3)
            self.at = at - (dx * m[0] - dy * m[1]) / s2
        self._moved()

    def mouseReleaseEvent(self, e) -> None:
        self._press = None
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self._timer.start()

    def mouseDoubleClickEvent(self, e) -> None:
        self.show_domain()

    def wheelEvent(self, e) -> None:
        k = 1.2 ** (e.angleDelta().y() / 120.0)
        new = float(np.clip(self.zoom * k, 0.05, 500.0))
        m, _ = self._transform()
        s2 = (m[0] ** 2).sum() * np.linalg.norm(self.size3)
        dx, dy = e.position().x() - 0.5 * self.width(), e.position().y() - 0.5 * self.height()
        self.at = self.at + (dx * m[0] - dy * m[1]) / s2 * (1.0 - self.zoom / new)   # the point under the pointer stays
        self.zoom = new
        self._moved()
        e.accept()
