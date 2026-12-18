"""Small rectangular MSH 4.1 ASCII fixtures."""
import math
from pathlib import Path
import random


def rectangle(path, nx, ny, *, triangles=False, jitter=0., angle=0., width=1., height=1.):
    """Rotate about the origin in radians. Jitter is a fraction of the spacing."""
    if min(nx, ny, width, height) <= 0 or not 0 <= jitter < .25:
        raise ValueError("invalid rectangle or jitter")
    rng = random.Random(42)
    c, s = math.cos(angle), math.sin(angle)
    points = {}
    sides = [[], [], [], []]
    cells = []
    stride = 2 * (nx + 1)
    for j in range(ny + 1):
        for i in range(nx + 1):
            a = 1 + j * stride + 2 * i
            d = jitter if 0 < i < nx and 0 < j < ny else 0
            x = width * (i + rng.uniform(-d, d)) / nx
            y = height * (j + rng.uniform(-d, d)) / ny
            points[a] = (c*x - s*y, s*x + c*y)
            if j < ny and i in (0, nx):
                sides[int(i == nx)].append((a, a + stride))
            if i < nx and j in (0, ny):
                sides[2 + int(j == ny)].append((a, a + 2))
            if i < nx and j < ny:
                b, e, h = a + 2, a + stride + 2, a + stride
                cells.extend([(a, b, e), (a, e, h)] if triangles else [(a, b, e, h)])

    with Path(path).open("w", encoding="ascii", newline="\r\n") as out:
        def emit(*args):
            print(*args, file=out)

        emit("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n5")
        for i, name in enumerate(("left", "right", "bottom", "top"), 1):
            emit(1, i, f'"{name}"')
        emit('2 1 "fluid"\n$EndPhysicalNames\n$Entities\n0 4 1 0')
        for i, block in enumerate(sides + [cells], 1):
            xs, ys = zip(*(points[n] for row in block for n in row))
            tag = i if i <= 4 else 1
            emit(tag, min(xs), min(ys), 0, max(xs), max(ys), 0, 1, tag, 0)
        emit("$EndEntities\n$Nodes")
        emit(1, len(points), 1, max(points))
        emit(2, 1, 0, len(points))
        for tag in points:
            emit(tag)
        for x, y in points.values():
            emit(x, y, 0)
        emit("$EndNodes\n$Elements")
        total = len(cells) + 2*(nx + ny)
        emit(5, total, 1, total)
        tag = 0
        for i, block in enumerate(sides + [cells], 1):
            emit(*( (1, i, 1) if i <= 4 else (2, 1, 2 if triangles else 3) ), len(block))
            for row in block:
                tag += 1
                emit(tag, *row)
        emit("$EndElements")
