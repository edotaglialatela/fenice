"""Small mapped and rectangular MSH 4.1 ASCII fixtures."""
import math
from pathlib import Path
import random


def rectangle(path, nx, ny, *, triangles=False, jitter=0., angle=0., width=1., height=1., mapping=None,
              approach=0):
    """Map or rotate the grid. Jitter is a fraction of the spacing.

    A positive approach gives the first such number of bottom edges their own patch.
    """
    if min(nx, ny, width, height) <= 0 or not 0 <= jitter < .25:
        raise ValueError("invalid rectangle or jitter")
    if not 0 <= approach < nx:
        raise ValueError("the approach must leave at least one bottom edge")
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
            points[a] = mapping(x, y) if mapping else (c*x - s*y, s*x + c*y)
            if j < ny and i in (0, nx):
                sides[int(i == nx)].append((a, a + stride))
            if i < nx and j in (0, ny):
                sides[2 + int(j == ny)].append((a, a + 2))
            if i < nx and j < ny:
                b, e, h = a + 2, a + stride + 2, a + stride
                cells.extend([(a, b, e), (a, e, h)] if triangles else [(a, b, e, h)])

    names = ["left", "right", "bottom", "top"]
    if approach:
        # Split the upstream portion of the lower boundary off the plate.
        names.append("approach")
        sides.append(sides[2][:approach])
        sides[2] = sides[2][approach:]
    with Path(path).open("w", encoding="ascii", newline="\r\n") as out:
        def emit(*args):
            print(*args, file=out)

        emit("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n" + str(len(names)+1))
        for i, name in enumerate(names, 1):
            emit(1, i, f'"{name}"')
        emit('2 1 "fluid"\n$EndPhysicalNames\n$Entities\n0', len(names), 1, 0)
        for i, block in enumerate(sides + [cells], 1):
            xs, ys = zip(*(points[n] for row in block for n in row))
            tag = i if i <= len(names) else 1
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
        emit(len(names)+1, total, 1, total)
        tag = 0
        for i, block in enumerate(sides + [cells], 1):
            emit(*( (1, i, 1) if i <= len(names) else (2, 1, 2 if triangles else 3) ), len(block))
            for row in block:
                tag += 1
                emit(tag, *row)
        emit("$EndElements")


def wedge(path):
    """Mach 2 wedge with a flat approach and a 10 degree compression corner."""
    def map_point(x, y):
        floor = max(x - .25, 0.) * math.tan(math.radians(10))
        return x, floor + (1.5 - floor)*y

    rectangle(path, 96, 80, width=1.5, mapping=map_point)


def cylinder(path, n=32):
    """Upper quadrant of the upstream annulus, from cylinder to far field."""
    def map_point(x, y):
        radius = 1 + 3*x
        angle = math.pi*y/2
        return -radius*math.cos(angle), radius*math.sin(angle)

    rectangle(path, 3*n, 2*n, mapping=map_point)
