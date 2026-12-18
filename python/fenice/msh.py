"""MSH 4.1 ASCII files: the named boundaries of a mesh, and small fixtures (mapped and rectangular planes, boxes of the four
3-D cell types)."""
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


# The faces of the 3-D cells as positions in their node lists, by element type (4 to 7).
FACES = {
    4: ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    5: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
    6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    7: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
}


def box(path, nx, ny, nz, *, cells="hex", jitter=0., rotation=None, width=1., height=1., depth=1.):
    """A box of hexahedra, prisms, tetrahedra or pyramids, sides left/right (x), bottom/top (y), back/front (z).

    `cells` is "hex", "prism" (two per lattice cell), "tet" (six) or "pyramid" (six, round a node at the centre).
    Jitter is a fraction of the spacing, for interior nodes. `rotation` is a 3x3 matrix applied to every node.
    """
    kind = {"tet": 4, "hex": 5, "prism": 6, "pyramid": 7}.get(cells)
    if kind is None or min(nx, ny, nz, width, height, depth) <= 0 or not 0 <= jitter < .2:
        raise ValueError("invalid box, cell type or jitter")
    rng = random.Random(42)
    nodes, lattice, size = [], {}, (nx, ny, nz)
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                d = jitter if 0 < i < nx and 0 < j < ny and 0 < k < nz else 0
                lattice[i, j, k] = len(nodes)
                nodes.append([(index + rng.uniform(-d, d)) * length / n
                              for index, n, length in zip((i, j, k), size, (width, height, depth))])
    logical = {tag: key for key, tag in lattice.items()}
    elements = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                c = [lattice[i+a, j+b, k+e] for e in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
                if kind == 5:
                    elements.append(c)
                elif kind == 6:
                    elements += [[c[0], c[1], c[2], c[4], c[5], c[6]], [c[0], c[2], c[3], c[4], c[6], c[7]]]
                elif kind == 4:
                    elements += [[c[0], c[a], c[b], c[6]] for a, b in ((1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1))]
                else:
                    apex = len(nodes)
                    nodes.append([sum(nodes[n][q] for n in c) / 8 for q in range(3)])
                    elements += [[c[a] for a in base] + [apex] for base in
                                 ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (0, 3, 7, 4), (1, 5, 6, 2))]
    seen = {}
    for element in elements:
        for face in FACES[kind]:
            row = [element[a] for a in face]
            key = frozenset(row)
            seen[key] = None if key in seen else row
    names = ["left", "right", "bottom", "top", "back", "front"]
    sides = [[] for _ in names]
    for row in (r for r in seen.values() if r is not None):
        for axis in range(3):
            values = {logical[n][axis] if n in logical else -1 for n in row}
            if values in ({0}, {size[axis]}):
                sides[2*axis + (values != {0})].append(row)
                break
        else:
            raise AssertionError("a face on no side of the box")
    if rotation is not None:
        nodes = [[sum(rotation[a][b] * p[b] for b in range(3)) for a in range(3)] for p in nodes]

    blocks = []   # (dimension, entity, element type, rows)
    for tag, rows in enumerate(sides, 1):
        for element_type, corners in ((2, 3), (3, 4)):
            part = [r for r in rows if len(r) == corners]
            if part:
                blocks.append((2, tag, element_type, part))
    blocks.append((3, 1, kind, elements))
    with Path(path).open("w", encoding="ascii", newline="\r\n") as out:
        def emit(*args):
            print(*args, file=out)

        emit("$MeshFormat\n4.1 0 8\n$EndMeshFormat\n$PhysicalNames\n7")
        for i, name in enumerate(names, 1):
            emit(2, i, f'"{name}"')
        emit('3 1 "fluid"\n$EndPhysicalNames\n$Entities\n0 0 6 1')
        bounds = [min(p[q] for p in nodes) for q in range(3)] + [max(p[q] for p in nodes) for q in range(3)]
        for i in range(1, 7):
            emit(i, *bounds, 1, i, 0)
        emit(1, *bounds, 1, 1, 0)
        emit("$EndEntities\n$Nodes")
        emit(1, len(nodes), 1, len(nodes))
        emit(3, 1, 0, len(nodes))
        for tag in range(1, len(nodes) + 1):
            emit(tag)
        for p in nodes:
            emit(*p)
        emit("$EndNodes\n$Elements")
        total = sum(len(block[3]) for block in blocks)
        emit(len(blocks), total, 1, total)
        tag = 0
        for dim, entity, element_type, rows in blocks:
            emit(dim, entity, element_type, len(rows))
            for row in rows:
                tag += 1
                emit(tag, *(n + 1 for n in row))
        emit("$EndElements")


# Nodes per element of the first-order types, by element type: line, triangle, quadrangle, four 3-D cells, point.
_NODES_PER_ELEMENT = {1: 2, 2: 3, 3: 4, 4: 4, 5: 8, 6: 6, 7: 5, 15: 1}


def boundaries(path):
    """The named boundaries of a mesh: {"dim": 2 or 3, "cells": count, "names": [...], "edges": {name: [((x, y), (x, y)), ...]}}.

    "names" are the physical groups one dimension below the cells that hold elements; "edges" is filled for a planar mesh only.
    A file that cannot be read as such a mesh raises ValueError with what to change.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    sections, name, body = {}, None, []
    for line in text.splitlines():
        if line.startswith("$End"):
            if name:
                sections[name] = body
            name = None
        elif line.startswith("$"):
            name, body = line[1:].strip(), []
        elif name:
            body.append(line)
    version = " ".join(sections.get("MeshFormat", [])).split()
    if version[:2] != ["4.1", "0"]:
        raise ValueError("not an MSH 4.1 ASCII file: save it in that format")
    try:
        labels = {}
        for line in sections.get("PhysicalNames", [])[1:]:
            dim, tag, label = line.split(None, 2)
            labels[int(dim), int(tag)] = label.strip().strip('"')

        def reader(key):
            return iter(" ".join(sections.get(key, [])).split())

        groups = {}
        tokens = reader("Entities")
        counts = [int(next(tokens, 0)) for _ in range(4)]
        for dim, count in enumerate(counts):
            for _ in range(count):
                tag = int(next(tokens))
                for _ in range(6 if dim else 3):
                    next(tokens)
                groups[dim, tag] = [abs(int(next(tokens))) for _ in range(int(next(tokens)))]
                if dim:
                    for _ in range(int(next(tokens))):
                        next(tokens)

        points = {}
        tokens = reader("Nodes")
        blocks = int(next(tokens))
        for _ in range(3):
            next(tokens)
        for _ in range(blocks):
            dim, _, parametric, count = (int(next(tokens)) for _ in range(4))
            tags = [int(next(tokens)) for _ in range(count)]
            for tag in tags:
                points[tag] = (float(next(tokens)), float(next(tokens)))
                for _ in range(1 + (dim if parametric else 0)):
                    next(tokens)

        found = []   # (dimension, entity, element type, node lists)
        tokens = reader("Elements")
        blocks = int(next(tokens))
        for _ in range(3):
            next(tokens)
        for _ in range(blocks):
            dim, entity, kind, count = (int(next(tokens)) for _ in range(4))
            if kind not in _NODES_PER_ELEMENT:
                raise ValueError("only first-order elements can be read: mesh with element order 1")
            rows = []
            for _ in range(count):
                next(tokens)
                rows.append([int(next(tokens)) for _ in range(_NODES_PER_ELEMENT[kind])])
            found.append((dim, entity, kind, rows))

        top = max((dim for dim, _, _, rows in found if rows), default=0)
        if top < 2:
            raise ValueError("the file holds no cells: mesh the region, and put it in a physical group if the boundaries are in one")
        tags, edges = set(), {}
        for dim, entity, _, rows in found:
            if dim != top - 1 or not rows:
                continue
            for tag in groups.get((dim, entity), []):
                if (dim, tag) not in labels:
                    raise ValueError(f"boundary group {tag} has no name")
                tags.add(tag)
                if top == 2:
                    edges.setdefault(labels[dim, tag], []).extend((points[a], points[b]) for a, b in rows)
    except (StopIteration, KeyError, IndexError) as exc:
        raise ValueError("the file is incomplete or malformed") from exc
    if not tags:
        raise ValueError("no named boundaries: put every boundary in a named physical group")
    return {"dim": top, "cells": sum(len(rows) for dim, _, _, rows in found if dim == top),
            "names": [labels[top - 1, tag] for tag in sorted(tags)], "edges": edges}

