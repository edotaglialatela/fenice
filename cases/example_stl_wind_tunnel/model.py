"""Writes model.stl: a cone of half angle 15 degrees with a round nose, 100 mm across at its flat base. The tip of the nose is the origin."""
import math
import struct
from pathlib import Path

import numpy as np

NOSE, BASE, ANGLE, AROUND = 25.0, 50.0, math.radians(15.0), 48   # radii [mm], half angle, sides round the axis

# the outline (x, r) from the tip to the rim of the base
arc = np.linspace(0.0, math.pi / 2 - ANGLE, 17)
outline = [(NOSE * (1 - math.cos(a)), NOSE * math.sin(a)) for a in arc]
x, r = outline[-1]
end = x + (BASE - r) / math.tan(ANGLE)
outline += [(x + s * (end - x), r + s * (BASE - r)) for s in np.linspace(0.0, 1.0, 9)[1:]] + [(end, 0.0)]

turn = 2 * math.pi * np.arange(AROUND + 1) / AROUND
turn[-1] = 0.0   # the last side ends where the first begins
ring = [np.array([(x, r * math.cos(t), r * math.sin(t)) for t in turn]) for x, r in outline]
triangles = []
for a, b in zip(ring, ring[1:]):
    for k in range(AROUND):
        for t in ((a[k], b[k + 1], b[k]), (a[k], a[k + 1], b[k + 1])):
            if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-9:
                triangles.append(t)
with open(Path(__file__).with_name("model.stl"), "wb") as f:   # binary STL: 80 bytes of text, the count, then 50 bytes per triangle
    f.write(b"blunt cone, millimetres".ljust(80) + struct.pack("<I", len(triangles)))
    for t in triangles:
        f.write(struct.pack("<12fH", 0, 0, 0, *np.ravel(t), 0))
