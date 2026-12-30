#!/usr/bin/env python3
"""Write a closed, capped cylinder OBJ that fits examples/guides/barrel_v01.json (radius 0.3, z in [-0.5, 0.5]).

Usage: python3 examples/guides/make_cylinder.py out.obj [segments=48] [rings=24]
Stdlib only. This is a stand-in so the barrel_v01.json example has a mesh to run on; it is NOT a barrel.
"""
import math
import sys

if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
    print(__doc__.strip())
    sys.exit(0)
if len(sys.argv) < 2 or sys.argv[1].startswith("-"):  # a flag is never an output name (D3 P3: '--help' was written)
    print(__doc__.strip(), file=sys.stderr)
    sys.exit(2)
out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 48
m = int(sys.argv[3]) if len(sys.argv) > 3 else 24
R, H = 0.3, 1.0
v, f = [], []
for j in range(m + 1):  # side rings, bottom (z=-H/2) to top
    z = -H / 2 + H * j / m
    for i in range(n):
        a = 2 * math.pi * i / n
        v.append((R * math.cos(a), R * math.sin(a), z))
bot, top = len(v), len(v) + 1
v += [(0.0, 0.0, -H / 2), (0.0, 0.0, H / 2)]
for j in range(m):
    for i in range(n):
        a, b = j * n + i, j * n + (i + 1) % n
        f += [(a, b, b + n), (a, b + n, a + n)]  # outward (counter-clockwise seen from outside)
for i in range(n):
    i2 = (i + 1) % n
    f.append((bot, i2, i))  # bottom cap, normal -z
    f.append((top, m * n + i, m * n + i2))  # top cap, normal +z
with open(out, "w") as fh:
    fh.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in v)
    fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
print(f"{out}: {len(v)} vertices, {len(f)} triangles")
