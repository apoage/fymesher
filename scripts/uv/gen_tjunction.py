"""usage: gen_tjunction.py <seed> <out.obj>: synthetic 'fire-truck class' mesh: an assembly of boxes (body, cab, 4 wheel
blocks) whose edges carry extra collinear vertices (T-junction fixes); every box face is a polygon fan-triangulated
from one corner, so the fans along the extra vertices give exactly zero-area (collinear) triangles, as in the Kenney
fire truck. Coordinates are multiples of 1/40 (exact in binary up to the /40)."""
import sys, random
seed, out = int(sys.argv[1]), sys.argv[2]
rng = random.Random(seed)
V, F = [], []
def vid(p):
    V.append(p); return len(V) - 1
def box(x0, y0, z0, x1, y1, z1):
    # corners
    c = {}
    for i, x in enumerate((x0, x1)):
        for j, y in enumerate((y0, y1)):
            for k, z in enumerate((z0, z1)):
                c[(i, j, k)] = vid((x, y, z))
    # extra points on the 12 edges
    edge = {}
    def epts(a, b):
        key = (min(a, b), max(a, b))
        if key not in edge:
            n = rng.choice((0, 1, 2, 3))
            ts = sorted(rng.sample(range(1, 20), n))
            pa, pb = V[key[0]], V[key[1]]
            edge[key] = [vid(tuple(pa[d] + (pb[d] - pa[d]) * t / 20 for d in range(3))) for t in ts]
        pts = edge[key]
        return pts if key[0] == a else pts[::-1]
    quads = [((0,0,0),(0,1,0),(1,1,0),(1,0,0)), ((0,0,1),(1,0,1),(1,1,1),(0,1,1)), ((0,0,0),(1,0,0),(1,0,1),(0,0,1)),
             ((0,1,0),(0,1,1),(1,1,1),(1,1,0)), ((0,0,0),(0,0,1),(0,1,1),(0,1,0)), ((1,0,0),(1,1,0),(1,1,1),(1,0,1))]
    for q in quads:
        cs = [c[k] for k in q]
        poly = []
        for i in range(4):
            poly.append(cs[i]); poly += epts(cs[i], cs[(i + 1) % 4])
        s = rng.randrange(len(poly))
        poly = poly[s:] + poly[:s]
        for i in range(1, len(poly) - 1):
            F.append((poly[0], poly[i], poly[i + 1]))
d = lambda v: v / 40
box(d(-30), d(4), d(-66), d(30), d(48), d(30))
box(d(-26), d(48), d(-60), d(26), d(68), d(-20))
for sx in (-1, 1):
    for z in (-50, 14):
        x0 = 30 if sx > 0 else -38
        box(d(x0), d(0), d(z), d(x0 + 8), d(16), d(z + 16))
order = list(range(len(F))); rng.shuffle(order)
with open(out, "w") as f:
    for p in V: f.write("v %r %r %r\n" % p)
    for i in order: f.write("f %d %d %d\n" % tuple(v + 1 for v in F[i]))
