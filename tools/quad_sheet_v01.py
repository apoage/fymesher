"""Quad wireframe sheet for docs/m3 (JPEG <= 300 KB): orthographic CPU ray casts (open3d) of each panel's mesh
shaded grey, triangles tinted orange, its polygon edges drawn dark (depth-tested against the ray-cast surface),
irregular vertices dotted (valence 3 blue, 5 red, >= 6 magenta).
python -I quad_sheet_v01.py <out.jpg (new)> <title> <panel> [<panel> ...]
panel = "<label>|<quads.obj or .glb>|<view>[,<view>...][|<game bakeref_v01.json>]"   views from VIEWS (frame: the
mesh's own, glTF Y up); with a bakeref json the mesh is in the project's bench frame and is mapped back (p / scale + offset).
Own code (numpy + open3d + PIL)."""
import os
import sys

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

VIEWS = {"front": [0, 0, -1], "side": [-1, 0, 0], "zside": [0, 0.0001, -1], "xside": [-1, 0.0001, 0], "xside3q": [-0.8, -0.35, -0.3], "top": [0, -1, 0.0001], "bottom": [0, 1, 0.0001],
         "3q": [-0.6, -0.55, -0.6], "3qlow": [0.6, 0.35, -0.6], "back3q": [0.6, -0.55, 0.6], "3qb": [0.6, -0.45, 0.6]}
PX = int(os.environ.get("SHEET_PX", "420"))


def load_obj(path):
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.array(V), F


def triangulate(F):
    T, owner = [], []
    for i, f in enumerate(F):
        for k in range(1, len(f) - 1):
            T.append([f[0], f[k], f[k + 1]])
            owner.append(i)
    return np.array(T, np.int64), np.array(owner)


def render(V, F, view, px=PX):
    T, owner = triangulate(F)
    d = np.array(VIEWS[view], float)
    d /= np.linalg.norm(d)
    up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([0, 0, 1.0])
    r = np.cross(d, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, d)
    c = (V.min(0) + V.max(0)) / 2
    ext = np.linalg.norm(V.max(0) - V.min(0)) * 0.55
    xs = np.linspace(-ext, ext, px)
    gx, gy = np.meshgrid(xs, -xs)
    org = c + gx[..., None] * r + gy[..., None] * u - d * ext * 4
    rays = np.concatenate([org, np.broadcast_to(d, org.shape)], -1).reshape(-1, 6).astype(np.float32)
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(T.astype(np.uint32)))
    ans = sc.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy().reshape(px, px)
    pid = ans["primitive_ids"].numpy().reshape(px, px).astype(np.int64)
    hit = np.isfinite(t)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    L = -d + 0.6 * u + 0.3 * r
    L /= np.linalg.norm(L)
    img = np.full((px, px, 3), 255.0)
    nn = n[np.where(hit, pid, 0)]
    sh = np.clip(np.abs((nn * L).sum(-1)), 0, 1) * 0.65 + 0.3
    is_tri = np.array([len(F[o]) == 3 for o in owner])
    base = np.where(is_tri[np.where(hit, pid, 0)][..., None], np.array([250, 190, 120.0]), np.array([205, 205, 210.0]))
    img[hit] = (base * sh[..., None])[hit]
    im = Image.fromarray(img.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    # project helpers
    def proj(p):
        q = p - c
        return ((q @ r + ext) / (2 * ext) * (px - 1), (ext - q @ u) / (2 * ext) * (px - 1), q @ d + ext * 4)
    tol = 0.004 * ext * 4
    edges = set()
    for f in F:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edges.add((min(a, b), max(a, b)))
    for a, b in edges:
        pa, pb = V[a], V[b]
        m = max(2, int(np.linalg.norm(pb - pa) / (2 * ext) * px))
        pts = pa[None] + (pb - pa)[None] * np.linspace(0, 1, m + 1)[:, None]
        seg = []
        for p in pts:
            x, y, z = proj(p)
            ix, iy = int(round(x)), int(round(y))
            vis = 0 <= ix < px and 0 <= iy < px and hit[iy, ix] and z <= t[iy, ix] + tol
            seg.append((x, y, vis))
        for i in range(len(seg) - 1):
            if seg[i][2] and seg[i + 1][2]:
                dr.line([seg[i][:2], seg[i + 1][:2]], fill=(25, 25, 40), width=1)
    val = np.zeros(len(V), int)
    for a, b in edges:
        val[a] += 1
        val[b] += 1
    for v in np.nonzero((val != 4) & (val > 0))[0]:
        x, y, z = proj(V[v])
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < px and 0 <= iy < px and hit[iy, ix] and z <= t[iy, ix] + tol:
            col = (40, 90, 230) if val[v] == 3 else (220, 40, 40) if val[v] == 5 else (200, 0, 200)
            rad = 2.5 if len(V) < 1500 else 1.4
            dr.ellipse([x - rad, y - rad, x + rad, y + rad], fill=col)
    return im


def main():
    out, title, panels = sys.argv[1], sys.argv[2], sys.argv[3:]
    if os.path.exists(out):
        raise SystemExit("exists " + out)
    rows = []
    for pan in panels:
        parts = pan.split("|")
        label, path, views = parts[:3]
        if path.endswith(".glb"):
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import glb_np
            V, T = glb_np.load(path)
            F = [list(map(int, t)) for t in T]
        else:
            V, F = load_obj(path)
        if len(parts) > 3:
            import json
            fr = json.load(open(parts[3]))["frame"]
            V = V / fr["scale"] + np.array(fr["offset"])
        nq = sum(len(f) == 4 for f in F)
        nt = sum(len(f) == 3 for f in F)
        ims = [render(V, F, v) for v in views.split(",")]
        rows.append((label + "  (%d quads, %d tris = %d triangles)" % (nq, nt, 2 * nq + nt), ims))
    w = max(len(r[1]) for r in rows) * PX
    H = 34 + len(rows) * (PX + 22)
    sheet = Image.new("RGB", (w, H), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
        small = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = small = ImageFont.load_default()
    dr.text((8, 8), title, fill=(0, 0, 0), font=font)
    y = 34
    for label, ims in rows:
        dr.text((8, y + 2), label, fill=(30, 30, 30), font=small)
        for i, im in enumerate(ims):
            sheet.paste(im, (i * PX, y + 20))
        y += PX + 22
    for q in (88, 80, 72, 64, 56, 48, 40):
        sheet.save(out, "JPEG", quality=q, optimize=True)
        if os.path.getsize(out) <= 300_000:
            break
    print(out, os.path.getsize(out), sheet.size)


if __name__ == "__main__":
    main()
