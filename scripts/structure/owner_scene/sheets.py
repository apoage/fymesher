#!/usr/bin/env python3
"""FYM-FS5 contact sheets (numpy software rasteriser: orthographic, z-buffer, Lambert; no Blender).

    python sheets.py <out root> <variant> [--mid 1500]

Reads <out root>/<variant>/{input.obj,gt.json,labels.npz} and <out root>/results/<variant>/{rows from arm dirs,
oracle.json}; writes <out root>/sheets/<variant>.jpg (< 600 KB):
  row 1: input coloured by true part | function search on the fused input (term regions; grey = residual) |
         oracle split: best term per true part, with its readable math
  row 2: wires at the middle budget: function arm (FS1 terms level) | best plain arm (lowest mean_vis) | Blender
         QuadriFlow
  row 3: the function arm's level ladder (every budget)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scene_common import PARTS, read_obj, triangulate  # noqa: E402

TILE = 420
TXT = 104
PART_RGB = {"cube": (220, 90, 70), "bevel_cube": (240, 170, 60), "sphere": (90, 160, 230), "canister": (110, 200, 120),
            "head": (200, 130, 210), "soup": (130, 130, 130)}
VIEW = np.array([0.55, -1.0, 0.55])


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def basis(view):
    d = view / np.linalg.norm(view)
    up = np.array([0, 0, 1.0])
    x = np.cross(up, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return x, y, d


def render(V, F, face_rgb, frame, wire=False, size=TILE):
    """V (n,3), F polygon list, face_rgb (len(F),3) uint8; frame = (centre, half) shared by all tiles."""
    centre, half = frame
    x, y, d = basis(VIEW)
    P = V - centre
    sc = (size * 0.47) / half
    px = size / 2 + (P @ x) * sc
    py = size / 2 - (P @ y) * sc
    pz = P @ d
    T = triangulate(F)
    owner = np.repeat(np.arange(len(F)), [len(f) - 2 for f in F])
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    light = np.array([0.3, -0.8, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    col = np.asarray(face_rgb, float)[owner] * shade[:, None]
    img = np.full((size, size, 3), 250.0)
    zb = np.full((size, size), -np.inf)
    X, Y, Z = px[T], py[T], pz[T]
    x0 = np.clip(np.floor(X.min(1)).astype(int), 0, size - 1)
    x1 = np.clip(np.ceil(X.max(1)).astype(int), 0, size - 1)
    y0 = np.clip(np.floor(Y.min(1)).astype(int), 0, size - 1)
    y1 = np.clip(np.ceil(Y.max(1)).astype(int), 0, size - 1)
    for t in range(len(T)):  # bounded by the triangle count
        if x1[t] < x0[t] or y1[t] < y0[t]:
            continue
        gx, gy = np.meshgrid(np.arange(x0[t], x1[t] + 1) + 0.5, np.arange(y0[t], y1[t] + 1) + 0.5)
        ax, ay, bx, by, cx, cy = X[t, 0], Y[t, 0], X[t, 1], Y[t, 1], X[t, 2], Y[t, 2]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        l0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
        l1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        z = l0 * Z[t, 0] + l1 * Z[t, 1] + l2 * Z[t, 2]
        iy, ix = (gy[m] - 0.5).astype(int), (gx[m] - 0.5).astype(int)
        zz = z[m]
        w = zz > zb[iy, ix]
        zb[iy[w], ix[w]] = zz[w]
        img[iy[w], ix[w]] = col[t]
    if wire:
        tol = 0.012 * half  # world units: an edge is drawn when it is not behind the z-buffer by more than this
        for f in F:
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                L = int(max(abs(px[a] - px[b]), abs(py[a] - py[b]))) + 2
                s = np.linspace(0, 1, L)
                qx = px[a] + s * (px[b] - px[a])
                qy = py[a] + s * (py[b] - py[a])
                qz = pz[a] + s * (pz[b] - pz[a])
                ix, iy = qx.astype(int), qy.astype(int)
                ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
                ix, iy, qz = ix[ok], iy[ok], qz[ok]
                vis = qz >= zb[iy, ix] - tol
                img[iy[vis], ix[vis]] = (25, 25, 35)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def tile(img, title, lines, f1, f2):
    t = Image.new("RGB", (TILE, TILE + TXT), (255, 255, 255))
    t.paste(img, (0, 0))
    d = ImageDraw.Draw(t)
    d.text((6, TILE + 2), title, fill=(0, 0, 0), font=f1)
    for i, ln in enumerate(lines[:6]):
        d.text((6, TILE + 22 + 13 * i), ln[:72], fill=(40, 40, 40), font=f2)
    return t


def load_poly(p):
    V, F = read_obj(p)
    return V, F


def rows_of(res: Path):
    out = {}
    for j in sorted(res.glob("*/arm.json")):
        r = json.loads(j.read_text())
        d = j.parent
        if r["arm"] == "fs1_terms":
            for m in sorted(d.glob("mesh_*.obj")):
                b = int(m.stem.split("_")[1])
                sj = m.with_suffix(".score.json")
                out[("fs1_terms", b)] = (m, json.loads(sj.read_text()) if sj.is_file() else None, r)
        elif r.get("mesh"):
            sj = d / "mesh.score.json"
            out[(r["arm"], r["budget"])] = (d / "mesh.obj", json.loads(sj.read_text()) if sj.is_file() else None, r)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("variant")
    ap.add_argument("--mid", type=int, default=1500)
    ap.add_argument("--budgets", default="300,1500,6000")
    a = ap.parse_args(argv)
    f1, f2 = font(15), font(11)
    vdir = a.root / a.variant
    res = a.root / "results" / a.variant
    V, F = load_poly(vdir / "input.obj")
    T = triangulate(F)
    lab = np.load(vdir / "labels.npz")["labels"].astype(int)
    lo, hi = V.min(0), V.max(0)
    frame = ((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 * 0.9)
    rgbT = np.array([PART_RGB[PARTS[i]] for i in lab])
    tiles = []
    tiles.append(tile(render(V, T.tolist(), rgbT, frame), f"{a.variant}: input coloured by TRUE part",
                      [f"{len(T)} triangles; " + ", ".join(f"{p}" for p in PARTS),
                       "red cube, orange bevelled cube, blue ball,", "green squashed canister, violet face, grey soup"],
                      f1, f2))
    rows = rows_of(res)
    arm = json.loads((res / "fs1_terms" / "arm.json").read_text()) if (res / "fs1_terms" / "arm.json").is_file() else {}
    dec = arm.get("decision") or {}
    terms = arm.get("terms") or []
    grey = np.tile([150, 150, 150], (len(T), 1))
    tl = [f"decision: {'FOUND' if dec.get('found') else 'DECLINED'}; explained {dec.get('explained_visible_share')}",
          "best rejected term(s): " + "; ".join(t["math"][:40] for t in terms[:2]),
          "everything grey = residual, cooked by fymesher decimate"]
    tiles.append(tile(render(V, T.tolist(), grey, frame), "function search (FS1 terms) on the fused input", tl, f1, f2))
    orc = json.loads((res / "oracle.json").read_text()) if (res / "oracle.json").is_file() else {}
    rgbO = np.tile([150, 150, 150], (len(T), 1))
    ol = []
    for p, row in orc.items():
        cands = [(eng, row[eng]) for eng in ("fs1", "fs3_deformed") if row.get(eng) and row[eng].get("math")]
        acc = [c for c in cands if c[1].get("accepted")]
        pid = PARTS.index(p)
        if acc:
            rgbO[lab == pid] = PART_RGB[p]
            eng, r = acc[0]
            ol.append(f"{p}: ACCEPTED {eng}: {r['math'][:34]}")
        elif cands:
            eng, r = min(cands, key=lambda c: (not (c[1].get("errors") or {}).get("family_match"),
                                               c[1].get("loss_h", c[1].get("loss", 9e9))))
            e = r.get("errors") or {}
            em = max([v for k, v in e.items() if k.endswith("_rel") and k != "bevel_r_rel"] or [float("nan")])
            ol.append(f"{p}: rejected {eng}: {r['math'][:18]}.. err {em:.2g}")
        else:
            ol.append(f"{p}: nothing fitted")
    tiles.append(tile(render(V, T.tolist(), rgbO, frame), "ORACLE split: accepted term per true part (grey = none)",
                      ol, f1, f2))
    mid = a.mid
    plain = [(k, v) for k, v in rows.items() if k[1] == mid and k[0] in
             ("decimate", "quad", "voxel", "route_default", "route_low_poly") and v[1] and v[1].get("bench", {}).get("mean_vis_rel") is not None]
    best_plain = min(plain, key=lambda kv: kv[1][1]["bench"]["mean_vis_rel"]) if plain else None
    picks = [(("fs1_terms", mid), "function arm FS1 terms"), (best_plain[0] if best_plain else None, "best plain arm"),
             ((("bl_quadriflow", mid) if ("bl_quadriflow", mid) in rows else
               ("bl_quadriflow_on_voxel", mid) if ("bl_quadriflow_on_voxel", mid) in rows else ("bl_voxel_quads", mid)),
              "Blender floor (QuadriFlow refused the input when voxel+quads shown)")]
    for key, lbl in picks:
        if key is None or key not in rows:
            tiles.append(tile(Image.new("RGB", (TILE, TILE), (235, 235, 235)), f"{lbl}: no mesh", [], f1, f2))
            continue
        m, sc, _ = rows[key]
        Vm, Fm = load_poly(m)
        b = (sc or {}).get("bench", {})
        tiles.append(tile(render(Vm, Fm, np.tile([215, 215, 220], (len(Fm), 1)), frame, wire=True),
                          f"{lbl}: {key[0]} @ {key[1]}",
                          [f"tris {sc.get('tris')} quads {sc.get('quad_share')} comps {sc.get('components')} "
                           f"watertight {sc.get('watertight')}",
                           f"mean_vis/diag {b.get('mean_vis_rel')} sil IoU {round(b.get('sil_iou_mean') or 0, 3)}",
                           f"irregular {sc.get('irregular_share')} double walls {sc.get('double_walls', {}).get('faces')}"],
                          f1, f2))
    for bud in [int(x) for x in a.budgets.split(",")]:
        key = ("fs1_terms", bud)
        if key not in rows:
            tiles.append(tile(Image.new("RGB", (TILE, TILE), (235, 235, 235)), f"ladder {bud}: no mesh", [], f1, f2))
            continue
        m, sc, _ = rows[key]
        Vm, Fm = load_poly(m)
        tiles.append(tile(render(Vm, Fm, np.tile([215, 215, 220], (len(Fm), 1)), frame, wire=True),
                          f"function arm ladder: budget {bud}",
                          [f"tris {sc.get('tris')} (budget {bud}) comps {sc.get('components')} "
                           f"watertight {sc.get('watertight')}",
                           f"mean_vis/diag {(sc.get('bench') or {}).get('mean_vis_rel')}"], f1, f2))
    W = 3
    sheet = Image.new("RGB", (W * TILE, ((len(tiles) + W - 1) // W) * (TILE + TXT)), (255, 255, 255))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % W) * TILE, (i // W) * (TILE + TXT)))
    od = a.root / "sheets"
    od.mkdir(parents=True, exist_ok=True)
    out = od / f"{a.variant}.jpg"
    for q in (85, 75, 65, 55):  # bounded: keep under 600 KB
        sheet.save(out, quality=q)
        if out.stat().st_size < 600_000:
            break
    print(json.dumps({"sheet": str(out.name), "bytes": out.stat().st_size, "tiles": len(tiles)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
