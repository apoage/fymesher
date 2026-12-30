#!/usr/bin/env python3
"""FYM-FS4 contact sheets: per cell one JPEG with three tiles: input (shaded) | the function search with the template
term (wireframe, closed quad loops around the template features red, the features' edge rings orange) | the quad arm
at the same count (wireframe, its loops around the same features red). Software rasteriser (orthographic, z-buffer,
Lambert, hidden-line wire), numpy + Pillow; no Blender. View: from the mesh centre towards the face features (eyes /
mouth) when the template has them, else along the smallest principal axis.

    python3 sheets_characters.py --bench DIR --cells model@level,... --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import terms.loops_measure as LM  # noqa: E402

TILE = 520
TEXT_H = 64


def _font(sz: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def view_frame(V: np.ndarray, features: list[dict], F: list[list[int]] | None = None) -> np.ndarray:
    c = V.mean(0)
    face = [f for f in features if any(k in f["name"] for k in ("eye", "mouth", "muzzle"))]
    if face and F:
        # look along the summed area normal of the input around the face features
        T = tri_faces(F)
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        cen = V[T].mean(1)
        d = np.zeros(3)
        for f in face:
            m = np.linalg.norm(cen - np.asarray(f["centre"]), axis=1) < 3.0 * float(f["radius"])
            d += n[m].sum(0)
        if np.linalg.norm(d) < 1e-12:
            d = np.mean([f["centre"] for f in face], axis=0) - c
        d = d / max(np.linalg.norm(d), 1e-12)
    else:
        _, _, Vt = np.linalg.svd(V - c, full_matrices=False)
        d = Vt[2]
    eyes = [f["centre"] for f in features if "eye" in f["name"]]
    mouth = [f["centre"] for f in features if "mouth" in f["name"]]
    if eyes and mouth:                  # face up: mouth -> eyes
        up0 = np.mean(eyes, axis=0) - np.mean(mouth, axis=0)
    else:
        _, _, Vt = np.linalg.svd(V - c, full_matrices=False)
        up0 = Vt[0] if abs(float(Vt[0] @ d)) < 0.9 else Vt[1]
    up0 = up0 - (up0 @ d) * d
    x = np.cross(up0, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    return np.stack([x, y, d])          # rows: screen x, screen y, towards the viewer


def tri_faces(faces: list[list[int]]) -> np.ndarray:
    out = []
    for f in faces:
        for k in range(1, len(f) - 1):
            out.append([f[0], f[k], f[k + 1]])
    return np.asarray(out, np.int64).reshape(-1, 3)


def render(V: np.ndarray, faces: list[list[int]], R: np.ndarray, lo: np.ndarray, scale: float, wire: bool,
           red: list[list[int]] = (), orange: list[np.ndarray] = ()) -> Image.Image:
    P = V @ R.T
    xy = (P[:, :2] - lo) * scale + 0.04 * TILE
    xy[:, 1] = TILE - xy[:, 1]
    z = P[:, 2]
    T = tri_faces(faces)
    zb = np.full((TILE, TILE), -np.inf)
    img = np.full((TILE, TILE, 3), 255.0)
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    nn = np.linalg.norm(n, axis=1)
    shade = np.abs(n[:, 2]) / np.maximum(nn, 1e-30)
    for t in range(len(T)):
        a, b, c = xy[T[t]]
        x0, x1 = int(max(0, np.floor(min(a[0], b[0], c[0])))), int(min(TILE - 1, np.ceil(max(a[0], b[0], c[0]))))
        y0, y1 = int(max(0, np.floor(min(a[1], b[1], c[1])))), int(min(TILE - 1, np.ceil(max(a[1], b[1], c[1]))))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
        l1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
        l2 = 1 - l0 - l1
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not m.any():
            continue
        zz = l0 * z[T[t, 0]] + l1 * z[T[t, 1]] + l2 * z[T[t, 2]]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        w = m & (zz > sub)
        sub[w] = zz[w]
        g = 90 + 150 * shade[t]
        img[y0:y1 + 1, x0:x1 + 1][w] = (g * 0.93, g * 0.95, g)
    im = Image.fromarray(img.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    eps = 2e-3 * float(np.ptp(z) or 1.0)

    def visible(p, q):
        mx = 0.5 * (xy[p] + xy[q])
        i, j = int(np.clip(mx[1], 0, TILE - 1)), int(np.clip(mx[0], 0, TILE - 1))
        return 0.5 * (z[p] + z[q]) >= zb[i, j] - eps

    if wire:
        seen = set()
        for f in faces:
            for k in range(len(f)):
                p, q = int(f[k]), int(f[(k + 1) % len(f)])
                e = (min(p, q), max(p, q))
                if e in seen:
                    continue
                seen.add(e)
                if visible(p, q):
                    dr.line([tuple(xy[p]), tuple(xy[q])], fill=(40, 40, 60), width=1)
    for lp in red:
        for k in range(len(lp)):
            p, q = lp[k], lp[(k + 1) % len(lp)]
            if visible(p, q):
                dr.line([tuple(xy[p]), tuple(xy[q])], fill=(220, 20, 20), width=3)
    for pts in orange:
        Q = (np.asarray(pts, float) @ R.T)
        s = (Q[:, :2] - lo) * scale + 0.04 * TILE
        s[:, 1] = TILE - s[:, 1]
        if len(s) >= 2:
            dr.line([tuple(p) for p in np.vstack([s, s[:1]])], fill=(255, 140, 0), width=2)
    return im


def loops_near(V: np.ndarray, faces, features: list[dict]) -> list[list[int]]:
    if not faces or all(len(f) != 4 for f in faces):
        return []
    loops = LM.closed_quad_loops(V, faces)
    out = []
    for f in features:
        if f.get("closed", True):
            out += [lp for lp in loops if LM.loops_around(V, [lp], f["centre"], float(f["radius"])) == 1]
    return out


def sheet(cell_dir: Path, level: str, row: dict, out: Path) -> Path:
    ref = cell_dir / "work" / "input_welded.obj"
    Vi, Fi = LM.read_poly_obj(ref)
    feats = row.get("features") or []
    R = view_frame(Vi, feats, Fi)
    P = Vi @ R.T
    lo = P[:, :2].min(0)
    scale = 0.92 * TILE / float(max(np.ptp(P[:, 0]), np.ptp(P[:, 1]), 1e-12))
    kind = row["ours_kind"]
    ours = {"joined": f"level_{level}_joined.obj", "template_quads": f"level_{level}_quads.obj"}.get(kind,
                                                                                                    f"level_{level}.obj")
    Vo, Fo = LM.read_poly_obj(cell_dir / ours)
    qa = row.get("quad_arm", {})
    tiles = [render(Vi, Fi, R, lo, scale, False)]
    tiles.append(render(Vo, Fo, R, lo, scale, True, loops_near(Vo, Fo, feats),
                        [f["ring_points"] for f in feats if f.get("ring_points")]))
    if qa.get("file"):
        Vq, Fq = LM.read_poly_obj(cell_dir / f"quad_{level}" / qa["file"])
        tiles.append(render(Vq, Fq, R, lo, scale, True, loops_near(Vq, Fq, feats)))
    W = Image.new("RGB", (TILE * len(tiles), TILE + TEXT_H), "white")
    for i, t in enumerate(tiles):
        W.paste(t, (i * TILE, TEXT_H))
    dr = ImageDraw.Draw(W)
    f1 = _font(15)
    o = row.get("ours", {})
    def lp(d):
        return " ".join(f"{k}:{v}" for k, v in (d or {}).items()) or "-"
    labels = [[f"input ({len(Fi)} faces)", f"{row['model']} @ {level}",
               "red: closed quad loops round features; orange: template rings"],
              [f"terms + template ({kind}): {o.get('tris_equiv')} tris-eq", f"quad share {o.get('quad_share')}, "
               f"irregular {o.get('irregular')}", f"loops {lp(o.get('loops'))}"],
              [f"remesh --mode quad: {qa.get('tris_equiv')} tris-eq", f"quad share {qa.get('quad_share')}, "
               f"irregular {qa.get('irregular')}", f"loops {lp(qa.get('loops'))}"]]
    for i in range(len(tiles)):
        for j, t in enumerate(labels[i]):
            dr.text((i * TILE + 6, 3 + 20 * j), t[:62], fill=(0, 0, 0) if j < 2 else (90, 0, 0), font=f1)
    out.parent.mkdir(parents=True, exist_ok=True)
    W.save(out, quality=88)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = json.loads((a.bench / "characters_bench.json").read_text())
    for cell in a.cells.split(",")[:12]:
        m, lv = cell.split("@")
        r = [x for x in rows if x["model"] == m and str(x["level"]) == lv]
        if not r:
            print(f"no row {cell}", file=sys.stderr)
            continue
        p = sheet(a.bench / m, lv, r[0], a.out / f"{m}_{lv}.jpg")
        print(p, p.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
