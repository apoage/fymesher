"""FYM-FS2 layout sheets (what the owner looks at): per object one JPEG < 600 KB. Rows = arms (ours UV0, ours UV1,
Blender Smart UV); per row: the UV layout with charts coloured by program term and labelled (residual grey), next to a
checker-textured view of the mesh with that UV (software z-buffer render, no Blender). Needs Pillow.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75), (227, 119, 194),
           (23, 190, 207), (188, 189, 34), (57, 59, 121), (173, 73, 74), (99, 121, 57), (206, 109, 189), (49, 130, 189)]
GREY = (150, 150, 150)


def _font(sz: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def term_colour(group: int | None) -> tuple[int, int, int]:
    return GREY if group is None or group < 0 else PALETTE[group % len(PALETTE)]


def draw_layout(uv: np.ndarray, face_group: np.ndarray, labels: list[tuple[str, np.ndarray]], size: int, title: str) -> Image.Image:
    """UV triangles filled with their group colour (light), edges darker; labels at given UV points."""
    im = Image.new("RGB", (size, size), (255, 255, 255))
    d = ImageDraw.Draw(im, "RGBA")
    pad = 6
    s = size - 2 * pad
    d.rectangle([pad, pad, pad + s, pad + s], outline=(0, 0, 0))
    P = uv.reshape(-1, 2)
    lo = np.minimum(P.min(0), 0.0)
    hi = np.maximum(P.max(0), 1.0)
    span = float(max(hi - lo))

    def tx(p):
        return (pad + (p[0] - lo[0]) / span * s, pad + s - (p[1] - lo[1]) / span * s)
    for f in range(len(uv)):
        c = term_colour(int(face_group[f]))
        pts = [tx(p) for p in uv[f]]
        d.polygon(pts, fill=c + (150,), outline=tuple(int(x * 0.6) for x in c) + (255,))
    fnt = _font(max(11, size // 40))
    for txt, p in labels:
        x, y = tx(p)
        d.text((x, y), txt, fill=(0, 0, 0), font=fnt, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    d.text((pad + 4, pad + 2), title, fill=(0, 0, 0), font=_font(max(12, size // 34)), stroke_width=2, stroke_fill=(255, 255, 255))
    return im


def render_checker(V: np.ndarray, F: np.ndarray, uv: np.ndarray, face_group: np.ndarray, size: int, az: float = 35.0,
                   el: float = 28.0, checks: int = 24) -> Image.Image:
    """Orthographic z-buffer render, checker texture from the UV (checks per unit UV, so equal squares = uniform
    texel density), tinted with the group colour, Lambert shaded."""
    a, e = math.radians(az), math.radians(el)
    dview = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    up = np.array([0.0, 0.0, 1.0])
    rx = np.cross(up, dview)
    rx /= np.linalg.norm(rx)
    ry = np.cross(dview, rx)
    c = 0.5 * (V.min(0) + V.max(0))
    X = (V - c) @ rx
    Y = (V - c) @ ry
    Z = (V - c) @ dview
    ext = max(float(np.ptp(X)), float(np.ptp(Y)), 1e-12) * 1.08
    px = (X / ext + 0.5) * size
    py = (0.5 - Y / ext) * size
    zb = np.full((size, size), -np.inf)
    img = np.full((size, size, 3), 255.0)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    light = dview * 0.8 + np.array([0.2, -0.3, 0.6])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    for f in range(len(F)):
        i0, i1, i2 = F[f]
        xs = np.array([px[i0], px[i1], px[i2]])
        ys = np.array([py[i0], py[i1], py[i2]])
        x0, x1 = max(int(xs.min()), 0), min(int(math.ceil(xs.max())), size - 1)
        y0, y1 = max(int(ys.min()), 0), min(int(math.ceil(ys.max())), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-12:
            continue
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not ins.any():
            continue
        z = l0 * Z[i0] + l1 * Z[i1] + l2 * Z[i2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        win = ins & (z > sub)
        if not win.any():
            continue
        u = l0 * uv[f, 0, 0] + l1 * uv[f, 1, 0] + l2 * uv[f, 2, 0]
        v = l0 * uv[f, 0, 1] + l1 * uv[f, 1, 1] + l2 * uv[f, 2, 1]
        chk = ((np.floor(u * checks) + np.floor(v * checks)) % 2).astype(float)
        base = np.array(term_colour(int(face_group[f])), float)
        col = (0.55 + 0.45 * chk)[..., None] * (0.45 * base + 0.55 * 255.0)[None, None, :] * shade[f]
        sub[win] = z[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = col[win]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def compose(rows: list[dict[str, Any]], V: np.ndarray, F: np.ndarray, out: Path, title: str, cell: int = 420,
            az: float = 35.0, el: float = 28.0) -> int:
    """rows: [{"name", "uv", "group", "labels", "caption"}] -> one JPEG (quality lowered until < 600 KB)."""
    head = 34
    W, H = 2 * cell, head + len(rows) * (cell + 26)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), title, fill=(0, 0, 0), font=_font(18))
    y = head
    for r in rows:
        lay = draw_layout(r["uv"], r["group"], r.get("labels", []), cell, r["name"])
        ren = render_checker(V, F, r["uv"], r["group"], cell, az, el)
        sheet.paste(lay, (0, y))
        sheet.paste(ren, (cell, y))
        d.text((8, y + cell + 4), r.get("caption", ""), fill=(0, 0, 0), font=_font(13))
        y += cell + 26
    out.parent.mkdir(parents=True, exist_ok=True)
    for q in (88, 80, 70, 60, 50):
        sheet.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size < 600_000:
            break
    return out.stat().st_size
