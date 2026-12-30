#!/usr/bin/env python3
"""Fast deterministic wireframe-over-shaded comparison sheet renderer (JPEG < 600 KB).

Headless, zero OpenGL/X11/Blender dependency; uses Numba z-buffered flat shading + barycentric anti-aliased wireframe.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numba
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import camera_basis, load_welded_mesh  # noqa: E402


@numba.njit(cache=False)
def _raster_wire_shaded(
    V: np.ndarray,
    F: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    center: np.ndarray,
    radius: float,
    W: int,
    H: int,
    wire_px: float,
) -> np.ndarray:
    """Render (H, W, 3) uint8 shaded mesh with black wireframe edges."""
    img = np.full((H, W, 3), 245, dtype=np.uint8)
    zbuf = np.full((H, W), 1e30, dtype=np.float64)
    scale = (min(W, H) - 12) / (2.0 * radius)
    cx = 0.5 * W
    cy = 0.5 * H

    nv = V.shape[0]
    px = np.empty(nv, dtype=np.float64)
    py = np.empty(nv, dtype=np.float64)
    pz = np.empty(nv, dtype=np.float64)
    for i in range(nv):
        dx = V[i, 0] - center[0]
        dy = V[i, 1] - center[1]
        dz = V[i, 2] - center[2]
        u = dx * right[0] + dy * right[1] + dz * right[2]
        v = dx * up[0] + dy * up[1] + dz * up[2]
        d = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
        px[i] = cx + u * scale
        py[i] = cy - v * scale  # screen y down
        pz[i] = 2.0 * radius - d

    # Key light slightly upper-right of camera, fill light from left
    lx = 0.45 * right[0] + 0.55 * up[0] + 0.70 * fwd[0]
    ly = 0.45 * right[1] + 0.55 * up[1] + 0.70 * fwd[1]
    lz = 0.45 * right[2] + 0.55 * up[2] + 0.70 * fwd[2]
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll

    nf = F.shape[0]
    for fi in range(nf):
        a, b, c = F[fi, 0], F[fi, 1], F[fi, 2]
        x0, y0 = px[a], py[a]
        x1, y1 = px[b], py[b]
        x2, y2 = px[c], py[c]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area2) < 1e-9:
            continue
        # Face normal in world space
        e1x, e1y, e1z = V[b, 0] - V[a, 0], V[b, 1] - V[a, 1], V[b, 2] - V[a, 2]
        e2x, e2y, e2z = V[c, 0] - V[a, 0], V[c, 1] - V[a, 1], V[c, 2] - V[a, 2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl <= 1e-18:
            continue
        nx /= nl
        ny /= nl
        nz /= nl
        # Double-sided shading (tint backfaces slightly warmer so orientation flips stand out!)
        ndotv = nx * fwd[0] + ny * fwd[1] + nz * fwd[2]
        back = ndotv < 0.0
        if back:
            nx, ny, nz = -nx, -ny, -nz
        ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
        hemi = 0.5 + 0.5 * (nx * up[0] + ny * up[1] + nz * up[2])
        shade = 0.22 + 0.58 * ndotl + 0.20 * hemi
        if back:
            cr = min(255.0, shade * 235.0)
            cg = min(255.0, shade * 175.0)
            cb = min(255.0, shade * 165.0)
        else:
            cr = min(255.0, shade * 195.0)
            cg = min(255.0, shade * 212.0)
            cb = min(255.0, shade * 232.0)

        # Edge lengths in pixels for pixel-width wireframe computation
        l01 = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
        l12 = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        l20 = math.sqrt((x0 - x2) ** 2 + (y0 - y2) ** 2)
        abs_a = abs(area2)
        h0 = abs_a / max(l12, 1e-9)  # altitude to edge (1,2)
        h1 = abs_a / max(l20, 1e-9)
        h2 = abs_a / max(l01, 1e-9)

        inv_a = 1.0 / area2
        min_x = max(0, int(math.floor(min(x0, min(x1, x2)))))
        max_x = min(W - 1, int(math.ceil(max(x0, max(x1, x2)))))
        min_y = max(0, int(math.floor(min(y0, min(y1, y2)))))
        max_y = min(H - 1, int(math.ceil(max(y0, max(y1, y2)))))
        for j in range(min_y, max_y + 1):
            yj = float(j) + 0.5
            for i in range(min_x, max_x + 1):
                xi = float(i) + 0.5
                w0 = ((x1 - xi) * (y2 - yj) - (x2 - xi) * (y1 - yj)) * inv_a
                w1 = ((x2 - xi) * (y0 - yj) - (x0 - xi) * (y2 - yj)) * inv_a
                w2 = 1.0 - w0 - w1
                if w0 >= -1e-6 and w1 >= -1e-6 and w2 >= -1e-6:
                    z = w0 * pz[a] + w1 * pz[b] + w2 * pz[c]
                    if z < zbuf[j, i]:
                        zbuf[j, i] = z
                        if wire_px > 0.0:
                            d_edge = min(w0 * h0, min(w1 * h1, w2 * h2))
                            if d_edge < wire_px:
                                alpha = max(0.0, min(1.0, (wire_px - d_edge) / max(wire_px, 1e-6))) * 0.72
                                r_out = cr * (1.0 - alpha) + 25.0 * alpha
                                g_out = cg * (1.0 - alpha) + 28.0 * alpha
                                b_out = cb * (1.0 - alpha) + 34.0 * alpha
                                img[j, i, 0] = np.uint8(r_out)
                                img[j, i, 1] = np.uint8(g_out)
                                img[j, i, 2] = np.uint8(b_out)
                                continue
                        img[j, i, 0] = np.uint8(cr)
                        img[j, i, 1] = np.uint8(cg)
                        img[j, i, 2] = np.uint8(cb)
    return img


def render_comparison_sheet(
    out_jpg: Path,
    title: str,
    panels: list[dict[str, Any]],
    *,
    tile_size: int = 380,
    view_dir: tuple[float, float, float] = (0.55, 0.35, 0.75),
) -> Path:
    """Render a side-by-side comparison sheet (wire over shaded) and save as JPEG < 600 KB.

    Each panel dict has: {label, subtitle, mesh_path, wire (bool, default True)}.
    """
    # Compute shared camera bounds from first panel (reference mesh)
    V0, F0 = load_welded_mesh(panels[0]["mesh_path"])
    lo, hi = V0.min(axis=0), V0.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) * 1.06
    right, up, fwd = camera_basis(np.asarray(view_dir, dtype=np.float64))

    header_h = 46
    cap_h = 56
    pad = 8
    n = len(panels)
    total_w = n * tile_size + (n + 1) * pad
    total_h = header_h + tile_size + cap_h + 2 * pad
    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
    except OSError:
        font_title = ImageFont.load_default()
        font_lbl = font_title
        font_sub = font_title

    draw.rectangle([0, 0, total_w, header_h], fill=(30, 36, 46))
    draw.text((14, 12), title, fill=(245, 248, 252), font=font_title)

    for idx, p in enumerate(panels):
        x0 = pad + idx * (tile_size + pad)
        y0 = header_h + pad
        V, F = (V0, F0) if idx == 0 else load_welded_mesh(p["mesh_path"])
        wire_px = 0.0 if (not p.get("wire", True) or len(F) > 40_000) else (0.95 if len(F) < 6000 else 0.55)
        arr = _raster_wire_shaded(V, F, right, up, fwd, center, radius, tile_size, tile_size, wire_px)
        tile_im = Image.fromarray(arr, mode="RGB")
        canvas.paste(tile_im, (x0, y0))
        draw.rectangle([x0, y0, x0 + tile_size - 1, y0 + tile_size - 1], outline=(190, 198, 210), width=1)
        draw.text((x0 + 4, y0 + tile_size + 5), p["label"], fill=(20, 25, 35), font=font_lbl)
        sub = p.get("subtitle", "")
        for li, line in enumerate(sub.splitlines()[:2]):
            draw.text((x0 + 4, y0 + tile_size + 24 + li * 14), line, fill=(70, 78, 92), font=font_sub)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    # Save with adaptive quality ensuring strictly < 600 KB
    for q in (88, 80, 72, 62):
        canvas.save(out_jpg, format="JPEG", quality=q, optimize=True)
        if out_jpg.stat().st_size < 590_000:
            break
    return out_jpg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON with {title, out_jpg, panels:[{label,subtitle,mesh_path,wire}]}")
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out = render_comparison_sheet(
        Path(spec["out_jpg"]),
        spec["title"],
        spec["panels"],
        view_dir=tuple(spec.get("view_dir", (0.55, 0.35, 0.75))),
    )
    print(json.dumps({"out": str(out), "bytes": out.stat().st_size}))


if __name__ == "__main__":
    main()
