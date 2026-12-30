#!/usr/bin/env python3
"""The bench-score UV row (FYM-INT309): measures a mesh with UVs; it holds no threshold and no win rule.

    python3 scripts/bench/uv_score.py candidate.glb [--reference input.glb] [--texture-size 1024] [--margin-px 4]

Stretch, angle distortion, packing, density spread, islands and the exact overlap test are the reference
implementation `scripts/uv/uv_metrics.py`. This file adds the exact flip sign, the texel raster (texels used,
overlapping texels, gap between islands), the seam length and the texel density. Field meanings: scripts/bench/README.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

UV_DIR = Path(__file__).resolve().parents[1] / "uv"
if str(UV_DIR) not in sys.path:
    sys.path.insert(0, str(UV_DIR))

from glb_io import GlbError, read_glb  # noqa: E402
from uv_metrics import _wquantile, jacobian_singular_values, overlap_faces, signed_uv_area, uv_islands  # noqa: E402

TEXTURE_SIZE = 1024
MARGIN_PX = 4
DEGENERATE_REL = 1e-12  # a 3D face with area <= this x (longest edge)^2 has no stretch
INSIDE_EPS = 1e-9  # barycentric-edge tolerance of the texel raster (in texels)


def exact_signs(UV: np.ndarray) -> np.ndarray:
    """Sign (-1, 0, 1) of each face's signed UV area, exact: near-zero cases are redone in rationals."""
    d1, d2 = UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]
    p, q = d1[:, 0] * d2[:, 1], d1[:, 1] * d2[:, 0]
    sign = np.sign(p - q).astype(int)
    for f in np.flatnonzero(np.abs(p - q) <= 1e-9 * (np.abs(p) + np.abs(q))):
        (ax, ay), (bx, by), (cx, cy) = ((Fraction(float(u)), Fraction(float(v))) for u, v in UV[f])
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        sign[f] = (area > 0) - (area < 0)
    return sign


def _raster(UV: np.ndarray, size: int):
    """`(face, texel index, strictly inside)` for every texel centre of the [0, 1] tile inside a UV triangle."""
    faces, texels, strict = [], [], []
    P = UV * size
    area = signed_uv_area(P)
    lo = np.clip(np.ceil(P.min(1) - 0.5 - INSIDE_EPS), 0, size).astype(np.int64)
    hi = np.clip(np.floor(P.max(1) - 0.5 + INSIDE_EPS), -1, size - 1).astype(np.int64)
    for f in np.flatnonzero((area != 0) & (hi >= lo).all(1)):
        x = np.arange(lo[f, 0], hi[f, 0] + 1)
        y = np.arange(lo[f, 1], hi[f, 1] + 1)
        X, Y = np.meshgrid(x + 0.5, y + 0.5)
        worst = np.full(X.shape, np.inf)  # signed distance to the nearest edge, in texels
        turn = 1.0 if area[f] > 0 else -1.0
        for k in range(3):
            a, b = P[f, k], P[f, (k + 1) % 3]
            ex, ey = b - a
            length = math.hypot(ex, ey)
            if length == 0.0:
                continue
            worst = np.minimum(worst, turn * (ex * (Y - a[1]) - ey * (X - a[0])) / length)
        j, i = np.nonzero(worst >= -INSIDE_EPS)
        faces.append(np.full(len(i), f))
        texels.append(y[j] * size + x[i])
        strict.append(worst[j, i] > INSIDE_EPS)
    if not faces:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, bool)
    return np.concatenate(faces), np.concatenate(texels), np.concatenate(strict)


def _min_gap(UV: np.ndarray, label: np.ndarray, faces: np.ndarray, texels: np.ndarray, size: int) -> float | None:
    """Fewest texels between two islands: nearest texel-centre distance - 1 (0 = touching or sharing a texel).
    An island thinner than a texel is represented by the texels of its face centroids. None below 2 islands."""
    n = int(label.max()) + 1
    if n < 2:
        return None
    lab = label[faces]
    bare = np.flatnonzero(np.bincount(lab, minlength=n)[label] == 0)
    cen = np.clip((UV[bare].mean(1) * size).astype(np.int64), 0, size - 1)
    pairs = np.unique(np.concatenate([texels * n + lab, (cen[:, 1] * size + cen[:, 0]) * n + label[bare]]))
    t, lab = pairs // n, pairs % n
    if np.any(t[1:] == t[:-1]):
        return 0.0
    img = np.full(size * size, -1, np.int64)
    img[t] = lab
    pad = np.pad(img.reshape(size, size), 1, constant_values=-1)
    core = pad[1:-1, 1:-1]
    # only texels on an island's rim can be nearest to another island
    rim = (core != pad[:-2, 1:-1]) | (core != pad[2:, 1:-1]) | (core != pad[1:-1, :-2]) | (core != pad[1:-1, 2:])
    keep = rim.ravel()[t]
    pts = np.stack([t[keep] // size, t[keep] % size], 1)
    lab = lab[keep]
    best = math.inf
    for bit in range((n - 1).bit_length()):  # two different labels differ in at least one bit
        side = (lab >> bit) & 1
        if side.all() or not side.any():
            continue
        d, _ = cKDTree(pts[side == 0]).query(pts[side == 1], k=1)
        best = min(best, float(d.min()))
    return None if math.isinf(best) else max(best - 1.0, 0.0)


def score_arrays(V: np.ndarray, F: np.ndarray, UV: np.ndarray, *, texture_size: int = TEXTURE_SIZE,
                 margin_px: int = MARGIN_PX, uv_set: int = 0, v_down: bool = False) -> dict[str, Any]:
    """The UV row of welded mesh `(V, F)` with per-corner `UV` (nf, 3, 2). CCW is the front side; `v_down=True`
    means the UVs are in glTF's top-left convention, so they are used as stored and the area sign is inverted."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    UV = np.asarray(UV, float).reshape(len(F), 3, 2)
    nf = len(F)
    if nf == 0 or texture_size <= 0:
        raise ValueError("no faces, or texture size <= 0")
    if not np.isfinite(UV).all() or not np.isfinite(V).all():
        raise ValueError("non-finite position or UV")
    tri = V[F]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    A3 = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    longest2 = np.max(np.sum((tri - np.roll(tri, 1, axis=1)) ** 2, axis=2), axis=1)
    good = A3 > DEGENERATE_REL * longest2
    if not good.any():
        raise ValueError("every face has zero area")
    sign = exact_signs(UV) * (-1 if v_down else 1)
    auv = np.abs(signed_uv_area(UV))
    lo, hi = UV.reshape(-1, 2).min(0), UV.reshape(-1, 2).max(0)
    side = float(max(hi - lo))

    isl = uv_islands(F, UV)
    lab, n = isl["label"], isl["n"]
    count = np.bincount(lab, minlength=n)
    area_all = np.bincount(lab, weights=auv, minlength=n)
    area_neg = np.bincount(lab, weights=auv * (sign < 0), minlength=n)
    edges = isl["edges"]
    cut_len = float(np.linalg.norm(V[edges[:, 1]] - V[edges[:, 0]], axis=1)[isl["cut"]].sum())

    w = A3[good] / A3[good].sum()
    scale = math.sqrt(A3[good].sum() / max(auv[good].sum(), 1e-300))
    G, g = jacobian_singular_values(V, F[good], UV[good] * scale)
    fin = np.isfinite(G) & (g > 0)
    l2 = linf = angle = math.inf
    if fin.all():
        l2 = float(math.sqrt(np.sum(w * (G ** 2 + g ** 2) / 2.0)))
        linf = float(G.max())
        angle = float(np.sum(w * (G / g + g / G - 2.0)))
    with np.errstate(divide="ignore"):
        per_unit = texture_size / (G * scale)  # worst direction: texels per unit of surface
    diag = float(np.linalg.norm(V[F].reshape(-1, 3).max(0) - V[F].reshape(-1, 3).min(0)))
    dens = np.sqrt(auv[good] / A3[good])
    p5 = _wquantile(dens, A3[good], 0.05)

    faces, texels, strict = _raster(UV, texture_size)
    used = len(np.unique(texels))
    hits = np.bincount(texels[strict], minlength=1)
    return {
        "texture_size": int(texture_size), "margin_px": int(margin_px), "uv_set": int(uv_set),
        "faces": nf, "degenerate_faces": int(nf - good.sum()),
        "uv_flipped": int((sign < 0).sum()),
        "uv_overlap_faces": int(overlap_faces(UV).sum()),
        "uv_overlap_texels": int((hits > 1).sum()),
        "uv_out_of_bounds": int(((UV < 0.0) | (UV > 1.0)).any(axis=(1, 2)).sum()),
        "islands": int(n),
        "mirrored_islands": int((area_neg > 0.5 * area_all).sum()),
        "tiny_islands": int((count <= 2).sum()),
        "stretch_l2": l2, "stretch_linf": linf, "angle_dist_mean": angle,
        "seam_len_rel": cut_len / math.sqrt(A3.sum()),
        "packing": float(auv.sum() / max(side * side, 1e-300)),
        "texels_used": used / float(texture_size) ** 2,
        "density_p5": _wquantile(per_unit, A3[good], 0.05) * diag,
        "density_spread": _wquantile(dens, A3[good], 0.95) / p5 if p5 > 0 else math.inf,
        "min_gap_px": _min_gap(UV, lab, faces, texels, texture_size),
    }


def load_glb(path: Path | str, uv_set: int = 0):
    """`(glb, V, F, UV as stored (v down) or None)` of a GLB, welded by position."""
    glb = read_glb(path)
    V, F, _ = glb.welded()
    name = f"TEXCOORD_{uv_set}"
    UV = None
    if all(name in p.attrs for p in glb.prims):
        parts = []
        for p in glb.prims:
            a = p.attrs[name]
            if a.dtype != np.float32 and p.attr_meta[name].get("normalized"):
                a = a.astype(np.float64) / float(np.iinfo(a.dtype).max)
            parts.append(a.astype(np.float64)[p.faces])
        UV = np.concatenate(parts)
    return glb, V, F, UV


def _textures_sampling(gltf: dict, uv_set: int) -> int:
    """Texture references (textureInfo objects) of used materials that sample `TEXCOORD_<uv_set>`."""
    used = {p["material"] for m in gltf.get("meshes", []) for p in m["primitives"] if "material" in p}

    def walk(node: Any) -> int:
        if isinstance(node, dict):
            total = 0
            for key, val in node.items():
                if key.endswith("Texture") and isinstance(val, dict) and "index" in val:
                    override = val.get("extensions", {}).get("KHR_texture_transform", {}).get("texCoord")
                    total += int((val.get("texCoord", 0) if override is None else override) == uv_set)
                total += walk(val)
            return total
        if isinstance(node, list):
            return sum(walk(v) for v in node)
        return 0

    return sum(walk(gltf["materials"][i]) for i in sorted(used))


def score_files(reference: Path | str | None, candidate: Path | str, *, texture_size: int = TEXTURE_SIZE,
                margin_px: int = MARGIN_PX, uv_set: int = 0) -> dict[str, Any]:
    """The UV row of GLB `candidate`. `orphaned_textures` needs the input the UVs were made from: it is 0 when the
    input had no such set or the candidate kept it, and None when the input is absent or not a GLB."""
    glb, V, F, UV = load_glb(candidate, uv_set)
    if UV is None:
        raise ValueError(f"{candidate}: no TEXCOORD_{uv_set} on every primitive")
    row = score_arrays(V, F, UV, texture_size=texture_size, margin_px=margin_px, uv_set=uv_set, v_down=True)
    row["orphaned_textures"] = None
    if reference is not None and Path(reference).suffix.lower() == ".glb":
        old = load_glb(reference, uv_set)[3]
        replaced = old is not None and (old.shape != UV.shape or not np.array_equal(old, UV))
        row["orphaned_textures"] = _textures_sampling(glb.gltf, uv_set) if replaced else 0
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("candidate", type=Path, help=".glb with UVs")
    ap.add_argument("--reference", type=Path, default=None, help="the input .glb (for orphaned_textures)")
    ap.add_argument("--texture-size", type=int, default=TEXTURE_SIZE)
    ap.add_argument("--margin-px", type=int, default=MARGIN_PX)
    ap.add_argument("--set", dest="uv_set", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        row = score_files(a.reference, a.candidate, texture_size=a.texture_size, margin_px=a.margin_px,
                          uv_set=a.uv_set)
    except (OSError, ValueError, KeyError, IndexError, GlbError) as e:
        print("uv_score: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    print(json.dumps({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in row.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
