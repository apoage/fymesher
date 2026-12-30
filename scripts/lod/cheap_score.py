#!/usr/bin/env python3
"""FYM-LOD1: the cheap (no Blender) score `make_lods.py --route best` ranks its two candidates by.

    python3 cheap_score.py <input.glb> <candidate.glb> [--n 100000] [--seed 1]

Prints one JSON line with two scores. `splat_psnr` (the one make_lods.py ranks by) = an unlit 'render' without
Blender: 1 M area-weighted surface samples of each mesh, coloured by its OWN material, z-buffered into 6 axis-aligned
orthographic 128 px views (per pixel the mean colour of the front 1 % depth slab), PSNR over the union of the two
coverage masks, mean of the views; hidden surfaces do not count. Noise floor: input vs input 39.4 dB (WaterBottle).
`tex_psnr` = base-colour PSNR (dB, 8-bit) of the CANDIDATE's own material (its own UVs and its
own base-colour texture / factor: works for a keep-UV output with the input's textures and for a baked output with a
new atlas alike) against the INPUT's base colour at the nearest input surface sample (area-weighted samples; the
sampling and the bilinear lookup are scripts/attrs/tex_err.py's, imported, not copied). Geometry error shows up in it
too (a sample whose nearest input point lies on another part gets that part's colour). It is NOT used for ranking:
it penalises a bake for HIDDEN surfaces (WaterBottle: 21 % of the baked samples lie on the body under the rubber band,
baked with the band's colour that the renders never show; tex_psnr 12 dB vs 26 dB for keep-UV while the rendered
unlit PSNR is 35 vs 49 dB at 50 % and 29 vs 26 dB at 10 %). Lighting channels (normal,
metallic / roughness, emission) are NOT in it. `mean_vis` (geometry) comes from `fymesher bench-score`, run by the
caller. Needs numpy, scipy and PIL (system python3 has them; the repo venv has no PIL, so make_lods.py runs this file
with `--score-python`, default `python3`).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attrs"))

import numpy as np  # noqa: E402

# tex_err (and through it PIL / scipy) is imported inside the functions that read files, so the splat core below can be
# imported and unit-tested with numpy alone (the repo venv has no PIL).


def psnr(d) -> float:
    mse = float(np.mean(np.asarray(d, dtype=np.float64) ** 2))
    return 99.0 if mse <= 0 else 10 * np.log10(255.0 ** 2 / mse)


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float64) / 255.0, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return 255.0 * np.where(a <= 0.0031308, 12.92 * a, 1.055 * (a ** (1.0 / 2.4)) - 0.055)


def apply_base_color_factor(srgb_255: np.ndarray, linear_factor: np.ndarray) -> np.ndarray:
    """Multiply an sRGB [0..255] texture colour by glTF 2.0's linear baseColorFactor and return sRGB [0..255]."""
    fac = np.asarray(linear_factor, dtype=np.float64)
    if np.allclose(fac, 1.0):
        return np.asarray(srgb_255, dtype=np.float32)
    return _lin_to_srgb(_srgb_to_lin(srgb_255) * fac).astype(np.float32)


def _colour_own(mats, mid, uv):
    import tex_err
    out = np.zeros((len(uv), 3), dtype=np.float32)
    for m in np.unique(mid):
        sel = mid == m
        mm = mats[m] if 0 <= m < len(mats) else dict(factor=np.ones(3, np.float32), img=None)
        if mm["img"] is None:
            out[sel] = _lin_to_srgb(mm["factor"]).astype(np.float32)
            continue
        raw = tex_err.colour([dict(mm, factor=np.ones(3, np.float32))], np.zeros(int(sel.sum()), dtype=int), uv[sel])
        out[sel] = apply_base_color_factor(raw, mm["factor"])
    return out


def tex_psnr_own(inp: str, cand: str, n: int = 100000, seed: int = 1) -> dict:
    import tex_err
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    Pi, UVi, Mi, mats_i = tex_err.load_gltf(inp)
    Po, UVo, Mo, mats_o = tex_err.load_gltf(cand)
    fi, wi = tex_err.sample(Pi, 4 * n, rng)
    xi = np.einsum("nk,nkd->nd", wi, Pi[fi])
    ci = _colour_own(mats_i, Mi[fi], np.einsum("nk,nkd->nd", wi, UVi[fi]))
    fo, wo = tex_err.sample(Po, n, rng)
    xo = np.einsum("nk,nkd->nd", wo, Po[fo])
    co = _colour_own(mats_o, Mo[fo], np.einsum("nk,nkd->nd", wo, UVo[fo]))
    _, nn = cKDTree(xi).query(xo, workers=4)
    d = co - ci[nn]
    return {"tex_psnr": round(float(psnr(d)), 3), "tex_mae": round(float(np.abs(d).mean()), 3),
            "faces": int(len(Po)), "n": n, "seed": seed}


VIEWS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
BG = np.array([40.0, 42.0, 46.0])


def _basis(d):
    a = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, d)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def _splat(x, c, d, lo, span, res, slab=0.01):
    """Orthographic z-buffer of points x (colours c) seen along -d: per pixel the MEAN colour of the points within
    `slab` x span of the front-most point (one random point per pixel aliases textures); image + coverage mask."""
    u, v = _basis(d)
    px = np.clip(((x @ u - lo[0]) / span * (res - 1)).round().astype(np.int64), 0, res - 1)
    py = np.clip(((x @ v - lo[1]) / span * (res - 1)).round().astype(np.int64), 0, res - 1)
    pix = py * res + px
    depth = x @ d  # larger = nearer the viewer
    front = np.full(res * res, -np.inf)
    np.maximum.at(front, pix, depth)
    sel = depth >= front[pix] - slab * span
    acc = np.zeros((res * res, 3))
    cnt = np.zeros(res * res)
    np.add.at(acc, pix[sel], c[sel])
    np.add.at(cnt, pix[sel], 1.0)
    mask = cnt > 0
    img = np.tile(BG, (res * res, 1))
    img[mask] = acc[mask] / cnt[mask, None]
    return img, mask


def splat_psnr_points(a: tuple, b: tuple, res: int = 128) -> dict:
    """Core of splat_psnr on two coloured point clouds a = (xyz, rgb), b = (xyz, rgb); views framed on a."""
    out = []
    xa = a[0]
    for d in VIEWS:
        u, v = _basis(d)
        lo = np.array([(xa @ u).min(), (xa @ v).min()])
        span = max((xa @ u).max() - lo[0], (xa @ v).max() - lo[1]) * 1.02 + 1e-12
        ia, ma = _splat(*a, d, lo, span, res)
        ib, mb = _splat(*b, d, lo, span, res)
        m = ma | mb
        out.append(float(psnr(ia[m] - ib[m])))
    return {"splat_psnr": round(float(np.mean(out)), 3), "splat_psnr_views": [round(x, 2) for x in out],
            "splat_res": res}


def splat_psnr(inp: str, cand: str, n: int = 1000000, res: int = 128, seed: int = 1) -> dict:
    """Unlit 'render' without Blender: n area-weighted surface samples of each mesh, coloured by its OWN material, are
    z-buffered into 6 axis-aligned orthographic views of res x res px; PSNR over the union of the two coverage masks
    (background = the study grey), mean over the views. Hidden surfaces do not count (they are behind in the z-buffer)."""
    import tex_err
    rng = np.random.default_rng(seed)
    pts = []
    for path in (inp, cand):
        P, UV, M, mats = tex_err.load_gltf(path)
        f, w = tex_err.sample(P, n, rng)
        pts.append((np.einsum("nk,nkd->nd", w, P[f]), _colour_own(mats, M[f], np.einsum("nk,nkd->nd", w, UV[f]))))
    return dict(splat_psnr_points(pts[0], pts[1], res), splat_n=n)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    n = int(argv[argv.index("--n") + 1]) if "--n" in argv else 100000
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else 1
    r = tex_psnr_own(argv[0], argv[1], n, seed)
    r.update(splat_psnr(argv[0], argv[1], seed=seed))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
