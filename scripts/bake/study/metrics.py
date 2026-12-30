"""Image metrics of the FYM-B3 bake study (pure numpy + PIL; no Blender).

PSNR is the FYM-A3 definition (the A3v `compose_sheets.compute_6view_psnr` it was measured with): each RGBA render is
composited over the grey (40, 42, 46) background, the squared error is taken over the UNION of the two alpha masks
(alpha > 10), 60 dB when the error is ~0; the per-model number is the mean over the 6 views.

SSIM: the standard Wang et al. 2004 index (Gaussian window sigma 1.5, K1 0.01, K2 0.03, L 255) on the luma of the
same composited images, averaged over the union mask (so the empty background does not inflate it).

Silhouette IoU: |A & B| / |A | B| of the alpha > 127 masks.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

BG = (40.0, 42.0, 46.0)
N_VIEWS = 6


def composite(rgba: np.ndarray, bg=BG) -> np.ndarray:
    a = rgba[:, :, 3:4].astype(np.float64) / 255.0
    return rgba[:, :, :3].astype(np.float64) * a + np.asarray(bg, dtype=np.float64) * (1.0 - a)


def union_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = (a[:, :, 3] > 10) | (b[:, :, 3] > 10)
    if m.sum() < 16:
        m = np.ones(a.shape[:2], dtype=bool)
    return m


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = union_mask(a, b)
    d = composite(a)[m] - composite(b)[m]
    mse = float(np.mean(d * d))
    return 60.0 if mse <= 0.0 else min(60.0, 10.0 * math.log10(255.0 * 255.0 / mse))


def _gauss_blur(x: np.ndarray, sigma: float = 1.5, radius: int = 5) -> np.ndarray:
    t = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(t * t) / (2.0 * sigma * sigma))
    k /= k.sum()
    p = np.pad(x, radius, mode="reflect")
    h = sum(k[i] * p[:, i:i + x.shape[1]] for i in range(len(k)))
    return sum(k[i] * h[i:i + x.shape[0], :] for i in range(len(k)))


def ssim_map(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mx, my = _gauss_blur(x), _gauss_blur(y)
    sxx = _gauss_blur(x * x) - mx * mx
    syy = _gauss_blur(y * y) - my * my
    sxy = _gauss_blur(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))


def luma(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114])


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    m = union_mask(a, b)
    ys, xs = np.nonzero(m)
    pad = 6
    y0, y1 = max(0, ys.min() - pad), min(m.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(m.shape[1], xs.max() + pad + 1)
    la = luma(composite(a[y0:y1, x0:x1]))
    lb = luma(composite(b[y0:y1, x0:x1]))
    return float(ssim_map(la, lb)[m[y0:y1, x0:x1]].mean())


def sil_iou(a: np.ndarray, b: np.ndarray) -> float:
    ma, mb = a[:, :, 3] > 127, b[:, :, 3] > 127
    u = int((ma | mb).sum())
    return 1.0 if u == 0 else float((ma & mb).sum()) / u


def load_rgba(p: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(p).convert("RGBA"))


def compare_dirs(ref_dir: Path, cand_dir: Path, n_views: int = N_VIEWS) -> dict:
    """Mean / worst PSNR, mean SSIM and mean silhouette IoU over the views v0..v{n-1}.png of two render dirs."""
    ps, ss, ious = [], [], []
    for i in range(n_views):
        a = load_rgba(Path(ref_dir) / f"v{i}.png")
        b = load_rgba(Path(cand_dir) / f"v{i}.png")
        ps.append(psnr(a, b))
        ss.append(ssim(a, b))
        ious.append(sil_iou(a, b))
    return {"psnr": round(float(np.mean(ps)), 2), "psnr_worst": round(float(np.min(ps)), 2),
            "ssim": round(float(np.mean(ss)), 4), "iou": round(float(np.mean(ious)), 4)}
