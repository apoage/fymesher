"""FYM-U4: pack-driven chart splitting.

A few big charts pack badly: two 0.53 x 0.53 blobs cannot sit side by side in the unit square, so the packer's
uniform scale collapses (water bottle: 34 % of the atlas used, 2.5 dB behind xatlas at 64 %). Smart UV / xatlas get
their efficiency from many small islands; we want it from FEW charts, so cut only where the pack is wasting space:
after a pack, rank charts by wasted bounding box (bbox area - true UV area), bisect the worst ones along the
cheapest (hidden / colour / crease) cut with the existing weighted bisection, re-unwrap, re-pack, and keep the
round only if the pack improved. Off by default (`pack_split_rounds=0`); fully deterministic.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from unwrap_charts import ChartUV, _weighted_bisect_chart


def chart_waste(charts: list[ChartUV]) -> np.ndarray:
    """Per chart: axis-aligned bbox area minus true UV area, in atlas units (after packing)."""
    out = np.zeros(len(charts))
    for i, c in enumerate(charts):
        uv = c.uv_corners
        d1 = uv[:, 1] - uv[:, 0]
        d2 = uv[:, 2] - uv[:, 0]
        area = float(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum())
        q = uv.reshape(-1, 2)
        w, h = q.max(0) - q.min(0)
        out[i] = float(w * h) - area
    return out


def pick_charts_to_split(charts: list[ChartUV], frac: float = 0.15, min_waste: float = 0.01, min_faces: int = 8) -> list[int]:
    """Indices of the charts to bisect this round: the `frac` of charts with most wasted bbox (>= `min_waste` of the atlas)."""
    waste = chart_waste(charts)
    order = sorted(range(len(charts)), key=lambda i: (-waste[i], i))
    k = max(1, int(math.ceil(frac * len(charts))))
    return [i for i in order[:k] if waste[i] >= min_waste and len(charts[i].face_ids) >= min_faces]


def split_struct_info(V, F, topo, struct_info: dict[str, Any], charts: list[ChartUV], idx: list[int]) -> tuple[dict[str, Any], int]:
    """Return a copy of `struct_info` with the bisection cuts of charts `idx` added as seams (tag `pack_split`)."""
    seam_mask = struct_info["seam_mask"].copy()
    seam_tag = struct_info["seam_tag"].copy()
    n_new = 0
    for i in idx:
        fids = charts[i].face_ids
        fa, fb, cut = _weighted_bisect_chart(V, F, fids, topo, struct_info["edge_cut_weight"], seam_mask)
        if len(fa) < 4 or len(fb) < 4 or len(cut) == 0:
            continue
        new_e = cut[~seam_mask[cut]]
        if len(new_e) == 0:
            continue
        seam_mask[new_e] = True
        seam_tag[new_e] = "pack_split"
        n_new += 1
    out = dict(struct_info)
    out["seam_mask"] = seam_mask
    out["seam_tag"] = seam_tag
    return out, n_new
