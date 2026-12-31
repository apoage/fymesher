"""FYM-FS12 output guard: before scripts/structure/run.py returns a program as `ok`, its emitted mesh is measured against
the input and a wrong shape is DECLINED (exit 10).

Why: on khr-lantern the spike engine emitted the base at the chain links' transforms and dropped the post and the beam,
with exit 0 (FYM-RD1 open question 1). Decline rather than report an invalid result as a success.
The cause is fixed (structure_arm.face_components); this guard catches the whole class.

Decline when ANY of (every threshold is an existing line; none is new):
  sil      `fymesher bench-score` `sil_iou_mean` (mean IoU of 32 view silhouettes) < SIL_IOU_MIN = 0.5: FYM-FSv's pass
           line for "a part is found" (scene parts found at IoU >= 0.5 against the true part). The mean, not the worst
           view (`sil_iou_min`, recorded too): a correct 3-triangle pentagon sheet seen edge-on has a worst-view IoU of
           0.42 at a contour error of 1.1 px (mean 0.96). NOT applied at the 'min' level by default (terms.Level: 'min'
           = resolution diag, every detail dropped by definition); run.py --guard-min-silhouette applies it there too.
  dist     bench-score `mean_vis` x d > ACCEPT_LOSS x delta: the terms engine's accept line (terms.ACCEPT_LOSS = 2.5 in
           units of the loss's length unit; FSv re-fitted it on a 50/50 held-out split and kept it) applied to the
           distance term alone. delta = the engine's quantisation step at the output's level,
           max(h, CHORD_FRAC x level resolution) (terms/__init__.py, FS11 MDL); h = terms_engine's h rule (median edge,
           at most diag / H_DIAG_DIV); level resolution = terms.Level.for_budget(output triangles).
  missing  a visible input component is MISSING when less than 0.5 (FSv's part line) of its visible area (area x
           `fymesher visibility` score) lies within MDL_COVER_H x delta (= 3 delta: the engine's "explained"
           tolerance, terms.explained_mask / MDL_COVER_H) of the output; the run declines when the missing components
           carry more than COMPONENT_COVERAGE_DELTA = 0.05 of the visible area (scripts/bench/score.py, FYM-M2 win rule:
           "max drop in visible-area-weighted component coverage below baseline (dropped parts)", against the ideal
           baseline: every part present). bench-score's own `component_coverage` uses a fixed 0.02 d cage, which a
           correct 12-triangle 'min' level of a cone fails; delta scales with the level, so it is used instead.
  status   bench-score did not return status `ok` (empty / broken mesh) or could not run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

SIL_IOU_MIN = 0.5                # FYM-FSv: a part counts as found at IoU >= 0.5 (applied to bench-score sil_iou_mean)
PART_FOUND_MIN = 0.5             # the same FSv line, on the share of a component's visible area the output explains
COMPONENT_COVERAGE_DELTA = 0.05  # scripts/bench/score.py (FYM-M2): dropped-parts line of the win rule
GUARD_SAMPLES = 200_000          # bench-score's default sample count
QUALITY_KEYS = ("mean_vis", "sil_iou_mean", "back_facing_vis_share")


def _number(fields, key):
    value = fields.get(key) if isinstance(fields, dict) else None
    if type(value) not in (int, float):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:  # JSON integers can exceed the float range
        return None


def _lines() -> dict[str, float]:
    import terms as T
    import terms_engine as TE
    return {"accept_loss": float(T.ACCEPT_LOSS), "chord_frac": float(T.CHORD_FRAC), "h_diag_div": float(TE.H_DIAG_DIV),
            "cover_h": float(T.MDL_COVER_H)}


def length_unit(V: np.ndarray, F: np.ndarray, out_tris: int) -> dict[str, float]:
    """delta = max(h, CHORD_FRAC x resolution of `out_tris` uniform triangles on the input's area) (terms engine)."""
    import terms as T
    ln = _lines()
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    diag = float(np.linalg.norm(V.max(0) - V.min(0))) if len(V) else 0.0
    e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2)
    h = min(float(np.median(e)), diag / ln["h_diag_div"]) if len(F) else 0.0
    area = float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum())
    res = T.Level.for_budget(max(1, int(out_tris)), area, diag).resolution
    return {"h": h, "resolution": res, "delta": max(h, ln["chord_frac"] * res), "diag": diag}


def missing_parts(V: np.ndarray, F: np.ndarray, vis: np.ndarray | None, Vo: np.ndarray, Fo: np.ndarray,
                  delta: float, h: float) -> dict[str, Any]:
    """Per visible input component: the share of its visible area whose face centroids lie within MDL_COVER_H x delta of
    the output (exact point-triangle distance, terms.point_mesh_distance); components below PART_FOUND_MIN are missing.
    Returns the missing components' share of the visible area and their count."""
    import terms as T
    from fym_io import mesh_components
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    nc, lab = mesh_components(V, F)
    area = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    w = area if vis is None or len(vis) != len(F) else area * np.asarray(vis, np.float64)
    wtot = float(w.sum())
    if wtot <= 0 or len(Fo) == 0:
        return {"missing_visible_share": 1.0 if len(Fo) == 0 else 0.0, "missing_components": int(nc),
                "components": int(nc)}
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    d = T.point_mesh_distance(V[F].mean(1), np.asarray(Vo, np.float64), np.asarray(Fo, np.int64),
                              max(2.0 * h, diag / T.LOSS_EDGE_DIV), k=T.LOSS_K)
    ok = d <= _lines()["cover_h"] * delta
    cw = np.bincount(lab, weights=w, minlength=nc)
    cf = np.bincount(lab, weights=np.where(ok, w, 0.0), minlength=nc)
    vis_c = cw > 0
    missing = vis_c & (cf < PART_FOUND_MIN * np.maximum(cw, 1e-300))
    return {"missing_visible_share": float(cw[missing].sum() / wtot), "missing_components": int(missing.sum()),
            "components": int(vis_c.sum())}


def decide(score: dict[str, Any] | None, unit: dict[str, float], parts: dict[str, Any] | None = None,
           sil_applies: bool = True) -> dict[str, Any]:
    """The guard's verdict from one bench-score JSON object and the missing-parts measure (pure: no CLI).
    `sil_applies` False (the 'min' level by default): the silhouette is measured and recorded, not judged."""
    ln = _lines()
    th = {"sil_iou_mean_min": SIL_IOU_MIN if sil_applies else None, "part_found_min": PART_FOUND_MIN,
          "missing_visible_share_max": COMPONENT_COVERAGE_DELTA, "cover_tol": round(ln["cover_h"] * unit["delta"], 9),
          "mean_vis_abs_max": round(ln["accept_loss"] * unit["delta"], 9), "accept_loss": ln["accept_loss"],
          "delta": unit["delta"],
          "source": "sil + part found: FYM-FSv part line 0.5; missing share: bench score.COMPONENT_COVERAGE_DELTA; "
                    "distance: terms.ACCEPT_LOSS x delta; cover tolerance: terms.MDL_COVER_H x delta"}
    if not score or score.get("status") != "ok":
        st = None if not score else score.get("status")
        return {"pass": False, "why": [f"bench-score status {st!r}"], "measured": {}, "thresholds": th}
    m = score.get("metrics")
    m = {k: _number(m, k) for k in (*QUALITY_KEYS, "sil_iou_min", "haus_vis", "component_coverage")}
    d = _number(score, "d")
    sil = m.get("sil_iou_mean")
    mv = m.get("mean_vis")
    mv_abs = None if mv is None or d is None else float(mv) * d
    why = []
    if sil_applies and (sil is None or float(sil) < SIL_IOU_MIN):
        why.append(f"silhouette IoU (mean of 32 views) {sil} < {SIL_IOU_MIN}")
    if mv_abs is None or not math.isfinite(mv_abs) or mv_abs > th["mean_vis_abs_max"]:
        why.append(f"visible mean distance {mv_abs} > {ln['accept_loss']} x delta = {th['mean_vis_abs_max']:.6g}")
    miss = None if parts is None else parts.get("missing_visible_share")
    if miss is not None and miss > COMPONENT_COVERAGE_DELTA:
        why.append(f"{parts['missing_components']} input part(s) missing, {miss:.4f} of the visible area > "
                   f"{COMPONENT_COVERAGE_DELTA}")
    measured = {"sil_iou_mean": sil, "sil_iou_min": m.get("sil_iou_min"), "mean_vis_rel": mv, "mean_vis_abs": mv_abs, "haus_vis_rel": m.get("haus_vis"),
                "component_coverage_bench": m.get("component_coverage"), "d": d, "tris_out": score.get("tris_out"),
                **({} if parts is None else parts)}
    return {"pass": not why, "why": why, "measured": measured, "thresholds": th}


def check(cli: Path, ref: Path, cand: Path, V: np.ndarray, F: np.ndarray, vis: np.ndarray | None = None,
          timeout_s: int = 600, sil_applies: bool = True, ref_fallback: Path | None = None) -> dict[str, Any]:
    """bench-score `ref` (the run's input file) against `cand` (the emitted mesh), the missing-parts measure on the
    welded input (V, F, per-face visibility `vis` or None = all visible), and decide. When the CLI cannot read `ref`
    (exit 2: e.g. a .gltf whose buffer URI has a '..' component, which the CLI refuses and run.py's loader accepts),
    `ref_fallback` (the welded input as GLB: the geometry the search worked on) is the reference instead."""
    from fym_io import _run_fymesher, load_any_mesh
    used = "input file"
    rc, out, err = _run_fymesher(cli, ["bench-score", str(ref), str(cand), "--samples", str(GUARD_SAMPLES)],
                                 max(10, int(timeout_s)))
    if rc == 2 and ref_fallback is not None and Path(ref_fallback).is_file():
        used = "welded input (the CLI cannot read the input file: " + (err.strip().splitlines() or [""])[-1][:160] + ")"
        rc, out, err = _run_fymesher(cli, ["bench-score", str(ref_fallback), str(cand), "--samples",
                                           str(GUARD_SAMPLES)], max(10, int(timeout_s)))
    score = None
    if rc == 0:
        try:
            score = json.loads(out)
            if not isinstance(score, dict):
                score = None
        except ValueError:
            score = None
    try:
        Vo, Fo = load_any_mesh(cand, weld=False)
    except Exception:
        Vo, Fo = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    unit = length_unit(V, F, len(Fo))
    parts = missing_parts(V, F, vis, Vo, Fo, unit["delta"], unit["h"])
    res = decide(score if score is not None else {"status": f"bench-score exit {rc}"}, unit, parts, sil_applies)
    if score is None:
        res["why"] = [f"bench-score exit {rc}: {(err.strip().splitlines() or [''])[-1][:200]}"]
    res["reference"] = used
    if score and score.get("status") == "ok":
        res["quality"] = {k: _number(score.get("metrics"), k) for k in QUALITY_KEYS}
    return res


def prefer_plain(program: dict | None, plain: dict | None) -> tuple[bool, str]:
    """Only a complete passing plain can replace the program. Compare before report rounding."""
    for name, report in (("plain", plain), ("program", program)):
        if not isinstance(report, dict):
            return name == "program", f"not compared: {name} missing report"
        missing = next((k for k in QUALITY_KEYS if _number(report.get("quality"), k) is None), None)
        if missing or report.get("pass") is not True:
            why = report.get("why")
            if isinstance(why, list):
                why = "; ".join(str(reason) for reason in why)
            reason = f"{name} rejected" if report.get("pass") is False else f"not compared: {name} missing verdict"
            if missing:
                reason = f"not compared: {name} missing {missing}"
            return name == "program", f"{reason}: {why}" if why else reason

    worse = []
    for key in QUALITY_KEYS:
        a, b = program["quality"][key], plain["quality"][key]
        if a < b if key == "sil_iou_mean" else a > b:
            worse.append(key)
    return (True, "program worse: " + ", ".join(worse)) if worse else (False, "program matches or improves all three")
