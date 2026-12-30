#!/usr/bin/env python3
"""The generator-artefact DEGRADER (FYM-L3): clean design (ground-truth JSON from shapes.py) -> 'generated-like' mesh
+ a log JSON of exactly what was applied, so recovery can be scored (which relations were broken, by how much).

!! Every default magnitude below is UNCALIBRATED: invented, not measured on real generated meshes (FYM-A1 review B5).
!! When `degrader_calibration.json` (calibrate.py, ROUTER_v02 5.6) is present and well-formed, the magnitudes in
!! CALIBRATED_PARAMS are sampled from its quartiles instead and the log says `degrader_calibrated: true`; every other
!! magnitude stays invented. Without such a file the log and the manifest say "UNCALIBRATED".

Operations (each separately switchable, seeded, logged with its magnitude; applied in this order):
  program stage  relation_jitter     tilt parts 0.5-3 deg, radius/length mismatch 1-5 %, shift parts 0.2-1 % diag
                                     (breaks parallel / coaxial / symmetric / pattern relations); before/after residual
                                     of every declared relation is logged. Only terms of relations BETWEEN terms are
                                     jittered; a shape without such a relation is skipped (logged, no label): a
                                     global similarity of a single body is unobservable (FYM-L3r, review N2)
                 fused_parts         smooth union of the add terms (blend radius 1-3 % diag)
                 hidden_junk         3-8 closed debris shells fully inside the solid (2-5 % diag)
                 double_skin         a second skin: the level set at -d inside (d 0.5-2 % diag), same orientation
                 floating_fragments  1-20 remesh crumbs: tiny closed octahedra (0.1-0.3 % diag) floating just outside
                                     the surface (gap 0.2-2 % diag) or, with p = bubble_p, inverted (inward-facing)
                                     bubbles just inside it (FYM-L3s: real generated meshes carry many tiny islands,
                                     few large extra parts; review REV-FYM-L3r S3 knob 2)
  field stage    wobble              low-frequency SDF displacement (4 plane waves, wavelength 20-50 % diag, amplitude
                                     A 0.1-0.4 % diag): straight edges and circles wobble. The field adds
                                     A * sum(sin) / 2, so the displacement reaches 2 A (`peak_bound` in the log)
                 lumpy_rounding      creases rounded by a Gaussian of the SDF whose radius varies along the surface
                                     between two values in 0.2-1 % diag (low-frequency mix)
  extraction     remesh              surface nets on a randomly rotated and offset grid (isotropic, grid connectivity
                                     never aligned with the design), `staircase` 0-0.35 pulls vertices toward cell
                                     centres (quantisation residue); spacing from target_tris. Every 4-face edge of
                                     naive surface nets (two sheets touching diagonally in a cell) is split
                                     (geom.split_nonmanifold, logged `nets_vertices_split`): the remesh is 2-manifold,
                                     non-manifold edges come only from the explicit op (review S3 knob 1)
  mesh stage     surface_noise       Gaussian displacement along vertex normals, sigma 0.03-0.15 % diag
                 holes               1-3 patches of faces removed (radius 1-3 % diag): open boundaries
                 nonmanifold         1-3 fins on existing edges: a closed two-sided flap (two back-to-back
                                     triangles), so the edge has 4 faces and no boundary edge is added
The field-stage ops, fused_parts and double_skin need remesh; without remesh the output is the clean construction
with the program/mesh-stage changes applied (a tilted part with its own shell is rotated rigidly).

Thin walls (FYM-L3r): a field shift thins a wall from both sides, so wobble and the lumpy blur are capped by the
declared thinnest wall t (wobble peak 2A <= 0.05 t, blur sigma <= 0.1 t); when the wall left after them is under
MIN_WALL_H voxels (+ room for a resolvable double skin), the field is dilated by `thicken` (logged in the remesh op,
with the wall thickness it yields) instead of letting the surface shatter.

After all ops the output is MEASURED (topology.py: components per part, boundary / non-manifold edges, crumbs, major
components in excess of the degraded design's own surface components) into `output.topology`, and the topology
defect labels are derived from that measurement, never from the op list (`log["defects"]`).

usage:
  python3 scripts/bench/gen/degrade.py TRUTH.json --out mesh.glb --log log.json [--seed N]
        [--preset generated | --ops relation_jitter,remesh,...] [--set remesh.target_tris=20000 ...]
  python3 scripts/bench/gen/degrade.py --list-ops
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geom import (dumps, edge_use_counts, face_areas, merge, polyhedron, random_rotation, rng_of, rotation_about,  # noqa: E402
                  signed_volume, split_nonmanifold, surface_nets, vertex_normals, write_mesh)
from program import (axes, construction_mesh, feature_size, program_sdf, relation_residual, residual_max,  # noqa: E402
                     rigid_about, term, term_center, term_sdf, term_world_bbox)
from calibrate import FAMILIES, QUANTILES, SCHEMA, STATISTICS  # noqa: E402
from topology import design_components, face_parts_from_ranges, measure, topology_defects  # noqa: E402

FORMAT = "fymesher-degrade-log/1"
CALIBRATION = ("UNCALIBRATED: every default magnitude is invented, not measured on real generated meshes "
               "(FYM-A1 review B5); calibration is a later lane")

CALIBRATION_PATH = Path(__file__).resolve().parent / "degrader_calibration.json"
# (op, parameter) -> (statistic of the calibration file, factor). The parameter becomes [p25, p75] x factor.
CALIBRATED_PARAMS = {
    ("surface_noise", "sigma_rel"): ("plane_offset_rel_d", 1.0),
    ("wobble", "amp_rel"): ("edge_wobble_long_rel_d", 2 ** 0.5),  # field RMS = A / sqrt(2)
    ("lumpy_rounding", "sigma_rel"): ("rounding_radius_rel_d", 0.5),  # 0.8 sigma = r (sqrt 2 - 1) at a 90 deg crease
    ("double_skin", "offset_rel"): ("double_wall_offset_rel_d", 1.0),
    ("relation_jitter", "shift_rel"): ("hoop_axis_residual_rel_d", 1.0),
    ("relation_jitter", "scale_pct"): ("hoop_radius_residual_rel_r", 100.0),
}
OPS = ["relation_jitter", "fused_parts", "hidden_junk", "double_skin", "floating_fragments", "wobble",
       "lumpy_rounding", "remesh", "surface_noise", "holes", "nonmanifold"]
NEEDS_REMESH = {"fused_parts", "double_skin", "wobble", "lumpy_rounding"}
# [lo, hi] = sampled uniformly from the op's seeded stream; a scalar = fixed. ALL UNCALIBRATED.
DEFAULTS = {
    "relation_jitter": {"tilt_deg": [0.5, 3.0], "tilt_count": 1, "scale_pct": [1.0, 5.0], "scale_count": 1,
                        "shift_rel": [0.002, 0.01], "shift_count": 1, "explicit": None},
    "fused_parts": {"blend_rel": [0.01, 0.03]},
    "hidden_junk": {"count": [3, 8], "size_rel": [0.02, 0.05]},
    "double_skin": {"offset_rel": [0.005, 0.02]},
    "floating_fragments": {"count": [1, 20], "size_rel": [0.001, 0.003], "gap_rel": [0.002, 0.02], "bubble_p": 0.3},
    "wobble": {"amp_rel": [0.001, 0.004], "wavelength_rel": [0.2, 0.5], "waves": 4},
    "lumpy_rounding": {"sigma_rel": [0.002, 0.01], "wavelength_rel": 0.4},
    "remesh": {"target_tris": 20000, "staircase": [0.0, 0.35], "max_n": 320},
    "surface_noise": {"sigma_rel": [0.0003, 0.0015]},
    "holes": {"count": [1, 3], "radius_rel": [0.01, 0.03]},
    "nonmanifold": {"count": [1, 3]},
}
# labels of the ops that change geometry without changing topology (label when the op had an effect); the topology
# labels (holes, nonmanifold, remesh_crumbs, thin_wall_under_resolved, floating_fragments, hidden_junk, double_skin,
# double_shell) come from the measured output only (topology.topology_defects)
DEFECT = {"relation_jitter": "relation_jitter", "fused_parts": "fused_parts", "wobble": "wobble",
          "lumpy_rounding": "lumpy_rounding", "remesh": "isotropic_remesh", "surface_noise": "surface_noise"}
PRESET_ALWAYS = ["relation_jitter", "wobble", "lumpy_rounding", "remesh", "surface_noise"]
PRESET_MAYBE = ["fused_parts", "hidden_junk", "double_skin", "floating_fragments", "holes", "nonmanifold"]
# per-op probability of the 'generated' preset (FYM-L3s: tuned so the topology shares of the generated-like items are
# near the 17 real generated meshes of scripts/bench/models.json, review REV-FYM-L3r S3 table; magnitudes UNCALIBRATED)
PRESET_P = {"fused_parts": 0.35, "hidden_junk": 0.06, "double_skin": 0.10, "floating_fragments": 0.28, "holes": 0.35,
            "nonmanifold": 0.30}
THIN_CAP = {"wobble": 0.025, "lumpy_rounding": 0.1, "double_skin": 0.3}  # x the declared thinnest wall (wobble: A)
MIN_WALL_H = 2.0  # thinnest wall left after the field ops, in voxels (thinner: the field is dilated, `thicken`)
TRIS_CAP = 240000  # remesh spacing floor: outputs stay under 300k triangles (thin walls + double skin overshoot it)


def well_formed(doc):
    """The P95 jitter and every statistic present, each with finite, non-negative, monotone quantiles or an explicit
    "nothing measured" (null quantiles, 0 samples); every one of the design's five statistics is measured."""
    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and 0.0 <= x <= sys.float_info.max

    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not num(doc.get("jitter_p95_rel_d")):
        return False
    stats = doc.get("statistics")
    if not isinstance(stats, dict):
        return False
    measured = set()
    for name in STATISTICS:
        entry = stats.get(name)
        if not isinstance(entry, dict) or "quantiles" not in entry:
            return False
        q = entry["quantiles"]
        if q is None and entry.get("n_samples") == 0:
            continue
        measured.add(name)
        if not isinstance(q, dict) or not all(num(q.get(k)) for k in QUANTILES):
            return False
        vals = [q[k] for k in QUANTILES]
        if any(a > b for a, b in zip(vals, vals[1:])):
            return False
    return all(measured.intersection(keys) for keys in FAMILIES.values())


def load_calibration(path):
    """The calibration document, or None when the file is missing or not well-formed."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if well_formed(doc) else None


def _draw(rng, x, integer=False):
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
        if integer:
            return int(rng.integers(int(x[0]), int(x[1]) + 1))
        return float(rng.uniform(x[0], x[1]))
    return int(x) if integer else (float(x) if isinstance(x, (int, float)) else x)


def preset_ops(name, seed):
    if name != "generated":
        raise ValueError(f"unknown preset {name}")
    rng = rng_of("preset", seed)
    on = list(PRESET_ALWAYS) + [op for op in PRESET_MAYBE if rng.random() < PRESET_P[op]]
    return {op: {} for op in OPS if op in on}


# ---------------------------------------------------------------- program stage

_SCALABLE = {"cylinder": ["r"], "cone": ["r0", "r1"], "sphere": ["r"], "capsule": ["r"], "torus": ["r"]}


def _related_terms(truth):
    """Terms of relations BETWEEN terms (single-term profile relations cannot be broken by a rigid jitter)."""
    ids = set()
    for r in truth["relations"]:
        if len(r.get("terms", [])) >= 2:
            ids.update(r["terms"])
        for a, b in r.get("pairs", []):
            ids.update((a, b))
    return sorted(ids)


def _perp(rng, w):
    a = rng.normal(size=3)
    a -= np.dot(a, w) * w
    return a / np.linalg.norm(a)


def relation_jitter(truth, terms, prm, rng, diag):
    rel_ids = _related_terms(truth)
    parts = [i for i in rel_ids if terms[i]["role"] != "body"] or rel_ids
    effects = []
    if not parts and not prm.get("explicit"):
        return effects
    explicit = prm.get("explicit")
    plan = []
    if explicit:
        plan = [dict(e) for e in explicit]
    else:
        for _ in range(int(prm["tilt_count"])):
            plan.append({"kind": "tilt", "term": int(rng.choice(parts)), "deg": _draw(rng, prm["tilt_deg"])})
        sc = [i for i in parts if terms[i]["type"] in _SCALABLE or terms[i]["type"] in ("box", "extrude")]
        for _ in range(int(prm["scale_count"])):
            if sc:
                plan.append({"kind": "scale", "term": int(rng.choice(sc)),
                             "pct": _draw(rng, prm["scale_pct"]) * (1 if rng.random() < 0.5 else -1)})
        for _ in range(int(prm["shift_count"])):
            plan.append({"kind": "shift", "term": int(rng.choice(parts)), "rel": _draw(rng, prm["shift_rel"])})
    for e in plan:
        i = e["term"]
        t = terms[i]
        o, u, v, w = axes(t)
        if e["kind"] == "tilt":
            ax = np.asarray(e["axis"], float) if "axis" in e else _perp(rng, w)
            ax = ax / np.linalg.norm(ax)
            piv = term_center(t)
            terms[i] = rigid_about(t, rotation_about(ax, np.radians(e["deg"])), piv)
            effects.append({"kind": "tilt", "term": i, "deg": e["deg"], "axis": ax.tolist(), "pivot": piv.tolist()})
        elif e["kind"] == "scale":
            f = 1.0 + e["pct"] / 100.0
            t = copy.deepcopy(t)
            if t["type"] in _SCALABLE:
                keys = _SCALABLE[t["type"]]
                for k in keys:
                    t["p"][k] *= f
            elif t["type"] == "box":
                j = int(e.get("axis_index", rng.integers(3)))
                t["p"]["half"][j] *= f
                keys = [f"half.{j}"]
            else:  # extrude: length along w about its middle
                zm = 0.5 * (t["p"]["z0"] + t["p"]["z1"])
                t["p"]["z0"] = zm + (t["p"]["z0"] - zm) * f
                t["p"]["z1"] = zm + (t["p"]["z1"] - zm) * f
                keys = ["z0", "z1"]
            terms[i] = t
            effects.append({"kind": "scale", "term": i, "pct": e["pct"], "factor": f, "params": keys})
        elif e["kind"] == "shift":
            d = np.asarray(e["dir"], float) if "dir" in e else _perp(rng, w)
            d = d / np.linalg.norm(d)
            t = copy.deepcopy(t)
            t["o"] = (o + e["rel"] * diag * d).tolist()
            terms[i] = t
            effects.append({"kind": "shift", "term": i, "rel": e["rel"], "dir": d.tolist(),
                            "distance": e["rel"] * diag})
    return effects


def relations_log(truth, before, after, diag):
    out = []
    for k, r in enumerate(truth["relations"]):
        b = relation_residual(r, before, diag)
        a = relation_residual(r, after, diag)
        out.append({"index": k, "type": r["type"], "before": b, "after": a, "broken": residual_max(a) > 1e-6})
    return out


def interior_candidates(terms, lo, hi, rng, n=1 << 15):
    """Uniform candidates in the bbox with their interior depth (-SDF), one vectorised SDF call."""
    P = lo + (hi - lo) * rng.random((n, 3))
    return P, -program_sdf(terms, P)


def place_inside(P, depth, rng, size, h_min=0.0):
    """A random candidate at depth > 2 size; the size shrinks to 0.45 x the deepest candidate when nothing is deep
    enough (thin walls). Returns (point, size) or None when even that is below 1.5 h_min."""
    if depth.max() <= 0:
        return None
    if (depth > 2 * size).sum() == 0:
        size = 0.45 * float(depth.max())
    if size < 1.5 * h_min:
        return None
    ok = np.nonzero(depth > 2 * size)[0]
    if len(ok) == 0:
        return None
    return P[int(rng.choice(ok))], size


def junk_terms(terms, prm, rng, diag, lo, hi, h_min=0.0):
    n = _draw(rng, prm["count"], integer=True)
    P, depth = interior_candidates(terms, lo, hi, rng)
    out = []
    for _ in range(n):
        r = place_inside(P, depth, rng, diag * _draw(rng, prm["size_rel"]), h_min)
        if r is None:
            continue
        p, s = r
        if rng.random() < 0.5:
            out.append(term("box", o=p, w=rng.normal(size=3), u=rng.normal(size=3),
                            half=(s * rng.uniform(0.5, 1, 3)).tolist(), role="junk"))
        else:
            out.append(term("sphere", o=p, r=float(s * rng.uniform(0.6, 1.0)), role="junk"))
    return out


def fragment_meshes(terms, clean_V, clean_F, prm, rng, diag):
    """Remesh crumbs: tiny closed octahedra floating just outside the clean surface, or (p = bubble_p) inverted
    bubbles just inside it. -> ([(V, F)], [info])."""
    n = _draw(rng, prm["count"], integer=True)
    A = face_areas(clean_V, clean_F)
    cdf = np.cumsum(A) / A.sum()
    N = np.cross(clean_V[clean_F[:, 1]] - clean_V[clean_F[:, 0]], clean_V[clean_F[:, 2]] - clean_V[clean_F[:, 0]])
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-300)[:, None]
    out, info = [], []
    for _ in range(n):
        fi = min(int(np.searchsorted(cdf, rng.random())), len(clean_F) - 1)
        c = clean_V[clean_F[fi]].mean(0)
        s = diag * _draw(rng, prm["size_rel"])
        g = diag * _draw(rng, prm["gap_rel"])
        bubble = rng.random() < float(prm.get("bubble_p", 0.0))
        p = c + (g + s) * N[fi] * (-1.0 if bubble else 1.0)
        d = float(program_sdf(terms, p[None])[0])
        if (bubble and d > -1.5 * s) or (not bubble and d < 1.5 * s):  # thin wall / concave spot: not clear of it
            continue
        V, F = polyhedron(p, s, rng, inward=bubble)
        out.append((V, F))
        info.append({"kind": "inverted_bubble" if bubble else "crumb", "center": p.tolist(), "size": s})
    return out, info


# ---------------------------------------------------------------- extraction

def _grid_points(O, Rg, h, idx):
    return O + (idx * h) @ Rg.T


def eval_band(fn, O, Rg, h, n, band, lipschitz=1.6, step=4):
    """Narrow-band evaluation of fn on the grid O + Rg (h ijk), ijk < n: exact values where the coarse (step) grid says
    the surface may be within band + its own error, clamped +-(threshold) elsewhere (same sign)."""
    nc = [(n[i] - 1) // step + 2 for i in range(3)]
    ci = np.stack(np.meshgrid(*[np.arange(nc[i]) * step for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    fc = fn(_grid_points(O, Rg, h, ci.astype(float))).reshape(nc)
    thr = band + lipschitz * np.sqrt(3) * (step / 2.0 + 0.5) * h
    # nearest coarse sample of every fine voxel (float32 fields: half the memory of a 320^3 grid)
    idx = [np.minimum((np.arange(n[i]) + step // 2) // step, nc[i] - 1) for i in range(3)]
    FC = fc.astype(np.float32)[np.ix_(*idx)]
    near = np.abs(FC) < thr
    f = np.full(tuple(n), thr, np.float32)
    f[FC < 0] = -thr
    del FC
    ii = np.nonzero(near)
    del near
    pts = np.stack(ii, 1).astype(float)
    vals = np.empty(len(pts))
    chunk = 1 << 18
    for s in range(0, len(pts), chunk):
        vals[s:s + chunk] = fn(_grid_points(O, Rg, h, pts[s:s + chunk]))
    f[ii] = np.clip(vals, -thr, thr)
    return f


SPLIT_EPS = 1e-3  # x h: the copies of a split surface-nets vertex move this far toward their fans


def extract(f, O, Rg, h, staircase, stats=None):
    V, F = surface_nets(f, staircase)
    V, F, ns = split_nonmanifold(V, F, SPLIT_EPS)
    if stats is not None:
        stats["nets_vertices_split"] = stats.get("nets_vertices_split", 0) + ns
    return O + (V * h) @ Rg.T, F


# ---------------------------------------------------------------- the degrader

def degrade(truth, ops, seed, clean=None, calibration="default"):
    """truth: ground-truth dict (shapes.finalize); ops: {op name: params overriding DEFAULTS} (absent = off);
    clean: optional (V, F) of the clean mesh (for fragments placement; rebuilt when None).
    calibration: path of the L14 file ("default" = CALIBRATION_PATH), or None for the invented magnitudes only.
    Returns (V, F, log)."""
    for op in ops:
        if op not in OPS:
            raise ValueError(f"unknown op {op} (known: {', '.join(OPS)})")
    remesh = "remesh" in ops
    for op in ops:
        if op in NEEDS_REMESH and not remesh:
            raise ValueError(f"op {op} needs remesh (the field is re-extracted)")
    if calibration == "default":
        calibration = CALIBRATION_PATH
    cal = None if calibration is None else load_calibration(calibration)
    prm = {op: dict(DEFAULTS[op]) for op in ops}
    from_file = {}  # op -> parameters taken from the calibration file
    if cal:
        for (op, key), (stat, factor) in CALIBRATED_PARAMS.items():
            if op in ops and key not in (ops[op] or {}):
                q = cal["statistics"][stat]["quantiles"]
                if q is None:  # nothing measured it: the invented magnitude stays, and is named
                    continue
                prm[op][key] = [q["p25"] * factor, q["p75"] * factor]
                from_file.setdefault(op, []).append(key)
    for op in ops:
        prm[op].update(ops[op] or {})
    diag = truth["diag"]
    terms0 = truth["program"]["terms"]
    terms = copy.deepcopy(terms0)
    seg = truth["seg"]
    log = {"format": FORMAT, "shape_id": truth["shape_id"], "seed": seed, "calibration": CALIBRATION, "ops": [],
           "defects": [], "degrader_calibrated": bool(cal)}
    if cal:
        log["uncalibrated_params"] = [f"{o}.{k}" for o, k in CALIBRATED_PARAMS
                                      if o in ops and k not in from_file.get(o, ())]
        log["calibration"] = ("calibrated (L14) magnitudes: "
                              + (", ".join(f"{o}.{k}" for o in sorted(from_file) for k in from_file[o]) or "none")
                              + "; every other magnitude is invented")

    def rng(op):
        return rng_of("degrade", truth["shape_id"], seed, op)
    lo, hi = np.asarray(truth["bbox"][0]), np.asarray(truth["bbox"][1])

    # ---- program stage
    if "relation_jitter" in ops:
        eff = relation_jitter(truth, terms, prm["relation_jitter"], rng("relation_jitter"), diag)
        rl = relations_log(truth, terms0, terms, diag)
        log["ops"].append({"op": "relation_jitter", "params": prm["relation_jitter"], "effects": eff,
                           "relations": rl, "calibration": "UNCALIBRATED",
                           **({} if eff else {"skipped": "no relation between terms: a rigid jitter of the whole "
                                                         "body is unobservable (review N2)"})})
        log["relations_broken"] = [r["index"] for r in rl if r["broken"]]
        if not remesh:
            cut_terms = {j for c in truth["construction"] for j in c.get("cuts", [])}
            for e in eff:
                if e["kind"] == "tilt" and e["term"] in cut_terms:
                    raise ValueError("relation_jitter tilted a cut term: needs remesh")
    fuse_k = 0.0
    if "fused_parts" in ops:
        r = rng("fused_parts")
        b = _draw(r, prm["fused_parts"]["blend_rel"])
        fuse_k = b * diag
        log["ops"].append({"op": "fused_parts", "params": prm["fused_parts"], "blend_rel": b, "blend": fuse_k,
                           "calibration": "UNCALIBRATED"})

    # grid (needed early for minimum part sizes)
    h = None
    if remesh:
        r = rng("remesh")
        target = int(prm["remesh"]["target_tris"])
        if "double_skin" in ops:  # a second skin of about the same area: keep the total near the target
            target = max(target // 2, 500)
        area = truth["clean"]["area"]
        h = float(np.sqrt(3.0 * area / target))
        h_floor = float(np.sqrt(3.0 * area / (TRIS_CAP / (2 if "double_skin" in ops else 1))))
        thin = truth.get("thin")
        if thin:  # walls thinner than ~2.5 voxels break up: resolve them, within the triangle cap
            h = max(min(h, thin / 2.5), h_floor)
        Rg = random_rotation(r)
        stair = _draw(r, prm["remesh"]["staircase"])
        shift = r.random(3)
    extra_objs = []  # (name, sdf fn, closed mesh fallback terms)
    if "hidden_junk" in ops:
        r = rng("hidden_junk")
        jt = junk_terms(terms, prm["hidden_junk"], r, diag, lo, hi, h or 0.0)
        extra_objs += [("hidden_junk", t) for t in jt]
        log["ops"].append({"op": "hidden_junk", "params": prm["hidden_junk"], "terms": jt,
                           "count": len(jt), "calibration": "UNCALIBRATED"})
    if clean is None and "floating_fragments" in ops:
        from shapes import finalize
        _, cV, cF = finalize(truth["shape_id"], check=False)
        clean = (cV, cF)
    frag_meshes = []
    if "floating_fragments" in ops:
        r = rng("floating_fragments")
        frag_meshes, fi = fragment_meshes(terms, clean[0], clean[1], prm["floating_fragments"], r, diag)
        log["ops"].append({"op": "floating_fragments", "params": prm["floating_fragments"], "fragments": fi,
                           "count": len(fi), "calibration": "UNCALIBRATED"})
    skin = None
    if "double_skin" in ops:
        r = rng("double_skin")
        o = _draw(r, prm["double_skin"]["offset_rel"])
        if truth.get("thin"):  # the second skin must exist inside the thinnest wall
            o = min(o, THIN_CAP["double_skin"] * truth["thin"] / diag)
        skin = o * diag
        log["ops"].append({"op": "double_skin", "params": prm["double_skin"], "offset_rel": o, "offset": skin,
                           "orientation": "same (nested shell, like scripts/perf/double_shell_ico.py)",
                           "calibration": "UNCALIBRATED"})

    def main_sdf(P):
        return program_sdf(terms, P, fuse_k)

    meshes = []
    shells_info = []
    if remesh:
        wob = None
        if "wobble" in ops:
            r = rng("wobble")
            p = prm["wobble"]
            A = _draw(r, p["amp_rel"]) * diag
            A_drawn = A
            if truth.get("thin"):  # a wobble deeper than the wall punches through it
                A = min(A, THIN_CAP["wobble"] * truth["thin"])
            waves = []
            for _ in range(int(p["waves"])):
                lam = _draw(r, p["wavelength_rel"]) * diag
                d = r.normal(size=3)
                d /= np.linalg.norm(d)
                waves.append({"k": (TAU_ * d / lam).tolist(), "phase": float(r.uniform(0, TAU_)), "wavelength": lam})
            wob = (A, waves)
            log["ops"].append({"op": "wobble", "params": p, "amplitude": A, "amp_rel": A / diag, "waves": waves,
                               "peak_bound": 2 * A, "capped_by_thin_wall": A < A_drawn,
                               "field": "A * sum_k sin(k . p + phase) / sqrt(waves): |displacement| <= 2 A",
                               "calibration": "UNCALIBRATED"})
        lump = None
        if "lumpy_rounding" in ops:
            r = rng("lumpy_rounding")
            p = prm["lumpy_rounding"]
            s1, s2 = sorted([_draw(r, p["sigma_rel"]), _draw(r, p["sigma_rel"])])
            capped = False
            if truth.get("thin"):  # a blur wider than the wall dissolves it
                cap = THIN_CAP["lumpy_rounding"] * truth["thin"] / diag
                capped = s2 > cap
                s1, s2 = min(s1, cap), min(s2, cap)
            d = r.normal(size=3)
            d /= np.linalg.norm(d)
            lump = {"sigma_min": s1 * diag, "sigma_max": s2 * diag, "k": (TAU_ * d / (p["wavelength_rel"] * diag)).tolist(),
                    "phase": float(r.uniform(0, TAU_))}
            log["ops"].append({"op": "lumpy_rounding", "params": p, "sigma_min_rel": s1, "sigma_max_rel": s2,
                               "capped_by_thin_wall": capped,
                               **lump, "calibration": "UNCALIBRATED"})
        # thin walls: the wall left after the field ops must stay >= MIN_WALL_H voxels (+ a resolvable double skin),
        # else the field is dilated by `thicken` (logged) instead of letting the surface shatter (FYM-L3r M3)
        thicken, wall_eff = 0.0, None
        if thin:
            wall_eff = thin - 4 * (wob[0] if wob else 0.0) - 1.6 * (lump["sigma_max"] if lump else 0.0)
        corners = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                             lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
        for _, t in extra_objs:
            a, b = term_world_bbox(t)
            corners = np.vstack([corners, a, b])
        G = corners @ Rg
        maxn = int(prm["remesh"]["max_n"])
        for _ in range(20):  # the grid cap (max_n) coarsens h, which needs more thicken, which widens the grid: iterate
            if thin:
                need = MIN_WALL_H * h + (2 * skin if skin else 0.0)
                thicken = max(0.0, need - wall_eff) / 2.0
            # grid frame: bbox of everything in the rotated frame + margins
            margin = 4 * h + (skin or 0) + (wob[0] * 2 if wob else 0) + (3 * lump["sigma_max"] if lump else 0) + thicken
            glo, ghi = G.min(0) - margin - shift * h, G.max(0) + margin
            n = np.ceil((ghi - glo) / h).astype(int) + 1
            if n.max() <= maxn:
                break
            h = max(h * (n.max() - 1) / (maxn - 1), h * (1 + 1e-9))
        else:
            raise RuntimeError("degrade: remesh grid did not converge under max_n")
        if thin and wall_eff + 2 * thicken < MIN_WALL_H * h:
            raise RuntimeError("degrade: thin wall below MIN_WALL_H voxels after thicken")
        O = Rg @ glo
        band = 2 * h + (3 * lump["sigma_max"] if lump else 0) + (skin or 0) + (2 * wob[0] if wob else 0) + thicken

        def field(P):
            f = main_sdf(P) - thicken
            if wob:
                A, waves = wob
                acc = np.zeros(len(P))
                for wv in waves:
                    acc += np.sin(P @ np.asarray(wv["k"]) + wv["phase"])
                f = f + A * acc / np.sqrt(len(waves))
            return f
        f = eval_band(field, O, Rg, h, n, band)
        if lump:
            fa = gaussian_filter(f, lump["sigma_min"] / h, mode="nearest")
            fb = gaussian_filter(f, lump["sigma_max"] / h, mode="nearest")
            kg = h * (Rg.T @ np.asarray(lump["k"]))  # k . p = k . O + kg . ijk (separable, no n^3 x 3 arrays)
            arg = (float(np.dot(lump["k"], O)) + lump["phase"] + kg[0] * np.arange(n[0])[:, None, None]
                   + kg[1] * np.arange(n[1])[None, :, None] + kg[2] * np.arange(n[2])[None, None, :])
            wgt = (0.5 + 0.5 * np.sin(arg)).astype(np.float32)
            del arg
            f = (1 - wgt) * fa + wgt * fb
            del fa, fb, wgt
        nets = {}
        V, F = extract(f, O, Rg, h, stair, nets)
        meshes.append(("main", V, F))
        cnt = edge_use_counts(F)
        nets_nm = int((cnt > 2).sum())  # 0: the 4-face edges of naive surface nets are split (measured, logged)
        if skin:
            V2, F2 = extract(f + skin, O, Rg, h, stair, nets)
            meshes.append(("double_skin", V2, F2))
        del f
        for ex in truth.get("extras", []):
            if ex["kind"] == "inner_copy":
                c, s = np.asarray(ex["center"]), ex["scale"]
                fi = eval_band(lambda P: s * main_sdf((P - c) / s + c), O, Rg, h, n, 2 * h)
                meshes.append(("inner_copy", *extract(fi, O, Rg, h, stair, nets)))
            elif ex["kind"] == "debris":
                for t in ex["terms"]:
                    extra_objs.append(("debris", t))
        for name, t in extra_objs:
            a, b = term_world_bbox(t)
            # local sub-grid around the part (same lattice)
            cb = np.array([[a[0] if i & 1 == 0 else b[0], a[1] if i & 2 == 0 else b[1], a[2] if i & 4 == 0 else b[2]]
                           for i in range(8)])
            ga = (cb @ Rg) - glo
            i0 = np.maximum(np.floor(ga.min(0) / h).astype(int) - 3, 0)
            i1 = np.minimum(np.ceil(ga.max(0) / h).astype(int) + 4, n)
            if (i1 - i0).min() < 3:
                continue
            fo = eval_band(lambda P, t=t: term_sdf(t, P), O + Rg @ (i0 * h), Rg, h, i1 - i0, 2 * h, step=2)
            Vx, Fx = extract(fo, O + Rg @ (i0 * h), Rg, h, stair, nets)
            if len(Fx):
                meshes.append((name, Vx, Fx))
        log["ops"].append({"op": "remesh", "params": prm["remesh"], "target_main": target, "h": h,
                           "thin_wall": thin, "wall_after_field_ops": wall_eff, "thicken": thicken,
                           "wall_after_thicken": (wall_eff + 2 * thicken) if thin else None,
                           "min_wall_voxels": MIN_WALL_H,
                           "main_nonmanifold_edges": nets_nm, "main_boundary_edges": int((cnt == 1).sum()),
                           "nets_vertices_split": nets.get("nets_vertices_split", 0), "h_rel": h / diag, "grid_n": n.tolist(),
                           "grid_rotation": Rg.tolist(), "grid_origin": O.tolist(), "staircase": stair,
                           "method": "surface nets (vertex = mean of edge crossings), 4-face edges split",
                           "calibration": "UNCALIBRATED"})
    else:
        shells = construction_mesh(terms, truth["construction"], seg, diag / 110.0)
        for (V, F, si) in shells:
            shells_info.append({"term": truth["construction"][si]["term"], "shell": si})
            meshes.append(("main", V, F))
        for ex in truth.get("extras", []):
            if ex["kind"] == "inner_copy":
                c, s = np.asarray(ex["center"]), ex["scale"]
                Vm, Fm = merge([(V, F) for _, V, F in meshes if _ == "main"])
                meshes.append(("inner_copy", c + s * (Vm - c), Fm))
            elif ex["kind"] == "debris":
                extra_objs += [("debris", t) for t in ex["terms"]]
        for name, t in extra_objs:
            (V, F, _), = construction_mesh([t], [{"shell": "term", "term": 0}], 16, 0.0)
            meshes.append((name, V, F))
    for Vx, Fx in frag_meshes:
        meshes.append(("floating_fragments", Vx, Fx))
    # vertex ranges per part (before the mesh-stage ops; they do not renumber surviving vertices)
    parts, off = [], 0
    for k, (name, V, F) in enumerate(meshes):
        e = {"part": name, "v0": off, "v1": off + len(V), "faces": int(len(F))}
        if not remesh and k < len(shells_info):
            e.update(shells_info[k])
        parts.append(e)
        off += len(V)
    V, F = merge([(V, F) for _, V, F in meshes])
    n_main = sum(p["v1"] - p["v0"] for p in parts if p["part"] == "main")

    # ---- mesh stage
    if "surface_noise" in ops:
        r = rng("surface_noise")
        s = _draw(r, prm["surface_noise"]["sigma_rel"])
        N = vertex_normals(V, F)
        d = r.normal(size=len(V)) * s * diag
        V = V + d[:, None] * N
        log["ops"].append({"op": "surface_noise", "params": prm["surface_noise"], "sigma_rel": s, "sigma": s * diag,
                           "measured_rms": float(np.sqrt((d * d).mean())), "calibration": "UNCALIBRATED"})
    if "holes" in ops:
        r = rng("holes")
        p = prm["holes"]
        k = _draw(r, p["count"], integer=True)
        main_faces = np.nonzero((F < n_main).all(1))[0]
        removed = np.zeros(len(F), bool)
        hl = []
        for _ in range(k):
            fi = int(r.choice(main_faces))
            c = V[F[fi]].mean(0)
            rad = _draw(r, p["radius_rel"]) * diag
            hit = (np.linalg.norm(V[F].mean(1) - c, axis=1) < rad) & (F < n_main).all(1)
            hl.append({"center": c.tolist(), "radius": rad, "faces": int((hit & ~removed).sum())})
            removed |= hit
        F = F[~removed]
        log["ops"].append({"op": "holes", "params": p, "holes": hl, "faces_removed": int(removed.sum()),
                           "calibration": "UNCALIBRATED"})
    if "nonmanifold" in ops:
        r = rng("nonmanifold")
        k = _draw(r, prm["nonmanifold"]["count"], integer=True)
        fins = []
        newV, newF = [], []
        for _ in range(k):
            fi = int(r.integers(len(F)))
            a, b, c = F[fi]
            e = V[b] - V[a]
            nrm = np.cross(e, V[c] - V[a])
            nrm /= max(np.linalg.norm(nrm), 1e-300)
            tip = 0.5 * (V[a] + V[b]) + 1.5 * np.linalg.norm(e) * nrm
            newV.append(tip)
            ti = len(V) + len(newV) - 1
            newF += [(a, b, ti), (b, a, ti)]  # a closed two-sided flap: edge (a, b) gets 4 faces, no boundary
            fins.append({"edge": [int(a), int(b)], "tip": tip.tolist()})
        if newV:
            V = np.vstack([V, np.array(newV)])
            F = np.vstack([F, np.array(newF, np.int64)])
        log["ops"].append({"op": "nonmanifold", "params": prm["nonmanifold"], "fins": fins,
                           "calibration": "UNCALIBRATED"})
    # ---- measure the output; labels from the measurement (topology) and from the ops that had an effect
    expected = None
    if remesh:
        expected = degraded_design_components(truth, terms, fuse_k)
    fpart, names = face_parts_from_ranges(F, parts)
    topo = measure(V, F, fpart, names, expected)
    effect = {"relation_jitter": bool(log.get("relations_broken") is not None and
                                      any(o.get("effects") for o in log["ops"] if o["op"] == "relation_jitter")),
              "fused_parts": "fused_parts" in ops, "wobble": "wobble" in ops, "lumpy_rounding": "lumpy_rounding" in ops,
              "remesh": remesh, "surface_noise": "surface_noise" in ops}
    log["defects"] = sorted({DEFECT[o] for o, on in effect.items() if on} | set(topology_defects(topo)))
    for o in log["ops"]:
        if o["op"] in from_file:
            o["calibration"], o["calibrated_params"] = "calibrated", from_file[o["op"]]
    log["degraded_terms"] = terms
    log["parts"] = parts
    log["output"] = {"faces": int(len(F)), "vertices": int(len(V)), "signed_volume": signed_volume(V, F),
                     "topology": topo}
    log["max_displacement_bound"] = displacement_bound(log, truth, h if remesh else 0.0)
    return V, F, log


def degraded_design_components(truth, terms, fuse_k):
    """Surface components of the degraded design (jittered terms, smooth union), from every add term's own shell and
    the declared cavities (topology.design_components)."""
    diag = truth["diag"]
    shells = []
    for i, t in enumerate(terms):
        cav = any(c["shell"] == "cavity" and c["term"] == i for c in truth["construction"])
        if t["op"] == "add" or cav:
            h_c = min(diag / 80.0, 0.25 * feature_size(t))
            (V, F, _), = construction_mesh([t], [{"shell": "term", "term": 0}], truth["seg"], h_c)
            shells.append((i, V, F))
    return design_components(terms, shells, term_sdf, fuse_k)


def displacement_bound(log, truth, h):
    """Upper bound of the injected displacement of the design surface (review N1): relation jitter (tilt: angle x the
    term's reach from the pivot; scale: |f - 1| x the term's half extent; shift), wobble peak 2 A, thicken, lumpy blur
    (0.8 sigma_max at a crease), staircase (stair x half a voxel diagonal), surface noise (3 sigma)."""
    b = {}
    for o in log["ops"]:
        if o["op"] == "relation_jitter":
            tot = 0.0
            for e in o["effects"]:
                lo, hi = term_world_bbox(truth["program"]["terms"][e["term"]])
                C = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1],
                               lo[2] if i & 4 == 0 else hi[2]] for i in range(8)])
                if e["kind"] == "tilt":
                    tot += np.radians(e["deg"]) * float(np.linalg.norm(C - np.asarray(e["pivot"]), axis=1).max())
                elif e["kind"] == "scale":
                    tot += abs(e["factor"] - 1.0) * 0.5 * float(np.linalg.norm(hi - lo))
                else:
                    tot += e["distance"]
            b["relation_jitter"] = tot
        elif o["op"] == "wobble":
            b["wobble"] = o["peak_bound"]
        elif o["op"] == "lumpy_rounding":
            b["lumpy_rounding"] = 0.8 * o["sigma_max"]
        elif o["op"] == "remesh":
            b["staircase"] = o["staircase"] * 0.5 * np.sqrt(3) * h
            b["thicken"] = o["thicken"]
        elif o["op"] == "surface_noise":
            b["surface_noise"] = 3 * o["sigma"]
    return {"total": float(sum(b.values())), "total_rel": float(sum(b.values())) / truth["diag"], "terms": b,
            "doc": "upper bound of the distance between the degraded main surface and the design surface (sum of "
                   "the per-op bounds; fused_parts blends are not bounded here)"}


TAU_ = 2 * np.pi


def parse_set(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        op, key = k.split(".", 1)
        out.setdefault(op, {})[key] = json.loads(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth", nargs="?", help="ground-truth JSON written by shapes.py / build_set.py")
    ap.add_argument("--out", help="degraded mesh (.glb or .obj)")
    ap.add_argument("--log", help="log JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", default=None, help="'generated': remesh + jitter + wobble + lumpy + noise, each other "
                                                   f"op with p={PRESET_P}")
    ap.add_argument("--ops", default=None, help="comma list of ops to enable (overrides --preset)")
    ap.add_argument("--set", action="append", metavar="OP.KEY=JSON", help="override an op parameter, e.g. "
                    "remesh.target_tris=50000 or relation_jitter.tilt_deg=2.0")
    ap.add_argument("--no-calibration", action="store_true", help="ignore degrader_calibration.json")
    ap.add_argument("--list-ops", action="store_true", help="print the ops and their (UNCALIBRATED) defaults")
    a = ap.parse_args(argv)
    if a.list_ops:
        print(CALIBRATION)
        for op in OPS:
            print(f"{op:20s} {json.dumps(DEFAULTS[op])}{'  (needs remesh)' if op in NEEDS_REMESH else ''}")
        return 0
    if not a.truth or not a.out:
        ap.error("TRUTH and --out are required")
    truth = json.loads(Path(a.truth).read_text())
    if a.ops:
        ops = {o: {} for o in a.ops.split(",") if o}
    else:
        ops = preset_ops(a.preset or "generated", a.seed)
    for op, kv in parse_set(a.set).items():
        if op not in ops:
            ap.error(f"--set {op}.*: op {op} is not enabled")
        ops[op].update(kv)
    V, F, log = degrade(truth, ops, a.seed, calibration=None if a.no_calibration else "default")
    write_mesh(a.out, V, F)
    if a.log:
        Path(a.log).write_text(dumps(log))
    print(f"{a.out}: {len(F)} tris; ops: {', '.join(o['op'] for o in log['ops'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
