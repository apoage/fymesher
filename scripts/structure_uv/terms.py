"""FYM-FS2: program terms in one normalised form, read from the function search's outputs, plus instance groups.

A TERM is one function of a program (`docs/research/STRUCTURE_SPIKE_v03.md`): a box, cylinder, cone, sphere,
extrusion or revolution, added (`add`) or subtracted (`sub`). The normalised form (the bench generator's frame
convention, `scripts/bench/gen/program.py`) is

    {"id": k, "op": "add" | "sub", "type": T, "o": [3], "u": [3], "v": [3], "w": [3], "p": {...}, "proto": g | None}

with a right-handed orthonormal frame (local -> world: p = o + x u + y v + z w) and local parameters

    box       half [a, b, c]                  cylinder  r, z0, z1             cone  r0, r1, z0, z1
    sphere    r                               extrude   loops [[(x, y)...] outer ccw, holes...], z0, z1, taper
    revolve   profile [(r, z)...] closed      planar    loops (an open planar patch at z = 0)

Readers: the spike's program terms (`emit_mesh.build_term_manifold` specs: what `structure_arm.py` and
`program_search.py` write), the multipart analysis (`analytic_terms` with an instance transform `T` and the
repetition `group_id`: the program's own instancing), and the bench generator's ground truth (`*.truth.json`).

Instances: terms with the same type, op and intrinsic parameters are instances of one prototype and share UV space
(SPINE Pillar 6: "identical / mirrored terms are known instances ... without any symmetry detection"). The test compares
the functions' parameters, never the mesh. Each instance gets a CANONICAL frame in which all instances of its group have
the same local shape; mirrored instances (extrusion profiles congruent only under a reflection) carry `mirrored`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

SUPPORTED = ("box", "cylinder", "cone", "sphere", "extrude", "revolve", "planar")
REL_TOL = 0.015  # instance test: parameters equal within 1.5 % of the term's size (searched terms carry fit noise)


# ---------------------------------------------------------------- frames

def plane_frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (u, v) perpendicular to unit axis a, (u, v, a) right-handed."""
    a = np.asarray(a, float) / max(float(np.linalg.norm(a)), 1e-300)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = ref - float(ref @ a) * a
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return u, v


def orthonormal_rh(u, v, w) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Gram-Schmidt on (w, u); v rebuilt as w x u. Returns (u, v, w, flipped) with flipped = the input v pointed the
    other way (the input frame was left-handed)."""
    w = np.asarray(w, float)
    w = w / max(float(np.linalg.norm(w)), 1e-300)
    u = np.asarray(u, float) - float(np.asarray(u, float) @ w) * w
    u = u / max(float(np.linalg.norm(u)), 1e-300)
    v_rh = np.cross(w, u)
    flipped = float(v_rh @ np.asarray(v, float)) < 0.0
    return u, v_rh, w, flipped


def frame_matrix(t: dict[str, Any]) -> np.ndarray:
    """3x3 with columns u, v, w."""
    return np.column_stack([t["u"], t["v"], t["w"]]).astype(float)


def to_local(t: dict[str, Any], P: np.ndarray) -> np.ndarray:
    return (np.asarray(P, float) - np.asarray(t["o"], float)) @ frame_matrix(t)


def to_world(t: dict[str, Any], Q: np.ndarray) -> np.ndarray:
    return np.asarray(t["o"], float) + np.asarray(Q, float) @ frame_matrix(t).T


# ---------------------------------------------------------------- profile helpers

def sample_segments(loop: list[dict[str, Any]], step_rad: float = math.radians(2.0)) -> np.ndarray:
    """Bench-generator loop of line / arc segments -> closed polyline (k, 2) without the repeated end point."""
    pts = []
    for s in loop:
        if s["type"] == "line":
            pts.append(np.asarray(s["a"], float))
        else:
            a0, a1 = float(s["a0"]), float(s["a1"])
            n = max(2, int(math.ceil(abs(a1 - a0) / step_rad)))
            t = a0 + (a1 - a0) * np.arange(n) / n
            pts.extend(np.asarray(s["c"], float) + float(s["r"]) * np.stack([np.cos(t), np.sin(t)], 1))
    P = np.asarray(pts, float)
    keep = np.ones(len(P), bool)
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[i - 1]) < 1e-12:
            keep[i] = False
    return P[keep]


def signed_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def ccw(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, float)
    return P if signed_area(P) >= 0 else P[::-1].copy()


def cw(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, float)
    return P if signed_area(P) <= 0 else P[::-1].copy()


def resample_closed(P: np.ndarray, n: int) -> np.ndarray:
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])])


# ---------------------------------------------------------------- readers

def _term(k, op, typ, o, u, v, w, p, src="") -> dict[str, Any]:
    return {"id": int(k), "op": op, "type": typ, "o": np.asarray(o, float).tolist(), "u": np.asarray(u, float).tolist(),
            "v": np.asarray(v, float).tolist(), "w": np.asarray(w, float).tolist(), "p": p, "src": src, "proto": None}


def _emit_profile(poly: np.ndarray, h: float | None) -> np.ndarray:
    """The profile the spike's emitter really builds (fitted lines + arcs), when its module imports (manifold3d);
    else the raw polygon. Read-only use of scripts/spikes/structure/emit_mesh.py."""
    try:
        import sys
        from pathlib import Path
        sd = str(Path(__file__).resolve().parents[1] / "spikes" / "structure")
        if sd not in sys.path:
            sys.path.append(sd)
        import emit_mesh as E  # noqa: PLC0415
        prof = E.analyze_profile_2d(np.asarray(poly, float), h)
        return np.asarray(E.sample_profile_2d(prof, n_circle=180), float)
    except Exception:  # noqa: BLE001 - optional dependency: fall back to the raw polygon
        return np.asarray(poly, float)


def from_spike_spec(k: int, op: str, spec: dict[str, Any], h: float | None = None, T: np.ndarray | None = None) -> dict[str, Any] | None:
    """One `emit_mesh.build_term_manifold` spec (optionally moved by a 4x4 instance transform T) -> normalised term."""
    t = spec["type"]
    if t == "box":
        R = np.asarray(spec["R"], float)
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1.0
        out = _term(k, op, "box", spec["c"], R[:, 0], R[:, 1], R[:, 2], {"half": [float(x) for x in spec["half"]]}, "spike")
    elif t in ("cyl", "cone"):
        a = np.asarray(spec["axis"], float)
        a /= np.linalg.norm(a)
        u, v = plane_frame(a)
        h0, h1 = float(spec["h0"]), float(spec["h1"])
        if t == "cyl":
            out = _term(k, op, "cylinder", spec["c"], u, v, a, {"r": float(spec["r"]), "z0": h0, "z1": h1}, "spike")
        else:
            al, be = float(spec["alpha"]), float(spec["beta"])
            out = _term(k, op, "cone", spec["c"], u, v, a, {"r0": max(0.0, al * h0 + be), "r1": max(0.0, al * h1 + be), "z0": h0, "z1": h1}, "spike")
    elif t == "sphere":
        out = _term(k, op, "sphere", spec["c"], [1, 0, 0], [0, 1, 0], [0, 0, 1], {"r": float(spec["r"])}, "spike")
    elif t == "extrusion":
        u, v, w, flipped = orthonormal_rh(spec["u"], spec["v"], spec["w"])
        P = _emit_profile(np.asarray(spec["poly"], float), h)
        if flipped:
            P = np.column_stack([P[:, 0], -P[:, 1]])
        st = spec.get("scale_top", (1.0, 1.0))
        out = _term(k, op, "extrude", spec["origin"], u, v, w,
                    {"loops": [ccw(P).tolist()], "z0": 0.0, "z1": float(spec["depth"]), "taper": [float(st[0]), float(st[1])]}, "spike")
    elif t == "revolve":
        a = np.asarray(spec["axis"], float)
        a /= np.linalg.norm(a)
        u, v = plane_frame(a)
        rz = np.asarray(spec["profile_rz"], float).copy()
        rz[:, 0] = np.maximum(rz[:, 0], 0.0)
        if float(spec.get("revolve_degrees", 360.0)) < 359.9:
            return None
        out = _term(k, op, "revolve", spec["origin"], u, v, a, {"profile": ccw(rz).tolist()}, "spike")
    elif t == "planar_proxy":
        u, v, w, flipped = orthonormal_rh(spec["u"], spec["v"], spec["n"])
        loops = [np.asarray(spec["poly"], float)] + [np.asarray(x, float) for x in spec.get("holes", [])]
        if flipped:
            loops = [np.column_stack([L[:, 0], -L[:, 1]]) for L in loops]
        loops = [ccw(loops[0])] + [cw(L) for L in loops[1:]]
        thk = float(spec.get("thickness", 0.0))
        if thk > 1e-12:
            out = _term(k, op, "extrude", np.asarray(spec["origin"], float), u, v, w,
                        {"loops": [L.tolist() for L in loops], "z0": -0.5 * thk, "z1": 0.5 * thk, "taper": [1.0, 1.0]}, "spike")
        else:
            out = _term(k, op, "planar", spec["origin"], u, v, w, {"loops": [L.tolist() for L in loops]}, "spike")
    else:
        return None
    if T is not None:
        out = transform_term(out, np.asarray(T, float))
    return out


def transform_term(t: dict[str, Any], T: np.ndarray) -> dict[str, Any]:
    """Apply a rigid (possibly mirroring) 4x4 to a term. A mirror makes the frame left-handed; it is made right-handed
    again by negating v and the profile's y (extrude / planar), so the solid is the mirrored one."""
    T = np.asarray(T, float)
    R, tr = T[:3, :3], T[:3, 3]
    out = dict(t)
    out["p"] = dict(t["p"])
    out["o"] = (R @ np.asarray(t["o"], float) + tr).tolist()
    u, v, w = (R @ np.asarray(t[k], float) for k in ("u", "v", "w"))
    if float(np.cross(u, v) @ w) < 0:
        v = -v
        if t["type"] in ("extrude", "planar"):
            out["p"]["loops"] = [[[x, -y] for x, y in L][::-1] for L in t["p"]["loops"]]
    out["u"], out["v"], out["w"] = u.tolist(), v.tolist(), w.tolist()
    return out


def from_truth_term(k: int, t: dict[str, Any]) -> dict[str, Any] | None:
    """Bench-generator ground-truth term -> normalised term (None for types outside the UV vocabulary)."""
    typ, p = t["type"], t["p"]
    u, v, w, flipped = orthonormal_rh(t["u"], t["v"], t["w"])
    if flipped:
        return None
    if typ == "box":
        return _term(k, t["op"], "box", t["o"], u, v, w, {"half": [float(x) for x in p["half"]]}, "truth")
    if typ == "cylinder":
        return _term(k, t["op"], "cylinder", t["o"], u, v, w, {"r": float(p["r"]), "z0": float(p["z0"]), "z1": float(p["z1"])}, "truth")
    if typ == "cone":
        return _term(k, t["op"], "cone", t["o"], u, v, w, {"r0": float(p["r0"]), "r1": float(p["r1"]), "z0": float(p["z0"]), "z1": float(p["z1"])}, "truth")
    if typ == "sphere":
        return _term(k, t["op"], "sphere", t["o"], u, v, w, {"r": float(p["r"])}, "truth")
    if typ == "extrude":
        loops = [sample_segments(L) for L in p["loops"]]
        pv = np.asarray(p.get("pivot", [0.0, 0.0]), float)
        loops = [L - pv for L in loops]
        o = np.asarray(t["o"], float) + pv[0] * u + pv[1] * v
        loops = [ccw(loops[0])] + [cw(L) for L in loops[1:]]
        tp = float(p.get("taper", 1.0))
        return _term(k, t["op"], "extrude", o, u, v, w, {"loops": [L.tolist() for L in loops], "z0": float(p["z0"]), "z1": float(p["z1"]),
                                                          "taper": [tp, tp]}, "truth")
    if typ == "revolve":
        return _term(k, t["op"], "revolve", t["o"], u, v, w, {"profile": ccw(sample_segments(p["profile"])).tolist()}, "truth")
    return None


def terms_from_bundle(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Any supported program file -> (terms, info). Accepted shapes:
    - `structure_arm.py --cache-json` analysis: `accepted_terms` (single component) or `analytic_terms` + `slab_terms`
      (multipart, with instance transforms `T` and repetition `group_id`);
    - `program_search.py` output: `program` + `accepted_terms` (indices);
    - bench-generator truth: `program.terms`;
    - a plain {"terms": [normalised terms]}."""
    info: dict[str, Any] = {"source": None, "explicit_groups": False, "skipped_types": []}
    terms: list[dict[str, Any]] = []
    h = bundle.get("stats", {}).get("h") or bundle.get("h")

    def add(t):
        if t is not None:
            t["id"] = len(terms)
            terms.append(t)

    if isinstance(bundle.get("program"), dict) and "terms" in bundle["program"]:
        info["source"] = "truth"
        for k, t in enumerate(bundle["program"]["terms"]):
            nt = from_truth_term(k, t)
            if nt is None:
                info["skipped_types"].append(t["type"])
            else:
                nt["gt_index"] = k
            add(nt)
    elif "analytic_terms" in bundle or "slab_terms" in bundle:
        info["source"] = "structure_arm:multipart"
        info["explicit_groups"] = True
        for a in bundle.get("analytic_terms", []):
            nt = from_spike_spec(0, "add", a["spec"], h, T=np.asarray(a.get("T", np.eye(4)), float))
            if nt is None:
                info["skipped_types"].append(a["spec"]["type"])
                continue
            nt["explicit_group"] = None if a.get("group_id") is None else f"rep{a['group_id']}"
            nt["comp"] = a.get("comp")
            add(nt)
        for s in bundle.get("slab_terms", []):
            nt = from_spike_spec(0, "add", s["spec"], h)
            add(nt)
    elif "accepted_terms" in bundle and bundle["accepted_terms"] and isinstance(bundle["accepted_terms"][0], dict):
        info["source"] = "structure_arm:single"
        hh = bundle.get("s1b", {}).get("h", h)
        for t in bundle["accepted_terms"]:
            nt = from_spike_spec(0, t.get("op", "add"), t["spec"], hh)
            if nt is None:
                info["skipped_types"].append(t["spec"]["type"])
            add(nt)
    elif "program" in bundle and isinstance(bundle["program"], list):
        info["source"] = "program_search"
        acc = bundle.get("accepted_terms", list(range(len(bundle["program"]))))
        for i in acc:
            t = bundle["program"][i]
            nt = from_spike_spec(0, t["op"], t["spec"], bundle.get("h"))
            if nt is None:
                info["skipped_types"].append(t["spec"]["type"])
            add(nt)
    elif "terms" in bundle:
        info["source"] = "normalised"
        for t in bundle["terms"]:
            nt = dict(t)
            add(nt)
    else:
        raise ValueError("no program terms found (expected accepted_terms, analytic_terms, program or terms)")
    return terms, info


# ---------------------------------------------------------------- canonical frames + instance groups

def _size(t: dict[str, Any]) -> float:
    p = t["p"]
    ty = t["type"]
    if ty == "box":
        return float(max(p["half"])) * 2
    if ty in ("cylinder", "cone"):
        return float(max(p.get("r", 0), p.get("r0", 0), p.get("r1", 0), abs(p["z1"] - p["z0"])))
    if ty == "sphere":
        return 2 * float(p["r"])
    if ty == "extrude":
        L = np.asarray(p["loops"][0], float)
        return float(max(np.ptp(L[:, 0]), np.ptp(L[:, 1]), abs(p["z1"] - p["z0"])))
    if ty == "revolve":
        L = np.asarray(p["profile"], float)
        return float(max(np.ptp(L[:, 0]), np.ptp(L[:, 1])))
    if ty == "planar":
        L = np.asarray(p["loops"][0], float)
        return float(max(np.ptp(L[:, 0]), np.ptp(L[:, 1])))
    return 1.0


def _profile_canon(loops: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D canonical frame of a profile: centroid + principal axes (sign fixed by third moments).
    Returns (centroid, 2x2 rotation R with det +1, resampled outer loop in the canonical frame)."""
    L = np.asarray(loops[0], float)
    Q = resample_closed(L, 256)
    c = Q.mean(0)
    X = Q - c
    C = X.T @ X / len(X)
    ev, E = np.linalg.eigh(C)
    E = E[:, ::-1]
    for j in range(2):
        m3 = float(np.mean((X @ E[:, j]) ** 3))
        if m3 < -1e-15:
            E[:, j] *= -1
    if np.linalg.det(E) < 0:
        E[:, 1] *= -1
    return c, E, X @ E


def _loop_dist(A: np.ndarray, B: np.ndarray) -> float:
    """Symmetric mean nearest distance between two closed resampled loops."""
    from scipy.spatial import cKDTree
    return 0.5 * float(cKDTree(B).query(A)[0].mean() + cKDTree(A).query(B)[0].mean())


def canonicalise(t: dict[str, Any]) -> dict[str, Any]:
    """Attach `canon`: a frame {o, u, v, w} and the canonical local parameters, so that two instances of one prototype
    have identical canonical parameters. Boxes: axes sorted by half extent (descending), right-handed.
    Cylinders / cones / revolves / spheres: the term frame (rotation about the axis is free: each instance picks its own
    seam). Extrusions: the profile's principal frame (mirrored = the profile only matches after a reflection)."""
    ty, p = t["type"], t["p"]
    o = np.asarray(t["o"], float)
    U = frame_matrix(t)
    canon: dict[str, Any] = {"o": o, "R": U.copy(), "p": dict(p), "mirrored": False}
    if ty == "box":
        half = np.asarray(p["half"], float)
        order = np.argsort(-half, kind="stable")
        R = U[:, order].copy()
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
        canon["R"] = R
        canon["p"] = {"half": half[order].tolist()}
    elif ty in ("extrude", "planar"):
        c, E, Xc = _profile_canon(p["loops"])
        R2 = np.eye(3)
        R2[:2, :2] = E
        canon["o"] = o + U[:, :2] @ c
        canon["R"] = U @ R2
        canon["p"] = dict(p)
        canon["p"]["loops"] = [((np.asarray(L, float) - c) @ E).tolist() for L in p["loops"]]
        canon["shape"] = Xc
    t["canon"] = canon
    return t


def _same(a: float, b: float, scale: float) -> bool:
    return abs(a - b) <= REL_TOL * max(scale, 1e-12)


def same_function(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, Any]:
    """(identical-or-mirrored, mirror axis False | "x" | "y" of the profile) by comparing the canonical parameters
    (never the mesh)."""
    if a["type"] != b["type"] or a["op"] != b["op"]:
        return False, False
    ty = a["type"]
    pa, pb = a["canon"]["p"], b["canon"]["p"]
    s = max(_size(a), _size(b))
    if ty == "box":
        return all(_same(x, y, s) for x, y in zip(pa["half"], pb["half"])), False
    if ty == "cylinder":
        return _same(pa["r"], pb["r"], s) and _same(pa["z1"] - pa["z0"], pb["z1"] - pb["z0"], s), False
    if ty == "cone":
        return (_same(pa["r0"], pb["r0"], s) and _same(pa["r1"], pb["r1"], s) and _same(pa["z1"] - pa["z0"], pb["z1"] - pb["z0"], s)), False
    if ty == "sphere":
        return _same(pa["r"], pb["r"], s), False
    if ty == "revolve":
        A = resample_closed(np.asarray(pa["profile"], float), 256)
        B = resample_closed(np.asarray(pb["profile"], float), 256)
        return _loop_dist(A, B) <= REL_TOL * s, False
    if ty in ("extrude", "planar"):
        if ty == "extrude":
            if not _same(pa["z1"] - pa["z0"], pb["z1"] - pb["z0"], s):
                return False, False
            if any(abs(x - y) > 1e-3 for x, y in zip(pa.get("taper", [1, 1]), pb.get("taper", [1, 1]))):
                return False, False
        if len(pa["loops"]) != len(pb["loops"]):
            return False, False
        A, B = a["canon"]["shape"], b["canon"]["shape"]
        if _loop_dist(A, B) <= REL_TOL * s:
            return True, False
        for ax in (1, 0):
            Bm = B.copy()
            Bm[:, ax] *= -1.0
            if _loop_dist(A, Bm) <= REL_TOL * s:
                return True, ("y" if ax == 1 else "x")
        return False, False
    return False, False


def group_instances(terms: list[dict[str, Any]], unique: bool = False) -> list[list[int]]:
    """Instance groups (lists of term ids, prototype first = lowest id). Explicit program groups (multipart repetition)
    are kept as given; other terms are grouped by `same_function`. `unique=True`: every term its own group."""
    for t in terms:
        canonicalise(t)
        t["proto"] = t["id"]
        t["mirrored"] = False
    if unique:
        return [[t["id"]] for t in terms]
    groups: list[list[int]] = []
    for t in terms:
        placed = False
        for g in groups:
            p = terms[g[0]]
            ok, mir = same_function(p, t)
            if ok:
                g.append(t["id"])
                t["proto"] = p["id"]
                t["mirrored"] = bool(mir)
                if mir:
                    # a mirrored extrusion: reflect its canonical frame's axis so it maps onto the prototype's chart
                    ax = 1 if mir == "y" else 0
                    sgn = np.ones(2)
                    sgn[ax] = -1.0
                    R = t["canon"]["R"].copy()
                    R[:, ax] *= -1
                    t["canon"]["R"] = R
                    t["canon"]["p"]["loops"] = [(np.asarray(L, float) * sgn).tolist() for L in t["canon"]["p"]["loops"]]
                    t["canon"]["shape"] = t["canon"]["shape"] * sgn
                placed = True
                break
        if not placed:
            groups.append([t["id"]])
    return groups
