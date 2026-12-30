"""Animation templates (heads, bodies, hands, feet, animal heads) as ONE term family on the term interface (FYM-FS4).

Promotes the template spike (scripts/spikes/template: FYM-T1 / T2, docs/research/TEMPLATE_SPIKE_v01.md and
TEMPLATE_LIBRARY_v0.md) onto the function search: the spike's code is CALLED, not copied (library pre-filter,
landmark-free fit = multi-start rigid -> PCA / LBS -> Amberg non-rigid ICP -> strict gate, 3-LOD quad ladder).

The math of the term:  template_t( s R (V_rest + B beta) + t ) + d   with t = a library template (pure-quad artist
mesh with named feature loops: eyes, mouth, nose, joints), (s, R, t) a similarity, beta its PCA shape / LBS pose
parameters, d the non-rigid ICP displacement field (stored as the fitted finest-LOD vertex positions, `V_hi`).

Contract (terms/__init__.py):
- propose(region): the spike's cheap O(N) pre-filters (components, boundary share, PCA extents, crease share,
  bilateral symmetry; `library.prefilter_manifest`) decide which templates are tried at all; one candidate per
  surviving template.
- fit(candidate, region): the spike's fit + gate (`library_fitter.fit_library_template`); a declined gate is an
  infinite loss (the search skips it); an accepted fit is scored by the COMMON loss of the template drawn at the fit
  level (its finest LOD, trimmed to the supported part). The spike's own coverage numbers ride along in
  `params['report']` (pCov / fCov / explained share / stretch / start margin / gates).
- emit(params, level): the template's LOD ladder mapped onto the level (see `plan_level`):
    * the level's own triangle target for the term = template area / area of one uniform triangle at the level's
      resolution (the FS1 resolution rule);
    * target >= 4 x finest LOD: one or two Catmull-Clark steps of the finest LOD, re-projected onto the input when
      the input is known in this process (`remember_input`), else plain Catmull-Clark (stated in `dropped`);
    * else the largest template LOD whose triangles fit the target (pure quads, vertex lineage of the spike);
    * below the coarsest LOD: a STATED reduction of the coarsest LOD with `fymesher decimate --controls`: loops get
      cost multipliers by rank (eyes / mouth last, then joints, then nose / neck / waist, then brows / jaw:
      TOPOLOGY_BY_PURPOSE `JOINT_ORBITAL_CONCENTRIC_LOOPS`, `DEF_LOWPOLY_JOINT`); purpose `deforming` protects the
      top-rank loops' edges ("inf") at any budget; purpose `low_poly` protects nothing (the face becomes a few planes:
      `LP_INTERPRET_NOT_REPRESENT`); `general` = rank multipliers only.
  Guides: each closed feature loop is a guides.json loop (keep exact for rank >= 4 under `deforming`, soft
  otherwise, priority from the rank), open features (nose bridge, brows, jaw) are feature strokes.
- describe(params): 'template human_head (ICT-FaceKit, MIT) s=.. R=.. LOD1 ...'.
- complexity(params): 7 (similarity) + the template's parametric DOF (PCA modes / LBS joints x 3); the non-rigid
  displacement is not priced (it is bounded by the gate's stretch limit).

Purpose: `params['purpose']` (from `region.hints['purpose']` at fit time; 'general' when absent) or the `purpose`
argument of `emit` (until the router passes one: lane RT6 `--purpose`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from terms import Candidate, Emission, Fit, Level, Region, TermFamily, register

REPO = Path(__file__).resolve().parents[3]
TEMPLATES_ROOT = REPO / "templates"
# the animation templates tried by default (the two procedural primitives of the library are left to the analytic
# families of terms/primitives.py)
TEMPLATE_IDS = ("human_head", "human_body", "hand", "foot", "stylized_head", "animal_head", "quadruped_body")
PURPOSES = ("general", "deforming", "low_poly")
DEFAULT_PURPOSE = "general"    # used when the region carries no `purpose` hint (the router has no --purpose yet)
CC_MAX_STEPS = 2
SEED = 42

# feature loops that are open curves (strokes), all others are closed loops
OPEN_FEATURES = ("nose_bridge", "nose_base", "brow_R", "brow_L", "jaw")
# rank: higher = kept longer by the reduction below the coarsest LOD (TOPOLOGY_BY_PURPOSE cards)
RANK_RULES = (
    (5, ("eye", "mouth")),                                                        # JOINT_ORBITAL_CONCENTRIC_LOOPS
    (4, ("elbow", "knee", "hock", "wrist", "ankle", "knuckle", "finger", "thumb", "muzzle", "ear_")),  # DEF_LOWPOLY_JOINT
    (3, ("nose", "neck", "shoulder")),                                            # DEF_NASOLABIAL_LOOP / limb roots
    (2, ("waist", "chest", "ball", "arch", "equator", "ring")),
    (1, ("brow", "jaw")),
)
RANK_COST = {5: 64.0, 4: 16.0, 3: 6.0, 2: 3.0, 1: 1.5}
DEFORMING_INF_RANK = 4        # under `deforming`, loops of rank >= this keep their edges at any budget
LOW_POLY_MIN_FRAC = 0.05      # `min` level: low_poly reduces the coarsest LOD to this share of its triangles
SUPPORT_H = 3.0               # a template vertex lies ON the input when within this many h (terms.explained_mask's tol)
FULL_SUPPORT = 0.97           # below this share of supported finest-LOD vertices the fit is partial (trimmed tightly)


def loop_rank(name: str) -> int:
    for r, keys in RANK_RULES:
        if any(k in name for k in keys):
            return r
    return 1


def _spike():
    from terms._spikes import load
    m = load("template", ("library", "library_fitter", "fitter"))
    return m["library"], m["library_fitter"]


def _fitter():
    from terms._spikes import load
    return load("template", ("fitter",))["fitter"]


# ---------------------------------------------------------------- array <-> JSON (params must be JSON-serialisable)

def pack(a: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(a)
    return {"dtype": str(a.dtype), "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def unpack(d: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()


# ---------------------------------------------------------------- caches (process-local; never part of the params)

_TPL_CACHE: dict[tuple[str, str], Any] = {}
_INPUT_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _templates_root(hints: dict[str, Any] | None = None) -> Path:
    if hints and hints.get("templates_root"):
        return Path(hints["templates_root"])
    return Path(os.environ.get("FYMESHER_TEMPLATES_ROOT", str(TEMPLATES_ROOT)))


def load_template(tid: str, root: Path | None = None):
    lib, _ = _spike()
    root = Path(root) if root is not None else _templates_root()
    key = (str(root), tid)
    if key not in _TPL_CACHE:
        mf = [m for m in lib.discover_manifests(root) if m.id == tid]
        if not mf:
            raise KeyError(f"template {tid!r} not in {root}")
        _TPL_CACHE[key] = lib.load_library_template(mf[0])
    return _TPL_CACHE[key]


def input_key(V: np.ndarray, F: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(V, np.float64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(F, np.int64)).tobytes())
    return h.hexdigest()[:24]


def remember_input(V: np.ndarray, F: np.ndarray) -> str:
    """Keep the input surface in this process so Catmull-Clark levels can be re-projected onto it."""
    k = input_key(V, F)
    _INPUT_CACHE[k] = (np.asarray(V, np.float64), np.asarray(F, np.int64))
    return k


# ---------------------------------------------------------------- quad mesh helpers

def quads_to_tris(Q: np.ndarray) -> np.ndarray:
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    return np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]) if len(Q) else np.zeros((0, 3), np.int64)


def compact(V: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop unused vertices; returns (V', Q', old->new map with -1 for dropped)."""
    used = np.unique(Q)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[Q], remap


def catmull_clark(V: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One Catmull-Clark step of a pure-quad mesh (boundary edges / vertices: the cubic B-spline boundary rules)."""
    V = np.asarray(V, np.float64)
    Q = np.asarray(Q, np.int64)
    nv, nf = len(V), len(Q)
    fp = V[Q].mean(1)
    e = np.stack([Q, np.roll(Q, -1, axis=1)], axis=2).reshape(-1, 2)          # (4 nf, 2), face order
    ek = np.sort(e, axis=1)
    uniq, inv, cnt = np.unique(ek, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    ne = len(uniq)
    face_of = np.repeat(np.arange(nf), 4)
    fsum = np.zeros((ne, 3))
    np.add.at(fsum, inv, fp[face_of])
    mid = 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])
    bnd_e = cnt == 1
    ep = np.where(bnd_e[:, None], mid, (V[uniq[:, 0]] + V[uniq[:, 1]] + fsum) / (2.0 + cnt[:, None]))
    # vertex points
    val = np.zeros(nv)
    np.add.at(val, uniq.reshape(-1), 1.0)
    Fv = np.zeros((nv, 3))
    nfv = np.zeros(nv)
    np.add.at(Fv, Q.reshape(-1), np.repeat(fp, 4, axis=0))
    np.add.at(nfv, Q.reshape(-1), 1.0)
    Rv = np.zeros((nv, 3))
    np.add.at(Rv, uniq[:, 0], mid)
    np.add.at(Rv, uniq[:, 1], mid)
    n = np.maximum(val, 1)
    Vn = (Fv / np.maximum(nfv, 1)[:, None] + 2.0 * Rv / n[:, None] + (n[:, None] - 3.0) * V) / n[:, None]
    bv = np.zeros(nv, bool)
    bv[uniq[bnd_e].reshape(-1)] = True
    if bv.any():
        bs = np.zeros((nv, 3))
        np.add.at(bs, uniq[bnd_e][:, 0], V[uniq[bnd_e][:, 1]])
        np.add.at(bs, uniq[bnd_e][:, 1], V[uniq[bnd_e][:, 0]])
        Vn[bv] = 0.75 * V[bv] + 0.125 * bs[bv]
    Vout = np.vstack([Vn, ep, fp])
    E = inv.reshape(nf, 4) + nv                          # edge (i, i+1) of each face
    C = np.arange(nf) + nv + ne
    Qo = []
    for i in range(4):
        Qo.append(np.column_stack([Q[:, i], E[:, i], C, E[:, (i - 1) % 4]]))
    return Vout, np.vstack(Qo)


def project_onto(P: np.ndarray, V: np.ndarray, F: np.ndarray, max_dist: float) -> np.ndarray:
    """Closest points of P on the triangles (V, F); points farther than max_dist stay where they are."""
    import terms as T
    from scipy.spatial import cKDTree
    Vs, Fs = T.subdivide_long(V, F, max(max_dist, 1e-12))
    tree = cKDTree(Vs[Fs].mean(1))
    k = int(min(8, len(Fs)))
    _, J = tree.query(P, k=k)
    J = J.reshape(len(P), k)
    best = np.full(len(P), np.inf)
    out = P.copy()
    for col in range(k):
        T3 = Vs[Fs[J[:, col]]]
        c = T._closest_on_tri(P, T3[:, 0], T3[:, 1], T3[:, 2])
        d = np.linalg.norm(c - P, axis=1)
        m = d < best
        best[m] = d[m]
        out[m] = c[m]
    keep = best <= max_dist
    return np.where(keep[:, None], out, P)


# ---------------------------------------------------------------- feature loops

def _order_ring(P: np.ndarray) -> np.ndarray:
    """Order points around their centroid in their best-fit plane (closed loops given as vertex sets)."""
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    a = np.arctan2((P - c) @ Vt[1], (P - c) @ Vt[0])
    return np.argsort(a, kind="stable")


def feature_loops(tid: str, lod: int, V: np.ndarray, keep_v: np.ndarray | None = None,
                  root: Path | None = None) -> list[dict[str, Any]]:
    """The template's named feature loops at LOD `lod` with fitted positions V (one dict per feature: name, closed,
    rank, vertex ids (in the LOD's numbering), ordered points, centre, radius, normal). Features with fewer than 3
    supported vertices are dropped."""
    tpl = load_template(tid, root)
    out = []
    for name, ids in sorted(tpl.lods[lod]["loops"].items()):
        ids = np.asarray(ids, np.int64)
        if keep_v is not None:
            ids = ids[keep_v[ids]]
        if len(ids) < 3:
            continue
        P = V[ids]
        closed = name not in OPEN_FEATURES
        if closed:
            o = _order_ring(P)
            ids, P = ids[o], P[o]
        c = P.mean(0)
        _, s, Vt = np.linalg.svd(P - c, full_matrices=False)
        out.append({"name": name, "closed": closed, "rank": loop_rank(name), "ids": ids.tolist(), "points": P,
                    "centre": c, "radius": float(np.linalg.norm(P - c, axis=1).mean()), "normal": Vt[2]})
    return out


def edge_ring(V: np.ndarray, Q: np.ndarray, ids: list[int], closed: bool) -> list[int]:
    """The feature as an edge path of the quad mesh: shortest edge paths (Dijkstra, edge length) between consecutive
    feature vertices (and last -> first when closed); repeated vertices are cut out (the path stays simple)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    if len(ids) < 2:
        return list(ids)
    e = np.unique(np.sort(np.stack([Q, np.roll(Q, -1, axis=1)], axis=2).reshape(-1, 2), axis=1), axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1) + 1e-12
    n = len(V)
    G = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    src = list(ids) + ([ids[0]] if closed else [])
    D, P = dijkstra(G, directed=False, indices=np.asarray(ids, np.int64), return_predecessors=True)
    path: list[int] = [int(src[0])]
    for k in range(len(src) - 1):
        a, b = int(src[k]), int(src[k + 1])
        row = k % len(ids)
        if not np.isfinite(D[row, b]):
            return []
        seg = []
        x = b
        for _ in range(n):
            if x == a:
                break
            seg.append(x)
            x = int(P[row, x])
        path += seg[::-1]
    if closed and len(path) > 1 and path[-1] == path[0]:
        path = path[:-1]
    out: list[int] = []
    pos: dict[int, int] = {}
    for v in path:
        if v in pos:                       # a repeat: cut the excursion between the two visits
            cut = pos[v]
            for u in out[cut + 1:]:
                pos.pop(u, None)
            out = out[:cut + 1]
            continue
        pos[v] = len(out)
        out.append(v)
    return out


def ring_kept(V_out: np.ndarray, F_out: np.ndarray, ring_pts: np.ndarray, closed: bool = True) -> bool:
    """A protected ring survived a reduction: every ring vertex is still an output vertex (same position up to the
    OBJ round trip: 1e-7 x bbox diagonal) and consecutive ring vertices are joined by an output edge."""
    from scipy.spatial import cKDTree
    ring_pts = np.asarray(ring_pts, float).reshape(-1, 3)
    if len(ring_pts) < 3 or len(F_out) == 0:
        return False
    V_out = np.asarray(V_out, float)
    tol = 1e-7 * float(np.linalg.norm(V_out.max(0) - V_out.min(0)) or 1.0)
    d, ids = cKDTree(V_out).query(ring_pts)
    if float(d.max()) > tol:
        return False
    ids = [int(i) for i in ids]
    E = _edges_of(np.asarray(F_out, np.int64))
    pairs = list(zip(ids, ids[1:] + ids[:1])) if closed else list(zip(ids, ids[1:]))
    return all((min(a, b), max(a, b)) in E for a, b in pairs)


# ---------------------------------------------------------------- CLI for the reduction below the coarsest LOD

def find_cli() -> Path | None:
    for c in (os.environ.get("FYMESHER_BIN"), shutil.which("fymesher"),
              str(REPO / "target" / "release" / "fymesher")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c)
    return None


def _edges_of(F: np.ndarray) -> set[tuple[int, int]]:
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return {(int(a), int(b)) for a, b in np.unique(e, axis=0)}


def reduction_controls(F: np.ndarray, loops: list[dict[str, Any]], purpose: str) -> dict[str, Any]:
    """`decimate --controls` document (docs/API.md, FYM-X2). Per feature: its edge ring (`ring`, consecutive vertices
    joined by mesh edges; without a ring: the mesh edges between its vertices) gets the rank's cost multiplier;
    `deforming`: rings of rank >= DEFORMING_INF_RANK become protected curves with curve_tol 0 (their vertices never
    move and are never removed: the loop survives any budget); `low_poly`: no controls at all."""
    doc: dict[str, Any] = {"version": 1, "edge_cost": []}
    if purpose == "low_poly":
        return doc
    edges = _edges_of(F)
    seen: dict[tuple[int, int], Any] = {}
    curves = []
    on_curve: set[int] = set()
    for lp in sorted(loops, key=lambda x: -x["rank"]):
        ring = [int(v) for v in lp.get("ring") or []]
        closed = bool(lp.get("closed", True))
        if ring:
            pairs = list(zip(ring, ring[1:] + ring[:1])) if closed else list(zip(ring, ring[1:]))
            pe = [(min(a, b), max(a, b)) for a, b in pairs]
        else:
            ids = set(lp["ids"])
            pe = [(a, b) for (a, b) in edges if a in ids and b in ids]
        if ring and not all(e in edges for e in pe):
            pe = [e for e in pe if e in edges]
            ring = []
        protect = purpose == "deforming" and lp["rank"] >= DEFORMING_INF_RANK
        if protect and ring and len(ring) >= 3 and not (set(ring) & on_curve):
            curves.append({"vertices": ring, "closed": closed, "corners": []})
            on_curve |= set(ring)
            continue
        mult: Any = "inf" if protect else RANK_COST[lp["rank"]]
        for e in pe:
            if seen.get(e) != "inf":
                seen[e] = mult
    doc["edge_cost"] = [[a, b, m] for (a, b), m in sorted(seen.items())]
    if curves:
        doc["protected_curves"] = curves
        doc["curve_tol"] = 0.0
    return doc


def reduce_with_cli(V: np.ndarray, F: np.ndarray, target: int, controls: dict[str, Any], cli: Path,
                    timeout_s: int = 300) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        ti, to, tc = Path(td) / "in.obj", Path(td) / "out.obj", Path(td) / "controls.json"
        with open(ti, "w") as f:
            f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V))
            f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))
        cmd = [str(cli), "decimate", str(ti), "-o", str(to), "--target-faces", str(int(max(4, target)))]
        if controls.get("edge_cost") or controls.get("protected_curves") or controls.get("locked_vertices"):
            tc.write_text(json.dumps(controls))
            cmd += ["--controls", str(tc)]
        from fym_io import _run_fymesher
        rc, out_txt, err_txt = _run_fymesher(Path(cli), cmd[1:], timeout_s)
        if rc != 0:
            raise RuntimeError(f"fymesher decimate exit {rc}: {err_txt.strip()[:200]}")
        try:
            rep = json.loads(out_txt)
        except json.JSONDecodeError:
            rep = {}
        Vo, Fo = [], []
        for line in to.read_text().splitlines():
            if line.startswith("v "):
                Vo.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                Fo.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
        return np.asarray(Vo, float), np.asarray(Fo, np.int64), rep


# ---------------------------------------------------------------- level plan

def plan_level(params: dict[str, Any], level: Level, purpose: str) -> dict[str, Any]:
    """Which emission a level gets: {'kind': 'lod'|'cc'|'reduce', 'lod': k, 'steps': s, 'target': tris}."""
    tris = params["lod_tris"]                                      # trimmed triangles per LOD (coarse -> fine)
    fine = len(tris) - 1
    if level.name == "fit":
        return {"kind": "lod", "lod": fine, "target": tris[fine]}
    if level.budget is None:
        if purpose == "low_poly":
            return {"kind": "reduce", "lod": 0, "target": max(12, int(round(LOW_POLY_MIN_FRAC * tris[0])))}
        if purpose == "deforming":
            # the smallest mesh that still holds the top-rank loops: reduce to the low_poly floor with them protected
            return {"kind": "reduce", "lod": 0, "target": max(12, int(round(LOW_POLY_MIN_FRAC * tris[0])))}
        return {"kind": "lod", "lod": 0, "target": tris[0]}
    area = float(params["area"])
    res = max(float(level.resolution), 1e-12)
    target = int(math.ceil(area / (math.sqrt(3.0) / 4.0 * res * res)))
    if level.budget is not None:
        target = min(target, int(level.budget))
    if target >= 4 * tris[fine]:
        s = 1
        while s < CC_MAX_STEPS and target >= tris[fine] * 4 ** (s + 1):
            s += 1
        return {"kind": "cc", "lod": fine, "steps": s, "target": target}
    fit_lods = [k for k in range(len(tris)) if tris[k] <= target]
    if fit_lods:
        return {"kind": "lod", "lod": max(fit_lods), "target": target}
    return {"kind": "reduce", "lod": 0, "target": max(12, target)}


# ---------------------------------------------------------------- the family

class TemplateTerm(TermFamily):
    name = "template"

    # -- propose
    def propose(self, region: Region) -> list[Candidate]:
        lib, _ = _spike()
        ids = tuple(region.hints.get("template_ids") or TEMPLATE_IDS)
        root = _templates_root(region.hints)
        if len(region.F) < 200:
            return []
        if "tpl_desc" not in region._cache:
            try:
                region._cache["tpl_desc"] = lib.compute_mesh_descriptor(region.V, region.F, seed=SEED)
            except Exception as e:  # degenerate region: no template applies
                region._cache["tpl_desc"] = {"error": str(e)}
        desc = region._cache["tpl_desc"]
        if "error" in desc:
            return []
        out = []
        prefilter: dict[str, Any] = {}
        for mf in lib.discover_manifests(root):
            if mf.id not in ids:
                continue
            ok, why = lib.prefilter_manifest(mf, desc)
            prefilter[mf.id] = "pass" if ok else why
            if ok:
                out.append(Candidate(self.name, {"template": mf.id, "templates_root": str(root)}))
        region._cache["tpl_prefilter"] = prefilter
        return out

    # -- fit
    def fit(self, cand: Candidate, region: Region) -> Fit:
        _, lf = _spike()
        tid = cand.params["template"]
        root = Path(cand.params.get("templates_root") or _templates_root(region.hints))
        tpl = load_template(tid, root)
        res = lf.fit_library_template(tpl, region.V, region.F, seed=SEED, trim_partial=True)
        report = {"accepted": bool(res["accepted"]), "decline_reasons": list(res.get("decline_reasons", [])),
                  "metrics": {k: v for k, v in res["metrics"].items() if isinstance(v, (int, float, str, bool))},
                  "gates": [{k: g[k] for k in g if k in ("name", "value", "op", "threshold", "passed")}
                            for g in res.get("gate_evidence", [])],
                  "seconds": res.get("timings_s", {}).get("total")}
        if not res["accepted"]:
            return Fit(self.name, {"template": tid, "declined": True, "report": report}, float("inf"), {})
        lods = res["lods_fitted"]
        V_hi = np.asarray(lods[-1]["V_full"], np.float64)
        masks = [_kept_quads(lv) for lv in lods]
        # partial support (a face on a bust, a mask, a head with hair): keep only the template quads that lie ON the
        # input (every vertex within SUPPORT_H x h), largest edge-connected piece; coarser LODs follow through the
        # vertex lineage (a coarse vertex is supported when its finest-LOD representative is)
        d_hi = region.dist_to(V_hi, max(2.0 * region.h, region.diag / 64.0)) / max(region.h, 1e-12)
        sup_hi = d_hi <= SUPPORT_H
        Q_hi = np.asarray(lods[-1]["Q_full"], np.int64)
        support_share = float(sup_hi[np.unique(Q_hi[masks[-1]])].mean())
        partial = support_share < FULL_SUPPORT
        if partial:
            for k, lv in enumerate(lods):
                Qk = np.asarray(lv["Q_full"], np.int64)
                sup_k = sup_hi if k == len(lods) - 1 else sup_hi[np.asarray(tpl.lods[k]["rep_fine"], np.int64)]
                masks[k] = _largest_quad_component(Qk, masks[k] & sup_k[Qk].all(1))
        keep_q = [pack(np.packbits(km)) for km in masks]
        lod_tris = [int(2 * km.sum()) for km in masks]
        if min(lod_tris) == 0:
            return Fit(self.name, {"template": tid, "declined": True, "report": {
                **report, "decline_reasons": ["no template quad lies on the input (partial support trim)"]}},
                float("inf"), {})
        report["support_share"] = round(support_share, 4)
        report["partial"] = bool(partial)
        Qf = Q_hi[masks[-1]]
        c = np.cross(V_hi[Qf[:, 1]] - V_hi[Qf[:, 0]], V_hi[Qf[:, 2]] - V_hi[Qf[:, 0]])
        c2 = np.cross(V_hi[Qf[:, 2]] - V_hi[Qf[:, 0]], V_hi[Qf[:, 3]] - V_hi[Qf[:, 0]])
        area = float(0.5 * (np.linalg.norm(c, axis=1) + np.linalg.norm(c2, axis=1)).sum())
        mf = tpl.manifest
        params = {"template": tid, "templates_root": str(root), "source": mf.source, "licence": mf.licence,
                  "mirrored": bool(res["metrics"].get("mirrored", False)), "V_hi": pack(V_hi), "keep_q": keep_q,
                  "lod_tris": lod_tris, "area": area, "dof": _dof(tpl), "flip": False,
                  "input": remember_input(region.V, region.F), "h": float(region.h),
                  "purpose": region.hints.get("purpose", DEFAULT_PURPOSE), "report": report}
        ft = self.scored(params, region)
        if ft.parts.get("nrm", 0.0) > 1.0:        # emitted inside out (a mirrored chiral fit): flip the winding
            params["flip"] = True
            ft = self.scored(params, region)
        return ft

    # -- emit
    def emit(self, params: dict[str, Any], level: Level, purpose: str | None = None,
             force_lod: int | None = None) -> Emission:
        """`force_lod`: emit that template LOD as is, whatever the level (used by the partial-coverage join, which
        stitches the coarsest LOD and then reduces the joined mesh as a whole)."""
        purpose = purpose or params.get("purpose") or "general"
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}: {purpose!r}")
        tid = params["template"]
        root = Path(params["templates_root"])
        tpl = load_template(tid, root)
        _project_hi_to_coarse_lod = _fitter()._project_hi_to_coarse_lod
        V_hi = unpack(params["V_hi"])
        plan = plan_level(params, level, purpose)
        if force_lod is not None:
            plan = {"kind": "lod", "lod": int(force_lod), "target": params["lod_tris"][int(force_lod)], "forced": True}
        k = plan["lod"]
        lod = tpl.lods[k]
        V_k = V_hi if k == len(tpl.lods) - 1 else _project_hi_to_coarse_lod(V_hi, lod)
        Q_full = np.asarray(lod["Q"], np.int64)
        if params.get("mirrored"):
            Q_full = Q_full[:, ::-1].copy()
        km = np.unpackbits(unpack(params["keep_q"][k]))[: len(Q_full)].astype(bool)
        Q = Q_full[km]
        keep_v = np.zeros(len(V_k), bool)
        keep_v[np.unique(Q)] = True
        loops = feature_loops(tid, k, V_k, keep_v, root)
        dropped: list[str] = []
        Vq, Qq, remap = compact(V_k, Q)
        for lp in loops:
            lp["ids"] = [int(remap[i]) for i in lp["ids"]]
            lp["ring"] = edge_ring(Vq, Qq, lp["ids"], lp["closed"])
            lp["ring_points"] = Vq[lp["ring"]] if lp["ring"] else np.zeros((0, 3))
        info = {"plan": plan, "purpose": purpose}
        if plan["kind"] == "cc":
            for _ in range(plan["steps"]):
                Vq, Qq = catmull_clark(Vq, Qq)          # coarse vertex ids are kept: loops' ids stay valid
            inp = _INPUT_CACHE.get(params.get("input", ""))
            if inp is not None:
                Vq = project_onto(Vq, inp[0], inp[1], 4.0 * float(params.get("h", 0.0)) or np.inf)
                info["cc"] = f"{plan['steps']} Catmull-Clark step(s), re-projected onto the input"
            else:
                info["cc"] = f"{plan['steps']} Catmull-Clark step(s), NOT re-projected (input not in this process)"
                dropped.append("cc not re-projected (input not in this process)")
            for lp in loops:
                lp["points"] = Vq[lp["ids"]]
                lp["ring_points"] = Vq[lp["ring"]] if lp["ring"] else np.zeros((0, 3))
        if plan["kind"] == "reduce":
            F3 = quads_to_tris(Qq)
            cli = find_cli()
            if cli is None:
                dropped.append(f"no fymesher CLI: coarsest LOD emitted ({len(F3)} tris > target {plan['target']})")
                V, F = Vq, F3
                Qout = Qq
            else:
                ctl = reduction_controls(F3, loops, purpose)
                V, F, rep = reduce_with_cli(Vq, F3, plan["target"], ctl, cli)
                Qout = np.zeros((0, 4), np.int64)
                info["reduce"] = {"target": plan["target"], "controls_edges": len(ctl["edge_cost"]),
                                  "inf_edges": sum(1 for e in ctl["edge_cost"] if e[2] == "inf"),
                                  "protected_rings": [c["vertices"] for c in ctl.get("protected_curves", [])].__len__(),
                                  "rings_kept": {lp["name"]: ring_kept(V, F, lp["ring_points"], lp["closed"])
                                                 for lp in loops if lp["closed"] and len(lp["ring"]) >= 3},
                                  "faces_out": int(len(F)), "cli_report": {k2: rep.get(k2) for k2 in
                                                                          ("faces_out", "inf_edges_in", "inf_edges_out")
                                                                          if k2 in rep}}
                if purpose == "low_poly":
                    dropped.append("feature loops (low_poly: the face is interpreted as planes, loops fall into texture)")
                # loop points: nearest output vertices of the protected loops (for the guides); positions only
                from scipy.spatial import cKDTree
                tr = cKDTree(V)
                for lp in loops:
                    _, j = tr.query(lp["points"])
                    lp["points"] = V[np.unique(j)] if len(np.unique(j)) >= 3 else lp["points"]
        else:
            V, F, Qout = Vq, quads_to_tris(Qq), Qq
        if params.get("flip"):
            F = F[:, ::-1].copy()
            Qout = Qout[:, ::-1].copy()
        strokes, gl = _guides(loops, purpose, plan)
        em = Emission(np.asarray(V, float), np.asarray(F, np.int64), strokes, gl, dropped)
        em.quads = np.asarray(Qout, np.int64)            # the pure-quad face list (empty for a reduction)
        em.features = [{k2: (v.tolist() if isinstance(v, np.ndarray) else v) for k2, v in lp.items()} for lp in loops]
        em.info = info
        return em

    def describe(self, params: dict[str, Any]) -> str:
        if params.get("declined"):
            return f"template {params['template']}: declined by the gate"
        V = unpack(params["V_hi"])
        lo, hi = V.min(0), V.max(0)
        m = params.get("report", {}).get("metrics", {})
        return (f"template {params['template']} ({params.get('source', '')}, {params.get('licence', '')}): "
                f"scale {m.get('scale_tpl', 0):.4g}, extent ({', '.join(f'{x:.3g}' for x in hi - lo)}), "
                f"{params['dof']} shape/pose DOF + non-rigid ICP, LOD tris {params['lod_tris']}, "
                f"explained {m.get('input_explained_share', 0):.2f}{', mirrored' if params.get('mirrored') else ''}")

    def complexity(self, params: dict[str, Any]) -> int:
        return 7 + int(params.get("dof", 0))


def _dof(tpl) -> int:
    if tpl.shape_basis is not None:
        return int(tpl.shape_basis.shape[0]) if tpl.shape_basis.ndim >= 2 else 0
    if tpl.joint_names:
        return 3 * len(tpl.joint_names)
    return 3          # anisotropic scale


def _kept_quads(lv: dict[str, Any]) -> np.ndarray:
    """Mask over the LOD's full quad list of the quads the spike kept after trimming unsupported template parts."""
    Qf = np.asarray(lv["Q_full"], np.int64)
    if not lv.get("was_trimmed"):
        return np.ones(len(Qf), bool)
    Vf = np.asarray(lv["V_full"], np.float64)
    Ve = np.asarray(lv["V"], np.float64)
    Qe = np.asarray(lv["Q"], np.int64)
    pos = {Vf[i].tobytes(): i for i in range(len(Vf))}
    back = np.array([pos[Ve[i].tobytes()] for i in range(len(Ve))], np.int64)
    kept = {tuple(sorted(q)) for q in back[Qe].tolist()}
    return np.array([tuple(sorted(q)) in kept for q in Qf.tolist()], bool)


def _largest_quad_component(Q: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Mask of the largest edge-connected component among the kept quads (ties: the lowest first quad index)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return keep.copy()
    Qk = Q[idx]
    e = np.sort(np.stack([Qk, np.roll(Qk, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    fid = np.repeat(np.arange(len(idx)), 4)
    _, inv = np.unique(e, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    A = coo_matrix((np.ones(len(fid)), (fid, inv)), shape=(len(idx), int(inv.max()) + 1)).tocsr()
    n, lab = connected_components(A @ A.T, directed=False)
    big = int(np.argmax(np.bincount(lab)))
    out = np.zeros_like(keep)
    out[idx[lab == big]] = True
    return out


def _guides(loops: list[dict[str, Any]], purpose: str, plan: dict[str, Any]) -> tuple[list, list]:
    strokes, gl = [], []
    for lp in loops:
        pts = [[float(x) for x in p] for p in np.asarray(lp["points"])]
        if len(pts) < 3:
            continue
        if lp["closed"]:
            exact = purpose == "deforming" and lp["rank"] >= DEFORMING_INF_RANK
            if purpose == "low_poly" and plan["kind"] == "reduce":
                continue
            gl.append({"id": f"tpl_{lp['name']}", "points": pts, "keep": "exact" if exact else "soft",
                       "extra_loops": 1 if (exact and plan["kind"] != "reduce") else 0, "source": "auto",
                       "priority": 100 * lp["rank"]})
        else:
            strokes.append({"id": f"tpl_{lp['name']}", "points": pts, "kind": "feature", "weight": 1.0,
                            "source": "auto"})
    return strokes, gl


register(TemplateTerm())
