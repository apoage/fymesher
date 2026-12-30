"""FYM-FSv second-model validation tests: 5 named non-circular mutants + 5 red-first defect regressions.

Every input mesh in this module is built by pure-NumPy analytical constructors below (none of the term families'
`.emit()` methods are called to synthesize input shapes, avoiding R12 circularity). Runs in the repo `.venv` without
optional `manifold3d` and with `0 skipped` when `FYMESHER_BIN` is set.
"""
from __future__ import annotations

import importlib
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import terms as T
import terms_engine as TE
from fymesher_mcp import tools as _mcp_tools


def _find_bin() -> Path | None:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        p = Path(explicit)
        if not p.exists():
            pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit}")
        return p
    try:
        return Path(_mcp_tools._bin())
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------------------
# Pure-NumPy analytical mesh constructors (zero term-family `.emit()` calls)
# ---------------------------------------------------------------------------

def _np_uv_sphere(r: float = 0.5, center: tuple[float, float, float] = (0.0, 0.0, 0.0),
                  n_lat: int = 32, n_lon: int = 64) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(center, dtype=np.float64)
    vs = [[0.0, 0.0, r]]
    for i in range(1, n_lat):
        th = math.pi * i / n_lat
        st, ct = math.sin(th), math.cos(th)
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            vs.append([r * st * math.cos(ph), r * st * math.sin(ph), r * ct])
    vs.append([0.0, 0.0, -r])
    V = np.asarray(vs, dtype=np.float64) + c
    fs: list[list[int]] = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        fs.append([0, 1 + j, 1 + jn])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = r0 + n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            fs.append([r0 + j, r1 + j, r1 + jn])
            fs.append([r0 + j, r1 + jn, r0 + jn])
    last = 1 + (n_lat - 2) * n_lon
    south = len(V) - 1
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        fs.append([last + j, south, last + jn])
    return V, np.asarray(fs, dtype=np.int64)


def _np_box_grid(half: tuple[float, float, float] = (0.7, 0.5, 0.35),
                 center: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 subdiv: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented box tessellated on a regular `subdiv x subdiv` grid per face (exact welded)."""
    hx, hy, hz = half
    u = np.linspace(-1.0, 1.0, subdiv + 1)
    vs_all = []
    fs_all = []
    off = 0
    # 6 faces with right-handed (e1 x e2 = outward normal) parameterization
    faces_spec = [
        (np.array([hx, 0.0, 0.0]), np.array([0.0, hy, 0.0]), np.array([0.0, 0.0, hz])),
        (np.array([-hx, 0.0, 0.0]), np.array([0.0, 0.0, hz]), np.array([0.0, hy, 0.0])),
        (np.array([0.0, hy, 0.0]), np.array([0.0, 0.0, hz]), np.array([hx, 0.0, 0.0])),
        (np.array([0.0, -hy, 0.0]), np.array([hx, 0.0, 0.0]), np.array([0.0, 0.0, hz])),
        (np.array([0.0, 0.0, hz]), np.array([hx, 0.0, 0.0]), np.array([0.0, hy, 0.0])),
        (np.array([0.0, 0.0, -hz]), np.array([0.0, hy, 0.0]), np.array([hx, 0.0, 0.0])),
    ]
    for n_off, e1, e2 in faces_spec:
        uu, vv = np.meshgrid(u, u, indexing="ij")
        P = n_off[None, :] + uu.ravel()[:, None] * e1[None, :] + vv.ravel()[:, None] * e2[None, :]
        vs_all.append(P)
        m = subdiv + 1
        for i in range(subdiv):
            for j in range(subdiv):
                p00 = off + i * m + j
                p10 = off + (i + 1) * m + j
                p11 = off + (i + 1) * m + (j + 1)
                p01 = off + i * m + (j + 1)
                fs_all.append([p00, p10, p11])
                fs_all.append([p00, p11, p01])
        off += len(P)
    V_raw = np.vstack(vs_all) + np.asarray(center, dtype=np.float64)
    F_raw = np.asarray(fs_all, dtype=np.int64)
    keys = np.round(V_raw * 1e9).astype(np.int64)
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return V_raw[idx], inv[F_raw]


def _np_warped_blob(amp: float = 0.34, n_lat: int = 36, n_lon: int = 72) -> tuple[np.ndarray, np.ndarray]:
    V, F = _np_uv_sphere(r=1.0, n_lat=n_lat, n_lon=n_lon)
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    rad = 0.55 * (1.0 + amp * (np.sin(3.0 * x + 0.4) * np.cos(3.0 * y) + 0.7 * np.sin(4.0 * z - 0.3) * np.cos(2.0 * x)))
    return V * rad[:, None] * np.array([1.25, 0.9, 0.75]), F


def _np_open_planar_sheet(normal: tuple[float, float, float], nx: int = 20, ny: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Open rectangular planar sheet whose triangle normals all point strictly along `normal`."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)  # u x v = +n
    xs = np.linspace(-0.6, 0.6, nx + 1)
    ys = np.linspace(-0.4, 0.4, ny + 1)
    uu, vv = np.meshgrid(xs, ys, indexing="ij")
    V = np.array([0.1, -0.2, 0.15]) + uu.ravel()[:, None] * u[None, :] + vv.ravel()[:, None] * v[None, :]
    fs = []
    m = ny + 1
    for i in range(nx):
        for j in range(ny):
            p00 = i * m + j
            p10 = (i + 1) * m + j
            p11 = (i + 1) * m + (j + 1)
            p01 = i * m + (j + 1)
            fs.append([p00, p10, p11])
            fs.append([p00, p11, p01])
    return V, np.asarray(fs, dtype=np.int64)


def _np_bent_rounded_box(bend_rad: float = 1.05, subdiv: int = 44) -> tuple[np.ndarray, np.ndarray]:
    """Closed smooth crease-free bent rounded box (`sharp_share == 0`, high `flat_share`)."""
    half = np.array([0.34, 0.26, 0.82], dtype=np.float64)
    r = 0.12
    V0, F = _np_box_grid(half=tuple(half), subdiv=subdiv)
    inner = half - r
    q = np.clip(V0, -inner, inner)
    d = V0 - q
    dn = np.linalg.norm(d, axis=1, keepdims=True)
    Vl = q + np.where(dn > 1e-12, r * d / np.maximum(dn, 1e-12), 0.0)
    hz = float(half[2])
    k = bend_rad / (2.0 * hz)
    rho = 1.0 / k - Vl[:, 0]
    th = k * Vl[:, 2]
    Vb = np.column_stack([1.0 / k - rho * np.cos(th), Vl[:, 1], rho * np.sin(th)])
    return Vb, F


# ---------------------------------------------------------------------------
# Step 3: The 5 Named Mutant Tests (non-circular, independent pure-NumPy GT)
# ---------------------------------------------------------------------------

def test_fsv_mutant_loss_normal_sign_flipped():
    """Mutant 1: flipping normal orientation sign (or dropping signed normal penalty) in `common_loss`."""
    V, F_out = _np_uv_sphere(r=0.5, center=(0.05, -0.04, 0.08))
    F_in = F_out[:, [0, 2, 1]].copy()  # reversed winding (inside-out normals)
    reg_out = T.Region(V, F_out)
    loss_same, parts_same = T.common_loss(reg_out, V, F_out)
    loss_inv, parts_inv = T.common_loss(reg_out, V, F_in)
    assert parts_same["nrm"] < 0.05 and loss_same < 0.5
    assert parts_inv["nrm"] > 1.8 and loss_inv > T.ACCEPT_LOSS + 1.0
    # Full search on outward sphere must accept ["sphere"], whereas an inside-out closed surface must decline
    prog_out = T.search(reg_out, expensive=False)
    prog_in = T.search(T.Region(V, F_in), expensive=False)
    assert prog_out.accepted and [t.family for t in prog_out.terms] == ["sphere"]
    assert abs(prog_out.terms[0].params["r"] - 0.5) / 0.5 < 0.02
    assert not prog_in.accepted


@pytest.mark.needs_template_cache
def test_fsv_mutant_mdl_price_zero_overfits_extra_terms():
    """Mutant 2: setting description-length `PRICE = 0.0` causes greedy search to overfit extra spurious terms."""
    V, F = _np_uv_sphere(r=0.55, n_lat=36, n_lon=72)
    # Localized polar bump (> 3h so ~4 % of faces remain unexplained after round 1, but < MDL cost of a 2nd term)
    mask = V[:, 2] > 0.50
    Vd = V.copy()
    Vd[mask, 2] += 0.06
    prog = T.search(T.Region(Vd, F, h=0.015), max_terms=3, expensive=False)
    assert prog.accepted
    assert [t.family for t in prog.terms] == ["sphere"]


@pytest.mark.needs_template_cache
def test_fsv_mutant_accept_line_doubled_accepts_negative():
    """Mutant 3: doubling `ACCEPT_LOSS` (2.5 -> 5.0) falsely accepts an amorphous non-primitive negative blob."""
    V, F = _np_warped_blob(amp=0.34)
    prog = T.search(T.Region(V, F), expensive=False)
    assert 2.5 < prog.loss < 5.0
    assert not prog.accepted


def test_fsv_mutant_soft_budget_emits_over_budget(tmp_path: Path):
    """Mutant 4: making budget soft again emits status='ok' with > budget triangles instead of coarsening/declining."""
    Vs, Fs, off = [], [], 0
    for i in range(6):
        Vb, Fb = _np_box_grid(half=(0.4, 0.3, 0.2), center=(1.8 * i, 0.0, 0.0), subdiv=4)
        Vs.append(Vb)
        Fs.append(Fb + off)
        off += len(Vb)
    V = np.vstack(Vs)
    F = np.vstack(Fs)
    an = TE.analyse(V, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    # 6 disjoint boxes need >= 72 term triangles; at budget=30 with no residual cook CLI, emit_level MUST NOT write 72 tris
    lv = TE.emit_level(an, 30, tmp_path, "30", None, 30, ("visible", "cull", "pay"))
    if lv["status"] == "ok":
        assert lv["tris"] <= 30 and lv["budget_reached"] and not lv["over_budget"]
    else:
        assert lv["status"] == "declined" and lv["obj"] is None and not (tmp_path / "level_30.obj").exists()


@pytest.mark.needs_template_cache
def test_fsv_mutant_join_concatenation_opens_or_overlaps_closed_component(tmp_path: Path, monkeypatch):
    """Mutant 5 (R12-P1): replacing whole-component union join with partial cut + concatenation creates open rings / overlaps."""
    # Part A (R12-P1 open rings): ONE closed component = box with a large top dome bump (~12 % unexplained > 3 % limit).
    # Cutting out explained faces and concatenating the box solid next to the open bump leaves boundary_edges > 0!
    V, F = _np_box_grid(half=(0.8, 0.6, 0.3), subdiv=16)
    top_dome = (np.abs(V[:, 2] - 0.3) < 1e-6) & ((V[:, 0] ** 2 + V[:, 1] ** 2) < 0.52 ** 2)
    Vb = V.copy()
    r2 = Vb[top_dome, 0] ** 2 + Vb[top_dome, 1] ** 2
    Vb[top_dome, 2] += 0.32 * (1.0 - r2 / (0.52 ** 2))
    assert TE.boundary_edge_count(Vb, F) == 0

    monkeypatch.setattr(TE, "EXPENSIVE_MAX_REGIONS", 0)
    an = TE.analyse(Vb, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    reg_entry = next(r for r in an["regions"] if r.get("searched"))
    # Force an accepted 1-box program explaining the ~88 % box skin while leaving the ~12 % dome unexplained
    box_fit = T.families()["box"].scored(
        {"c": [0.0, 0.0, 0.0], "R": np.eye(3).tolist(), "half": [0.8, 0.6, 0.3], "bevel": 0.0},
        reg_entry["region"],
    )
    em_box = T.families()["box"].emit(box_fit.params, T.fit_level(reg_entry["region"]))
    expl = T.explained_mask(reg_entry["region"], em_box.V, em_box.F)
    assert 0.06 < float((~expl).mean()) < 0.40
    reg_entry["program"] = T.Program([box_fit], 1.2, expl, True)
    reg_entry["explained_faces"][:] = False
    reg_entry["explained_faces"][reg_entry["faces"][expl]] = True

    cli = _find_bin()
    lv = TE.emit_level(an, 400 if cli else 2000, tmp_path, "join", cli, 60, ("visible", "cull", "pay"))
    assert lv["status"] == "ok", lv
    assert lv["watertight"] == {"input_closed": True, "output_boundary_edges": 0}
    Vo, Fo = importlib.import_module("fym_io").load_any_mesh(tmp_path / lv["obj"], weld=True)
    assert TE.boundary_edge_count(Vo, Fo) == 0

    # Part B: two overlapping closed solids joined via `union_parts` must use boolean union (not raw 24-tri concatenation)
    V1, F1 = _np_box_grid(half=(0.5, 0.5, 0.5), center=(0.0, 0.0, 0.0), subdiv=1)
    V2, F2 = _np_box_grid(half=(0.5, 0.5, 0.5), center=(0.3, 0.0, 0.0), subdiv=1)
    try:
        import manifold3d as _m3d  # noqa: F401
    except ImportError:
        fake_m3d = types.ModuleType("manifold3d")
        fake_m3d.Error = types.SimpleNamespace(NoError=0)

        class FakeMesh:
            def __init__(self, vert_properties, tri_verts):
                self.vert_properties = np.asarray(vert_properties, np.float32)
                self.tri_verts = np.asarray(tri_verts, np.uint32)

        class FakeManifold:
            def __init__(self, mesh):
                self._v = mesh.vert_properties
                self._f = mesh.tri_verts

            def status(self):
                return 0

            def is_empty(self):
                return len(self._f) == 0

            def __add__(self, other):
                lo = np.minimum(self._v.min(0), other._v.min(0))
                hi = np.maximum(self._v.max(0), other._v.max(0))
                Vu, Fu = _np_box_grid(
                    half=tuple(0.5 * (hi - lo)),
                    center=tuple(0.5 * (lo + hi)),
                    subdiv=1,
                )
                return FakeManifold(FakeMesh(Vu, Fu))

            def to_mesh(self):
                return FakeMesh(self._v, self._f)

        fake_m3d.Mesh = FakeMesh
        fake_m3d.Manifold = FakeManifold
        monkeypatch.setitem(sys.modules, "manifold3d", fake_m3d)

    Vu, Fu, how = TE.union_parts([(V1, F1), (V2, F2)])
    assert how == "exact union (manifold3d)"
    assert TE.boundary_edge_count(Vu, Fu) == 0
    # Buried face centroids x=+0.5 of box1 and x=-0.2 of box2 must NOT survive inside the union interior
    cen_u = Vu[Fu].mean(1)
    buried = (np.abs(cen_u[:, 0] - 0.5) < 1e-4) | (np.abs(cen_u[:, 0] + 0.2) < 1e-4)
    assert not np.any(buried & (np.abs(cen_u[:, 1]) < 0.2) & (np.abs(cen_u[:, 2]) < 0.2))


# ---------------------------------------------------------------------------
# Step 6: Red-First Regression Tests for Defects D1 .. D5
# ---------------------------------------------------------------------------

def test_fsv_d1_planar_sheet_negative_normal_orientation():
    """D1 (`sweeps.py`): open planar sheet whose normal has negative dominant axis must not emit upside-down."""
    n_true = np.array([-0.30, -0.50, -0.81240384])
    n_true /= np.linalg.norm(n_true)
    V, F = _np_open_planar_sheet(tuple(n_true))
    reg = T.Region(V, F)
    prog = T.search(reg, expensive=False)
    assert prog.accepted, f"expected planar acceptance, got loss={prog.loss} terms={[t.family for t in prog.terms]}"
    assert [t.family for t in prog.terms] == ["planar"]
    em = T.emit_program(prog, T.Level("min", None, reg.diag))
    c = np.cross(em.V[em.F[:, 1]] - em.V[em.F[:, 0]], em.V[em.F[:, 2]] - em.V[em.F[:, 0]])
    n_em = c.sum(0) / np.linalg.norm(c.sum(0))
    assert float(n_em @ n_true) > 0.99


def test_fsv_d2_closed_circle_arc_profile_min_level_is_solid_prism():
    """D2 (`sweeps.py`): closed circular arc profile at `level=min` must emit >= 12-tri positive-volume prism, not 4-tri flap."""
    from terms.sweeps import ExtrusionTerm
    # 1 near-full-circle arc (358 deg) + closing line chord, as fitted on circular flanges (`flange6`)
    t0, t1 = 0.0, 2.0 * math.pi - 0.03
    r = 0.8
    a = [r * math.cos(t0), r * math.sin(t0)]
    b = [r * math.cos(t1), r * math.sin(t1)]
    pieces = [
        {"type": "arc", "c": [0.0, 0.0], "u": [1.0, 0.0], "v": [0.0, 1.0], "r": r, "t0": t0, "t1": t1, "a": a, "b": b},
        {"type": "line", "a": b, "b": a},
    ]
    params = {"u": [1.0, 0.0, 0.0], "v": [0.0, 1.0, 0.0], "w": [0.0, 0.0, 1.0], "z0": -0.1, "z1": 0.1, "profile": pieces}
    em = ExtrusionTerm().emit(params, T.Level("min", None, 2.0))
    assert len(em.F) >= 12
    assert TE.boundary_edge_count(em.V, em.F) == 0
    v0, v1, v2 = em.V[em.F[:, 0]], em.V[em.F[:, 1]], em.V[em.F[:, 2]]
    vol = abs(float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0)
    assert vol > 0.10, f"expected non-degenerate prism volume, got {vol} with {len(em.F)} tris"


def test_fsv_d3_clean_cad_s1_rejects_smooth_curved_strips_fast(tmp_path: Path, monkeypatch):
    """D3 (`structure_arm.py`): smooth crease-free bent solid (`sharp_share == 0`) must not spawn dozens of bogus planar loops."""
    try:
        import manifold3d as _m3d  # noqa: F401
    except ImportError:
        fake_m3d = types.ModuleType("manifold3d")
        fake_m3d.Manifold = object
        fake_m3d.Mesh = object
        monkeypatch.setitem(sys.modules, "manifold3d", fake_m3d)
    import program_search as PS
    import structure_arm as SA

    V, F = _np_bent_rounded_box(bend_rad=1.05)
    mp = tmp_path / "bent.obj"
    TE._save_obj(mp, V, F)
    st = SA._mesh_stats(V, F)
    assert st["sharp_share"] == 0.0 and st["flat_share"] > 0.40
    res = SA._clean_cad_s1_result(V, F, mp, st["diag"])
    hyps = PS.generate(res, np.array([V.min(0), V.max(0)]), res["h"], curve_profiles=False)
    # Unmodified main spawns 32 bogus curved-strip loops and 428 extrusion hypotheses (>300s hang);
    # normal-aligned plane + 3D loop planarity filter keeps <= 8 flat facets and <= 20 hypotheses (<2s).
    assert len(res["planar_loops"]) <= 8, f"got {len(res['planar_loops'])} loops, {len(hyps)} hyps"
    assert len(hyps) <= 20, f"got {len(hyps)} hyps"


def test_fsv_d4_csg_program_does_not_undercut_single_primitive_or_extrusion_mdl():
    """D4 (`csg_program.py`): 1-term additive duplicate primitives are not proposed, and CSG extrusion counts profile complexity."""
    csg = T.families()["csg_program"]
    V, F = _np_box_grid(half=(0.5, 0.4, 0.3), subdiv=4)
    # 1) A 1-term additive csg_program of an existing first-class family ('cyl', 'box', 'extrusion') must not steal single terms
    single_cyl = [{"op": "add", "spec": {"type": "cyl", "c": [0, 0, 0], "axis": [0, 0, 1], "h0": -0.5, "h1": 0.5, "r": 0.3}}]
    reg_single = T.Region(V, F, hints={"csg_programs": [single_cyl]})
    assert csg.propose(reg_single) == []

    # 2) A multi-term boolean CSG program IS proposed, and an L-extrusion inside it pays for its 6-segment profile (>= 17 params)
    l_poly = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.35], [0.35, 0.35], [0.35, 1.0], [0.0, 1.0]]
    pts = []
    for i in range(len(l_poly)):
        a, b = np.array(l_poly[i]), np.array(l_poly[(i + 1) % len(l_poly)])
        for s in np.linspace(0.0, 1.0, 25, endpoint=False):
            pts.append((a + s * (b - a)).tolist())
    multi_prog = [
        {"op": "add", "spec": {"type": "extrusion", "origin": [0, 0, 0], "u": [1, 0, 0], "v": [0, 1, 0],
                               "w": [0, 0, 1], "poly": pts, "depth": 0.6}},
        {"op": "sub", "spec": {"type": "cyl", "c": [0.2, 0.2, 0.3], "axis": [0, 0, 1], "h0": -0.5, "h1": 0.5, "r": 0.1}},
    ]
    reg_multi = T.Region(V, F, h=0.02, hints={"csg_programs": [multi_prog]})
    cands = csg.propose(reg_multi)
    assert len(cands) == 1
    assert csg.complexity(cands[0].params) >= (5 + 12) + 8


def test_fsv_d5_fs3_core_empty_candidate_mesh_does_not_divide_by_zero():
    """D5 (`_fs3_core.py`): empty candidate mesh `len(F) == 0` must return inf loss, not `ZeroDivisionError: 400000 // nf`."""
    from terms import _fs3_core as core
    from terms.fs3_families import _fs3_region

    V, F = _np_uv_sphere(r=0.5, n_lat=16, n_lon=32)
    freg = _fs3_region(T.Region(V, F))
    V_empty = np.zeros((0, 3), dtype=np.float64)
    F_empty = np.zeros((0, 3), dtype=np.int64)
    d, fid = core.point_mesh_distance(freg["P"][:32], V_empty, F_empty, return_face=True)
    assert len(d) == 32 and np.all(np.isinf(d)) and len(fid) == 32
    out = core.common_loss(freg, V_empty, F_empty, n=128)
    assert math.isinf(out["loss"])
