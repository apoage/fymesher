"""FYM-FS1 term interface: contract tests (numpy + scipy only; no manifold3d, no CLI)."""
import math

import numpy as np
import pytest

import terms as T

FINE = T.Level("fine", None, 0.005)


def _mesh(family, params):
    em = T.families()[family].emit(params, FINE)
    return T.Region(em.V, em.F, h=0.01)


def test_registry_has_the_ported_families_and_the_example():
    fam = T.families()
    assert {"box", "cylinder", "cone", "sphere"} <= set(fam)
    for f in fam.values():
        for m in ("propose", "fit", "emit", "describe", "complexity"):
            assert callable(getattr(f, m))


def test_register_rejects_a_name_clash():
    class Other(T.TermFamily):
        name = "box"
    with pytest.raises(ValueError):
        T.register(Other())


@pytest.mark.parametrize("family,params,check", [
    ("box", {"c": [0.1, 0.2, 0.3], "R": np.eye(3).tolist(), "half": [0.5, 0.3, 0.2], "bevel": 0.0},
     lambda p: np.allclose(sorted(p["half"]), [0.2, 0.3, 0.5], atol=2e-3)),
    ("cylinder", {"c": [0, 0, 0], "axis": [0, 0, 1.0], "h0": -0.5, "h1": 0.7, "r0": 0.3, "r1": 0.3},
     lambda p: abs(p["r0"] - 0.3) < 0.01 and abs(p["h1"] - p["h0"] - 1.2) < 0.01),
    ("cone", {"c": [0, 0, 0], "axis": [0, 1.0, 0], "h0": 0, "h1": 1, "r0": 0.4, "r1": 0.1},
     lambda p: abs(max(p["r0"], p["r1"]) - 0.4) < 0.01 and abs(min(p["r0"], p["r1"]) - 0.1) < 0.01),
    ("sphere", {"c": [0, 0, 0], "r": 0.5}, lambda p: abs(p["r"] - 0.5) < 0.01),
])
def test_search_recovers_each_family_from_its_own_surface(family, params, check):
    prog = T.search(_mesh(family, params))
    assert prog.accepted
    assert [t.family for t in prog.terms] == [family]
    assert check(prog.terms[0].params)


def test_bevelled_box_is_a_box_with_bevel_r_and_the_bevel_drops_below_the_level_resolution():
    reg = _mesh("box", {"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [0.5, 0.5, 0.5], "bevel": 0.08})
    prog = T.search(reg)
    assert prog.accepted and [t.family for t in prog.terms] == ["box"]
    r = prog.terms[0].params["bevel"]
    assert abs(r - 0.08) < 0.01
    coarse = T.emit_program(prog, T.Level.for_budget(100, reg.area, reg.diag))
    fine = T.emit_program(prog, T.Level.for_budget(20000, reg.area, reg.diag))
    assert len(coarse.F) == 12 and coarse.dropped           # plain box, the bevel falls into shading
    assert len(fine.F) > 12 and not fine.dropped            # bevel loops emitted
    assert "bevel" in T.families()["box"].describe(prog.terms[0].params)


def test_common_loss_is_zero_on_identity_and_grows_with_offset():
    reg = _mesh("sphere", {"c": [0, 0, 0], "r": 0.5})
    l0, p0 = T.common_loss(reg, reg.V, reg.F)
    l1, _ = T.common_loss(reg, reg.V * 1.1, reg.F)
    assert p0["dist_in"] < 1e-3 and p0["sil"] > 0.99 and l1 > l0 + 3.0


def test_levels_are_monotone_in_triangles_and_deterministic():
    reg = _mesh("cylinder", {"c": [0, 0, 0], "axis": [0, 0, 1.0], "h0": 0, "h1": 1, "r0": 0.3, "r1": 0.3})
    prog = T.search(reg)
    tris = [len(T.emit_program(prog, T.Level.for_budget(b, reg.area, reg.diag)).F) for b in (50, 500, 5000, 50000)]
    assert tris == sorted(tris) and tris[0] < tris[-1]
    a = T.emit_program(T.search(reg), T.Level.for_budget(500, reg.area, reg.diag))
    b = T.emit_program(prog, T.Level.for_budget(500, reg.area, reg.diag))
    assert np.array_equal(a.F, b.F) and np.array_equal(a.V, b.V)


def test_guides_are_guides_v1_shaped():
    reg = _mesh("cylinder", {"c": [0, 0, 0], "axis": [0, 0, 1.0], "h0": 0, "h1": 1, "r0": 0.3, "r1": 0.3})
    g = T.guides_doc(T.emit_program(T.search(reg), T.Level.for_budget(500, reg.area, reg.diag)), "cyl")
    assert g["version"] == 1 and len(g["loops"]) == 2
    assert all(lp["keep"] == "exact" and len(lp["points"]) >= 3 for lp in g["loops"])
    assert all(s["kind"] in ("flow", "feature", "seam") and len(s["points"]) >= 2 for s in g["strokes"])


def test_segments_for_chord():
    assert T.segments_for_chord(1.0, 2 * math.pi, 2.0, k_min=6) == 6
    n = T.segments_for_chord(1.0, 2 * math.pi, 0.001)
    assert 1 - math.cos(math.pi / n) <= 0.001


def test_r12_8_degenerate_bevel_box_does_not_raise_qhull_error():
    import terms_engine as TE
    box = T.families()["box"]
    for half, bev in (([0.0, 0.5, 0.5], 0.2), ([1e-13, 0.5, 0.5], 1e-13), ([0.1, 0.1, 0.1], 0.5),
                      ([1e-15, 1e-15, 0.5], 0.05)):
        em = box.emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": half, "bevel": bev},
                      T.Level("fine", None, 1e-15))
        assert len(em.F) >= 12
        if min(half) > 0:
            assert TE.boundary_edge_count(em.V, em.F) == 0


def test_r12_9_csg_program_coarsens_when_level_resolution_doubles(monkeypatch):
    import sys
    import types
    fake_emit = types.ModuleType("emit_mesh")
    fake_emit.emit_program = lambda terms, budget, **kw: (
        np.zeros((4, 3)),
        np.zeros((24 if budget == "min" else max(24, min(int(budget), 400)), 3), np.int64),
        {"tris": 24 if budget == "min" else max(24, min(int(budget), 400))},
    )
    monkeypatch.setitem(sys.modules, "emit_mesh", fake_emit)
    csg = T.families()["csg_program"]
    params = {"terms": [{"op": "add", "spec": {"type": "cyl", "c": [0.0, 0.0, 0.0], "axis": [0.0, 0.0, 1.0],
                                               "h0": -0.5, "h1": 0.5, "r": 0.3}}],
              "h": 0.02, "diag": 1.2, "area": 2.5}
    em_min = csg.emit(params, T.Level("min", None, 1.2))
    em_coarse = csg.emit(params, T.Level("1000", 1000, 0.4))   # budget=1000, but resolution coarsened to 0.4
    em_fine = csg.emit(params, T.Level("1000", 1000, 0.03))
    assert len(em_min.F) <= len(em_coarse.F) < len(em_fine.F)


def _pointed_cone_mesh(r0: float = 0.45, h: float = 1.20, n_ang: int = 80, n_z: int = 32):
    zs = np.linspace(-0.45 * h, 0.55 * h, n_z + 1)
    rs = r0 * (0.55 * h - zs) / h
    rs[-1] = 0.0
    prof = [(r0 * s, zs[0]) for s in np.linspace(0.0, 1.0, 8)[:-1]] + list(zip(rs, zs))
    phis = np.arange(n_ang) * (2.0 * math.pi / n_ang)
    cs, sn = np.cos(phis), np.sin(phis)
    vs, rings = [], []
    for r, z in prof:
        if r <= 1e-10:
            rings.append(("pole", len(vs)))
            vs.append((0.0, 0.0, float(z)))
        else:
            rings.append(("ring", len(vs)))
            for c, s in zip(cs, sn):
                vs.append((float(r * c), float(r * s), float(z)))
    fs = []
    for (k0, i0), (k1, i1) in zip(rings[:-1], rings[1:]):
        for j in range(n_ang):
            jn = (j + 1) % n_ang
            if k0 == "pole" and k1 == "ring":
                fs.append((i0, i1 + jn, i1 + j))
            elif k0 == "ring" and k1 == "pole":
                fs.append((i0 + j, i0 + jn, i1))
            else:
                fs.extend([(i0 + j, i0 + jn, i1 + jn), (i0 + j, i1 + jn, i1 + j)])
    return np.asarray(vs, float), np.asarray(fs, np.int64)


@pytest.mark.needs_template_cache
def test_fs1bv_pointed_cone_recovers_apex_height_under_noise():
    V, F = _pointed_cone_mesh(r0=0.45, h=1.20)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    Vn = V + np.random.default_rng(103).normal(0.0, 0.002 * diag, size=V.shape)
    for tag, V_in in (("clean", V), ("noisy", Vn)):
        prog = T.search(T.Region(V_in, F), expensive=False)
        assert prog.accepted and [t.family for t in prog.terms] == ["cone"], (tag, [t.family for t in prog.terms])
        p = prog.terms[0].params
        rmax, rmin = max(p["r0"], p["r1"]), min(p["r0"], p["r1"])
        height = abs(p["h1"] - p["h0"])
        assert abs(rmax - 0.45) / 0.45 <= 0.03, (tag, rmax)
        assert rmin / 0.45 <= 0.03, (tag, rmin)
        assert abs(height - 1.20) / 1.20 <= 0.03, (tag, height)


@pytest.mark.needs_template_cache
def test_fs1bv_m1_mdl_price_prevents_overfitting_and_false_negative_accept():
    # (1) Slightly noisy single box with a tiny localized dent (> 3h on ~3 % of faces): with PRICE = 0.05, adding a
    # second primitive (+0.40..0.50 h MDL cost for < 0.15 h loss drop) is rejected, keeping a 1-term ["box"] program;
    # with PRICE = 0.0, search greedily overfits extra spurious terms.
    em = T.families()["box"].emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [0.7, 0.5, 0.35], "bevel": 0.0},
                                  T.Level("fine", None, 0.03))
    V, F = T.subdivide_long(em.V, em.F, 0.06)
    mask = (V[:, 0] > 0.55) & (V[:, 1] > 0.35) & (np.abs(V[:, 2] - 0.35) < 1e-6)
    Vd = V.copy()
    Vd[mask, 2] += 0.055  # tiny corner bump (> 3h so round 2 proposes a 2nd term, but < MDL price)
    prog = T.search(T.Region(Vd, F, h=0.015), max_terms=3, expensive=False)
    assert prog.accepted and [t.family for t in prog.terms] == ["box"]


def test_fs1bv_m3_hard_budget_never_emits_over_budget(tmp_path):
    import terms_engine as TE
    em = T.families()["box"].emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [0.4, 0.3, 0.2], "bevel": 0.0},
                                  T.Level("min", None, 2.0))
    Vs, Fs, off = [], [], 0
    for i in range(6):
        Vs.append(em.V + np.array([2.0 * i, 0.0, 0.0]))
        Fs.append(em.F + off)
        off += len(em.V)
    V = np.vstack(Vs)
    F = np.vstack(Fs)
    an = TE.analyse(V, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    # 6 boxes need 6 * 12 = 72 triangles minimum; at budget=30 with no CLI cook available, hard budget MUST demote and
    # decline rather than returning status="ok" with 72 > 30 triangles.
    lv = TE.emit_level(an, 30, tmp_path, "30", None, 30, ("visible", "cull", "pay"))
    if lv["status"] == "ok":
        assert lv["tris"] <= 30 and lv["budget_reached"] and not lv["over_budget"]
    else:
        assert lv["status"] == "declined" and lv["obj"] is None


def test_fs1bv_m4_union_parts_uses_boolean_union_not_concatenation(monkeypatch):
    import sys
    import types
    import terms_engine as TE
    em1 = T.families()["box"].emit({"c": [0, 0, 0], "R": np.eye(3).tolist(), "half": [0.5, 0.5, 0.5], "bevel": 0.0},
                                   T.Level("min", None, 2.0))
    em2 = T.families()["box"].emit({"c": [0.3, 0, 0], "R": np.eye(3).tolist(), "half": [0.5, 0.5, 0.5], "bevel": 0.0},
                                   T.Level("min", None, 2.0))
    try:
        import manifold3d as _real_m3d  # noqa: F401
    except ImportError:
        # Provide a deterministic boolean-union stub in environments without optional manifold3d so union_parts's
        # manifold3d union branch is always exercised and never skipped.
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
                # Exact outer bounding box union of two axis-aligned overlapping boxes -> single 12-tri closed shell
                lo = np.minimum(self._v.min(0), other._v.min(0))
                hi = np.maximum(self._v.max(0), other._v.max(0))
                em_u = T.families()["box"].emit(
                    {"c": (0.5 * (lo + hi)).tolist(), "R": np.eye(3).tolist(),
                     "half": (0.5 * (hi - lo)).tolist(), "bevel": 0.0},
                    T.Level("min", None, 2.0),
                )
                return FakeManifold(FakeMesh(em_u.V, em_u.F))

            def to_mesh(self):
                return FakeMesh(self._v, self._f)

        fake_m3d.Mesh = FakeMesh
        fake_m3d.Manifold = FakeManifold
        monkeypatch.setitem(sys.modules, "manifold3d", fake_m3d)

    from fym_io import mesh_components
    Vu, Fu, how = TE.union_parts([(em1.V, em1.F), (em2.V, em2.F)])
    assert how == "exact union (manifold3d)", how
    assert mesh_components(Vu, Fu)[0] == 1 and TE.boundary_edge_count(Vu, Fu) == 0
