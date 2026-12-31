"""FYM-FS1 run.py (terms engine) + the measured-loss fixes on the smallest synthetics.

Needs the fymesher CLI for the end-to-end tests (same lookup rule as scripts/router/test_route.py: FYMESHER_BIN set but
missing = fail; truly absent = skip). The fix tests (cull / visible share / pay) feed visibility directly: no CLI."""
import functools
import importlib.util
import json
import os
import signal
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import terms as T
import terms_engine as TE

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "run.py"
from fymesher_mcp import tools as _mcp_tools  # noqa: E402  (pytest.ini pythonpath: mcp)


def _find_bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit:
        return explicit
    try:
        return _mcp_tools._bin()
    except FileNotFoundError:
        return ""


BIN = _find_bin()


def needs_cli(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        if os.environ.get("FYMESHER_BIN") and not Path(BIN).exists():
            pytest.fail(f"FYMESHER_BIN is set but does not exist: {BIN}")
        if not BIN:
            pytest.skip("fymesher CLI truly absent")
        return fn(*a, **kw)
    return wrapper


def _box(c, half, bevel=0.0, res=0.01):
    em = T.families()["box"].emit({"c": list(c), "R": np.eye(3).tolist(), "half": list(half), "bevel": bevel},
                                  T.Level("x", None, res))
    return em.V, em.F


def _write(path, parts):
    Vs, Fs, off = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    TE._save_obj(path, np.vstack(Vs), np.vstack(Fs))
    return path


def _run(*args, timeout=600):
    p = subprocess.run([sys.executable, str(RUN), *map(str, args)], capture_output=True, text=True, timeout=timeout,
                       stdin=subprocess.DEVNULL)
    return p.returncode, p.stdout, p.stderr


# ---------------------------------------------------------------- bad input: exit 2
@pytest.mark.parametrize("extra", [
    ["--budget", "0"], ["--levels", "0,100"], ["--levels", "100", "--budget", "100"], ["--levels", "x"],
    ["--budget", "100", "--engine", "spike", "--levels", "100"], ["--budget", "100", "--copy-to", "a.ply"],
])
def test_bad_arguments_exit_2(tmp_path, extra):
    m = _write(tmp_path / "m.obj", [_box((0, 0, 0), (1, 1, 1))])
    rc, _, err = _run("--in", m, "--out", tmp_path / "o", *extra)
    assert rc == 2 and err.startswith("structure:")


def test_missing_and_wrong_type_input_exit_2(tmp_path):
    assert _run("--in", tmp_path / "nope.obj", "--out", tmp_path / "o", "--budget", "10")[0] == 2
    (tmp_path / "m.ply").write_text("ply\n")
    assert _run("--in", tmp_path / "m.ply", "--out", tmp_path / "o", "--budget", "10")[0] == 2


# ---------------------------------------------------------------- --timeout: the one-shot alarm is never lost (exit 124)
@pytest.fixture
def run_mod():
    """run.py in-process under a private name (scripts/bench has a `run` module too); SIGALRM is restored afterwards."""
    spec = importlib.util.spec_from_file_location("fymesher_structure_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prev = signal.getsignal(signal.SIGALRM)
    yield mod
    signal.alarm(0)
    signal.signal(signal.SIGALRM, prev)


def _probe_argv(tmp_path, engine):
    m = _write(tmp_path / "m.obj", [_box((0, 0, 0), (1, 1, 1))])
    # no CLI call is made with --fixes none --probe: any existing file passes the --fymesher check
    return ["--in", str(m), "--out", str(tmp_path / "o"), "--probe", "--fixes", "none", "--engine", engine,
            "--fymesher", sys.executable]


@pytest.fixture
def m3d_or_stub(monkeypatch):
    """Use real manifold3d when installed; else stub it (Tier 2 allows no skip) and drop newly bound importers."""
    try:
        import manifold3d  # noqa: F401
    except ImportError:
        had = {k for k in ("structure_arm", "emit_mesh") if k in sys.modules}
        monkeypatch.setitem(sys.modules, "manifold3d", types.ModuleType("manifold3d"))
        try:
            yield
        finally:
            for k in ("structure_arm", "emit_mesh"):
                if k not in had:
                    sys.modules.pop(k, None)
    else:
        yield


@pytest.mark.parametrize("nested_catch", [False, True])
def test_alarm_inside_the_csg_hint_exits_124(tmp_path, monkeypatch, capsys, run_mod, m3d_or_stub, nested_catch):
    import structure_arm as SA
    calls, raised = [], []

    def analyse_structure(*a, **kw):
        calls.append(1)
        try:
            try:
                signal.raise_signal(signal.SIGALRM)  # the deadline expires inside the optional hint, without sleeping
            except BaseException as e:
                raised.append(type(e))
                raise
        except Exception:
            if not nested_catch:  # True: a fallback inside the called code catches Exception and carries on
                raise
        return {"accepted_terms": []}

    monkeypatch.setattr(SA, "analyse_structure", analyse_structure)
    rc = run_mod.main(_probe_argv(tmp_path, "terms"))
    assert calls == [1]
    # the handler raises _DeadlineExceeded, outside Exception (and so outside OSError / TimeoutError)
    assert raised == [run_mod._DeadlineExceeded] and not issubclass(run_mod._DeadlineExceeded, Exception)
    assert rc == 124
    assert "exceeded --timeout" in capsys.readouterr().err
    assert not (tmp_path / "o" / "program.json").exists() and not (tmp_path / "o" / "work").exists()


def test_alarm_while_hashing_the_input_exits_124(tmp_path, monkeypatch, capsys, run_mod, m3d_or_stub):
    monkeypatch.setattr(run_mod, "_sha256", lambda p: signal.raise_signal(signal.SIGALRM))
    assert run_mod.main(_probe_argv(tmp_path, "spike")) == 124
    assert "exceeded --timeout" in capsys.readouterr().err
    assert not (tmp_path / "o" / "program.json").exists()


# ---------------------------------------------------------------- fix (4): hidden-first culling
def _outer_inner():
    Vo, Fo = _box((0, 0, 0), (1, 1, 1))
    Vi, Fi = _box((0, 0, 0), (0.3, 0.3, 0.3))
    V = np.vstack([Vo, Vi])
    F = np.vstack([Fo, Fi + len(Vo)])
    vis = np.r_[np.ones(len(Fo)), np.zeros(len(Fi))]  # what `fymesher visibility` reports for a sealed inner box
    return V, F, vis, len(Fo)


def test_fix4_hidden_component_is_culled_before_the_search():
    V, F, vis, n_outer = _outer_inner()
    off = TE.analyse(V, F, vis, fixes=())
    on = TE.analyse(V, F, vis, fixes=("visible", "cull"))
    assert off["culled_hidden"]["components"] == 0 and sum(r["searched"] for r in off["regions"]) == 2  # red (spike)
    assert on["culled_hidden"] == {"components": 1, "faces": len(F) - n_outer}
    assert [r["searched"] for r in on["regions"]] == [True]


# ---------------------------------------------------------------- fix (2): visible-exterior explained share
def test_fix2_explained_share_counts_visible_exterior_only():
    V, F, vis, _ = _outer_inner()
    raw = TE.analyse(V, F, None, fixes=())          # area share: the hidden inner box counts as explained surface
    vis_on = TE.analyse(V, F, vis, fixes=("visible",))
    assert TE.explained_visible_share(vis_on) == pytest.approx(1.0, abs=1e-6)
    # the raw-area denominator includes the buried 0.3-box (area share 9 %): the visible share must not
    a_in = 6 * 4 * 0.3 * 0.3
    assert raw["visible_area"] == pytest.approx(6 * 4 + a_in, rel=1e-6)
    assert vis_on["visible_area"] == pytest.approx(6 * 4, rel=1e-6)


# ---------------------------------------------------------------- fix (3): a term only emitted when it pays
def test_fix3_term_that_does_not_pay_goes_to_the_residual(tmp_path, monkeypatch):
    sph_fam = T.families()["sphere"]
    orig = sph_fam.emit
    # a term whose drawing costs more than the residual floor at this level (a 256 x finer sphere than the level asks)
    monkeypatch.setattr(sph_fam, "emit", lambda p, lv: orig(p, T.Level(lv.name, lv.budget, lv.resolution / 256))
                        if lv.name != "fit" else orig(p, lv))
    big = _box((0, 0, 0), (1, 1, 1))
    sph = T.families()["sphere"].emit({"c": [3.0, 0, 0], "r": 0.15}, T.Level("x", None, 0.004))
    V = np.vstack([big[0], sph.V])
    F = np.vstack([big[1], sph.F + len(big[0])])
    an = TE.analyse(V, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    lv = TE.emit_level(an, 40, tmp_path, "40", None, 60, ("visible", "cull", "pay"))
    by = {tuple(r["families"]): r for r in lv["per_region"]}
    assert by[("box",)]["emitted"] and not by[("sphere",)]["emitted"]   # 1 % of the area cannot buy its triangles
    lv_off = TE.emit_level(an, 40, tmp_path, "40off", None, 60, ("visible", "cull"))
    assert all(r["emitted"] for r in lv_off["per_region"])               # red without the rule
    assert by[("sphere",)]["tris"] > 12


def test_fix3_a_term_under_the_residual_floor_always_pays(tmp_path):
    big = _box((0, 0, 0), (1, 1, 1))
    small = _box((3, 0, 0), (0.1, 0.1, 0.1))
    V = np.vstack([big[0], small[0]])
    F = np.vstack([big[1], small[1] + len(big[0])])
    an = TE.analyse(V, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    lv = TE.emit_level(an, 24, tmp_path, "24", None, 60, ("visible", "cull", "pay"))
    assert [r["emitted"] for r in lv["per_region"]] == [True, True] and lv["tris"] == 24


# ---------------------------------------------------------------- end to end (CLI): ladder, guides, determinism
@needs_cli
def test_ladder_from_one_program_is_deterministic_and_drops_the_bevel_at_low_levels(tmp_path, meshfile):
    m = _write(tmp_path / "bev.obj", [_box((0.1, 0, 0), (0.8, 0.5, 0.4), bevel=0.15, res=0.004)])
    outs = []
    for k in (1, 2):
        o = tmp_path / f"o{k}"
        rc, so, err = _run("--in", m, "--out", o, "--levels", "min,200,20000", "--fymesher", BIN, "--no-csg-hint",
                           "--keep-work")
        assert rc == 0, err
        outs.append(o)
    for name in ("program.json", "level_min.obj", "level_200.obj", "level_20000.obj", "guides_20000.json"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes(), name
    doc = json.loads((outs[0] / "program.json").read_text())
    assert doc["decision"]["found"] and [t["family"] for t in doc["terms"]] == ["box"]
    assert abs(doc["terms"][0]["params"]["bevel"] - 0.15) < 0.02
    tris = {lv["level"]: lv["tris"] for lv in doc["levels"]}
    assert tris["min"] == 12 and tris["200"] == 12 and tris["20000"] > 12
    # The 12-face box loses on silhouette. Check the delivered meshes against decimate independently,
    # and keep the original bounds, closure and budget checks on the actual program drawings as well.
    assert doc["levels"][1]["comparison"]["selected"] == "plain"
    assert "sil_iou_mean" in doc["levels"][1]["comparison"]["why"]
    for lv, budget in (("min", None), ("200", 200), ("20000", 20000)):
        delivered = outs[0] / f"level_{lv}.obj"
        actual = meshfile(delivered)
        assert actual.tris == tris[lv] and actual.boundary_edges == 0 and (budget is None or actual.tris <= budget)
        drawing = delivered
        if budget is not None:
            plain = tmp_path / f"plain_{lv}.obj"
            subprocess.run([BIN, "decimate", tmp_path / "bev.obj", "-o", plain, "--target-faces", str(tris[lv])],
                           check=True, timeout=60)
            assert delivered.read_bytes() == plain.read_bytes()
            drawing = outs[0] / "work" / f"program_{lv}.obj"
            assert drawing.read_bytes() == (outs[1] / "work" / drawing.name).read_bytes()
        m = meshfile(drawing)
        assert m.tris == tris[lv] and m.boundary_edges == 0 and (budget is None or m.tris <= budget), (lv, m.tris)
        ext = m.positions.max(0) - m.positions.min(0)
        assert np.allclose(ext, (1.6, 1.0, 0.8), atol=0.02), (lv, ext)
    g = tmp_path / "o1" / "guides_20000.json"
    r = subprocess.run([BIN, "validate-guides", str(g)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


@needs_cli
def test_structureless_input_declines_with_rc_10(tmp_path):
    rng = np.random.default_rng(0)
    V = rng.normal(size=(400, 3))
    from scipy.spatial import ConvexHull
    V = V / np.linalg.norm(V, axis=1, keepdims=True) * (1 + 0.25 * rng.random((400, 1)))  # a lumpy stone
    F = ConvexHull(V).simplices
    m = _write(tmp_path / "stone.obj", [(V, F)])
    rc, so, _ = _run("--in", m, "--out", tmp_path / "o", "--budget", "100", "--fymesher", BIN, "--engine", "terms",
                     "--decline-exit", "--no-csg-hint")
    assert rc == 10 and json.loads(so)["status"] == "declined"
    assert not (tmp_path / "o" / "structure.obj").exists()


# ---------------------------------------------------------------- FYM-FS1b: watertight join + hard budget
def _obj_boundary_edges(path):
    import fs1b_shapes as S
    from fym_io import load_any_mesh
    _, F = load_any_mesh(path, weld=True)
    return S.boundary_edges(F)


def _blob_on_box():
    """ONE closed component: a box with an amorphous bump fused on its top (not a term): partially explained."""
    import fs1b_shapes as S
    import gen_testset as G

    def sdf(P):
        box = G.sd_box(P, np.array([0, 0, -0.2]), np.array([0.8, 0.6, 0.3]))
        q = P - np.array([0.3, 0.1, 0.1])
        bump = np.linalg.norm(q / [0.22, 0.16, 0.18], axis=-1) - 1 + 0.15 * np.sin(9 * P[..., 0]) * np.cos(7 * P[..., 1])
        return np.minimum(box, 0.15 * bump)
    return S.sdf_mesh(sdf, n=65)


@needs_cli
def test_closed_input_with_a_partly_explained_component_comes_out_closed(tmp_path):
    # red before FYM-FS1b: the explained faces were cut out of the component and the term solid concatenated next to
    # the open residual (GLM-R12 R12-1)
    V, F = _blob_on_box()
    m = tmp_path / "blob_box.obj"
    TE._save_obj(m, V, F)
    o = tmp_path / "o"
    rc, so, err = _run("--in", m, "--out", o, "--budget", "600", "--engine", "terms", "--fymesher", BIN,
                       "--no-csg-hint")
    # FYM-STR8P (STR5c section 1: `rc in (0, 10)` let a regression that declines every input pass): this fixture is
    # partly explained, not structureless — today it succeeds (probe 2026-12-27: rc 0, structure.obj closed,
    # tris <= 600), so the success branch is pinned and the closed/budget asserts no longer hide behind `if rc == 0`.
    assert rc == 0, f"the blob-on-box fixture must come out closed with exit 0, got rc {rc}: {err or so}"
    doc = json.loads((o / "program.json").read_text())
    assert _obj_boundary_edges(o / "structure.obj") == 0
    lv = doc["levels"][0]
    assert lv["watertight"] == {"input_closed": True, "output_boundary_edges": 0}
    assert lv["tris"] <= 600 and lv["budget_reached"]


@needs_cli
def test_budget_is_hard_never_over_budget_with_exit_0(tmp_path, meshfile):
    # 10 separate boxes (120 triangles as terms) at a budget of 100: the terms alone cannot fit, so the residual must
    # be cooked to the budget and the run still exits 0 (probe 2026-12-27: rc 0, tris == 100, 0 boundary edges).
    # FYM-STR8P: this was 40 boxes, which the engine today declines with rc 10 — a decline ANY regression also
    # produces, so `rc in (0, 10)` made the test unfailable; the hard-budget-at-exit-0 property needs a fixture that
    # succeeds, and the clean-decline behaviour stays covered by test_structureless_input_declines_with_rc_10.
    boxes = [_box((1.5 * (i % 8), 1.5 * (i // 8), 0), (0.5, 0.4, 0.3)) for i in range(10)]
    m = _write(tmp_path / "crate_like.obj", boxes)
    o = tmp_path / "o"
    rc, so, err = _run("--in", m, "--out", o, "--budget", "100", "--engine", "terms", "--fymesher", BIN,
                       "--no-csg-hint")
    assert rc == 0, f"the hard budget must be met with exit 0 (cooked residual), got rc {rc}: {err or so}"
    doc = json.loads((o / "program.json").read_text())
    lv = doc["levels"][0]
    assert lv["tris"] <= 100 and lv["budget_reached"] and not lv["over_budget"]
    assert _obj_boundary_edges(o / "structure.obj") == 0
    # FYM-STR8P: the written file, not the report: the mesh has exactly the reported face count and is closed
    mf = meshfile(o / "structure.obj")
    assert mf.tris == lv["tris"] and mf.boundary_edges == 0, (mf.tris, lv["tris"], mf.boundary_edges)


@pytest.mark.needs_template_cache
@needs_cli
def test_a_term_never_cuts_an_open_ring_into_its_closed_component(tmp_path):
    # GLM-R12 R12-1, made deterministic: the program is GIVEN (the GT box of the blob-on-box component), so the test is
    # about the join alone. FS1: the box's faces were cut from the component and the cooked rest (an open patch) was
    # concatenated to the box solid -> boundary edges. FS1b: the component is cooked whole or replaced whole.
    V, F = _blob_on_box()
    an = TE.analyse(V, F, np.ones(len(F)), fixes=("visible", "cull", "pay"))
    reg = [r for r in an["regions"] if r.get("searched")][0]
    box = T.Fit("box", {"c": [0, 0, -0.2], "R": np.eye(3).tolist(), "half": [0.8, 0.6, 0.3], "bevel": 0.0}, 0.0, {})
    em = T.families()["box"].emit(box.params, T.fit_level(reg["region"]))
    expl = T.explained_mask(reg["region"], em.V, em.F)
    assert 0.02 < 1 - expl.mean() < 0.5                       # partly explained: the bump is not a box
    reg["program"] = T.Program([box], 0.5, expl, True)
    full = np.zeros(len(F), bool)
    full[reg["faces"][expl]] = True
    reg["explained_faces"] = full
    lv = TE.emit_level(an, 400, tmp_path, "400", Path(BIN), 300, ("visible", "cull", "pay"))
    assert lv["obj"], lv
    assert _obj_boundary_edges(tmp_path / lv["obj"]) == 0
    assert lv["tris"] <= 400


# ---------------------------------------------------------------- FYM-FIX224
def test_relative_fymesher_runs_the_named_file_not_a_path_decoy(tmp_path, monkeypatch, run_mod, m3d_or_stub):
    here, decoy_dir = tmp_path / "here", tmp_path / "decoy"
    for d in (here, decoy_dir):
        d.mkdir()
        (d / "fymesher").write_text(f"#!/bin/sh\n: > '{d}/ran'\nexit 1\n")
        (d / "fymesher").chmod(0o755)
    m = _write(tmp_path / "m.obj", [_box((0, 0, 0), (1, 1, 1))])
    monkeypatch.chdir(here)
    monkeypatch.setenv("PATH", f"{decoy_dir}{os.pathsep}{os.environ['PATH']}")
    run_mod.main(["--in", str(m), "--out", str(tmp_path / "o"), "--probe", "--engine", "terms", "--no-csg-hint",
                  "--fymesher", "fymesher"])
    assert (here / "ran").exists() and not (decoy_dir / "ran").exists()


def test_refining_a_self_crossing_outline_is_time_bounded(m3d_or_stub):
    """A 3200 point zigzag ring crosses itself all along: one refinement step per crossing took minutes."""
    import emit_mesh

    n = 3200
    x = np.arange(n) / n
    ring = np.c_[x * (1 - x), np.where(np.arange(n) % 2, 1.0, -1.0) * (x + 0.01)]

    def late(signum, frame):
        raise AssertionError("outline refinement still running after 20 s")

    prev = signal.signal(signal.SIGALRM, late)
    signal.alarm(20)
    try:
        out = emit_mesh._dp_simplify_closed(ring, 0.3)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)
    assert sorted(map(tuple, out)) == sorted(map(tuple, ring))  # the whole ring, not a collapsed outline
