"""FYM-FS12: the function search emitted a WRONG shape with exit 0 (khr-lantern: post + beam missing, the base repeated).

Cause: `analyse_structure` labels components on the in-memory welded mesh; `emit_from_analysis` reloaded the welded OBJ,
which `common.save_obj` writes with vertices renumbered by first reference, and labelled the components again: other
ids, so the repetition groups / analytic terms of the analysis pointed at other parts. Fix: the analysis stores its
per-face component labels (face order survives the OBJ round trip) and the emission uses them.

Guard (all engines): before run.py returns `ok`, the emitted mesh is checked against the input (output_guard.py).

The spike tests need manifold3d (marker m3d, requirements-dev.txt) and the CLI; the guard tests run in the repo venv."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_run import BIN, RUN, _box, _write, needs_cli


import terms as T


# ------------------------------------------------------------------ synthetic of the lantern's class
PARTS = {  # name: (centre, half extents): a base, a thin post, a beam, three identical small blocks (one repetition group)
    "base": ((0.0, 0.25, 0.0), (1.2, 0.25, 1.2)),
    "post": ((0.0, 3.0, 0.0), (0.08, 2.5, 0.08)),
    "beam": ((1.0, 5.4, 0.0), (1.2, 0.08, 0.08)),
    "blk0": ((2.0, 4.6, 0.0), (0.1, 0.1, 0.1)),
    "blk1": ((2.0, 4.2, 0.0), (0.1, 0.1, 0.1)),
    "blk2": ((2.0, 3.8, 0.0), (0.1, 0.1, 0.1)),
}


def _lantern_class_glb(path: Path) -> Path:
    """Six closed parts under TRANSFORMED glTF nodes (rotated 180 deg about y, like the lantern's nodes), the first
    node NOT the part with the smallest x (so first-reference order != welded order)."""
    import trimesh
    sc = trimesh.Scene()
    flip = np.diag([-1.0, 1.0, -1.0, 1.0])
    order = ["post", "beam", "blk0", "blk1", "blk2", "base"]
    for name in order:
        c, half = PARTS[name]
        V, F = _box((0, 0, 0), half, res=10.0)
        Tm = flip.copy()
        Tm[:3, 3] = c
        Vl = (np.linalg.inv(flip)[:3, :3] @ V.T).T  # local vertices: the node's rotation brings them back to world
        sc.add_geometry(trimesh.Trimesh(Vl, F, process=False), node_name=name, geom_name=name, transform=Tm)
    sc.export(path)
    return path


def _part_boxes():
    return {k: (np.asarray(c) - np.asarray(h), np.asarray(c) + np.asarray(h)) for k, (c, h) in PARTS.items()}


def _shape_errors(Vo: np.ndarray, Fo: np.ndarray, pad: float = 0.05) -> list[str]:
    """Independent check (no guard code): every part is present in the output, and no output vertex lies outside
    every (padded) part box."""
    errs = []
    boxes = _part_boxes()
    inside_any = np.zeros(len(Vo), bool)
    for k, (lo, hi) in boxes.items():
        m = np.all((Vo >= lo - pad) & (Vo <= hi + pad), axis=1)
        inside_any |= m
        if not m.any():
            errs.append(f"part {k} missing")
    if (~inside_any).any():
        errs.append(f"{int((~inside_any).sum())} output vertices outside every part (a part placed where none is)")
    return errs


@pytest.mark.m3d
@needs_cli
def test_fs12_spike_multipart_emits_every_part_where_it_is(tmp_path):
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    sys.path.insert(0, str(RUN.parent))
    import structure_arm as SA
    from fym_io import load_any_mesh
    src = _lantern_class_glb(tmp_path / "lantern_class.glb")
    an = SA.analyse_structure(src, tmp_path / "work", fixes=("cull", "fit", "pay", "visible"), cli=Path(BIN))
    assert an["pipeline"] == "multipart"
    assert an["repetition"]["groups"], "the three blocks must form a repetition group"
    out = tmp_path / "structure.obj"
    em = SA.emit_from_analysis(an, 1000, out, tmp_path / "emit", Path(BIN), fixes=("cull", "fit", "pay", "visible"))
    assert em["ok"]
    Vo, Fo = load_any_mesh(out, weld=False)
    assert _shape_errors(Vo, Fo) == []


@pytest.mark.m3d
def test_fs12_analysis_labels_survive_the_obj_round_trip(tmp_path):
    """The emission's component labels are the analysis's (stored per face), whatever order save_obj writes."""
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    sys.path.insert(0, str(RUN.parent))
    import structure_arm as SA
    from fym_io import load_any_mesh, mesh_components
    src = _lantern_class_glb(tmp_path / "lantern_class.glb")
    an = SA.analyse_structure(src, tmp_path / "work", fixes=())
    V0, F0 = load_any_mesh(src, weld=True)
    _, lab0 = mesh_components(V0, F0)
    assert an["face_comp"] == lab0.tolist()
    Vr, Fr = load_any_mesh(an["welded_obj"], weld=False)
    assert np.array_equal(SA.face_components(an, Vr, Fr), lab0)


@pytest.mark.m3d
@needs_cli
def test_fs12_guard_declines_the_pre_fix_wrong_shape(tmp_path, monkeypatch):
    """With the pre-fix label recomputation put back, run.py must DECLINE (exit 10, status declined), not return ok."""
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    sys.path.insert(0, str(RUN.parent))
    import structure_arm as SA
    # scripts/bench/run.py also answers to "run": load this one by path under its own name
    spec = importlib.util.spec_from_file_location("fymesher_structure_run_fs12", RUN)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    from fym_io import mesh_components
    monkeypatch.setattr(SA, "face_components", lambda an, V, F: mesh_components(V, F)[1])
    src = _lantern_class_glb(tmp_path / "lantern_class.glb")
    out = tmp_path / "fs"
    rc = R.main(["--in", str(src), "--out", str(out), "--budget", "1000", "--fymesher", BIN])
    doc = json.loads((out / "program.json").read_text())
    assert rc == 10 and doc["status"] == "declined" and doc["mesh"] is None
    assert not (out / "structure.obj").exists() and (out / "guard_rejected_1000.obj").is_file()
    assert doc["guard"][0]["pass"] is False and "output guard" in doc["decision"]["why"]


@pytest.mark.m3d
@needs_cli
def test_fs12_spike_lantern_class_is_ok_and_guarded(tmp_path):
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    src = _lantern_class_glb(tmp_path / "lantern_class.glb")
    out = tmp_path / "fs"
    r = subprocess.run([sys.executable, str(RUN), "--in", str(src), "--out", str(out), "--budget", "1000",
                        "--decline-exit", "--fymesher", BIN], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    doc = json.loads((out / "program.json").read_text())
    assert doc["status"] == "ok" and doc["guard"][0]["pass"] is True


# ------------------------------------------------------------------ the guard (repo venv)
def _parts_obj(path: Path, items) -> Path:
    """Parts as one OBJ: items = [(name, centre or None for the part's own centre)]."""
    parts = []
    for k, c in items:
        c0, half = PARTS[k]
        parts.append(_box(c0 if c is None else c, half, res=10.0))
    return _write(path, parts)


def _unit():
    import output_guard as G
    return G.length_unit(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]]),
                         np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]), 100)


def test_fs12_guard_decide_lines():
    import output_guard as G
    u = _unit()
    good = {"status": "ok", "d": 1.0, "metrics": {"sil_iou_mean": 0.9, "mean_vis": 0.0}}
    parts = {"missing_visible_share": 0.0, "missing_components": 0, "components": 3}
    assert G.decide(good, u, parts)["pass"] is True
    for k, v in (("sil_iou_mean", 0.49), ("mean_vis", 2.5 * u["delta"] * 1.01)):
        r = G.decide({**good, "metrics": {**good["metrics"], k: v}}, u, parts)
        assert r["pass"] is False and len(r["why"]) == 1, (k, r)
    r = G.decide(good, u, {**parts, "missing_visible_share": 0.051, "missing_components": 1})
    assert r["pass"] is False and "missing" in r["why"][0]
    at_line = {**good, "metrics": {"sil_iou_mean": 0.5, "mean_vis": 2.5 * u["delta"]}}
    assert G.decide(at_line, u, {**parts, "missing_visible_share": 0.05})["pass"] is True
    assert G.decide({"status": "empty"}, u, parts)["pass"] is False
    assert G.decide(None, u, parts)["pass"] is False


def test_fs12_missing_parts_is_level_aware_and_visibility_weighted():
    """A part dropped is missing; the same part drawn coarsely (within 3 delta) is not; a hidden part does not count."""
    import output_guard as G
    names = list(PARTS)
    Vs, Fs, off = [], [], 0
    for k in names:
        V, F = _box(PARTS[k][0], PARTS[k][1], res=10.0)
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    V, F = np.vstack(Vs), np.vstack(Fs)
    per = len(Fs[0])
    keep = [k for k in names if k != "post"]
    Vo, Fo = _box(PARTS["base"][0], PARTS["base"][1], res=10.0)
    parts_o = [(Vo, Fo)] + [_box(PARTS[k][0], PARTS[k][1], res=10.0) for k in keep if k != "base"]
    Vd = np.vstack([p[0] for p in parts_o])
    Fd = np.vstack([p[1] + sum(len(q[0]) for q in parts_o[:i]) for i, p in enumerate(parts_o)])
    u = G.length_unit(V, F, len(Fd))
    r = G.missing_parts(V, F, None, Vd, Fd, u["delta"], u["h"])
    assert r["missing_components"] == 1 and r["missing_visible_share"] > 0.05
    vis = np.ones(len(F))
    vis[names.index("post") * per:(names.index("post") + 1) * per] = 0.0  # the post never seen: not missing
    r = G.missing_parts(V, F, vis, Vd, Fd, u["delta"], u["h"])
    assert r["missing_components"] == 0 and r["missing_visible_share"] == 0.0
    Vs2 = V.copy()  # the whole input moved by 2 delta: still explained (coarse level), not missing
    r = G.missing_parts(V, F, None, Vs2 + 2.0 * u["delta"] / np.sqrt(3), F, u["delta"], u["h"])
    assert r["missing_components"] == 0


@needs_cli
def test_fs12_guard_measures_a_wrong_shape_and_the_right_one(tmp_path):
    import output_guard as G
    from fym_io import load_any_mesh
    ref = _parts_obj(tmp_path / "ref.obj", [(k, None) for k in PARTS])
    V, F = load_any_mesh(ref)
    same = G.check(Path(BIN), ref, ref, V, F)
    assert same["pass"] is True, same
    # the lantern's failure: post + beam gone, the base repeated where the small blocks are
    wrong = _parts_obj(tmp_path / "wrong.obj", [("base", None), ("base", PARTS["blk1"][0]), ("blk0", None),
                                                ("blk1", None), ("blk2", None)])
    Vw, Fw = load_any_mesh(wrong, weld=False)
    Vw, Fw = T.subdivide_long(Vw, Fw, 0.15)  # as many triangles as a real level (delta follows the triangle count)
    from terms_engine import _save_obj
    _save_obj(tmp_path / "wrong_fine.obj", Vw, Fw)
    r = G.check(Path(BIN), ref, tmp_path / "wrong_fine.obj", V, F)
    assert r["pass"] is False, r
    assert any("missing" in w for w in r["why"]), r


@needs_cli
def test_fs12_terms_engine_ok_runs_carry_the_guard(tmp_path, meshfile):
    src = _write(tmp_path / "box.obj", [_box((0, 0, 0), (1.0, 0.6, 0.4), res=0.05)])
    out = tmp_path / "fs"
    r = subprocess.run([sys.executable, str(RUN), "--in", str(src), "--out", str(out), "--levels", "min,300",
                        "--fymesher", BIN], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    doc = json.loads((out / "program.json").read_text())
    assert doc["status"] == "ok"
    assert [g["level"] for g in doc["guard"]] == ["min", "300"] and all(g["pass"] for g in doc["guard"])
    # FYM-STR1: the guarded levels on disk: closed, within the budget, on the box of half-extents 1.0 x 0.6 x 0.4
    for lv in doc["levels"]:
        m = meshfile(out / lv["file"]) if "file" in lv else meshfile(out / f"level_{lv['level']}.obj")
        assert m.boundary_edges == 0 and m.tris == lv["tris"], (lv, m.tris, m.boundary_edges)
        assert lv["level"] == "min" or m.tris <= int(lv["level"]), (lv, m.tris)
        assert np.allclose(m.positions.max(0) - m.positions.min(0), (2.0, 1.2, 0.8), atol=0.02), lv


def test_fs12_guard_silhouette_not_judged_at_min_by_default():
    import output_guard as G
    u = _unit()
    sc = {"status": "ok", "d": 1.0, "metrics": {"sil_iou_mean": 0.3, "mean_vis": 0.0}}
    parts = {"missing_visible_share": 0.0, "missing_components": 0, "components": 1}
    assert G.decide(sc, u, parts, sil_applies=False)["pass"] is True
    assert G.decide(sc, u, parts, sil_applies=True)["pass"] is False
    r = G.decide({**sc, "metrics": {"sil_iou_mean": 0.3, "mean_vis": 10.0}}, u, parts, sil_applies=False)
    assert r["pass"] is False  # the distance line still applies at min


@needs_cli
def test_fs12_guard_falls_back_to_the_welded_input_when_the_cli_cannot_read_it(tmp_path):
    """A .gltf whose buffer URI has a '..' component: run.py's loader reads it, the CLI refuses it (exit 2). The guard
    then measures against the welded input instead of declining a right answer."""
    import output_guard as G
    import fym_io
    from fym_io import load_any_mesh
    V, F = _box((0, 0, 0), (1.0, 0.5, 0.3), res=10.0)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.uint32)
    (tmp_path / "bin").mkdir()
    (tmp_path / "gl").mkdir()
    (tmp_path / "bin" / "b.bin").write_bytes(V.tobytes() + F.tobytes())
    gl = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "buffers": [{"uri": "../bin/b.bin", "byteLength": V.nbytes + F.nbytes}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": V.nbytes},
                          {"buffer": 0, "byteOffset": V.nbytes, "byteLength": F.nbytes}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                         "min": V.min(0).tolist(), "max": V.max(0).tolist()},
                        {"bufferView": 1, "componentType": 5125, "count": F.size, "type": "SCALAR"}]}
    ref = tmp_path / "gl" / "m.gltf"
    ref.write_text(json.dumps(gl))
    Vw, Fw = load_any_mesh(ref)
    welded = tmp_path / "welded.glb"
    fym_io.write_glb_vf(welded, Vw, Fw)
    cand = _write(tmp_path / "cand.obj", [(Vw, Fw)])
    assert G.check(Path(BIN), ref, cand, Vw, Fw)["pass"] is False  # without the fallback: an unreadable reference
    r = G.check(Path(BIN), ref, cand, Vw, Fw, ref_fallback=welded)
    assert r["pass"] is True and r["reference"].startswith("welded input"), r


def test_fs12_guard_lines_are_the_existing_ones():
    """No new constants: the coverage delta is the bench win rule's, the distance / cover lines the terms engine's."""
    import output_guard as G
    spec = importlib.util.spec_from_file_location("fs12_bench_score", RUN.parents[1] / "bench" / "score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    assert G.COMPONENT_COVERAGE_DELTA == score.COMPONENT_COVERAGE_DELTA
    assert G._lines()["accept_loss"] == T.ACCEPT_LOSS == 2.5 and G._lines()["cover_h"] == T.MDL_COVER_H == 3.0
    assert G.SIL_IOU_MIN == G.PART_FOUND_MIN == 0.5
