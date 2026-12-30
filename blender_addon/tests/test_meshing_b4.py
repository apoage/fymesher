"""FYM-B4 Mesh panel: every command line, the value parsing, the result lines, the capability check. No Blender; the
real-CLI tests run the CLI found by FYMESHER_BIN / PATH (skip-free in the gate: FYMESHER_BIN is set there)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fymesher_blender import commands, meshing

ROOT = Path(__file__).resolve().parents[2]
ICO = ROOT / "examples" / "quickstart" / "icosphere.obj"


def _cli():
    from fymesher_mcp import tools

    for cand in tools._candidates():
        if Path(cand).exists():
            return str(cand)
    return None


# ---------------------------------------------------------------------------------------------------------------------
# parsing


def test_parse_lod_levels():
    assert meshing.parse_lod_levels("50,25,10,4") == [50, 25, 10, 4]
    assert meshing.parse_lod_levels(" 50 %, 20, ") == [50, 20]
    for bad in ("", "50,50", "10,25", "0", "100", "x", "50,-1"):
        with pytest.raises(ValueError):
            meshing.parse_lod_levels(bad)


def test_decimate_target():
    assert meshing.decimate_target(1280, use_ratio=True, ratio=0.25, target=0) == 320
    assert meshing.decimate_target(10, use_ratio=True, ratio=0.01, target=0) == 4
    assert meshing.decimate_target(1280, use_ratio=False, ratio=0.5, target=500) == 500
    for kw in ({"use_ratio": True, "ratio": 0.0, "target": 0}, {"use_ratio": True, "ratio": 1.5, "target": 0},
               {"use_ratio": False, "ratio": 0.5, "target": 3}):
        with pytest.raises(ValueError):
            meshing.decimate_target(1280, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# command lines


def test_quad_cmd_solvers(tmp_path, monkeypatch):
    a, res = meshing.quad_cmd("fym", "in.obj", "out", faces=300)
    assert a == ["fym", "quad", "in.obj", "-o", "out", "--budgets", "600", "--mode", "quad-dominant"]
    assert res == str(Path("out") / "lod0_quads_v01.obj")
    a, _ = meshing.quad_cmd("fym", "in.obj", "out", faces=300, solver="flow", mode="quad", guides="g.json",
                            allow_open=True)
    assert a == ["fym", "quad", "in.obj", "-o", "out", "--budgets", "600", "--mode", "quad", "--params",
                 '{"integer_solver":"flow"}', "--guides", "g.json", "--allow-open"]
    a, res = meshing.quad_cmd("fym", "in.obj", "out", faces=300, solver="quadriflow", root=ROOT)
    assert a == ["fym", "run", str(ROOT / "recipes/gallery/quad_quadriflow.json"), "in.obj", "-o", "out", "--set",
                 "budget.tris=600"]
    assert res == str(Path("out") / "quad" / "lod0_quads_v01.obj")
    with pytest.raises(ValueError, match="quad_quadriflow"):
        meshing.quad_cmd("fym", "in.obj", "out", faces=300, solver="quadriflow", root=tmp_path)
    for kw in ({"solver": "x"}, {"mode": "tri"}, {"faces": 4}):
        with pytest.raises(ValueError):
            meshing.quad_cmd("fym", "in.obj", "out", **{"faces": 300, **kw})


def test_voxel_and_decimate_cmd():
    assert meshing.voxel_cmd("fym", "i.obj", "o.obj", faces=1500) == ["fym", "voxel", "i.obj", "-o", "o.obj",
                                                                       "--faces", "1500"]
    assert meshing.voxel_cmd("fym", "i.obj", "o.obj", faces=9, allow_open=True)[-1] == "--allow-open"
    a, res = meshing.decimate_cmd("fym", "i.obj", "o.obj", target_faces=320, keep_uvs=False)
    assert a == ["fym", "decimate", "i.obj", "-o", "o.obj", "--target-faces", "320"] and res == "o.obj"
    a, _ = meshing.decimate_cmd("fym", "i.obj", "o.obj", target_faces=320, keep_uvs=False, weights="w.json")
    assert a[-2:] == ["--weights", "w.json"]
    a, res = meshing.decimate_cmd("fym", "i.glb", "outdir", target_faces=320, keep_uvs=True, recipe_path="d.json")
    assert a == ["fym", "run", "d.json", "i.glb", "-o", "outdir", "--attributes"]
    assert res == str(Path("outdir") / "out.glb")
    with pytest.raises(ValueError, match="geometry-only"):
        meshing.decimate_cmd("fym", "i.glb", "o", target_faces=320, keep_uvs=True, recipe_path="d", weights="w")
    r = meshing.decimate_recipe(320)
    assert r["load"] == {"weld": {"mode": "raw"}} and [x.get("module") for x in r["steps"]] == [
        "clean.t210", "decimate.qem", None]
    assert r["steps"][1]["params"] == {"target_faces": 320, "attributes": {"seam_mode": "slide"}}
    assert r["steps"][-1] == {"do": "save", "id": "out", "path": "out.glb"}
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_lods_b4", ROOT / "scripts" / "lod" / "make_lods.py")
    ml = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ml)
    lod = ml.keep_uv_recipe(320)  # the same steps as the LOD chain's keep-UV candidate
    assert [x["params"] for x in lod["steps"][:2]] == [x["params"] for x in r["steps"][:2]]


def test_lod_and_router_cmd():
    a = meshing.lod_cmd("py", "/repo", "fym", "in.glb", "out", [50, 25, 10, 4])
    assert a == ["py", str(Path("/repo") / "scripts/lod/make_lods.py"), "--in", "in.glb", "--out", "out", "--lods",
                 "50,25,10,4", "--route", "auto", "--fymesher", "fym", "--force"]
    with pytest.raises(ValueError):
        meshing.lod_cmd("py", "/repo", "fym", "in.glb", "out", [50], route="nope")
    a = meshing.router_cmd("py", "/repo", "fym", "in.obj", "out", budget=800)
    assert a == ["py", str(Path("/repo") / "scripts/router/route.py"), "--in", "in.obj", "--budget", "800", "--out",
                 "out", "--purpose", "static_prop", "--fymesher", "fym"]
    a = meshing.router_cmd("py", "/repo", "fym", "in.obj", "out", budget=800, purpose="low_poly", want_quads=True)
    assert a[-5:] == ["low_poly", "--want", "quads", "--fymesher", "fym"]
    with pytest.raises(ValueError):
        meshing.router_cmd("py", "/repo", "fym", "in.obj", "out", budget=800, purpose="hero")


def test_lod_and_router_results(tmp_path):
    (tmp_path / "lods.json").write_text(json.dumps({"lods": [
        {"name": "LOD0", "file": "LOD0.glb", "route": "input (byte copy)", "faces": 1280},
        {"name": "LOD2", "file": "LOD2.glb", "route": "keep-uv", "faces": 320, "target": 320},
        {"name": "LOD1", "file": "LOD1.glb", "route": "bake", "faces": 640, "target": 640},
        {"name": "LOD3", "file": None, "route": "failed"}]}))
    rows = meshing.lod_results(tmp_path)
    assert [r["n"] for r in rows] == [0, 1, 2] and rows[1]["route"] == "bake"
    assert rows[2]["file"] == str(tmp_path / "LOD2.glb")
    assert meshing.router_result(tmp_path)["status"] == "missing"
    (tmp_path / "route.json").write_text(json.dumps({"status": "ok", "winner": {"arm": "tri_qem", "mesh": "m.glb"}}))
    assert meshing.router_result(tmp_path)["arm"] == "tri_qem"
    (tmp_path / "route.json").write_text(json.dumps({"status": "no_candidate_passed", "winner": None,
                                                     "best_failing": {"arm": "voxel", "guard_reasons": ["haus"]}}))
    r = meshing.router_result(tmp_path)
    assert r["arm"] is None and "voxel" in r["why"] and "haus" in r["why"]


def test_result_lines_and_names():
    assert meshing.edge_stats([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]) == (0, 0)  # tetrahedron
    assert meshing.edge_stats([[0, 1, 2, 3]]) == (4, 0)
    assert meshing.edge_stats([[0, 1, 2], [0, 1, 3], [0, 1, 4]])[1] == 1
    # a closed tetrahedron with every face on its own vertices (a glTF import split at hard normals): open by index,
    # closed by position
    p = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    tet = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]
    verts = [p[i] for f in tet for i in f]
    split = [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(4)]
    assert meshing.edge_stats(split) == (12, 0) and meshing.edge_stats(split, verts) == (0, 0)
    assert meshing.result_line(480, 470, 0, 0, 3.14, show_quads=True) == "480 faces, 98 % quads, WATERTIGHT, 3.1 s"
    assert meshing.result_line(1500, 0, 10, 2, None) == "1,500 faces, OPEN 12"
    assert meshing.result_name("Suzanne", "quad", 480) == "Suzanne_quad_480f"
    assert meshing.result_name("Suzanne", "decimate", 100) == "Suzanne_dec_100f"
    assert meshing.lod_name("Suzanne", 2) == "Suzanne_LOD2"
    doc = {"faces": 890, "clean": [{"faces_in": 968}], "decimate": [{"target_faces": 484, "budget_reached": False}]}
    assert meshing.budget_note(doc) == "budget 484 not reached"
    assert meshing.budget_note({"decimate": [{"target_faces": 484, "budget_reached": True}]}) == ""
    assert meshing.budget_note(None) == ""
    assert set(meshing.BOX_TAGS) | {"lod"} == set(meshing.BOXES)


# ---------------------------------------------------------------------------------------------------------------------
# capabilities


def test_parse_capabilities_and_quadriflow_status(tmp_path, monkeypatch):
    caps = meshing.parse_capabilities("fymesher 0.0.1\n", {"modules": [{"id": "decimate.qem"},
                                                                       {"id": "quad.quadriflow"}]})
    assert caps == {"version": "fymesher 0.0.1", "modules": ["decimate.qem", "quad.quadriflow"],
                    "quadriflow_module": True}
    assert meshing.quadriflow_status({"ok": False, "error": "nope"}) == (False, "nope")
    assert "without --features" in meshing.quadriflow_status({"ok": True, "quadriflow_module": False})[1]
    monkeypatch.setenv("FYMESHER_QUADRIFLOW", str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path))
    assert "executable not found" in meshing.quadriflow_status({"ok": True, "quadriflow_module": True})[1]
    qf = tmp_path / "quadriflow"
    qf.write_text("#!/bin/sh\n")
    qf.chmod(0o755)
    monkeypatch.setenv("FYMESHER_QUADRIFLOW", str(qf))
    monkeypatch.setenv("FYMESHER_REPO", str(ROOT))
    assert meshing.quadriflow_status({"ok": True, "quadriflow_module": True}) == (True, "")


def test_cli_capabilities_missing_and_broken(tmp_path):
    assert meshing.cli_capabilities(None)["ok"] is False
    assert "cannot read" in meshing.cli_capabilities(str(tmp_path / "none"))["error"]
    bad = tmp_path / "fym"
    bad.write_text("#!/bin/sh\necho '{\"error\": \"broken build\"}'\nexit 2\n")
    bad.chmod(0o755)
    caps = meshing.cli_capabilities(str(bad), refresh=True)
    assert caps["ok"] is False and "broken build" in caps["error"]


def test_real_cli_capabilities_and_commands(tmp_path):
    cli = _cli()
    if cli is None:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")
    caps = meshing.cli_capabilities(cli, refresh=True)
    assert caps["ok"] and caps["version"].startswith("fymesher") and "voxel.remesh" in caps["modules"]
    # each geometry box's command line, as built, runs on the icosphere (1,280 triangles)
    out = tmp_path / "vox.obj"
    r = subprocess.run(meshing.voxel_cmd(cli, str(ICO), str(out), faces=300), capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    assert commands.watertight_of(commands.parse_stdout_json(r.stdout))["watertight"] is True
    a, res = meshing.decimate_cmd(cli, str(ICO), str(tmp_path / "dec.obj"), target_faces=320, keep_uvs=False)
    assert subprocess.run(a, capture_output=True, timeout=600).returncode == 0
    from fymesher_blender import mesh_bridge

    _v, f = mesh_bridge.read_poly_obj(res)
    assert len(f) == 320 and meshing.edge_stats(f) == (0, 0)
    for solver in ("greedy", "flow"):
        a, res = meshing.quad_cmd(cli, str(ICO), str(tmp_path / solver), faces=150, solver=solver)
        r = subprocess.run(a, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-800:]
        _v, f = mesh_bridge.read_poly_obj(res)
        assert len(f) > 50 and sum(1 for x in f if len(x) == 4) > 0.5 * len(f)


def test_router_limit_problem():
    assert meshing.router_limit_problem(-1) == ""  # RLIM_INFINITY
    assert meshing.router_limit_problem(16 * 10 ** 9) == ""
    assert "10.0 GB" in meshing.router_limit_problem(10 * 10 ** 9)


def test_real_router_command_line_on_the_icosphere(tmp_path):
    """The router box's exact command line with the real CLI (the Blender suite runs under the mandated
    `prlimit --as=10 GB`, below route.py's own 12 GB `prlimit`, so the real router is proven here)."""
    cli = _cli()
    if cli is None:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")
    if meshing.router_limit_problem():
        pytest.skip(meshing.router_limit_problem())
    out = tmp_path / "route"
    cmd = meshing.router_cmd(sys.executable, ROOT, cli, str(ICO), str(out), budget=400)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    res = meshing.router_result(out)
    assert res["status"] == "ok" and res["arm"] and Path(res["mesh"]).is_file()
    from fymesher_blender import mesh_bridge

    v, f = mesh_bridge.read_mesh(res["mesh"])
    assert 0 < len(f) <= 408 and meshing.edge_stats(f, v) == (0, 0)
