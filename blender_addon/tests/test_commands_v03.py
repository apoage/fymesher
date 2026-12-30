"""FYM-B3: pure-Python tests of the command lines and result parsing behind the add-on's new operators
(`fymesher_blender.commands`: UV unwrap, consolidate, clean fill / keep_closed, function search, the watertight
record and exit 3). No Blender. The real-CLI tests need the fymesher CLI (same lookup as the MCP tests); the Blender
side runs in test_blender_v03.py (opt-in, `blender` marker)."""

from __future__ import annotations

import ast
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from fymesher_blender import commands
from fymesher_mcp import tools

ROOT = Path(__file__).resolve().parents[2]


def find_cli():
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


def _cube(lo, hi):
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, q


def write_obj(path, parts):
    lines, off = [], 0
    faces = []
    for v, q in parts:
        lines += [f"v {x} {y} {z}" for x, y, z in v]
        faces += ["f " + " ".join(str(i + 1 + off) for i in f) for f in q]
        off += len(v)
    Path(path).write_text("\n".join(lines + faces) + "\n")


def shim(tmp_path, code: int, doc: dict | None, stderr: str = "") -> str:
    """A fake CLI: prints `doc` as JSON, `stderr` on stderr, exits `code`."""
    p = tmp_path / f"shim_{code}.py"
    p.write_text(f"#!{sys.executable}\nimport json, sys\n"
                 f"print(json.dumps({doc!r})) if {doc!r} is not None else None\n"
                 f"sys.stderr.write({stderr!r})\nsys.exit({code})\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


WT_OPENED = {"watertight": False, "boundary_edges": 6, "nonmanifold_edges": 0, "inconsistent_edges": 0,
             "nonpositive_volume_components": 0, "volume": 65.1, "input_watertight": True, "opened": True,
             "open_by_design": False, "meshes_checked": 1, "allow_open": False}
WT_CLOSED = {**WT_OPENED, "watertight": True, "boundary_edges": 0, "opened": False}


# ---------------------------------------------------------------------------------------------------------------------
# command lines


def test_uv_args_sets_sizes_and_allow_open():
    assert commands.uv_args("a.glb", "b.glb") == ["uv", "a.glb", "-o", "b.glb", "--set", "0", "--texture-size",
                                                  "1024", "--margin-px", "4"]
    a = commands.uv_args("a.glb", "b.glb", uv_set=1, texture_size=2048, margin_px=8, allow_open=True)
    assert a == ["uv", "a.glb", "-o", "b.glb", "--set", "1", "--texture-size", "2048", "--margin-px", "8",
                 "--allow-open"]
    with pytest.raises(ValueError, match="set 1 needs a .glb"):
        commands.uv_args("a.glb", "b.obj", uv_set=1)
    with pytest.raises(ValueError, match="0 or 1"):
        commands.uv_args("a.glb", "b.glb", uv_set=2)


def test_clean_recipe_fill_modes_and_keep_closed():
    r = commands.clean_recipe()
    assert r["load"] == {"weld": {"mode": "raw"}}  # --attributes needs a raw load
    assert r["steps"][0] == {"do": "run", "id": "clean", "module": "clean.t210", "params": {"fill": "minimal"}}
    assert r["steps"][1] == {"do": "save", "path": "out.glb"}
    for fill in ("refine", "fair"):
        assert commands.clean_recipe(fill, True)["steps"][0]["params"] == {"fill": fill, "keep_closed": True}
    with pytest.raises(ValueError, match="fill must be one of minimal, refine, fair"):
        commands.clean_recipe("smooth")


def test_run_and_consolidate_args():
    assert commands.run_args("r.json", "in.glb", "out") == ["run", "r.json", "in.glb", "-o", "out", "--attributes"]
    assert commands.run_args("r.json", "in.glb", "out", attributes=False, allow_open=True, budget_tris=300) == [
        "run", "r.json", "in.glb", "-o", "out", "--set", "budget.tris=300", "--allow-open"]
    assert commands.consolidate_args("SURFACE", "c.json", "in.glb", "o", budget_tris=999) == [
        "run", "c.json", "in.glb", "-o", "o", "--attributes"]  # the surface recipe has no budget
    assert commands.consolidate_args("QUAD", "q.json", "in.glb", "o", budget_tris=4000, allow_open=True) == [
        "run", "q.json", "in.glb", "-o", "o", "--set", "budget.tris=4000", "--allow-open"]
    with pytest.raises(ValueError):
        commands.run_args("r.json", "a", "b", budget_tris=0)


def test_consolidate_recipe_lookup(tmp_path):
    p, why = commands.consolidate_recipe("SURFACE", ROOT)
    assert p == ROOT / "recipes" / "gallery" / "generated_consolidate.json" and why == ""
    (tmp_path / "recipes" / "gallery").mkdir(parents=True)
    p, why = commands.consolidate_recipe("QUAD", tmp_path)
    assert p is None and "generated_consolidate_quad.json is not in this checkout" in why
    (tmp_path / "recipes" / "gallery" / "generated_consolidate_quad.json").write_text("{}")
    assert commands.consolidate_recipe("QUAD", tmp_path)[0] is not None
    assert commands.consolidate_recipe("NOPE", tmp_path)[0] is None


def test_parse_levels():
    assert commands.parse_levels(" min, 300,3000 ") == ["min", "300", "3000"]
    assert commands.parse_levels("0300") == ["300"]
    for bad, msg in (("", "at least one"), ("min,min", "twice"), ("abc", "neither"), ("0", ">= 1"),
                     ("300,300", "twice")):
        with pytest.raises(ValueError, match=msg):
            commands.parse_levels(bad)


def test_structure_args():
    a = commands.structure_args("py", "run.py", "in.obj", "out", ["min", "300"], cli="/x/fymesher", timeout_s=120)
    assert a == ["py", "run.py", "--in", "in.obj", "--out", "out", "--levels", "min,300", "--timeout", "120",
                 "--fymesher", "/x/fymesher"]
    a = commands.structure_args("py", "run.py", "in.obj", "out", ["300"], split_parts=True)
    assert a[-2:] == ["--split", "parts"]


# ---------------------------------------------------------------------------------------------------------------------
# watertight record, exit 3


def test_watertight_summary_lines():
    assert commands.watertight_summary(None) == "watertight: not checked"
    assert commands.watertight_summary(WT_CLOSED) == "closed in -> closed out"
    assert commands.watertight_summary(WT_OPENED) == "closed in -> OPEN out (6 boundary edges)"
    assert commands.watertight_summary({**WT_OPENED, "allow_open": True}).endswith(", allowed (--allow-open)")
    assert commands.watertight_summary({**WT_OPENED, "open_by_design": True}).endswith(", open by design")
    open_in = {**WT_OPENED, "input_watertight": False, "opened": False, "boundary_edges": 4}
    assert commands.watertight_summary(open_in) == "open in -> open out (4 boundary edges)"
    assert commands.structure_watertight_summary({"input_closed": True, "output_boundary_edges": 0}) == \
        "closed in -> closed out"
    assert commands.structure_watertight_summary({"output_boundary_edges": 3}) == \
        "input not reported -> open out (3 boundary edges)"


def test_bh1_run_checked_exit_4_is_written_over_budget(tmp_path, capsys):
    """FYM-BH1: exit 4 = output written but more faces than the budget: the result is returned (imported), a warning
    names the miss; it is never a WatertightError or a RuntimeError."""
    four = shim(tmp_path, 4, {"faces": 124, "budget_missed": True, "watertight_check": WT_CLOSED},
                "fymesher: budget missed: 124 faces for a budget of 30 (more than 10 % over; output: keep-UV floor: "
                "uv_layout) (exit 4; pass --allow-over-budget to accept it)\n")
    doc, res = commands.run_checked([four])
    assert res.returncode == commands.BUDGET_MISSED_EXIT == 4 and doc["budget_missed"] is True
    assert "warning: budget missed: 124 faces for a budget of 30" in capsys.readouterr().out
    assert commands.budget_missed_message("").startswith("budget missed (exit 4)")


def test_bh1v_mesh_bridge_run_cli_exit_4_is_written_over_budget(tmp_path, capsys):
    """FYM-BH1v: `mesh_bridge.run_cli` (used by `nodes.execute_tree` for Fymesher Node Trees) returns CompletedProcess
    with a warning on exit 4 instead of aborting node-tree import with RuntimeError."""
    from fymesher_blender import mesh_bridge

    four = shim(tmp_path, 4, {"faces_out": 124, "budget_missed": True},
                "fymesher: budget missed: 124 faces for a budget of 30 (exit 4; pass --allow-over-budget to accept it)\n")
    res = mesh_bridge.run_cli(["run"], exe=four)
    assert res.returncode == mesh_bridge.BUDGET_MISSED_EXIT == 4
    assert json.loads(res.stdout)["budget_missed"] is True
    assert "warning: budget missed: 124 faces for a budget of 30" in capsys.readouterr().out
    two = shim(tmp_path, 2, {"error": "bad recipe"})
    with pytest.raises(RuntimeError, match="fymesher exited 2"):
        mesh_bridge.run_cli(["run"], exe=two)


def test_run_checked_exit_0_3_2_with_a_shim(tmp_path):
    ok = shim(tmp_path, 0, {"faces": 12, "watertight_check": WT_CLOSED})
    doc, res = commands.run_checked([ok])
    assert res.returncode == 0 and commands.watertight_of(doc) == WT_CLOSED
    three = shim(tmp_path, 3, {"faces": 12, "watertight_check": WT_OPENED},
                 "fymesher: watertight rule broken: the input is closed, the output is not\n")
    with pytest.raises(commands.WatertightError) as ei:
        commands.run_checked([three])
    msg = str(ei.value)
    assert "watertight rule broken: closed in -> OPEN out (6 boundary edges)" in msg
    assert "not imported" in msg and "Allow open" in msg and "--allow-open" in msg
    assert ei.value.watertight == WT_OPENED
    two = shim(tmp_path, 2, {"error": "uv: --set 1 needs an input set 0"})
    with pytest.raises(RuntimeError, match=r"exit 2: uv: --set 1 needs an input set 0") as e2:
        commands.run_checked([two])
    assert not isinstance(e2.value, commands.WatertightError)
    with pytest.raises(RuntimeError, match="cannot start"):
        commands.run_checked([str(tmp_path / "missing")])


def test_function_search_status(tmp_path, monkeypatch):
    ok, why = commands.function_search_status(sys.executable, ROOT, refresh=True)
    numpy_scipy = True
    try:
        import numpy  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:
        numpy_scipy = False
    assert ok is numpy_scipy, why
    ok, why = commands.function_search_status(sys.executable, tmp_path, refresh=True)
    assert not ok and "scripts/structure/run.py" in why
    nodeps = shim(tmp_path, 1, None, "ModuleNotFoundError: No module named 'scipy'\n")
    ok, why = commands.function_search_status(nodeps, ROOT, refresh=True)
    assert not ok and "numpy / scipy not importable" in why and "No module named 'scipy'" in why
    commands.clear_function_search_cache()


def test_function_search_poll_path_never_spawns(monkeypatch):
    commands.clear_function_search_cache()
    calls = []

    def fake_run(*a, **k):
        calls.append(a)
        return subprocess.CompletedProcess(a, 0, "", "")

    monkeypatch.setattr(commands.subprocess, "run", fake_run)
    ok, _why = commands.function_search_status(sys.executable, ROOT, probe=False)
    assert ok and calls == []
    ok, _why = commands.function_search_status(sys.executable, ROOT)  # lazy path probes
    assert ok and len(calls) == 1
    commands.function_search_status(sys.executable, ROOT, probe=False)
    commands.function_search_status(sys.executable, ROOT)
    assert len(calls) == 1  # cached
    commands.clear_function_search_cache()


def test_function_search_operator_poll_reads_the_cache_only():
    """cli_ops needs bpy, so it is parsed, not imported: poll runs on every redraw and may probe only in background
    mode (no redraw, no timers there), so its one status call passes probe=bpy.app.background."""
    tree = ast.parse((ROOT / "blender_addon" / "fymesher_blender" / "cli_ops.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FYM_OT_function_search")
    poll = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "poll")
    # every call in poll is listed: a second status call, an alias, a priming thread or a subprocess would show up
    calls = sorted(ast.unparse(n) for n in ast.walk(poll) if isinstance(n, ast.Call))
    assert calls == ["cls.poll_message_set(why)", "commands.function_search_status(probe=bpy.app.background)"]
    assert not [ast.unparse(n) for n in ast.walk(poll) if isinstance(n, (ast.Import, ast.ImportFrom))]


def test_function_search_timeout_not_cached(monkeypatch):
    commands.clear_function_search_cache()
    n = []

    def fake_run(*a, **k):
        n.append(1)
        if len(n) == 1:
            raise subprocess.TimeoutExpired(a, 60)
        return subprocess.CompletedProcess(a, 0, "", "")

    monkeypatch.setattr(commands.subprocess, "run", fake_run)
    ok, why = commands.function_search_status(sys.executable, ROOT)
    assert not ok and "cannot run" in why
    ok, _why = commands.function_search_status(sys.executable, ROOT)
    assert ok and len(n) == 2
    commands.clear_function_search_cache()


# ---------------------------------------------------------------------------------------------------------------------
# the real CLI: the arguments are accepted and the records parse


@pytest.fixture()
def cli():
    c = find_cli()
    if c is None:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")
    return c


def test_real_cli_uv_and_clean_closed_in_closed_out(cli, tmp_path, meshfile):
    src = tmp_path / "cube.obj"
    write_obj(src, [_cube((0, 0, 0), (1, 1, 1))])
    uv = tmp_path / "uv.glb"
    doc, _ = commands.run_checked([cli, *commands.uv_args(str(src), str(uv), texture_size=512)])
    assert uv.is_file() and doc["report"]["flipped"] == 0 and doc["report"]["overlapping"] == 0
    assert commands.watertight_summary(commands.watertight_of(doc)) == "closed in -> closed out"
    # FYM-STR1: the written GLB: the 12-triangle cube, closed, with every UV inside [0, 1]
    m = meshfile(uv)
    assert m.tris == 12 and m.boundary_edges == 0 and m.volume > 0.99, (m.tris, m.boundary_edges, m.volume)
    t = m.attribute("TEXCOORD_0")
    assert t is not None and len(t) == len(m.positions) and t.min() >= 0.0 and t.max() <= 1.0, "no / bad TEXCOORD_0"
    for fill in commands.FILL_MODES:
        rp = tmp_path / f"clean_{fill}.json"
        rp.write_text(json.dumps(commands.clean_recipe(fill, keep_closed=True)))
        out = tmp_path / f"clean_{fill}"
        doc, _ = commands.run_checked([cli, *commands.run_args(str(rp), str(uv), str(out))])
        assert (out / "out.glb").is_file() and doc["faces"] == 12
        assert commands.watertight_of(doc)["watertight"] is True
        c = meshfile(out / "out.glb")  # FYM-STR1: the cleaned file is the closed cube, not only the report
        assert c.tris == 12 and c.boundary_edges == 0 and abs(c.volume - 1.0) < 1e-4, (fill, c.tris, c.volume)


def test_real_cli_consolidate_surface_recipe(cli, tmp_path, meshfile):
    src = tmp_path / "two.obj"
    write_obj(src, [_cube((0, 0, 0), (1, 1, 1)), _cube((0.5, 0.5, 0.5), (1.5, 1.5, 1.5))])
    recipe, why = commands.consolidate_recipe("SURFACE", ROOT)
    assert recipe is not None, why
    out = tmp_path / "out"
    doc, _ = commands.run_checked([cli, *commands.consolidate_args("SURFACE", str(recipe), str(src), str(out))],
                                  timeout_s=300)
    saved = out / commands.CONSOLIDATE_SAVES["SURFACE"]
    assert saved.is_file()
    assert commands.watertight_summary(commands.watertight_of(doc)) == "closed in -> closed out"
    # FYM-STR8P (GPT STR5p 32 / section 3.3: existence + the report passed two untouched crossing cubes): the saved
    # mesh is the UNION — the two unit cubes with a 0.5 overlap: volume 1.875, one shell, no boundary, extrema
    # [0, 1.5] (probe 2026-12-27: 36 faces, volume 1.875, 1 body, closed).
    try:
        m = meshfile(saved)
    except Exception as e:
        raise AssertionError(f"{saved} is not a readable mesh (the union was not saved as a mesh): {e}") from e
    assert m.faces == doc["faces"], (m.faces, doc["faces"])
    assert m.boundary_edges == 0 and abs(m.volume - 1.875) < 0.02, (m.faces, m.boundary_edges, m.volume)
    trimesh = pytest.importorskip("trimesh")
    import numpy as np

    tm = trimesh.load(str(saved), force="mesh", process=False)
    assert len(tm.split(only_watertight=False)) == 1, "the union must be one connected shell"
    assert np.allclose(tm.bounds, [[0.0] * 3, [1.5] * 3], atol=1e-3), tm.bounds.tolist()


DROP_HIDDEN = {"recipe": 1, "id": "b3-drop-hidden", "load": {"weld": {"mode": "exact"}}, "steps": [
    {"do": "run", "id": "vis", "module": "analysis.visibility"},
    {"do": "run", "id": "drop", "module": "topo.drop_hidden", "inputs": {"vis": "vis"}},
    {"do": "save", "id": "out", "path": "out.obj"}]}


def test_real_cli_exit_3_then_allow_open(cli, tmp_path, meshfile):
    """A closed box with a closed cube half sunk into it; dropping the hidden faces opens it: the real exit 3."""
    src = tmp_path / "sunk.obj"
    write_obj(src, [_cube((0, 0, 0), (4, 4, 4)), _cube((3.5, 1.5, 1.5), (4.5, 2.5, 2.5))])
    rp = tmp_path / "drop.json"
    rp.write_text(json.dumps(DROP_HIDDEN))
    with pytest.raises(commands.WatertightError) as ei:
        commands.run_checked([cli, *commands.run_args(str(rp), str(src), str(tmp_path / "a"), attributes=False)])
    assert ei.value.watertight["opened"] is True and ei.value.watertight["boundary_edges"] > 0
    assert "closed in -> OPEN out" in str(ei.value) and "Allow open" in str(ei.value)
    doc, _ = commands.run_checked([cli, *commands.run_args(str(rp), str(src), str(tmp_path / "b"), attributes=False,
                                                           allow_open=True)])
    wt = commands.watertight_of(doc)
    assert wt["opened"] is True and wt["allow_open"] is True
    assert commands.watertight_summary(wt).endswith("allowed (--allow-open)")
    # FYM-STR8P (GPT STR5p 33: `isfile` + the report passed a stale or untouched file): the written out.obj really
    # has the opened boundary the report names, has the report's face count, and dropped hidden faces (the input
    # here is 24 triangles; the untouched input back as output has 0 boundary edges and fails both).
    m = meshfile(tmp_path / "b" / "out.obj")
    assert m.boundary_edges == wt["boundary_edges"] > 0, (m.boundary_edges, wt["boundary_edges"])
    assert m.faces == doc["faces_out"] < 24, (m.faces, doc.get("faces_out"))
    # the exit-3 run wrote its output too: the same opened mesh, byte for byte (--allow-open changes the exit only)
    a, b = tmp_path / "a" / "out.obj", tmp_path / "b" / "out.obj"
    ma = meshfile(a)
    assert ma.boundary_edges == ei.value.watertight["boundary_edges"] and ma.faces == m.faces, (ma.faces, m.faces)
    assert a.read_bytes() == b.read_bytes(), "a/out.obj differs from b/out.obj"
