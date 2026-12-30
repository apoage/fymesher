"""FYM-K1: the Mesh panel's ONE 'Inner parts' control (By target / Keep / Remove (aggressive)) for the clean and router
boxes: router -> `route.py --inner-parts keep|drop` (By target: no flag, the purpose decides); clean -> the recipe's
clean.t210 `inner_parts: drop` only for Remove (clean keeps by default). No Blender needed."""
from __future__ import annotations

from pathlib import Path

import pytest

from fymesher_blender import commands, meshing

ROOT = Path(__file__).resolve().parents[2]


def test_k1_items_and_default():
    assert [k for k, _, _ in meshing.INNER_PARTS_ITEMS] == ["TARGET", "KEEP", "DROP"]
    assert dict((k, n) for k, n, _ in meshing.INNER_PARTS_ITEMS)["DROP"] == "Remove (aggressive)"
    src = (ROOT / "blender_addon" / "fymesher_blender" / "mesh_panel.py").read_text(encoding="utf-8")
    assert 'inner_parts=bpy.props.EnumProperty(name="Inner parts", items=meshing.INNER_PARTS_ITEMS, default="TARGET"' in src
    assert src.count('col.prop(s, "inner_parts")') == 2  # clean box and router box: the same property


def test_k1_router_cmd_passes_the_choice():
    base = meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800)
    assert "--inner-parts" not in base
    assert meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800, inner_parts="TARGET") == base
    for v, flag in (("KEEP", "keep"), ("DROP", "drop")):
        a = meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800, inner_parts=v, generated="AUTO")
        assert a[a.index("--inner-parts") + 1] == flag and a[-4:] == ["--consolidate", "auto", "--fymesher", "fym"]
    with pytest.raises(ValueError):
        meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800, inner_parts="MAYBE")
    assert meshing.route_supports_inner_parts(ROOT)


def test_k1_router_cmd_refuses_an_old_router(tmp_path):
    (tmp_path / "scripts" / "router").mkdir(parents=True)
    (tmp_path / "scripts" / "router" / "route.py").write_text("# no flag\n")
    with pytest.raises(ValueError, match="--inner-parts"):
        meshing.router_cmd("py", tmp_path, "fym", "in.obj", "out", budget=800, inner_parts="DROP")


def test_k1_clean_recipe_params():
    assert meshing.clean_inner_parts_params("TARGET") == {} and meshing.clean_inner_parts_params("KEEP") == {}
    r = commands.clean_recipe("fair", True, extra=meshing.clean_inner_parts_params("DROP"))
    assert r["steps"][0]["params"] == {"fill": "fair", "keep_closed": True, "inner_parts": "drop"}


@pytest.mark.blender
def test_k1v_blender_panel_inner_parts_reaches_cli(tmp_path):
    import json
    import os
    import shutil
    import subprocess
    from fymesher_mcp import tools

    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found")
    cli = next((c for c in tools._candidates() if Path(c).exists()), None)
    if not cli:
        pytest.skip("fymesher CLI not found")
    suite = ROOT / "blender_addon" / "tests" / "blender_k1v_inner_parts.py"
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_K1V_BLENDER_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(suite)],
                         capture_output=True, text=True, env=env, timeout=900, stdin=subprocess.DEVNULL)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-1500:]
    assert "K1V_BLENDER RESULT PASS" in res.stdout
    checks = json.loads((tmp_path / "k1v_blender_report.json").read_text(encoding="utf-8"))["checks"]
    assert all(v["ok"] for v in checks.values()), checks
