"""FYM-KL2: the Mesh panel's ONE 'Source' drop-down (Auto / Generated (aggressive) / Authored (conservative)) for the
LOD and router boxes: -> `make_lods.py --source` / `route.py --source`; Auto = no flag (the commands before KL2).
No Blender needed."""
from __future__ import annotations

from pathlib import Path

import pytest

from fymesher_blender import meshing

ROOT = Path(__file__).resolve().parents[2]


def test_kl2_items_default_and_one_property_in_two_boxes():
    assert [k for k, _, _ in meshing.SOURCE_ITEMS] == ["AUTO", "GENERATED", "AUTHORED"]
    src = (ROOT / "blender_addon" / "fymesher_blender" / "mesh_panel.py").read_text(encoding="utf-8")
    assert 'source=bpy.props.EnumProperty(name="Source", items=meshing.SOURCE_ITEMS, default="AUTO"' in src
    assert src.count('col.prop(s, "source")') == 2  # LOD box and router box: the same property


def test_kl2_lod_cmd():
    base = meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50, 25])
    assert "--source" not in base and meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50, 25],
                                                      source="AUTO") == base
    g = meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50, 25], source="GENERATED")
    assert g[g.index("--source") + 1] == "generated" and "--route" not in g  # the hint picks the aggressive route
    gb = meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50, 25], route="bake", source="GENERATED")
    assert gb[gb.index("--route") + 1] == "bake"  # an explicit route wins
    a = meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50, 25], source="AUTHORED")
    assert a[a.index("--source") + 1] == "authored" and a[a.index("--route") + 1] == "auto"
    with pytest.raises(ValueError):
        meshing.lod_cmd("py", ROOT, "fym", "in.glb", "out", [50], source="AI")


def test_kl2_router_cmd():
    base = meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800)
    assert meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800, source="AUTO") == base
    g = meshing.router_cmd("py", ROOT, "fym", "in.obj", "out", budget=800, source="GENERATED", inner_parts="KEEP")
    assert g[g.index("--source") + 1] == "generated" and g[g.index("--inner-parts") + 1] == "keep"


def test_kl2_refuses_an_old_checkout(tmp_path):
    for rel in (meshing.MAKE_LODS, meshing.ROUTE_PY):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text('"--inner-parts" "--consolidate"\n')
    with pytest.raises(ValueError, match="--source"):
        meshing.lod_cmd("py", tmp_path, "fym", "in.glb", "out", [50], source="GENERATED")
    with pytest.raises(ValueError, match="--source"):
        meshing.router_cmd("py", tmp_path, "fym", "in.obj", "out", budget=800, source="AUTHORED")
