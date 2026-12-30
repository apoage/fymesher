"""FYM-BK3 Stage S7: pure-Python command lines, map validation, material slot plan, and real-CLI test for the
Blender add-on's 'Bake (internal)' and 'Bake (Blender, reference)' panel actions (no Blender needed)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fymesher_blender import meshing

ROOT = Path(__file__).resolve().parents[2]
ICO = ROOT / "examples" / "quickstart" / "icosphere.obj"


def _cli() -> str | None:
    from fymesher_mcp import tools

    for cand in tools._candidates():
        if Path(cand).exists():
            return str(cand)
    return None


def test_parse_bake_maps_internal_and_reference():
    assert meshing.parse_bake_maps("basecolor, normal, ao, bent_normal, curvature", engine="internal") == [
        "basecolor", "normal", "ao", "bent_normal", "curvature"
    ]
    # 'color' maps cleanly to 'basecolor' for the Blender reference baker
    assert meshing.parse_bake_maps("color,normal,ao,metalrough", engine="reference") == [
        "basecolor", "normal", "ao", "metalrough"
    ]
    with pytest.raises(ValueError, match="only supported by 'Bake \\(internal\\)'"):
        meshing.parse_bake_maps("normal,bent_normal", engine="reference")
    for bad in ("", "   ", "normal,not_a_map"):
        with pytest.raises(ValueError):
            meshing.parse_bake_maps(bad, engine="internal")


def test_bake_internal_and_reference_cmd(tmp_path):
    cmd = meshing.bake_internal_cmd(
        "fym", "hi.glb", "lo.glb", "out_dir",
        size=1024, maps=("basecolor", "normal", "ao", "metalrough"),
        margin_px=8, cage="survey", rays=32, normal_y="directx", backend="gpu",
        orm=True, match_by_name=True, udim=True,
    )
    assert cmd == [
        "fym", "bake", "--high", "hi.glb", "--low", "lo.glb", "-o", "out_dir",
        "--size", "1024", "--maps", "basecolor,normal,ao,metalrough",
        "--margin-px", "8", "--cage", "survey", "--rays", "32",
        "--normal-y", "directx", "--backend", "gpu", "--orm", "--match-by-name", "--udim",
    ]
    # Reference command line (`survey` gracefully degrades to `auto` for bake.py)
    rcmd = meshing.bake_reference_cmd(
        "py3", ROOT, "hi.glb", "lo.glb", "ref_out",
        size=1024, maps=("basecolor", "normal", "ao", "metalrough"),
        margin_px=8, cage="survey", samples=16, orm=True,
    )
    assert rcmd == [
        "py3", str(ROOT / "scripts/bake/bake.py"),
        "--high", "hi.glb", "--low", "lo.glb", "--out", "ref_out",
        "--size", "1024", "--maps", "basecolor,normal,ao,metalrough",
        "--margin-px", "8", "--cage", "auto", "--samples", "16", "--orm",
    ]
    with pytest.raises(ValueError, match="ORM packing"):
        meshing.bake_internal_cmd("fym", "h.glb", "l.glb", "o", maps=("normal", "ao"), orm=True)
    with pytest.raises(ValueError, match="scripts/bake/bake.py"):
        meshing.bake_reference_cmd("py3", tmp_path, "h.glb", "l.glb", "o")


def test_bake_margin_follows_the_cli_default_when_untouched(tmp_path):
    """GLM-D9F / audit D9 P3-3: the add-on used to pin `--margin-px 8`, so a bake at >= 1024 px kept the mip-3
    gutter while the CLI default is 16 (FYM-BK5). The panel default (-1 = not set) omits the flag so each engine
    applies its own default; a value the user set is passed through unchanged."""
    common = dict(size=1024, maps=("basecolor", "normal"), cage="auto")

    def internal(margin_px):
        return meshing.bake_internal_cmd("fym", "hi.glb", "lo.glb", "out", margin_px=margin_px, **common)

    def reference(margin_px):
        return meshing.bake_reference_cmd("py3", ROOT, "hi.glb", "lo.glb", "out", margin_px=margin_px, **common)

    # untouched -> no flag at all (the CLI applies 16 at 1024 px, bake.py its own 8)
    for unset in (meshing.BAKE_MARGIN_DEFAULT, None, -1):
        assert "--margin-px" not in internal(unset)
        assert "--margin-px" not in reference(unset)
    # set -> the value the user chose, right before --cage like before
    for set_to in (0, 4, 16, 256):
        i = internal(set_to)
        assert i[i.index("--margin-px"):i.index("--margin-px") + 2] == ["--margin-px", str(set_to)]
        assert i[i.index("--cage") - 2:i.index("--cage")] == ["--margin-px", str(set_to)]
        r = reference(set_to)
        assert r[r.index("--margin-px") + 1] == str(set_to)
    with pytest.raises(ValueError, match="margin must be 0..256"):
        internal(-2)
    with pytest.raises(ValueError, match="margin must be 0..256"):
        internal(257)


def test_panel_bake_margin_pins_meshing_default():
    """FYM-D9P P3-1: the panel property (parsed without bpy) must register the sentinel as default and min, so
    reverting it to `default=8` (the pre-D9F value) turns this red."""
    import ast

    src = (ROOT / "blender_addon" / "fymesher_blender" / "mesh_panel.py").read_text(encoding="utf-8")
    call = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.keyword) and node.arg == "bake_margin" and isinstance(node.value, ast.Call):
            call = node.value
    assert call is not None, "bake_margin property not found in mesh_panel.py"
    kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords if k.arg in ("default", "min", "max")}
    assert kw["default"] == meshing.BAKE_MARGIN_DEFAULT == -1
    assert kw["min"] == meshing.BAKE_MARGIN_DEFAULT
    assert kw["max"] == 256


def test_reference_bake_validates_effective_default_margin(tmp_path):
    """FYM-D9P P3-2: bake.py defaults to 8 px and refuses margin > size//4. The reference command builder must
    check that effective default when the margin is unset (still omitting the flag when valid) and an explicit
    margin as before; nothing is clamped."""
    for unset in (meshing.BAKE_MARGIN_DEFAULT, None):
        for size in (16, 31):  # size//4 = 4, 7 < 8
            with pytest.raises(ValueError, match=r"size/4 \(%d\)" % (size // 4)):
                meshing.bake_reference_cmd("py3", ROOT, "h.glb", "l.glb", "o", size=size, margin_px=unset)
        for size in (32, 1024):  # size//4 = 8, 256 >= 8
            cmd = meshing.bake_reference_cmd("py3", ROOT, "h.glb", "l.glb", "o", size=size, margin_px=unset)
            assert "--margin-px" not in cmd
    # explicit values are used as given: 0 is valid at any size, an explicit valid margin passes at size 16
    cmd = meshing.bake_reference_cmd("py3", ROOT, "h.glb", "l.glb", "o", size=16, margin_px=0)
    assert cmd[cmd.index("--margin-px") + 1] == "0"
    cmd = meshing.bake_reference_cmd("py3", ROOT, "h.glb", "l.glb", "o", size=16, margin_px=4)
    assert cmd[cmd.index("--margin-px") + 1] == "4"
    with pytest.raises(ValueError, match="size/4"):
        meshing.bake_reference_cmd("py3", ROOT, "h.glb", "l.glb", "o", size=16, margin_px=5)
    # the internal engine has its own default and is not subject to the reference rule
    assert "--margin-px" not in meshing.bake_internal_cmd("fym", "h.glb", "l.glb", "o", size=16)


def test_bake_material_map_slots_and_summary(tmp_path):
    for fname in ("basecolor.png", "normal.png", "orm.png", "height.png"):
        (tmp_path / fname).write_bytes(b"png")
    rep = {
        "size": 1024,
        "normal_y": "directx",
        "backend_used": "gpu",
        "adapter_name": "Test Adapter",
        "maps": {
            "basecolor": {"hit_share": 0.995},
            "normal": {"hit_share": 0.995},
            "ao": {"hit_share": 0.995},
            "metalrough": {"hit_share": 0.995},
            "height": {"hit_share": 0.995},
        },
        "material": {"metallic_factor": 0.0, "roughness_factor": 0.65, "emissive_factor": [0.0, 0.0, 0.0]},
        "seconds": 0.42,
    }
    slots = meshing.bake_material_map_slots(tmp_path, rep)
    assert slots["basecolor"]["colorspace"] == "sRGB"
    assert slots["normal"] == {"path": str(tmp_path / "normal.png"), "colorspace": "Non-Color", "normal_y": "directx"}
    assert slots["metalrough"]["is_orm"] is True
    assert slots["ao"]["from_orm"] is True
    assert [e["map"] for e in slots["extra"]] == ["height"]
    line = meshing.bake_result_summary(rep, "internal")
    assert "Bake (internal, gpu (Test Adapter)): 5 maps @ 1024 px, hit 99.5%, 0.4 s" == line


def test_real_cli_bake_internal_cmd(tmp_path, meshfile, pngfile):
    cli = _cli()
    if cli is None:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")
    low_dec = tmp_path / "low_dec.obj"
    low_uv = tmp_path / "low_uv.glb"
    r1 = subprocess.run([cli, "decimate", str(ICO), "-o", str(low_dec), "--target-faces", "200"],
                        capture_output=True, text=True, timeout=300)
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run([cli, "uv", str(low_dec), "-o", str(low_uv), "--texture-size", "256", "--margin-px", "4"],
                        capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0, r2.stderr
    bake_out = tmp_path / "baked"
    cmd = meshing.bake_internal_cmd(
        cli, str(ICO), str(low_uv), str(bake_out),
        size=128, maps=("basecolor", "normal", "ao", "height"), margin_px=4, rays=8, backend="cpu",
    )
    r3 = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert r3.returncode == 0, r3.stderr[-800:]
    rep = json.loads((bake_out / "bake_report.json").read_text(encoding="utf-8"))
    slots = meshing.bake_material_map_slots(bake_out, rep)
    assert slots["basecolor"] is not None and slots["normal"] is not None and slots["ao"] is not None
    assert any(e["map"] == "height" for e in slots["extra"])
    # FYM-STR1: the written files, not the report. The low mesh is the 200-face closed decimation, UV'd unchanged
    ld, lu = meshfile(low_dec), meshfile(low_uv)
    assert 150 <= ld.faces <= 200 and ld.boundary_edges == 0 and lu.tris == ld.faces and lu.boundary_edges == 0
    # the maps hold real values: tangent-space normals of a low icosphere baked from the high one point mostly +Z
    # (blue high), and an unoccluded convex surface has AO near white on the covered texels
    nrm = pngfile(slots["normal"]["path"])
    ao = pngfile(slots["ao"]["path"])
    assert nrm.shape[:2] == (128, 128) and ao.shape[:2] == (128, 128)
    assert nrm[..., 2].mean() > 200 and nrm[..., :3].std() > 0.5, (nrm[..., 2].mean(), nrm[..., :3].std())
    assert ao[..., 0].mean() > 200, ao[..., 0].mean()
    # FYM-STR8P (GPT STR5p 34: the pooled RGB std passed a SOLID (128,128,255) normal map — two constant channels
    # around one blue channel already give std ~59 — and height was never decoded): the R/G channels must vary over
    # SPACE (nx/ny change across the surface) and the height map must be decoded and non-constant.
    assert nrm[..., 0].std() > 0.5 or nrm[..., 1].std() > 0.5, \
        (nrm[..., 0].std(), nrm[..., 1].std(), "the normal map is spatially constant")
    height = pngfile(next(e["path"] for e in slots["extra"] if e["map"] == "height"))
    assert height.shape[:2] == (128, 128) and height[..., 0].std() > 0.5, \
        (height.shape, float(height[..., 0].std()), "the height map is missing or constant")
