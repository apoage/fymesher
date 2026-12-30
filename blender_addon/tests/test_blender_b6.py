"""Opt-in headless Blender test for FYM-B6 (the fast mesh bridge): runs blender_b6_suite.py.

Marked `blender` so the default `pytest` never launches Blender without the lease:
  orch-res run blender -- env FYMESHER_BIN=<cli> timeout -s KILL 900 \\
    python -m pytest -m blender -rs blender_addon/tests/test_blender_b6.py
Models: public Khronos glTF samples + Stanford scans from $FYM_BENCH (default ~/.cache/fymesher-bench/raw).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from fymesher_mcp import tools

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "blender_addon" / "tests" / "blender_b6_suite.py"


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_b6_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_B6_TEST_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    env.pop("FYM_B6_ONLY", None)
    env.pop("FYMESHER_LEGACY_BRIDGE", None)
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
                         capture_output=True, text=True, env=env, timeout=900)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "B6_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "b6_suite_report.json").read_text(encoding="utf-8"))
    failed = [k for k, v in rep["checks"].items() if not v["ok"]]
    assert not failed and len(rep["checks"]) >= 22, f"failed={failed}"
    for name in ("exact_synthetic_2M", "exact_quads_ngon", "exact_coverage_multi_material_multi_uv",
                 "no_per_element_loops_line_events", "no_per_element_loops_time_bound", "legacy_bridge_preference",
                 "panel_geometry_box_ply_foreach", "panel_attribute_box_native_glb", "panel_diagnose_overlay_native",
                 "panel_file_reduced_preview_fast", "quads_arrive_as_quads", "transform_local_ply_world_glb",
                 "modifiers_evaluated_vs_base"):
        assert rep["checks"][name]["ok"], name
    assert sum(1 for k in rep["checks"] if k.startswith("exact_") and k != "exact_coverage_multi_material_multi_uv") >= 10
