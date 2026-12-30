"""Opt-in headless Blender test for FYM-B4 (the Mesh panel: each box once, Live debounce / replace, Cancel, the face
guard, exit 3, the compare helpers, the Check): runs blender_b4_suite.py.

Marked `blender` so the default `pytest` never launches Blender without the lease:
  orch-res run blender -- env FYMESHER_BIN=<cli> FYMESHER_PYTHON=<python with numpy + scipy> timeout -s KILL 900 \\
    python -m pytest -m blender -rs blender_addon/tests/test_blender_b4.py
Optional: FYM_B4_QUADRIFLOW_CLI (a CLI built --features quadriflow) + FYMESHER_QUADRIFLOW (upstream executable).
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_b4_suite.py"


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_b4_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_B4_TEST_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    env.pop("FYM_B4_ONLY", None)
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
                         capture_output=True, text=True, env=env, timeout=900)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "B4_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "b4_suite_report.json").read_text(encoding="utf-8"))
    failed = [k for k, v in rep["checks"].items() if not v["ok"]]
    assert not failed and len(rep["checks"]) >= 24, f"failed={failed}"
    for box in ("voxel", "decimate_keep_uvs", "quad_greedy", "quad_flow", "clean", "uv", "consolidate", "lod",
                "fsearch"):
        assert rep["checks"][f"box_{box}"]["ok"]
    assert rep["checks"]["live_two_changes_one_result_first_killed"]["ok"]
    assert rep["checks"]["cancel_kills_group_removes_dir"]["ok"]
