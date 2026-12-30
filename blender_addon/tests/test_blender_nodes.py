"""Opt-in headless Blender tests for FYM-N1 (Attributes, Fymesher Nodes, Geometry Nodes groups, Demo).

Marked `blender` so default `pytest` (`addopts = -m "not blender"`) never launches Blender without the lease.
Run under the machine-wide Blender lease:
  orch-res run blender -- env FYMESHER_BIN=<cli> timeout -s KILL 900 \\
    python -m pytest -m blender -rs blender_addon/tests/test_blender_nodes.py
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_nodes_suite.py"
DEMO = ROOT / "blender_addon" / "demo_nodes.py"


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_nodes_and_attributes_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_NODES_TEST_OUT=str(tmp_path))
    res = subprocess.run(
        [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-1500:]
    assert "NODES_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "nodes_suite_report.json").read_text(encoding="utf-8"))
    failed = [k for k, v in rep["checks"].items() if not v["ok"]]
    assert not failed and len(rep["checks"]) >= 14, f"failed={failed}"


@pytest.mark.blender
def test_blender_nodes_demo_headless(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli)
    res = subprocess.run(
        [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(DEMO), "--", "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-1500:]
    assert "DEMO RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "demo_report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "PASS"
    assert rep["node_vs_cli"]["byte_identical_obj"] is True
    assert rep["node_vs_cli"]["max_vertex_dist"] == 0.0
    assert rep["protect_decimate"]["protected_region_tris_with"] > rep["protect_decimate"]["protected_region_tris_without"]
