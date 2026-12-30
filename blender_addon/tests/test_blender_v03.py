"""Opt-in headless Blender test for FYM-B3 (UV unwrap, consolidate, clean fill / keep_closed, function search, the
watertight record and exit 3 / Allow open, attributes round trip on a rigged fixture): runs blender_v03_suite.py.

Marked `blender` so the default `pytest` (`addopts = -m "not blender"`) never launches Blender without the lease:
  orch-res run blender -- env FYMESHER_BIN=<cli> timeout -s KILL 900 \\
    python -m pytest -m blender -rs blender_addon/tests/test_blender_v03.py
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_v03_suite.py"


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_v03_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_V03_TEST_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
                         capture_output=True, text=True, env=env, timeout=900)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "V03_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "v03_suite_report.json").read_text(encoding="utf-8"))
    failed = [k for k, v in rep["checks"].items() if not v["ok"]]
    assert not failed and len(rep["checks"]) >= 20, f"failed={failed}"
    for op in ("clean", "consolidate", "uv_unwrap"):
        assert rep["checks"][f"attrs_{op}"]["info"]["armature_modifier"] is True
