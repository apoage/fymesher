"""Opt-in headless Blender integration test for FYM-BK3 Stage S7 ('Bake (internal)' + 'Bake (Blender, reference)'):
runs blender_bk3_suite.py under the `blender` marker.

Run with:
  orch-res run blender -- env FYMESHER_BIN=<cli> FYMESHER_PYTHON=<python> \\
    timeout -s KILL 900 prlimit --as=10000000000 python -m pytest -m blender -rs blender_addon/tests/test_blender_bk3.py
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_bk3_suite.py"


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_bk3_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")
    buser = tmp_path / "blender_user"
    for sub in ("config", "scripts", "datafiles", "xdg_config", "xdg_cache"):
        (buser / sub).mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        FYMESHER_BIN=cli,
        FYM_BK3_TEST_OUT=str(tmp_path),
        BLENDER_USER_RESOURCES=str(buser),
        BLENDER_USER_CONFIG=str(buser / "config"),
        BLENDER_USER_SCRIPTS=str(buser / "scripts"),
        BLENDER_USER_DATAFILES=str(buser / "datafiles"),
        XDG_CONFIG_HOME=str(buser / "xdg_config"),
        XDG_CACHE_HOME=str(buser / "xdg_cache"),
    )
    res = subprocess.run(
        [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "BK3_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "bk3_suite_report.json").read_text(encoding="utf-8"))
    checks = rep["checks"]
    assert all(v["ok"] for v in checks.values()), [k for k, v in checks.items() if not v["ok"]]
