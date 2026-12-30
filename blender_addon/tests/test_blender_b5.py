"""Opt-in headless Blender test for FYM-B5 (the Mesh panel on big meshes: progress through each operator, Cancel
mid-run, stalled reader, tick cost, Diagnose overlay, pre-pass / generated refusals, Mesh from FILE + reduced import,
export time): runs blender_b5_suite.py.

Marked `blender` so the default `pytest` never launches Blender without the lease:
  orch-res run blender -- env FYMESHER_BIN=<cli with diagnose> FYMESHER_PYTHON=<python with numpy + scipy> \\
    timeout -s KILL 900 python -m pytest -m blender -rs blender_addon/tests/test_blender_b5.py
Needs a CLI with `diagnose` (FYM-DG1) and `--progress` (FYM-P1); the public bunny / armadillo checks need
~/.cache/fymesher-bench/raw (or $FYM_BENCH) and are listed as missing otherwise.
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_b5_suite.py"
CORE = ("cli", "progress_decimate", "progress_decimate_keepuv", "progress_voxel", "progress_quad", "progress_uv",
        "progress_clean", "prepass_keep_uv_refused", "prepass_decimate_on_runs", "prepass_quad_follows_the_cli",
        "generated_needs_route_consolidate", "export_measured", "no_job_left")
BENCH_CHECKS = ("diagnose_overlay", "diagnose_toggle", "diagnose_rerun_replaces", "diagnose_closed_mesh",
                "cancel_mid_run", "stalled_reader_catches_up", "tick_under_100ms", "use_file_anchor",
                "file_decimate_reduced_import", "file_diagnose")


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_b5_suite(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_B5_TEST_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    env.pop("FYM_B5_ONLY", None)
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
                         capture_output=True, text=True, env=env, timeout=900)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "B5_SUITE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "b5_suite_report.json").read_text(encoding="utf-8"))
    checks = rep["checks"]
    assert all(v["ok"] for v in checks.values()), [k for k, v in checks.items() if not v["ok"]]
    for name in CORE:
        assert checks.get(name, {}).get("ok"), name
    bench = Path(os.environ.get("FYM_BENCH") or Path.home() / ".cache" / "fymesher-bench" / "raw")
    if (bench / "stanford-armadillo").is_dir() and (bench / "stanford-bunny").is_dir():
        for name in BENCH_CHECKS:
            assert checks.get(name, {}).get("ok"), name
