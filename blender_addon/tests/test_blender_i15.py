"""Opt-in headless Blender test for FYM-I15: the Mesh panel's router box with 'Generated mesh' on runs
`route.py --consolidate on` ('On', FYM-R6) on a public generated model (the consolidation arm wins, the result imports,
progress events stream), 'Auto' passes `--consolidate auto` (route.json records the layers rule, FYM-R6), Cancel during the consolidation candidate leaves nothing behind, and with the box off the panel's call
has no --consolidate. Runs blender_i15_router_generated.py.

Marked `blender` so the default `pytest` never launches Blender without the lease:
  orch-res run blender -- env FYMESHER_BIN=<cli> FYMESHER_PYTHON=<python with numpy + scipy> \\
    timeout -s KILL 900 python -m pytest -m blender -rs blender_addon/tests/test_blender_i15.py
Needs ~/.cache/fymesher-bench/raw (or $FYM_BENCH) with arena-triposr-baby-penguin (public) and Blender's hard
address-space limit >= 12 GB (the router's own `prlimit` on its CLI calls).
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
SUITE = ROOT / "blender_addon" / "tests" / "blender_i15_router_generated.py"
CHECKS = ("setup", "generated_on_fires_consolidation_arm", "generated_auto_passes_consolidate_auto_layers_rule",
          "cancel_during_consolidation_candidate",
          "generated_off_penguin", "no_job_left")


def _find_cli() -> str | None:
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


@pytest.mark.blender
def test_blender_i15_router_generated(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH)")
    cli = _find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH)")
    bench = Path(os.environ.get("FYM_BENCH") or Path.home() / ".cache" / "fymesher-bench" / "raw")
    if not (bench / "arena-triposr-baby-penguin" / "a_baby_penguin.glb").is_file():
        pytest.skip(f"public model arena-triposr-baby-penguin not under {bench}")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_I15_OUT=str(tmp_path),
               BLENDER_USER_RESOURCES=str(tmp_path / "blender_user"))
    env.pop("FYM_I15_ONLY", None)
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(SUITE)],
                         capture_output=True, text=True, env=env, timeout=900)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-1500:]
    assert "I15_SUITE RESULT PASS" in res.stdout
    checks = json.loads((tmp_path / "i15_report.json").read_text(encoding="utf-8"))["checks"]
    assert all(v["ok"] for v in checks.values()), [k for k, v in checks.items() if not v["ok"]]
    for name in CHECKS:
        assert checks.get(name, {}).get("ok"), name
