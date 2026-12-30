"""Runs tests/blender/smoke_m4_v01.py inside headless Blender. OPT-IN: marked `blender`, deselected by pytest.ini
(`addopts = -m "not blender"`), so a plain `pytest` (CI, gates) never starts Blender. Run it with
`orch-res run blender -- env FYMESHER_BIN=<cli> python -m pytest -m blender -rs blender_addon/tests/test_blender_smoke.py`.

Blender: $BLENDER, else `blender` on PATH. CLI: same lookup as the MCP tests (fymesher_mcp.tools._candidates:
$FYMESHER_BIN > <repo>/target/release/fymesher > $CARGO_TARGET_DIR/{release,debug}/fymesher > PATH).
Either missing -> a skip with the reason (never a silent pass)."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from fymesher_mcp import tools

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "tests" / "blender" / "smoke_m4_v01.py"


def find_cli():
    """First existing CLI in the MCP lookup order, or None."""
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


def test_cli_lookup_order_matches_mcp(monkeypatch, tmp_path):
    mk = lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(""))[1] or str(p)
    explicit = mk(tmp_path / "explicit" / "fymesher")
    repo = tmp_path / "repo"
    repo_rel = mk(repo / "target" / "release" / "fymesher")
    tdir = tmp_path / "tgt"
    rel, dbg = mk(tdir / "release" / "fymesher"), mk(tdir / "debug" / "fymesher")
    monkeypatch.setattr(tools, "REPO", repo)
    monkeypatch.setenv("FYMESHER_BIN", explicit)
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tdir))
    monkeypatch.setenv("PATH", "")
    assert find_cli() == explicit
    monkeypatch.delenv("FYMESHER_BIN", raising=False)
    assert find_cli() == repo_rel  # <repo>/target/release beats $CARGO_TARGET_DIR/release (GLM-R10 P3-3 / W2)
    monkeypatch.setenv("FYMESHER_BIN", str(tmp_path / "missing"))
    assert find_cli() == repo_rel  # a non-existent FYMESHER_BIN falls through to <repo>/target/release
    os.remove(repo_rel)
    assert find_cli() == rel
    os.remove(rel)
    assert find_cli() == dbg


@pytest.mark.blender
def test_blender_smoke_m4(tmp_path):
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH): add-on smoke not run")
    cli = find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN, build target/release, or put it on PATH): the smoke's preview/remesh need it")
    env = dict(os.environ, FYMESHER_BIN=cli, FYM_SMOKE_OUT=str(tmp_path))
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(SMOKE)],
                         capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-1000:]
    assert "SMOKE RESULT PASS" in res.stdout
    rep = json.loads((tmp_path / "smoke_report_v01.json").read_text())
    failed = [k for k, v in rep["checks"].items() if not v["ok"]]
    assert not failed and len(rep["checks"]) >= 15


@pytest.mark.blender
def test_blender_addon_smoke(tmp_path):
    """tests/blender/smoke_addon.py: install from zip, classes + documented names, remesh vs CLI hash, recipes, unregister."""
    blender = os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        pytest.skip("Blender not found (set BLENDER or put `blender` on PATH): add-on smoke not run")
    cli = find_cli()
    if not cli:
        pytest.skip("fymesher CLI not found (set FYMESHER_BIN): the remesh and recipe checks need it")
    script = ROOT / "tests" / "blender" / "smoke_addon.py"
    env = dict(os.environ, FYMESHER_BIN=cli, TMPDIR=str(tmp_path))
    res = subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script)],
                         capture_output=True, text=True, env=env, timeout=600)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-1000:]
    assert "SMOKE RESULT PASS (" in res.stdout and " 0 skip)" in res.stdout
