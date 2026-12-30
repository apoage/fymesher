"""The root conftest.py prints how to run the opt-in Blender smoke when it was deselected.

Every inner pytest here runs with a `blender` shim as $BLENDER and first on PATH (plus a dummy FYMESHER_BIN, so the
smoke would not skip on a missing CLI): the shim records each call, and every test asserts it was never called. An
inner `-m blender` overrides the default addopts (-m "not blender"), so it may only COLLECT the smoke, never run it:
a plain `pytest` must never start Blender without the machine-wide lease (REV-FYM-T16t M1)."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HINT = "1 blender test(s) deselected (opt-in): run orch-res run blender -- env FYMESHER_BIN=<cli> python -m pytest -m blender"


def _pytest(tmp_path, *args):
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir(exist_ok=True)
    log = tmp_path / "blender_calls.log"
    shim = shim_dir / "blender"
    shim.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\nexit 1\n')
    shim.chmod(0o755)
    env = dict(os.environ, BLENDER=str(shim), FYMESHER_BIN=str(shim),
               PATH=str(shim_dir) + os.pathsep + os.environ.get("PATH", ""))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                       cwd=ROOT, capture_output=True, text=True, timeout=300, env=env)
    assert not log.exists(), "inner pytest started Blender: " + log.read_text() + r.stdout[-2000:]
    return r


def test_explicit_node_id_deselected_prints_hint(tmp_path):
    r = _pytest(tmp_path, "blender_addon/tests/test_blender_smoke.py::test_blender_smoke_m4")
    assert r.returncode == 5, r.stdout + r.stderr  # nothing selected
    assert HINT in r.stdout, r.stdout


def test_hint_absent_when_nothing_deselected(tmp_path):
    r = _pytest(tmp_path, "blender_addon/tests/test_guides_io.py")
    assert r.returncode == 0 and "deselected (opt-in)" not in r.stdout, r.stdout


def test_hint_absent_when_blender_marker_selected(tmp_path):
    # collect only: `-m blender` selects the real smoke, and running it here would start Blender (REV-FYM-T16t M1)
    r = _pytest(tmp_path, "-m", "blender", "--collect-only", "blender_addon/tests/test_blender_smoke.py")
    assert r.returncode == 0 and "test_blender_smoke_m4" in r.stdout, r.stdout + r.stderr
    assert "deselected (opt-in)" not in r.stdout, r.stdout


def test_hint_names_bake_blender_files_when_deselected(tmp_path):
    """FYM-RT5v + E7: scripts/bake takes the blender lease itself, so the deselect hint must name bake's Blender files
    without wrapping them in `orch-res run blender --` (which deadlocks on a single lease slot)."""
    r = _pytest(tmp_path, "--collect-only", "scripts/bake")
    assert r.returncode == 0, r.stdout + r.stderr
    hint_lines = [ln for ln in r.stdout.splitlines() if "blender test(s) deselected (opt-in):" in ln]
    assert len(hint_lines) == 1, r.stdout
    hint = hint_lines[0]
    assert "scripts/bake/test_bake.py" in hint and "scripts/bake/test_bake_pbr.py" in hint, hint
    assert "orch-res run blender --" not in hint, hint
    assert "do not wrap in orch-res" in hint, hint


def test_hint_separates_self_leased_and_lease_wrapped_files(tmp_path):
    """E7: when both add-on tests (need orch-res) and bake/lod tests (self-leased) are deselected, only the add-on
    tests are wrapped in `orch-res run blender --`."""
    r = _pytest(
        tmp_path,
        "--collect-only",
        "blender_addon/tests/test_blender_smoke.py",
        "scripts/bake/test_bake.py",
        "scripts/lod/test_make_lods.py",
    )
    assert r.returncode == 0, r.stdout + r.stderr
    hint_lines = [ln for ln in r.stdout.splitlines() if "blender test(s) deselected (opt-in):" in ln]
    assert len(hint_lines) == 1, r.stdout
    hint = hint_lines[0]
    wrapped, sep, self_leased = hint.partition("; and ")
    assert sep, hint
    assert "orch-res run blender --" in wrapped and "blender_addon/tests/test_blender_smoke.py" in wrapped, hint
    assert "scripts/bake/test_bake.py" not in wrapped and "scripts/lod/test_make_lods.py" not in wrapped, hint
    assert "orch-res run blender --" not in self_leased, hint
    assert "scripts/bake/test_bake.py" in self_leased and "scripts/lod/test_make_lods.py" in self_leased, hint
