"""Skip-free unit tests for `scripts/bench/baselines/blender_arms.py` using a fake Blender executable (FYM-B1)."""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from baselines import arms as arms_mod  # noqa: E402
from baselines import blender_arms as bl_mod  # noqa: E402


def _make_fake_blender(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "fake_blender.py"
    script.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def test_build_blender_command_uses_orch_res_lease_and_kill_timeout(tmp_path):
    inp = tmp_path / "in.glb"
    out = tmp_path / "out.glb"
    tf = tmp_path / "arm.time"
    for arm in bl_mod.BLENDER_ARMS:
        cmd = bl_mod.build_blender_command(arm, inp, out, 1000, tf, timeout_s=900, use_lease=True)
        assert cmd[:4] == ["orch-res", "run", "blender", "--"]
        assert "/usr/bin/time" in cmd
        assert "timeout" in cmd
        t_idx = cmd.index("timeout")
        assert cmd[t_idx + 1:t_idx + 4] == ["-s", "KILL", "900"]
        assert "-b" in cmd and "--factory-startup" in cmd and "-P" in cmd
        dash = cmd.index("--", 4)
        worker_args = cmd[dash + 1:]
        assert worker_args == ["--arm", arm, "--input", str(inp), "--output", str(out), "--budget", "1000"]

    with pytest.raises(ValueError, match="unknown Blender arm"):
        bl_mod.build_blender_command("bl_bogus", inp, out, 100, tf)
    with pytest.raises(ValueError, match="budget"):
        bl_mod.build_blender_command("bl_collapse", inp, out, 0, tf)


def test_parse_blender_json_ignores_banner_noise():
    noisy = (
        "Blender 5.0.0 (hash abc)\n"
        "Read blend: ...\n"
        f"{bl_mod.JSON_PREFIX}" + json.dumps({"arm": "bl_collapse", "blender_version": "5.0.0", "status": "ok"}) + "\n"
        "Blender quit\n"
    )
    doc = bl_mod.parse_blender_json(noisy)
    assert doc is not None
    assert doc["arm"] == "bl_collapse"
    assert doc["blender_version"] == "5.0.0"
    assert bl_mod.parse_blender_json("no json here") is None


def test_fake_blender_ok_not_applicable_error_missing_and_timeout(tmp_path, monkeypatch):
    fake_bl = _make_fake_blender(
        tmp_path,
        """
import json, sys, time
from pathlib import Path
args = sys.argv[sys.argv.index("--") + 1:]
kv = {args[i]: args[i + 1] for i in range(0, len(args), 2)}
arm = kv["--arm"]
out = Path(kv["--output"])
mode = Path(kv["--input"]).stem
if mode == "ok":
    out.write_bytes(b"glTF_fake_bytes")
    print("Blender 5.0.1 Fake")
    print("FYMESHER_BLENDER_JSON:" + json.dumps({
        "arm": arm, "blender_version": "5.0.1", "status": "ok", "tris_out": int(kv["--budget"])
    }))
    sys.exit(0)
elif mode == "na":
    print("FYMESHER_BLENDER_JSON:" + json.dumps({
        "arm": arm, "blender_version": "5.0.1", "status": "not_applicable", "error": "unsubdiv did not reduce mesh"
    }))
    sys.exit(3)
elif mode == "missing":
    print("FYMESHER_BLENDER_JSON:" + json.dumps({
        "arm": arm, "blender_version": "5.0.1", "status": "ok"
    }))
    sys.exit(0)
elif mode == "timeout":
    time.sleep(5)
    sys.exit(0)
else:
    print("FYMESHER_BLENDER_JSON:" + json.dumps({
        "arm": arm, "blender_version": "5.0.1", "status": "arm_error", "error": "quadriflow boom"
    }))
    print("quadriflow boom", file=sys.stderr)
    sys.exit(2)
""",
    )
    out_root = tmp_path / "bench_out"
    out_root.mkdir()
    monkeypatch.setenv("BLENDER_BIN", str(fake_bl))
    monkeypatch.setenv("FYMESHER_BLENDER_NO_LEASE", "1")

    for name in ("ok", "na", "missing", "fail", "timeout"):
        (tmp_path / f"{name}.glb").write_bytes(b"in")

    # 1. ok path through arms.run_arm dispatch
    r_ok = arms_mod.run_arm(
        "bl_collapse", tmp_path / "ok.glb", 500, out_root, ("outputs", "ok", "bl_collapse", "b500"),
        fymesher_bin="fymesher", timeout_s=30,
    )
    assert r_ok["rc"] == 0
    assert r_ok["status"] == "ok"
    assert r_ok["candidate"] is not None and Path(r_ok["candidate"]).is_file()
    assert r_ok["module_version"] == "bl_collapse@blender-5.0.1"
    assert r_ok["run_json"] is not None and Path(r_ok["run_json"]).is_file()
    assert r_ok["wall_s"] >= 0.0
    assert r_ok["peak_kb"] is not None and r_ok["peak_kb"] > 0

    # 2. not_applicable path (bl_unsubdiv)
    r_na = arms_mod.run_arm(
        "bl_unsubdiv", tmp_path / "na.glb", 500, out_root, ("outputs", "na", "bl_unsubdiv", "b500"),
        fymesher_bin="fymesher", timeout_s=30,
    )
    assert r_na["rc"] == 3
    assert r_na["status"] == "not_applicable"
    assert r_na["candidate"] is None
    assert "unsubdiv" in r_na["error"]

    # 3. missing_output path
    r_miss = arms_mod.run_arm(
        "bl_planar", tmp_path / "missing.glb", 500, out_root, ("outputs", "miss", "bl_planar", "b500"),
        fymesher_bin="fymesher", timeout_s=30,
    )
    assert r_miss["rc"] == 0
    assert r_miss["status"] == "missing_output"
    assert r_miss["candidate"] is None

    # 4. arm_error path
    r_fail = arms_mod.run_arm(
        "bl_quadriflow", tmp_path / "fail.glb", 500, out_root, ("outputs", "fail", "bl_quadriflow", "b500"),
        fymesher_bin="fymesher", timeout_s=30,
    )
    assert r_fail["rc"] == 2
    assert r_fail["status"] == "arm_error"
    assert r_fail["candidate"] is None
    assert "quadriflow boom" in r_fail["error"]

    # 5. timeout path (1s timeout kills 5s sleep)
    r_to = arms_mod.run_arm(
        "bl_voxel", tmp_path / "timeout.glb", 500, out_root, ("outputs", "to", "bl_voxel", "b500"),
        fymesher_bin="fymesher", timeout_s=1,
    )
    assert r_to["rc"] == 124
    assert r_to["status"] == "timeout"
    assert r_to["candidate"] is None
