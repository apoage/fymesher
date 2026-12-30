"""FYM-V1b: scripts/perf/double_shell_ico.py (the generator of the ds_ico6 / ds_ico8 perf rows) is deterministic
(no seed: two runs give the same bytes) and its meshes give the expected hidden share through the CLI at any
position and scale: 0.97^2 / (1 + 0.97^2) = 0.4848 at the origin, at +1e6 and at x0.001 / x1000."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fymesher_mcp import tools

GEN = Path(__file__).resolve().parents[2] / "scripts" / "perf" / "double_shell_ico.py"
SHARE = 0.97 ** 2 / (1 + 0.97 ** 2)


def _bin() -> str:
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _gen(path, *args):
    r = subprocess.run([sys.executable, "-I", str(GEN), str(path), *map(str, args)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    return path.read_bytes()


def test_generator_is_deterministic_and_documented(tmp_path):
    for ext in ("glb", "obj"):
        a = _gen(tmp_path / f"a.{ext}", 2)
        b = _gen(tmp_path / f"b.{ext}", 2, "--check")
        assert a == b and len(a) > 1000
    r = subprocess.run([sys.executable, "-I", str(GEN), "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "0.4848" in r.stdout and "SUBDIV" in r.stdout.upper()
    r = subprocess.run([sys.executable, "-I", str(GEN), str(tmp_path / "x.ply"), "2"], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 2 and ".glb or .obj" in r.stderr


@pytest.mark.parametrize("args", [(), ("--offset", 1e6, 1e6, 1e6), ("--scale", 1e-3), ("--scale", 1e3)],
                         ids=["origin", "offset1e6", "x0.001", "x1000"])
def test_hidden_share_does_not_depend_on_position_or_scale(tmp_path, args):
    exe = _bin()
    m = tmp_path / "ds3.obj"
    _gen(m, 3, *args)
    r = subprocess.run([exe, "visibility", str(m)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    j = json.loads(r.stdout)
    never = j["hidden_share"]["hidden"][0]
    assert j["faces"] == 2560 and never["faces"] == 1280, never
    assert never["area_share"] == pytest.approx(SHARE, abs=1e-6)
    assert j["params"]["eps_relative"] is True
