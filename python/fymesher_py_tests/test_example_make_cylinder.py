"""examples/guides/make_cylinder.py: a flag is never taken as the output file name (D3 P3: `--help` wrote a file named
`--help`); the plain call still writes the documented 1202-vertex / 2400-triangle cylinder."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "examples/guides/make_cylinder.py"


def run(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=cwd, timeout=60)


def test_help_prints_usage_and_writes_nothing(tmp_path):
    for flag in ("--help", "-h"):
        r = run(tmp_path, flag)
        assert r.returncode == 0, r.stderr
        assert "Usage:" in r.stdout
    assert list(tmp_path.iterdir()) == []


def test_unknown_flag_or_no_argument_is_exit_2(tmp_path):
    for args in (("-x",), ()):
        r = run(tmp_path, *args)
        assert r.returncode == 2 and "Usage:" in r.stderr, (args, r.stdout, r.stderr)
    assert list(tmp_path.iterdir()) == []


def test_plain_call_writes_the_documented_cylinder(tmp_path):
    r = run(tmp_path, "cyl.obj")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "cyl.obj: 1202 vertices, 2400 triangles"
    lines = (tmp_path / "cyl.obj").read_text().splitlines()
    assert sum(ln.startswith("v ") for ln in lines) == 1202 and sum(ln.startswith("f ") for ln in lines) == 2400
