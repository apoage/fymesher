"""FYM-BH1v (session 3): the longshot families pick their candidate on `run_fymesher(...)["rc"] == 0`; a CLI run that
exits 4 (FYM-BH1 EXIT_BUDGET_MISSED: the mesh WAS written, over its budget) must therefore be reported as rc 0 with
`budget_missed` kept, or every family arm marks a written candidate as `arm_error`. Any other non-zero exit is
unchanged. Fake CLI only (no build needed)."""
from __future__ import annotations

import importlib.util
import stat
import subprocess
import sys
import types
from pathlib import Path

import pytest

LONGSHOT = Path(__file__).resolve().parents[2] / "longshot"

try:
    import numpy  # noqa: F401  (the repo venv has numpy; `_common` needs it at import)
except ImportError:  # pragma: no cover
    pytest.skip("numpy missing", allow_module_level=True)


def _load_longshot_common():
    """Load longshot `_common` without leaving anything in `sys.modules` or `sys.path` (FYM-FIX145).

    `_common` imports open3d / trimesh for its rendering helpers; `run_fymesher` uses neither, so stand-ins cover the
    ones not already imported, for the duration of this import only. A leftover empty `trimesh` breaks later tests.
    """
    added = [n for n in ("open3d", "trimesh") if n not in sys.modules]
    try:
        for name in added:
            sys.modules[name] = types.ModuleType(name)
        spec = importlib.util.spec_from_file_location("_fym_bh1v_longshot_common", LONGSHOT / "_common.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name in added:
            sys.modules.pop(name, None)


_common = _load_longshot_common()
run_fymesher = _common.run_fymesher


def _fake_cli(tmp_path: Path, code: int) -> str:
    p = tmp_path / f"fake_ls_{code}.py"
    p.write_text(f"#!{sys.executable}\nimport sys\n"
                 "sys.stdout.write('{\"budget_missed\": true}')\n"
                 f"sys.exit({code})\n")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


def test_bh1v_longshot_run_fymesher_reads_exit_4_as_written_over_budget(tmp_path):
    assert getattr(_common, "EXIT_BUDGET_MISSED", None) == 4
    r4 = run_fymesher(_fake_cli(tmp_path, 4), ["quad", "x.obj"], timeout_s=60)
    assert r4["rc"] == 0 and r4["cli_rc"] == 4 and r4["budget_missed"] is True, r4
    r0 = run_fymesher(_fake_cli(tmp_path, 0), ["quad", "x.obj"], timeout_s=60)
    assert r0["rc"] == 0 and r0["cli_rc"] == 0 and r0["budget_missed"] is False, r0
    for code in (2, 3, 101):
        r = run_fymesher(_fake_cli(tmp_path, code), ["quad", "x.obj"], timeout_s=60)
        assert r["rc"] == code and r["cli_rc"] == code and r["budget_missed"] is False, r


# Run in a fresh interpreter, so the import state is controlled and the pytest process is never touched.
_PROBE = """
import importlib.util, sys, types
import pytest

names = ("open3d", "trimesh", "_common")
assert not [n for n in names if n in sys.modules], "probe is not cold"
host = {}
if sys.argv[2] == "warm":
    for n in names:
        host[n] = sys.modules[n] = types.ModuleType(n)
        host[n].load = host[n].run_fymesher = object()
loads = {n: m.load for n, m in host.items()}
path_before = list(sys.path)

spec = importlib.util.spec_from_file_location("_fym_bh1v_probe", sys.argv[1])
spec.loader.exec_module(importlib.util.module_from_spec(spec))

leaked = [n for n in names if sys.modules.get(n) is not host.get(n)]
assert not leaked, f"sys.modules changed by the import: {leaked}"
assert all(m.load is loads[n] for n, m in host.items()), "host module `load` changed"
assert sys.path == path_before, f"sys.path changed: {[p for p in sys.path if p not in path_before]}"
"""


@pytest.mark.parametrize("state", ["cold", "warm"])
def test_fix145_importing_this_module_leaves_import_state_unchanged(state):
    proc = subprocess.run([sys.executable, "-B", "-c", _PROBE, str(Path(__file__).resolve()), state],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
