"""FYM-POLISH7: run_checked must not die with UnicodeDecodeError on non-UTF-8 CLI output."""

from __future__ import annotations

import sys

import pytest

from fymesher_blender import commands


def test_run_checked_nonutf8_stderr_gives_runtime_error():
    code = "import sys; sys.stderr.buffer.write(b'bad \\xff\\xfe byte\\n'); sys.exit(2)"
    with pytest.raises(RuntimeError) as ei:
        commands.run_checked([sys.executable, "-c", code], timeout_s=60)
    assert "exit 2" in str(ei.value)


def test_run_checked_nonutf8_stdout_exit0_returns_none_doc():
    code = "import sys; sys.stdout.buffer.write(b'\\xff\\xfe not json')"
    doc, res = commands.run_checked([sys.executable, "-c", code], timeout_s=60)
    assert doc is None and res.returncode == 0
