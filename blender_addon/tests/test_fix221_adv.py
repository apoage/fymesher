"""FYM-FIX221: adversarial-round findings in the add-on: deep GLB trees / deep JSON in fast_io, function search greying."""

from __future__ import annotations

import ast
import json
import struct
import sys
import tracemalloc
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fymesher_blender import commands, fast_io  # noqa: E402


def _glb(path, js: bytes):
    js += b" " * (-len(js) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    return path


def test_glb_deep_node_tree_uses_linear_memory(tmp_path):
    # ADV200 S1: a spine with one leaf per node; a per-entry ancestry tuple costs ~n^2/2 references (> 250 MB here)
    n = 8000
    nodes = []
    for k in range(n):
        leaf, nxt = 2 * k + 1, 2 * k + 2
        nodes += [{"children": [leaf, nxt] if k + 1 < n else [leaf]}, {}]
    p = _glb(tmp_path / "deep.glb", json.dumps({"scenes": [{"nodes": [0]}], "nodes": nodes}).encode())
    tracemalloc.start()
    try:
        g = fast_io.read_glb_full(p)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(g.tris) == 0
    assert peak < 60e6, f"peak {peak / 1e6:.0f} MB"


@pytest.mark.parametrize("read", [fast_io.glb_info, fast_io.read_glb_full])
def test_glb_deeply_nested_json_is_a_value_error(tmp_path, read):
    # ADV200 S5: the callers catch OSError / ValueError only
    p = _glb(tmp_path / "nest.glb", b'{"extras":' + b"[" * 200000 + b"]" * 200000 + b"}")
    with pytest.raises(ValueError, match="nested too deeply"):
        read(p)


def test_function_search_is_primed_so_the_poll_greys_out(tmp_path, monkeypatch):
    # ADV202 S3: with numpy / scipy missing the poll (probe=False) must say so before the first click
    nodeps = tmp_path / "nodeps.py"
    nodeps.write_text(f"#!{sys.executable}\nraise SystemExit(\"ModuleNotFoundError: No module named 'scipy'\")\n")
    nodeps.chmod(0o755)
    monkeypatch.setenv("FYMESHER_PYTHON", str(nodeps))
    monkeypatch.setenv("FYMESHER_REPO", str(ROOT))
    commands.clear_function_search_cache()
    try:
        commands.prime_function_search().join(60)
        ok, why = commands.function_search_status(probe=False)
        assert not ok and "numpy / scipy not importable" in why
    finally:
        commands.clear_function_search_cache()


def test_register_primes_function_search_from_a_timer():
    # cli_ops needs bpy, so it is parsed, not imported
    tree = ast.parse((ROOT / "blender_addon" / "fymesher_blender" / "cli_ops.py").read_text(encoding="utf-8"))
    funcs = {n.name: ast.unparse(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "bpy.app.timers.register(_prime_function_search" in funcs["register"]
    assert "bpy.app.timers.unregister(_prime_function_search)" in funcs["unregister"]
    assert "commands.prime_function_search()" in funcs["_prime_function_search"]
    assert "function_search_status(probe=bpy.app.background)" in ast.unparse(tree)  # no timers in background mode
