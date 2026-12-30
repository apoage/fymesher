"""FYM-T43 (A1-3): the feature edge lists the bindings return are sorted and equal across PROCESSES.

The edges come out of a HashSet whose iteration order depends on std's per-process hasher seed, so one process can never
show an order dependence: two fresh interpreters are run and their outputs compared."""

import subprocess
import sys

import pytest

fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
pytestmark = pytest.mark.skipif(not hasattr(fymesher, "feature_edges_voting"),
                                reason=f"installed fymesher wheel predates feature_edges_voting: {fymesher.__file__}")

SCRIPT = r"""
import json, numpy as np, fymesher
V = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)], dtype=float)
F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
              [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], dtype=np.int64)
print(json.dumps({"dihedral": fymesher.feature_edges(V, F, 35.0).tolist(),
                  "voting": fymesher.feature_edges_voting(V, F).tolist()}))
"""


def run_once():
    r = subprocess.run([sys.executable, "-I", "-c", SCRIPT], capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_edge_lists_are_sorted_and_equal_in_three_processes():
    outs = [run_once() for _ in range(3)]
    assert outs[0] == outs[1] == outs[2]
    import json
    d = json.loads(outs[0])
    # FYM-STR8P (GPT STR5p 36: `>= 12 entries` + sorted passed twelve duplicates of one edge and an empty voting
    # list): the cube's feature edges are EXACTLY its 12 axis edges (vertex ids differ in bit 1, 2 or 4), each once,
    # and the voting list is the same non-empty set — not a filtered echo.
    edges = {tuple(sorted(e)) for e in d["dihedral"]}
    assert len(d["dihedral"]) == 12 and len(edges) == 12, (len(d["dihedral"]), len(edges))
    assert edges == {(v, v ^ k) for v in range(8) for k in (1, 2, 4) if v < (v ^ k)}, sorted(edges)
    vedges = {tuple(sorted(e)) for e in d["voting"]}
    assert len(d["voting"]) == len(vedges) == 12 and vedges == edges, (len(d["voting"]), len(vedges), len(edges))
    for k in ("dihedral", "voting"):
        assert d[k] == sorted(d[k]), k
