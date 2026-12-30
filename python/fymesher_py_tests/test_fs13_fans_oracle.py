"""FYM-FS13fast192: the one-pass incidence build in `region_partial._fans_and_euler` against the reference scan.

The reference below is the earlier implementation (one scan of all faces per vertex), kept as the oracle. It is not under
scripts/structure/, so that it runs in the default collection (everything there is Tier 2)."""
import importlib.util
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[2] / "scripts" / "structure" / "region_partial.py"
_spec = importlib.util.spec_from_file_location("fym_fs13_fans_region_partial", _SRC)
RP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RP)


def _fans_and_euler_reference(F):
    F = np.asarray(F, np.int64)
    fans = {}
    for v in np.unique(F).tolist():
        rows = np.nonzero((F == v).any(1))[0].tolist()
        par = {r: r for r in rows}

        def find(r):
            while par[r] != r:
                par[r] = par[par[r]]
                r = par[r]
            return r
        by_nb = {}
        for r in rows:
            for x in F[r].tolist():
                if x != v:
                    if x in by_nb:
                        par[find(r)] = find(by_nb[x])
                    else:
                        by_nb[x] = r
        fans[v] = len({find(r) for r in rows})
    return fans, len(fans) - len(np.unique(RP._edges_undirected(F), axis=0)) + len(F)


def _soup(rng, k):
    """Random face soup: varied face and vertex counts, sparse / negative ids, repeated ids and degenerate rows."""
    nf = int(rng.integers(0, 60)) if k % 50 else int(rng.integers(200, 600))
    nv = int(rng.integers(1, 2 * nf + 4))
    F = rng.integers(0, nv, size=(nf, 3))
    if k % 3 == 0:
        F = F * int(rng.integers(2, 1000)) - int(rng.integers(0, 500))
    if nf:
        rows = rng.integers(0, nf, size=1 + nf // 8)
        F[rows, 1] = F[rows, 0]                             # (a, a, b)
        rows = rng.integers(0, nf, size=1 + nf // 16)
        F[rows] = F[rows, :1]                               # (a, a, a)
        F[rng.integers(0, nf)] = F[rng.integers(0, nf)]     # duplicated row
    return F


def _same(F):
    fans, x = RP._fans_and_euler(F)
    ref_fans, ref_x = _fans_and_euler_reference(F)
    # items() as lists: the key order is part of the result, and repr tells int from numpy int
    assert repr((list(fans.items()), x)) == repr((list(ref_fans.items()), ref_x)), F.tolist()
    return fans


def test_fans_and_euler_equals_the_reference_scan_on_random_soups():
    rng = np.random.default_rng(192)
    most_fans = degenerate = 0
    for k in range(2000):
        F = _soup(rng, k)
        fans = _same(F)
        most_fans = max(most_fans, max(fans.values(), default=0))
        degenerate += sum(len(set(row)) < 3 for row in F.tolist())
    assert most_fans > 1 and degenerate > 2000              # the soups do reach pinched vertices and degenerate rows


def test_fans_and_euler_equals_the_reference_scan_on_hand_cases():
    for F in ([], [[0, 1, 2]], [[5, 5, 5]], [[0, 1, 2], [0, 3, 4]], [[0, 1, 2], [0, 2, 3]], [[0, 0, 1], [1, 1, 0]]):
        _same(np.asarray(F, np.int64).reshape(-1, 3))
