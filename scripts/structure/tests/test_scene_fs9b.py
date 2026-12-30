"""FYM-FS9b: the low head cages (60 / 250 quads) by a global re-layout (terms/head_relayout.py).

Ground truth without the module where it can be: edge counts / Euler characteristic counted directly, loops by FS4's
strict counter (terms/loops_measure.py), volume against the closed fine head, double walls by the scene scorer."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "owner_scene"))

from terms import head_cages as HC  # noqa: E402
from terms import head_relayout as HR  # noqa: E402
from terms.loops_measure import closed_quad_loops, loops_around  # noqa: E402

LOW = {"cage_60": 60, "cage_250": 250}


def _edges(Q):
    d = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    _, uc = np.unique(np.sort(d, 1), axis=0, return_counts=True)
    return dc, uc


def _closed_genus0(V, Q):
    dc, uc = _edges(np.asarray(Q))
    used = len(np.unique(Q))
    return bool((uc == 2).all() and (dc == 1).all()) and used - len(uc) + len(Q) == 2


def _lod2():
    from terms.template import load_template
    return np.asarray(load_template("human_head").lods[-1]["V"], float)


@pytest.fixture(scope="module")
def placed():
    V2 = _lod2()
    lad = HC.load_ladder()
    return {c["name"]: (np.asarray(c["W"] @ V2), c["Q"], c) for c in lad}


def test_box_surface_is_a_closed_genus0_quad_surface():
    X, Y, Z = np.linspace(-1, 1, 3), np.linspace(-1, 1, 4), np.array([-1.0, 0.2, 0.5, 1.0])
    P, Q, cells = HR.box_surface(X, Y, Z)
    assert len(Q) == 2 * (2 * 3 + 3 * 3 + 3 * 2) and len(cells) == len(Q)
    assert _closed_genus0(P, Q)
    assert HC.signed_volume(P, Q) == pytest.approx(8.0)          # outward, the box's volume


def test_socket_rings_are_strict_closed_loops_around_the_centre():
    X = Y = Z = np.linspace(-1, 1, 4)
    P, Q, cells = HR.box_surface(X, Y, Z)
    qi = cells[(2, 1, 1, 1)]                                    # the front face's middle cell
    P2, Q2, loops, inset, corners = HR.add_socket(P, Q, qi, np.array([0.05, -0.02]), [0.25, 0.15])
    assert len(Q2) == len(Q) - 1 + 13 and _closed_genus0(P2, Q2)
    assert HC.signed_volume(P2, Q2) == pytest.approx(8.0)
    L = closed_quad_loops(P2, Q2)
    cen = np.array([0.05, -0.02, 1.0])
    assert loops_around(P2, L, cen, 0.1) == 2                  # the two rings, nothing else around this centre
    assert sorted(map(sorted, loops)) == sorted(sorted(lp) for lp in L if len(lp) == 4 and set(lp) <= set(sum(loops, [])))


def test_affine_weights_reproduce_points_and_sum_to_one():
    rng = np.random.default_rng(3)
    Vf = rng.normal(size=(200, 3))
    P = rng.normal(size=(10, 3)) * 0.5
    W = HR.affine_weights(P, Vf)
    assert np.abs(W @ Vf - P).max() < 1e-9
    assert np.abs(np.asarray(W.sum(1)).ravel() - 1).max() < 1e-9


@pytest.mark.parametrize("name", sorted(LOW))
def test_low_cage_reaches_its_budget_closed_genus0(placed, name):
    V, Q, c = placed[name]
    assert abs(len(Q) - LOW[name]) <= 0.1 * LOW[name], len(Q)
    assert _closed_genus0(V, Q)
    assert HC.signed_volume(V, Q) > 0


@pytest.mark.parametrize("name", sorted(LOW))
def test_low_cage_keeps_the_volume(placed, name):
    V, Q, _ = placed[name]
    Vf, Qf, _ = placed["fine"]
    assert HC.signed_volume(V, Q) >= 0.85 * HC.signed_volume(Vf, Qf)


def test_cage_250_has_two_eye_loops_and_a_mouth_loop(placed):
    feats = HC.load_features()
    V, Q, _ = placed["cage_250"]
    Vf = placed["fine"][0]
    L = closed_quad_loops(V, Q)
    need = {"eye_R": 2, "eye_L": 2, "mouth": 1}
    for k, n in need.items():
        Pk = Vf[np.asarray(feats[k]["ids"])]
        cen = Pk.mean(0)
        r = float(np.linalg.norm(Pk - cen, axis=1).mean())
        assert loops_around(V, L, cen, r) >= n, k


@pytest.mark.parametrize("name", sorted(LOW))
def test_low_cage_has_no_double_walls(placed, name):
    import scene_score as S
    V, Q, _ = placed[name]
    assert S.double_walls(V, Q.tolist(), rel_gap=0.0155)["faces"] == 0


def test_low_cages_are_nested_into_the_next_finer(placed):
    for name, finer in (("cage_60", "cage_250"), ("cage_250", "cage_1000")):
        c = placed[name][2]
        assert c["parent_of"] == finer
        par = c["parent"]
        assert par is not None and len(np.unique(par)) == len(par) and par.max() < len(placed[finer][0])


def test_cage_1000_is_cage_250_split_once_closed_without_double_walls(placed):
    # FYM-FS9b: cage_1000 = cage_250 split once (4 quads per quad) + refit; the collapsed cage_1000 of FS9 had 73
    # double-wall faces at the scene gap and was a worse surface than the new cage_250
    import scene_score as S
    V, Q, c = placed["cage_1000"]
    V250, Q250, c250 = placed["cage_250"]
    assert len(Q) == 4 * len(Q250) and _closed_genus0(V, Q)
    assert c250["parent_of"] == "cage_1000" and np.array_equal(c250["parent"], np.arange(len(V250)))
    # the split keeps cage_250's vertex ids: each cage_250 quad's corners are corners of 4 quads of cage_1000
    corners = set(map(int, Q.reshape(-1)))
    assert set(range(len(V250))) <= corners
    assert S.double_walls(V, Q.tolist(), rel_gap=0.0155)["faces"] == 0
    assert HC.signed_volume(V, Q) >= 0.85 * HC.signed_volume(*placed["fine"][:2])


def test_ladder_error_falls_from_60_to_1000(placed):
    # the budget allocation takes the cheapest cage under a common error level: a finer rung must be more accurate,
    # or it is never chosen (FS9's collapsed cage_1000 was not: 0.0079 vs the new cage_250's 0.0033)
    from scene_head import emission_error
    from terms.template import quads_to_tris
    Vf, Qf, _ = placed["fine"]
    Ff = quads_to_tris(Qf)
    err = [emission_error(placed[n][0], quads_to_tris(placed[n][1]), Vf, Ff) for n in ("cage_60", "cage_250", "cage_1000")]
    assert err[0] > err[1] > err[2], err


class _NumpyHeadFrame(HR.HeadFrame):
    """Möller–Trumbore ray hits so live relayout tests run in the repo .venv without rtree / embreex."""

    def __init__(self, Vf: np.ndarray, Ff: np.ndarray):
        super().__init__(Vf, Ff)
        self._v0 = self.V[self.F[:, 0]]
        self._e1 = self.V[self.F[:, 1]] - self._v0
        self._e2 = self.V[self.F[:, 2]] - self._v0

    def hits(self, O: np.ndarray, D: np.ndarray, first: bool = True) -> tuple[np.ndarray, np.ndarray]:
        best = np.full(len(O), np.inf if first else -np.inf)
        out = np.full((len(O), 3), np.nan)
        for i in range(len(O)):
            o, d = O[i], D[i]
            h = np.cross(d, self._e2)
            det = np.einsum("ij,ij->i", self._e1, h)
            m = np.abs(det) > 1e-12
            inv = np.zeros_like(det)
            inv[m] = 1.0 / det[m]
            s = o - self._v0
            u = inv * np.einsum("ij,ij->i", s, h)
            idx = np.flatnonzero(m & (u >= -1e-9) & (u <= 1.0 + 1e-9))
            if not len(idx):
                continue
            q = np.cross(s[idx], self._e1[idx])
            v = inv[idx] * (d @ q.T)
            t = inv[idx] * np.einsum("ij,ij->i", self._e2[idx], q)
            ok = (v >= -1e-9) & (u[idx] + v <= 1.0 + 1e-9) & (t > 1e-12)
            if ok.any():
                tb = float(t[ok].min() if first else t[ok].max())
                best[i], out[i] = tb, o + tb * d
        return out, best


@pytest.fixture(scope="module")
def fine_live():
    from terms.template import quads_to_tris
    fine = HC.closed_fine_head()
    Vf, Qf = fine["V"], fine["Q"]
    Wf = fine["W"].matrix(fine["n_base"])
    Ff = quads_to_tris(Qf)
    feats = fine["features"]
    paths = HC._fine_feature_paths(Vf, Qf, feats)
    fr = _NumpyHeadFrame(Vf, Ff)
    return Vf, Qf, Wf, feats, paths, fr


def test_live_relayout_refit_recovers_volume_and_weights_reproduce_off_surface_cage(fine_live):
    Vf, Qf, Wf, feats, paths, fr = fine_live
    V2 = _lod2()
    vol_fine = HC.signed_volume(Vf, Qf)
    r60 = HR.build_low_rung(HR.LOW_RUNGS[0], Vf, Qf, Wf, feats, fr=fr, samples=Vf[::4], fine_ids=paths)
    assert len(r60["Q"]) == 56 and _closed_genus0(r60["V"], r60["Q"])
    assert r60["report"]["volume_on_surface"] < 0.75 * vol_fine
    assert HC.signed_volume(r60["V"], r60["Q"]) >= 0.85 * vol_fine
    assert r60["report"]["refit_mean_dist"][-1] < 0.55 * r60["report"]["refit_mean_dist"][0]
    assert np.abs(r60["W"] @ V2 - r60["V"]).max() < 1e-9
    assert np.abs(np.asarray(r60["W"].sum(1)).ravel() - 1.0).max() < 1e-9


def test_live_relayout_socket_flattening_eliminates_lid_double_walls_and_split_nests(fine_live):
    import scene_score as S
    Vf, Qf, Wf, feats, paths, fr = fine_live
    V2 = _lod2()
    r250 = HR.build_low_rung(HR.LOW_RUNGS[1], Vf, Qf, Wf, feats, fr=fr, samples=Vf[::2], fine_ids=paths)
    assert len(r250["Q"]) == 246 and _closed_genus0(r250["V"], r250["Q"])
    assert S.double_walls(r250["V"], r250["Q"].tolist(), rel_gap=0.0155)["faces"] == 0
    assert r250["report"]["socket_flatten_max_move"] > 1e-2
    spec_split = dict(HR.SPLIT_RUNG, refit_rounds=2)
    s1000 = HR.build_split_rung(r250["V"], r250["Q"], Vf, Qf, Wf, feats, spec_split, fr=fr, samples=Vf[::4])
    assert len(s1000["Q"]) == 4 * len(r250["Q"]) and _closed_genus0(s1000["V"], s1000["Q"])
    assert np.array_equal(s1000["parent_of_coarse"], np.arange(len(r250["V"])))
    assert S.double_walls(s1000["V"], s1000["Q"].tolist(), rel_gap=0.0155)["faces"] == 0
    assert np.abs(s1000["W"] @ V2 - s1000["V"]).max() < 1e-9

