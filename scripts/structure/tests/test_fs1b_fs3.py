"""FYM-FS1b step 5: FS3's deformed / horn families on the ONE term interface and loss.

Ground truth is built without FS3's code (tests/fs1b_shapes.py: a hand-built bent tube, an SDF twisted box), so the
recovery is not circular (review GLM-R12 point 4)."""
import math

import numpy as np

import terms as T
import fs1b_shapes as S

FAM = T.families()


def _best(name, region):
    fits = [FAM[name].fit(c, region) for c in FAM[name].propose(region)]
    return min(fits, key=lambda f: f.loss)


def test_fs3_families_are_registered_as_expensive_on_the_interface():
    assert FAM["deformed"].expensive and FAM["horn"].expensive
    assert not FAM["box"].expensive and not FAM["revolve"].expensive


def test_bent_tube_is_a_cylinder_bent_by_a_quarter_turn_and_beats_the_cheap_families():
    V, F = S.bent_tube(R=0.7, r=0.12, angle=math.pi / 2)
    reg = T.Region(V, F)
    d = _best("deformed", reg)
    assert d.params["kind"] == "rcyl" and "bend" in d.params["fit"]["deforms"]
    # bend angle = curvature x length = (bend / 2h) x 2h = bend: a quarter turn; radius 0.12; arc length 0.7 x pi / 2
    assert abs(abs(d.params["bend"]) - math.pi / 2) < 0.05
    assert abs(d.params["half"][0] - 0.12) < 0.006
    assert abs(2 * d.params["half"][2] - 0.7 * math.pi / 2) < 0.03
    assert d.loss <= T.ACCEPT_LOSS
    cheap = min(_best(n, reg).loss for n in ("revolve", "extrusion", "box", "cylinder"))
    assert d.loss < cheap
    for res in (0.002, 0.05, reg.diag):    # closed at every level, side count a multiple of 4
        em = FAM["deformed"].emit(d.params, T.Level("x", None, res))
        assert S.boundary_edges(em.F) == 0


def test_twisted_box_is_found_with_a_twist():
    V, F = S.twisted_box(half=(0.5, 0.25, 0.9), twist=1.2)
    reg = T.Region(V, F)
    d = _best("deformed", reg)
    assert d.params["kind"] == "rbox" and d.params["fit"]["deforms"] == ["twist"]
    half = sorted(d.params["half"])
    assert np.allclose(half, [0.25, 0.5, 0.9], atol=0.02)
    assert d.loss <= T.ACCEPT_LOSS and d.loss < _best("box", reg).loss


def test_a_folding_bend_is_refused():
    fam = FAM["deformed"]
    p = {"kind": "rcyl", "half": [0.3, 0.3, 0.5], "bend": 2.0}   # k = 2 / 1 = 2, k x a = 0.6: fine
    assert fam.fold(p) == ""
    p["bend"] = 4.0                                               # k x a = 1.2: the inner side folds
    assert fam.fold(p) == "bend folds"


def test_expensive_families_are_not_fitted_when_a_cheap_family_already_explains_the_region():
    V, F = S.sdf_mesh(lambda G: np.abs(G).max(-1) - 0.6, n=41)     # a cube
    seen = []
    prog = T.search(T.Region(V, F), on_fit=lambda f: seen.append(f.family))
    assert prog.accepted and "deformed" not in seen and "horn" not in seen
