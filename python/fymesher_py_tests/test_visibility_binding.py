"""FYM-V1b: the PyO3 `fymesher.face_visibility` binding rejects what the core rejects, with the core's text.

Non-finite vertices, bad params (dirs 0 / over the 4096 cap, eps <= 0 / non-finite, cone angle outside (0, 180], zero
or NaN view vectors), unknown params keys and a non-finite weld raise ValueError; nothing scores silently. The test
exercises the INSTALLED wheel (see test_wheel_provenance.py): a wheel built before FYM-V1 has no `face_visibility`,
and its tests are then skipped with that reason (rebuild: maturin develop -m crates/fymesher-py/Cargo.toml).
"""

import json

import numpy as np
import pytest

fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
# per test, not per module: the collected count (a README fact) must not depend on the installed wheel
pytestmark = pytest.mark.skipif(not hasattr(fymesher, "face_visibility"),
                                reason=f"installed fymesher wheel predates FYM-V1 (no face_visibility): {fymesher.__file__}")

CUBE_V = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                   [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]])
CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                   [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])


def test_cube_scores_and_reported_eps():
    s, o, i, rep = fymesher.face_visibility(CUBE_V, CUBE_F)
    assert s.dtype == np.float32 and s.shape == (12,)
    assert (s == 1).all() and (o == 1).all() and (i == 0).all()
    rep = json.loads(rep)
    assert rep["params"]["eps_relative"] is True
    assert rep["params"]["eps"] == pytest.approx(1e-4 * 3 ** 0.5, rel=1e-12)
    rep = json.loads(fymesher.face_visibility(CUBE_V, CUBE_F, json.dumps({"eps": 1e-3}))[3])
    assert rep["params"]["eps"] == 1e-3 and rep["params"]["eps_relative"] is False


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_vertex_raises(bad):
    v = CUBE_V.copy()
    v[3, 1] = bad
    with pytest.raises(ValueError, match=r"vertex 3 .* is not finite"):
        fymesher.face_visibility(v, CUBE_F)


@pytest.mark.parametrize("params, needle", [
    ({"dirs": 0}, "dirs 0"),
    ({"dirs": 4098}, "4096"),
    ({"dirs": 100000000}, "4096"),
    ({"eps": 0.0}, "eps"),
    ({"eps": -1.0}, "eps"),
    ({"views": {"kind": "cone", "axis": [0, 0, 1], "half_angle_deg": 181}}, "half angle"),
    ({"views": {"kind": "cone", "axis": [0, 0, 0], "half_angle_deg": 30}}, "axis"),
    ({"views": {"kind": "views", "dirs": [[0, 0, 1], [0, 0, 0]]}}, "view 1"),
    ({"views": {"kind": "views", "dirs": [[0, 0, 1]] * 4097}}, "4096"),
    ({"dir": 64}, "unknown field"),
])
def test_bad_params_raise(params, needle):
    with pytest.raises(ValueError, match=needle):
        fymesher.face_visibility(CUBE_V, CUBE_F, json.dumps(params))


def test_non_finite_eps_and_weld_raise():
    # JSON has no NaN literal; serde_json reads `NaN` as an error: either way a ValueError, never a silent score
    with pytest.raises(ValueError):
        fymesher.face_visibility(CUBE_V, CUBE_F, '{"eps": NaN}')
    with pytest.raises(ValueError, match="weld"):
        fymesher.face_visibility(CUBE_V, CUBE_F, None, float("nan"))
