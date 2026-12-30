"""FYM-FIX54: separable_parts(max_parts) bounds the ACCEPTED parts, not only the number of hosts visited.

Hand-built descriptions (only the keys separable_parts / split_description read), no fitting: one plane host (patch 0)
at z=0, a body below it (patch 1, loop 0: the pocket side) and bosses above it, one closed loop each."""
import numpy as np
import pytest

from terms import patches as PT

V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
F = np.array([[0, 1, 2]])          # the host's one face, outward +z


def _patch(pid, curves, z, kind="freeform"):
    p = {"id": pid, "type": kind, "curves": list(curves), "sample": [[0.0, 0.0, float(z)]], "area": 1.0,
         "sigma": 1, "n_faces": 0, "params": {}}
    if kind == "plane":
        p["params"] = {"n": [0.0, 0.0, 1.0], "frame": {"o": [0.0, 0.0, float(z)]}}
    return p


def _curve(cid, a, b):
    return {"id": cid, "closed": True, "patches": [a, b], "sides": {str(a): 1, str(b): -1}}


def _desc(patches, curves):
    return {"patches": patches, "curves": curves, "face_patch": [0], "input": {"area": float(len(patches))}}


def _bosses(n=4):
    loops = [10 + i for i in range(n)]
    patches = [_patch(0, [0] + loops, 0, "plane"), _patch(1, [0], -1)]
    patches += [_patch(2 + i, [10 + i], 1) for i in range(n)]
    return _desc(patches, [_curve(0, 0, 1)] + [_curve(10 + i, 0, 2 + i) for i in range(n)])


def _stacked():
    """A boss (patch 2, a plane) on the host, with a knob (patch 3) on the boss."""
    patches = [_patch(0, [0, 10], 0, "plane"), _patch(1, [0], -1), _patch(2, [10, 20], 1, "plane"),
               _patch(3, [20], 2)]
    return _desc(patches, [_curve(0, 0, 1), _curve(10, 0, 2), _curve(20, 2, 3)])


@pytest.mark.parametrize("cap", [1, 2, 3])
def test_max_parts_bounds_many_loops_on_one_host(cap):
    d = _bosses(4)
    full = PT.separable_parts(d, V, F)
    assert [p["patches"] for p in full] == [[2], [3], [4], [5]]
    got = PT.separable_parts(d, V, F, max_parts=cap)
    assert got == full[:cap]
    assert PT.separable_parts(d, V, F, max_parts=cap) == got


def test_parts_over_the_bound_stay_in_the_rest():
    d = _bosses(4)
    rest, taken = d, []
    for pt in PT.separable_parts(d, V, F, max_parts=2):
        part, rest = PT.split_description(rest, pt)
        taken += [p["id"] for p in part["patches"] if p["id"] in pt["patches"]]
    assert taken == [2, 3]
    assert sorted(p["id"] for p in rest["patches"]) == [0, 1, 4, 5]
    assert sorted(c["id"] for c in rest["curves"]) == [0, 12, 13]
    assert next(p for p in rest["patches"] if p["id"] == 0)["curves"] == [0, 12, 13]


@pytest.mark.parametrize("cap", [1, 2])
def test_bound_is_a_prefix_of_the_split_order_for_nested_parts(cap):
    d = _stacked()
    full = PT.separable_parts(d, V, F)
    assert [(p["host"], p["patches"]) for p in full] == [(2, [3]), (0, [2])]
    assert PT.separable_parts(d, V, F, max_parts=cap) == full[:cap]


@pytest.mark.parametrize("cap", [0, -1])
def test_zero_and_negative_bound_give_no_parts(cap):
    assert PT.separable_parts(_bosses(4), V, F, max_parts=cap) == []
