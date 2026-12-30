"""Tests for the pattern library of lane GLM-V1 (scripts/spikes/bridge_patterns/patterns.py).

  - every parametric family reproduces its card's stored instance at the stored parameters;
  - every family member passes the card checker (check_patterns.check_mesh) for parameters 1..8;
  - the face / vertex / pole counts of every family follow the formulas its card states.

Zero CLI dependency - run OUTSIDE any cargo lease:
  timeout -s KILL 900 setsid -w .venv/bin/python -m pytest -q scripts/spikes/bridge_patterns < /dev/null
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

import check_patterns as cp  # noqa: E402
import patterns as P  # noqa: E402

CARDS = P.load_patterns()
FAMILY_CARDS = sorted(P.FAMILY_OF)                         # 13 rule ids that have a parametric family
NO_COORDINATE_MATCH = {"FILL_DOME_QUADSPHERE", "FILL_DIGON_2_SIDED"}   # card layout differs from the family's
# families whose stored card lists the faces exactly as the family builds them (same start vertex, same order)
SAME_FACE_LIST = {"RED_3_TO_1_UTURN", "RED_4_TO_2_UTURN", "RED_5_TO_3_UTURN", "RED_5_TO_1_DOUBLE_UTURN",
                 "RED_4_TO_2_KITE", "DENS_STAGGERED_HALF_CASCADE", "FILL_HOLE_FLAT_GRID", "JOINT_ORBITAL_CONCENTRIC_LOOPS"}
PARAMETERS = range(1, 9)                                   # the parameter range the task names


def _value(rule_id: str, p: int) -> int:
    """Parameter p of a family; the digon starts at k = 3."""
    return p + 2 if P.FAMILY_OF[rule_id].name == "digon_fill" else p


def _cycles(faces) -> list[tuple[int, ...]]:
    return sorted(tuple(sorted(int(v) for v in f)) for f in faces)


def _passing(mesh: P.Mesh) -> cp.Report:
    rep = P.check_instance(mesh)
    assert rep.ok, f"{mesh.rule_id} {mesh.params}: {rep.line()}"
    return rep


# --------------------------------------------------------------------------- loading

def test_load_patterns_returns_the_exact_cards() -> None:
    assert len(CARDS) == 38
    assert all(rule["exact_pattern"] for rule in CARDS.values())
    assert list(CARDS) == [rule["id"] for rule in cp.load_rules()["rules"] if rule.get("exact_pattern")]


@pytest.mark.parametrize("rule_id", sorted(CARDS))
def test_stored_instance_is_the_card(rule_id: str) -> None:
    pattern = CARDS[rule_id]["exact_pattern"]
    mesh = P.instantiate(rule_id)
    vertices, quads, boundary_sides = mesh                      # the 3-tuple of the task
    assert np.allclose(vertices, pattern["vertices"], atol=0.0)
    assert [tuple(f) for f in quads] == [tuple(f) for f in pattern["faces"]]
    assert boundary_sides == pattern["boundary_sides"]
    assert mesh.corners == tuple(pattern["corners"])
    assert mesh.rule_id == rule_id and mesh.params is None


def test_unknown_rule_id_raises() -> None:
    with pytest.raises(KeyError):
        P.instantiate("NO_SUCH_RULE")


# --------------------------------------------------------------------------- families reproduce their cards

@pytest.mark.parametrize("rule_id", FAMILY_CARDS)
def test_family_reproduces_its_card(rule_id: str) -> None:
    stored = P.stored_instance(rule_id)
    mesh = P.instantiate(rule_id, P.FAMILY_OF[rule_id].stored[rule_id])
    assert len(mesh.vertices) == len(stored.vertices)
    assert _cycles(mesh.quads) == _cycles(stored.quads), "faces differ from the stored card"
    assert mesh.boundary_sides == stored.boundary_sides and mesh.corners == stored.corners
    assert mesh.coord_dim == stored.coord_dim and mesh.domain == stored.domain
    if rule_id not in NO_COORDINATE_MATCH:
        assert np.abs(mesh.vertices - stored.vertices).max() <= 2e-3, "coordinates differ from the stored card"
    if rule_id in SAME_FACE_LIST:
        assert [tuple(int(v) for v in f) for f in mesh.quads] == [tuple(f) for f in stored.quads], "face order differs"


@pytest.mark.parametrize("rule_id", FAMILY_CARDS)
@pytest.mark.parametrize("p", PARAMETERS)
def test_family_member_passes_the_checker(rule_id: str, p: int) -> None:
    mesh = P.instantiate(rule_id, _value(rule_id, p))
    assert mesh.rule_id == rule_id and mesh.params[0] == _value(rule_id, p)
    rep = _passing(mesh)
    assert rep.facts["n_faces"] == len(mesh.quads)


@pytest.mark.parametrize(("builder", "name"), [(P.grid_cap, "FILL_CYL_CAP_GRID"),
                                               (P.inset_grid_cap, "FILL_CYL_CAP_INSET_GRID")])
@pytest.mark.parametrize("n", PARAMETERS)
@pytest.mark.parametrize("m", PARAMETERS)
def test_grid_families_pass_for_every_pair(builder, name: str, m: int, n: int) -> None:
    mesh = builder(m, n)
    assert mesh.boundary_sides == [2 * (m + n)]
    rep = _passing(mesh)
    assert rep.facts["irregular_summary"] == GRID_V3      # only the 4 grid corners, for every m and n


@pytest.mark.parametrize("n", range(3, 9))
@pytest.mark.parametrize("q", range(1, 4))
def test_ngon_fill_any_n(n: int, q: int) -> None:
    mesh = P.ngon_fill(n, q)
    assert mesh.boundary_sides == [2 * q] * n and len(mesh.corners) == n
    rep = _passing(mesh)
    assert rep.facts["irregular_summary"] == ({} if n == 4 else {f"v{n}": 1})


# --------------------------------------------------------------------------- the counts the cards state

GRID_V3 = {"v3": 4}       # the 4 grid corners on the rim; true for every m, n >= 1


COUNTS = {     # family name: (boundary sides, faces, vertices, irregular summary) as functions of the parameters
    "uturn_reducer": lambda k: ([k, 1, k + 2, 1], 2 * k + 2, 3 * k + 5, {"v3": 2, "v5": 2}),
    "double_uturn": lambda x: ([1, 1, 2 * x + 3, 1], 3 * x + 4, 4 * x + 8, {"v3": 2, "v5": 2}),
    "half_cascade": lambda m: ([2 * m, 1, 4 * m, 1], 3 * m, 6 * m + 2, {"v3": m, "v5": m}),
    "grid_cap": lambda m, n: ([2 * (m + n)], m * n, (m + 1) * (n + 1), GRID_V3),
    "inset_grid_cap": lambda m, n: ([2 * (m + n)], 2 * (m + n) + m * n, 2 * (m + n) + (m + 1) * (n + 1), GRID_V3),
    "dome_cap": lambda m: ([4 * m], 4 * m + m * m, 4 * m + (m + 1) ** 2, {"v3": 4}),
    "hole_in_grid": lambda r: ([4, 4, 4, 4], 12 + 8 * r, 24 + 8 * r, {"v5": 4}),
    "ngon_fill": lambda q, n: ([2 * q] * n, n * q * q, n * q * q + q * n + 1, {f"v{n}": 1}),   # V = F + B/2 + 1
    "digon_fill": lambda k: ([k, k], 2 * k - 2, 3 * k - 1, {"v3": 2}),
}


@pytest.mark.parametrize("name", sorted(COUNTS))
@pytest.mark.parametrize("p", PARAMETERS)
def test_family_counts_follow_the_card_formulas(name: str, p: int) -> None:
    builder = P.FAMILIES[name].build
    if name in ("grid_cap", "inset_grid_cap"):
        mesh = builder(p, 2 * p - 1)                       # keep the two parameters different
        sides, faces, vertices, poles = COUNTS[name](p, 2 * p - 1)
    elif name == "ngon_fill":
        mesh = builder(q=p, n=5)
        sides, faces, vertices, poles = COUNTS[name](p, 5)
    else:
        value = p + 2 if name == "digon_fill" else p
        mesh = builder(value)
        sides, faces, vertices, poles = COUNTS[name](value)
    assert mesh.boundary_sides == sides
    assert len(mesh.quads) == faces and len(mesh.vertices) == vertices
    assert _passing(mesh).facts["irregular_summary"] == poles


# --------------------------------------------------------------------------- parameter forms

def test_parameter_forms_are_equivalent() -> None:
    forms = [P.instantiate("FILL_CYL_CAP_GRID", (3, 2)), P.instantiate("FILL_CYL_CAP_GRID", [3, 2]),
             P.instantiate("FILL_CYL_CAP_GRID", {"m": 3, "n": 2}), P.instantiate("FILL_CYL_CAP_GRID", m=3, n=2)]
    for other in forms[1:]:
        assert np.array_equal(other.vertices, forms[0].vertices)
        assert np.array_equal(other.quads, forms[0].quads) and other.params == forms[0].params == (3, 2)
    square = P.instantiate("FILL_CYL_CAP_GRID", 3)
    assert square.params == (3, 3) and square.boundary_sides == [12]
    assert P.instantiate("RED_3_TO_1_UTURN", 4) == P.instantiate("RED_3_TO_1_UTURN", k=4)


@pytest.mark.parametrize(("rule_id", "params"), [
    ("RED_3_TO_1_UTURN", 0), ("RED_3_TO_1_UTURN", -2), ("RED_3_TO_1_UTURN", 1.5), ("RED_3_TO_1_UTURN", True),
    ("RED_5_TO_1_DOUBLE_UTURN", 0), ("RED_4_TO_2_KITE", 0), ("FILL_TRI_3QUAD", 0), ("FILL_DIGON_2_SIDED", 2),
    ("FILL_DIGON_2_SIDED", 1), ("FILL_HOLE_FLAT_GRID", 0), ("FILL_DOME_QUADSPHERE", 0),
    ("FILL_CYL_CAP_GRID", (0, 2)), ("FILL_CYL_CAP_GRID", (2, 0)), ("FILL_CYL_CAP_GRID", (2, 2, 2)),
    ("FILL_CYL_CAP_GRID", (2, 2.5)), ("FILL_CYL_CAP_GRID", 2.5),
    ("FILL_CYL_CAP_GRID", {"m": 2, "n": 2, "j": 2}), ("RED_3_TO_1_UTURN", {"j": 2}), ("RED_3_TO_1_UTURN", "2"),
    ("FILL_TRI_3QUAD", {"q": 1, "n": 4}), ("FILL_TRI_3QUAD", {"q": 1, "n": 2}),
])
def test_bad_parameters_raise(rule_id: str, params) -> None:
    with pytest.raises(ValueError):
        P.instantiate(rule_id, params)


def test_n_of_an_ngon_card_is_fixed_but_the_builder_is_free() -> None:
    assert P.instantiate("FILL_TRI_3QUAD", {"q": 2, "n": 3}).params == (2,)
    assert P.instantiate("FILL_PENT_5QUAD", 2).boundary_sides == [4] * 5
    assert P.ngon_fill(6, 1).boundary_sides == [2] * 6


def test_card_without_a_family_rejects_parameters() -> None:
    assert P.instantiate("POLE_E_CONCAVE_EXTRUDE").params is None       # the stored instance is always available
    with pytest.raises(ValueError, match="no parametric family"):
        P.instantiate("POLE_E_CONCAVE_EXTRUDE", 2)


def test_family_table_lists_every_parametric_card_once() -> None:
    listed = [rule_id for family in P.FAMILIES.values() for rule_id in family.stored]
    assert sorted(listed) == FAMILY_CARDS and len(listed) == len(set(listed))
    for family in P.FAMILIES.values():
        for rule_id, stored in family.stored.items():
            assert len(stored) == len(family.params)
            assert P.instantiate(rule_id, stored).params == stored
