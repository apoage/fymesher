"""Tests for the pattern checker of lane GLM-V1 (scripts/spikes/bridge_patterns/check_patterns.py).

Two jobs:
  1. the checker itself must be red on broken meshes (every check is fed a mesh that breaks exactly it) and
     green on hand-built correct ones;
  2. the gate: every rule card of recipes/tree/topology_rules.json that carries an exact pattern passes, and
     the catalogue numbers and the doc table agree with the cards.

Zero CLI dependency - run OUTSIDE any cargo lease:
  timeout -s KILL 900 setsid -w .venv/bin/python -m pytest -q scripts/spikes/bridge_patterns < /dev/null
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import numpy as np
import pytest

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

import check_patterns as cp  # noqa: E402

DOC_PATH = cp.REPO_ROOT / "docs" / "research" / "TOPOLOGY_RULES_v01.md"
SQUARE_CLAIMS = {"boundary_sides": [1, 1, 1, 1], "corners": [0, 1, 2, 3], "boundary_loops": 1,
                 "domain": "unit_square"}
UNIT_QUAD = ([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [[0, 1, 2, 3]])


def _grid(m: int, n: int):
    """m x n quad grid in the unit square, corner order bottom-left, bottom-right, top-right, top-left."""
    verts = [[i / m, j / n] for j in range(n + 1) for i in range(m + 1)]
    faces = [[j * (m + 1) + i, j * (m + 1) + i + 1, (j + 1) * (m + 1) + i + 1, (j + 1) * (m + 1) + i]
             for j in range(n) for i in range(m)]
    corners = [0, m, (n + 1) * (m + 1) - 1, n * (m + 1)]
    return verts, faces, [m, n, m, n], corners


def _grid_claims(m: int, n: int) -> dict:
    _, _, sides, corners = _grid(m, n)
    return {"boundary_sides": sides, "corners": corners, "boundary_loops": 1, "domain": "unit_square"}


def _prism_band():
    """Side band of a triangular prism: pure quad, 3 quads, two boundary loops of 3 edges each (each odd)."""
    verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
             [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]
    faces = [[0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]
    return verts, faces, {"boundary_sides": [3, 3], "boundary_loops": 2, "coord_dim": 3}


def _rules() -> dict:
    return {rule["id"]: rule for rule in cp.load_rules()["rules"]}


def _failed(rep: cp.Report) -> set[str]:
    return {c.name for c in rep.failures}


# --------------------------------------------------------------------------- checker is green on correct meshes

def test_single_quad_passes_with_square_claims() -> None:
    verts, faces = UNIT_QUAD
    rep = cp.check_mesh(verts, faces, **SQUARE_CLAIMS)
    assert rep.ok, rep.line()
    assert rep.facts["loops"] == [[0, 1, 2, 3]]
    assert rep.facts["sum_int"] == 0 and rep.facts["chi"] == 1


@pytest.mark.parametrize(("m", "n"), [(1, 1), (2, 2), (3, 2), (5, 1), (8, 8)])
def test_grids_pass(m: int, n: int) -> None:
    verts, faces, _, _ = _grid(m, n)
    rep = cp.check_mesh(verts, faces, **_grid_claims(m, n))
    assert rep.ok, rep.line()
    assert rep.facts["n_faces"] == m * n
    assert rep.facts["irregular"] == {}


def test_prism_band_passes_each_loop_may_be_odd() -> None:
    """Even boundary sum is a constraint on the total: a pure-quad patch may have odd single loops."""
    verts, faces, claims = _prism_band()
    rep = cp.check_mesh(verts, faces, **claims)
    assert rep.ok, rep.line()
    assert sorted(len(loop) for loop in rep.facts["loops"]) == [3, 3]
    assert rep.facts["boundary_edge_sum"] == 6


def test_odd_faces_match_boundary_parity() -> None:
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, 5, endpoint=False)
    verts = [[0.5 + 0.5 * float(np.cos(a)), 0.5 + 0.5 * float(np.sin(a))] for a in angles] + [[0.5, 0.5]]
    faces = [[i, (i + 1) % 5, 5] for i in range(5)]
    rep = cp.check_mesh(verts, faces, pure_quad=False, boundary_sides=[5], boundary_loops=1, domain="unit_disk")
    assert rep.ok, rep.line()
    assert rep.facts["irregular_summary"] == {"v5": 1}


# --------------------------------------------------------------------------- checker is red on broken meshes

def test_clockwise_quad_fails_geometry_only() -> None:
    verts, _ = UNIT_QUAD
    rep = cp.check_mesh(verts, [[0, 3, 2, 1]], pure_quad=True)
    assert _failed(rep) == {"geometry"}


def test_flipped_face_fails_orientation() -> None:
    verts, faces, _, _ = _grid(2, 2)
    faces[2] = faces[2][::-1]
    rep = cp.check_mesh(verts, faces, pure_quad=True)
    assert _failed(rep) == {"orientation"}


def test_bow_tie_vertex_fails_vertex_manifold() -> None:
    verts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]
    rep = cp.check_mesh(verts, [[0, 1, 2, 3], [2, 4, 5, 6]], pure_quad=True)
    assert "vertex_manifold" in _failed(rep)


def test_three_faces_on_one_edge_fail_edges() -> None:
    verts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, -1.0], [0.0, -1.0], [2.0, 1.0], [2.0, 2.0]]
    rep = cp.check_mesh(verts, [[0, 1, 2, 3], [1, 0, 5, 4], [0, 1, 6, 7]], pure_quad=True)
    assert "edges" in _failed(rep)


def test_unused_vertex_fails_connected() -> None:
    verts, faces = UNIT_QUAD
    rep = cp.check_mesh(verts + [[5.0, 5.0]], faces, pure_quad=True)
    assert "connected" in _failed(rep)


def test_duplicate_face_fails_faces_distinct() -> None:
    verts, faces = UNIT_QUAD
    rep = cp.check_mesh(verts, faces + [list(faces[0])], pure_quad=True)
    assert "faces_distinct" in _failed(rep)


def test_t_junction_fails_geometry() -> None:
    verts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0], [0.0, 1.0], [0.5, 0.0]]
    rep = cp.check_mesh(verts, [[0, 1, 2, 5], [5, 2, 3, 4]], boundary_sides=[1, 1, 2, 2],
                        corners=[0, 1, 2, 4], boundary_loops=1)
    assert "geometry" in _failed(rep)


def test_triangle_in_a_pure_quad_card_fails_faces() -> None:
    verts = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [1.0, 1.0]]
    faces = [[0, 1, 3], [1, 2, 3]]
    rep = cp.check_mesh(verts, faces, pure_quad=True, boundary_sides=[3], boundary_loops=1)
    assert "faces" in _failed(rep)


def test_all_quad_card_saying_not_pure_quad_fails_faces() -> None:
    verts, faces = UNIT_QUAD
    rep = cp.check_mesh(verts, faces, pure_quad=False)
    assert "faces" in _failed(rep)


def test_inward_prism_band_fails_geometry() -> None:
    verts, faces, claims = _prism_band()
    rep = cp.check_mesh(verts, [f[::-1] for f in faces], **claims)
    assert _failed(rep) == {"geometry"}


def test_out_of_range_index_fails_structure_and_skips_the_rest() -> None:
    verts, faces = UNIT_QUAD
    rep = cp.check_mesh(verts, [[0, 1, 2, 7]], **SQUARE_CLAIMS)
    assert _failed(rep) == {"structure"}
    assert "geometry" in rep.skipped


def test_repeated_vertex_in_face_fails_structure() -> None:
    verts, _ = UNIT_QUAD
    rep = cp.check_mesh(verts, [[0, 1, 1, 3]])
    assert _failed(rep) == {"structure"}


def test_wrong_counts_fail_counts() -> None:
    verts, faces = UNIT_QUAD
    stated = {"vertex_count": 4, "edge_count": 5, "face_count": 1, "quad_count": 1,
              "face_counts_by_arity": {"4": 1}, "euler_characteristic": 1, "boundary_edge_sum": 4}
    rep = cp.check_mesh(verts, faces, **SQUARE_CLAIMS, stated=stated)
    assert _failed(rep) == {"counts"}


def test_wrong_pole_list_fails_valences() -> None:
    rule = _rules()["RED_3_TO_1_UTURN"]
    pattern = copy.deepcopy(rule["exact_pattern"])
    stated_poles = pattern["irregular_vertices"]
    pattern["irregular_vertices"] = [
        dict(item, patch_degree=item["patch_degree"] + (1 if item["role"] == "interior" else -1),
             embedded_valence=item["embedded_valence"] + (1 if item["role"] == "interior" else -1))
        for item in stated_poles
    ]
    rep = cp.check_pattern(pattern)
    assert {"valences_interior", "valences_boundary"} <= _failed(rep)


def test_regular_vertex_listed_as_pole_fails_valences() -> None:
    pattern = copy.deepcopy(_rules()["FILL_CYL_CAP_GRID"]["exact_pattern"])
    topo = cp.Topo(len(pattern["vertices"]), pattern["faces"])
    roles, irregular = cp.classify_vertices(topo, pattern["corners"])
    vertex = next(v for v in roles if v not in irregular and roles[v] == "interior")
    pattern["irregular_vertices"].append({"vertex": vertex, "role": roles[vertex],
                                          "patch_degree": topo.degree[vertex],
                                          "embedded_valence": topo.degree[vertex] + cp.ROLE_DELTA[roles[vertex]]})
    assert "valences_interior" in _failed(cp.check_pattern(pattern))


def test_wrong_summary_fails_valence_summary() -> None:
    pattern = copy.deepcopy(_rules()["RED_3_TO_1_UTURN"]["exact_pattern"])
    pattern["irregular_summary"]["v3"] += 1
    assert _failed(cp.check_pattern(pattern)) == {"valence_summary"}


def test_wrong_side_counts_fail_sides() -> None:
    verts, faces, sides, corners = _grid(3, 2)
    rep = cp.check_mesh(verts, faces, boundary_sides=[3, 3, 2, 3], corners=corners, boundary_loops=1)
    assert _failed(rep) == {"sides"}


def test_corners_in_reverse_order_fail_sides() -> None:
    verts, faces, sides, corners = _grid(3, 2)
    rep = cp.check_mesh(verts, faces, boundary_sides=sides, corners=corners[::-1], boundary_loops=1)
    assert "sides" in _failed(rep)


def test_wrong_loop_count_fails_boundary_loops() -> None:
    verts, faces, claims = _prism_band()
    rep = cp.check_mesh(verts, faces, **dict(claims, boundary_loops=1))
    assert _failed(rep) == {"boundary_loops"}


def test_vertex_outside_the_unit_square_fails_domain() -> None:
    verts, faces, _, _ = _grid(2, 2)
    verts[4] = [0.5, 1.5]
    rep = cp.check_mesh(verts, faces, **_grid_claims(2, 2))
    assert "domain" in _failed(rep)


def test_unit_square_side_not_on_its_edge_fails_domain() -> None:
    verts, faces, sides, corners = _grid(3, 2)
    rep = cp.check_mesh(verts, faces, boundary_sides=sides, corners=[corners[1]] + corners[:1] + corners[2:],
                        boundary_loops=1, domain="unit_square")
    assert "domain" in _failed(rep)


def test_irregular_triangle_called_regular_fails_domain() -> None:
    """Take a valid triangle patch and stretch it: only the domain claim may fail."""
    stored = _rules()["POLE_SLIDE_LOOP_SHIFT"]["exact_pattern"]
    pattern = copy.deepcopy(stored)
    pattern["vertices"] = [[x, 1.1 * y] for x, y in pattern["vertices"]]
    rep = cp.check_pattern(pattern)
    assert _failed(rep) == {"domain"}


# --------------------------------------------------------------------------- laws behave as the checker states them

def test_interior_only_law_needs_a_regular_boundary() -> None:
    """RED_3_TO_1_UTURN has two poles on the boundary: sum_int(4-deg) = 2 is not 4 - N = 0, the embedded budget is 0."""
    rep = cp.check_rule(_rules()["RED_3_TO_1_UTURN"])
    assert rep.ok, rep.line()
    assert rep.facts["sum_int"] == 2
    law = next(c for c in rep.notes if c.name == "law_4_minus_N")
    assert "not applicable" in law.detail
    budget = next(c for c in rep.checks if c.name == "pole_budget")
    assert budget.ok and budget.detail.startswith("irregular budget 0")


def test_n_sided_disc_law_holds_when_boundary_is_regular() -> None:
    for rule_id, want in (("FILL_TRI_3QUAD", 1), ("FILL_PENT_5QUAD", -1), ("FILL_DIGON_2_SIDED", 2),
                          ("FILL_CYL_CAP_INSET_GRID", 4)):
        rep = cp.check_rule(_rules()[rule_id])
        assert rep.ok, rep.line()
        law = next(c for c in rep.checks if c.name == "law_4_minus_N")
        assert law.ok and f"4 - N = {want}" in law.detail, (rule_id, law.detail)


def test_gauss_bonnet_identity_is_checked_on_every_card() -> None:
    for rule in _rules().values():
        pattern = rule.get("exact_pattern")
        if not pattern:
            continue
        rep = cp.check_rule(rule)
        gauss = next(c for c in rep.checks if c.name == "gauss_bonnet")
        assert gauss.ok, (rule["id"], gauss.detail)


# --------------------------------------------------------------------------- mutations of real cards

def _mutate(pattern: dict, how: str) -> bool:
    """Corrupt a stored pattern; False when the corruption does not apply to that card."""
    if how == "flip_face":
        pattern["faces"][0] = pattern["faces"][0][::-1]
    elif how == "drop_face":
        pattern["faces"].pop()
    elif how == "duplicate_face":
        pattern["faces"].append(list(pattern["faces"][0]))
    elif how == "edge_count":
        pattern["edge_count"] += 1
    elif how == "euler":
        pattern["euler_characteristic"] += 1
    elif how == "arity":
        pattern["face_counts_by_arity"]["4"] += 1
        pattern["quad_count"] += 1
    elif how == "side":
        pattern["boundary_sides"][0] += 1
    elif how == "loops":
        pattern["boundary_loops"] += 1
    elif how == "pure_quad":
        pattern["pure_quad"] = not pattern["pure_quad"]
    elif how == "drop_pole":
        if len(pattern["irregular_vertices"]) < 2:
            return False
        pattern["irregular_vertices"].pop()
    elif how == "pole_degree":
        if not pattern["irregular_vertices"]:
            return False
        pattern["irregular_vertices"][0]["patch_degree"] += 1
    elif how == "pole_embedded":
        if not pattern["irregular_vertices"]:
            return False
        pattern["irregular_vertices"][0]["embedded_valence"] += 1
    elif how == "summary":
        if not pattern["irregular_summary"]:
            pattern["irregular_summary"] = {"v3": 1}
        else:
            key = sorted(pattern["irregular_summary"])[0]
            pattern["irregular_summary"][key] += 1
    elif how == "vertex_away":
        coords = np.array(pattern["vertices"], dtype=float)
        centre = coords.mean(axis=0)
        far = int(np.argmax(np.linalg.norm(coords - centre, axis=1)))
        coords[far] += 10.0 * (coords[far] - centre)
        pattern["vertices"] = coords.tolist()
    else:
        raise AssertionError(how)
    return True


@pytest.mark.parametrize("how", ["flip_face", "drop_face", "duplicate_face", "edge_count", "euler", "arity",
                                 "side", "loops", "pure_quad", "drop_pole", "pole_degree", "pole_embedded",
                                 "summary", "vertex_away"])
@pytest.mark.parametrize("rule_id", ["RED_3_TO_1_UTURN", "RED_2_TO_1_MIXED_TRI", "FILL_T_JOINT_PIPE"])
def test_corrupted_card_is_rejected(rule_id: str, how: str) -> None:
    """A 2D square patch with poles on its boundary, a mixed-arity card, and a 3D patch with three loops."""
    pattern = copy.deepcopy(_rules()[rule_id]["exact_pattern"])
    assert _mutate(pattern, how), f"mutation {how} does not apply to {rule_id}"
    rep = cp.check_pattern(pattern, rule_id)
    assert not rep.ok, f"{how} on {rule_id} was not caught"


# --------------------------------------------------------------------------- the gate: the cards themselves

def _exact_rules() -> dict:
    return {rid: rule for rid, rule in _rules().items() if rule.get("exact_pattern")}


@pytest.mark.parametrize("rule_id", sorted(_exact_rules()))
def test_card_passes(rule_id: str) -> None:
    rep = cp.check_rule(_exact_rules()[rule_id])
    assert rep.ok, rep.line()


def test_catalogue_counts_match_the_cards() -> None:
    data = cp.load_rules()
    rules = data["rules"]
    exact = [r for r in rules if r.get("exact_pattern")]
    counts = data["counts"]
    assert len(rules) == counts["rules_total"] == 45
    assert len(exact) == counts["patterns_with_exact_data"]
    assert sum(1 for r in exact if r["exact_pattern"]["pure_quad"]) == counts["patterns_pure_quad_exact"]
    assert sum(1 for r in exact if not r["exact_pattern"]["pure_quad"]) == counts["patterns_mixed_arity_exact"]
    assert len(rules) - len(exact) == counts["rules_non_combinatorial"]
    kinds: dict[str, int] = {}
    for rule in rules:
        kinds[rule["kind"]] = kinds.get(rule["kind"], 0) + 1
    assert kinds == counts["rules_by_kind"]
    assert len({r["id"] for r in rules}) == len(rules)
    for rule in exact:
        if rule.get("exact") is False:
            assert rule.get("exact_pattern_note"), f"{rule['id']}: exact:false needs a reason"
            assert not cp.check_rule(rule).ok, f"{rule['id']}: exact:false but the stored pattern passes"
        else:
            assert rule.get("exact") is not False


def test_cli_prints_one_line_per_card_and_exits_with_the_gate() -> None:
    rules = _rules()
    bad = [rid for rid, rule in rules.items() if rule.get("exact_pattern")
           and not cp.check_rule(rule).ok and rule.get("exact") is not False]
    out = Path(cp.__file__).with_name(".check_cli_out.json")
    try:
        code = cp.main(["--json", str(out)])
    finally:
        out.unlink(missing_ok=True)
    assert code == (1 if bad else 0)
    assert not bad, bad


@pytest.mark.parametrize("ids", [["NO_SUCH_RULE"], ["RED_3_TO_1_UTURN,RED_4_TO_2_UTURN"], ["RED_3_TO_1_UTURN", "TYPO"]],
                         ids=["unknown", "comma-separated", "one-unknown"])
def test_cli_refuses_rule_ids_it_does_not_know(ids: list[str], capsys) -> None:
    """A typo in --rules must not turn the gate green by checking nothing."""
    assert cp.main(["--rules", *ids]) == 2
    assert "unknown rule id" in capsys.readouterr().err


def test_cli_known_rule_ids_still_pass_the_gate(capsys) -> None:
    assert cp.main(["--rules", "RED_3_TO_1_UTURN", "RED_4_TO_2_UTURN"]) == 0
    assert len(capsys.readouterr().out.strip().splitlines()) == 2


def test_card_without_pattern_data_is_reported_as_skip_not_pass(capsys) -> None:
    """The 7 non-combinatorial cards have nothing to check; their line must say so instead of PASS."""
    assert cp.main(["--rules", "POLE_CURVATURE_ISOLATION"]) == 0
    line = capsys.readouterr().out.strip().split()
    assert line[1] == "SKIP" and "no exact pattern" in " ".join(line)
    assert sum(1 for rule in _rules().values() if not rule.get("exact_pattern")) == 7


# --------------------------------------------------------------------------- 180-degree corners are reported, not failed

FLAT_CORNER_CARDS = {"RED_4_TO_2_KITE", "RED_3_TO_1_ASYM", "RED_4_TO_1_MIXED_PENT", "TERM_BEVEL_WIDTH_TRANSITION",
                    "TERM_PARTIAL_CHAMFER_END", "DENS_STAGGERED_HALF_CASCADE"}


def test_flat_corner_is_a_note_not_a_failure() -> None:
    kite_faces = [[0, 1, 4, 3], [1, 6, 5, 4], [1, 2, 7, 6]]
    kite = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0], [0.25, 1.0], [0.5, 1.0], [0.75, 1.0], [1.0, 1.0]]
    claims = dict(corners=[0, 2, 7, 3], boundary_sides=[2, 1, 4, 1])
    rep = cp.check_mesh(kite, kite_faces, **claims)
    assert rep.ok, rep.line()
    note = [c for c in rep.notes if c.name == "flat_corners"]
    assert len(note) == 1 and "faces 1;" in note[0].detail
    lifted = [list(v) for v in kite]
    lifted[5] = [0.5, 0.9]                                   # move the pole off the straight side: a real kite
    rep = cp.check_mesh(lifted, kite_faces, **claims)
    assert rep.ok, rep.line()
    assert not [c for c in rep.notes if c.name == "flat_corners"]
    assert cp._flat_corners(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]), [[0, 1, 2, 3]]) == []
    # 3D input takes the same test; v0, v2, v1 of the second quad are collinear
    strip = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    assert cp._flat_corners(strip, [[0, 1, 4, 3]]) == [] and cp._flat_corners(strip, [[3, 0, 2, 1]]) == [0]


def test_flat_corner_notes_name_exactly_the_kite_cards() -> None:
    """Six cards carry a quad with three collinear vertices in their flat reference layout (a pole on a straight line)."""
    reported = {rid for rid, rule in _exact_rules().items()
                if any(c.name == "flat_corners" for c in cp.check_rule(rule).notes)}
    assert reported == FLAT_CORNER_CARDS
    for rid in FLAT_CORNER_CARDS:
        assert "collinear" in _exact_rules()[rid]["exact_pattern"]["notes"], f"{rid}: the note must be stated on the card"


# --------------------------------------------------------------------------- the doc table agrees with the cards

def _doc_rows() -> dict[str, list[str]]:
    rows: dict[str, list[str]] = {}
    in_table = False
    for line in DOC_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("| ID | Kind |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                in_table = False
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            match = re.match(r"`([A-Z0-9_]+)`", cells[0])
            if match:
                rows[match.group(1)] = cells
    return rows


def _doc_sides(cell: str) -> list[int] | None:
    sides = re.search(r"`\[(\d+(?:,\d+)*)\](?:\*(\d+))?`", cell)
    if not sides:
        return None
    values = [int(v) for v in sides.group(1).split(",")]
    if sides.group(2):
        values = values * int(sides.group(2))
    hole = re.search(r"\+`O(\d+)`", cell)
    if hole:
        values = values + [int(hole.group(1))]
    return values


def _doc_faces(cell: str) -> tuple[int, int, int, int] | None:
    """(quads, tris, pentagons, other) as written, or None for the non-combinatorial rows."""
    if "non-combinatorial" in cell:
        return None
    quads = tris = pents = other = 0
    for count, kind in re.findall(r"(\d+)([QTP])", cell.split("->")[1]):
        if kind == "Q":
            quads += int(count)
        elif kind == "T":
            tris += int(count)
        else:
            pents += int(count)
    if not quads and not tris and not pents:
        slash = re.search(r"(\d+)/(\d+)", cell)
        quads = int(slash.group(1))
        assert slash.group(1) == slash.group(2), cell
    return quads, tris, pents, other


def test_doc_table_matches_the_cards() -> None:
    rows = _doc_rows()
    rules = _rules()
    assert set(rows) == set(rules), (set(rows) ^ set(rules))
    for rule_id, cells in rows.items():
        rule = rules[rule_id]
        assert cells[1].strip("`") == rule["kind"], rule_id
        pattern = rule.get("exact_pattern")
        faces = _doc_faces(cells[2])
        if pattern is None:
            assert faces is None, rule_id
            continue
        assert _doc_sides(cells[2]) == (list(pattern["boundary_sides"])
                                        + cp._as_list(pattern.get("inner_hole_edges"))), (rule_id, cells[2])
        quads, tris, pents, _ = faces
        arity = {int(k): v for k, v in pattern["face_counts_by_arity"].items()}
        assert (quads, tris, pents) == (arity.get(4, 0), arity.get(3, 0), arity.get(5, 0)), (rule_id, cells[2])
    # "0 int*" counts interior poles only (DENS_UNSUBDIVIDE_45_ROTATE has all its poles on the sawtooth rim)
        interior_only = cells[3].endswith("int*")
        poles = cells[3].replace(" int*", "").strip()
        want = {} if poles == "0" else {f"v{val}": int(n) for n, val in re.findall(r"(\d+)v(\d+)", poles)}
        topo = cp.Topo(len(pattern["vertices"]), pattern["faces"])
        _, irregular = cp.classify_vertices(topo, pattern["corners"])
        histogram: dict[str, int] = {}
        for vertex, (role, _, embedded) in irregular.items():
            if role == "interior" or not interior_only:
                histogram[f"v{embedded}"] = histogram.get(f"v{embedded}", 0) + 1
        assert want == histogram, (rule_id, cells[3])
        if not interior_only:
            assert want == {k: int(v) for k, v in pattern["irregular_summary"].items()}, (rule_id, cells[3])


# --------------------------------------------------------------------------- verified records and corrected sketches (GLM-V1)

CHANGED_CARDS = {"DENS_STAGGERED_HALF_CASCADE", "DENS_UNSUBDIVIDE_45_ROTATE", "FILL_CYL_CAP_GRID", "FILL_CYL_CAP_POLAR_WARNING",
                 "FILL_DOME_QUADSPHERE",
                 "POLE_SLIDE_LOOP_SHIFT", "RED_3_TO_1_ASYM", "RED_4_TO_1_MIXED_PENT", "RED_4_TO_2_KITE",
                 "TERM_ATOMIC_EDGE_ROTATE_DOUBLET", "TERM_BEVEL_WIDTH_TRANSITION", "TERM_PARTIAL_CHAMFER_END"}


def test_every_exact_card_has_a_verified_record() -> None:
    for rid, rule in _exact_rules().items():
        assert set(rule["verified"]) == {"by", "what_changed"}, rid
        assert rule["verified"]["by"].startswith("GLM-V1 "), rid
        assert rule["verified"]["what_changed"], rid
    assert not any(rule.get("verified") for rule in _rules().values() if not rule.get("exact_pattern"))


def test_the_cards_whose_text_was_corrected_are_pinned() -> None:
    """12 cards carry a correction or an added note; the other 26 passed as written and say so."""
    changed = {rid for rid, rule in _exact_rules().items()
               if not rule["verified"]["what_changed"].startswith("nothing: the card passed every check as written")}
    assert changed == CHANGED_CARDS and len(_exact_rules()) - len(changed) == 26


def test_every_law_carries_its_status() -> None:
    laws = cp.load_rules()["underlying_laws"]
    assert [law["id"] for law in laws] == ["LAW_1_PARITY", "LAW_2_GAUSS_BONNET", "LAW_3_POLE_PAIR_CONSERVATION",
                                           "LAW_4_VALENCE_3_5_COMPLETENESS", "LAW_5_POLE_IMMOBILITY_TRANSLATION",
                                           "LAW_6_TRIM_PAD_BASIS", "LAW_7_SUBD_STENCIL_ISOLATION", "LAW_8_AXIS_ALIGNED_PLANARITY"]
    for law in laws:
        assert set(law["verified"]) == {"by", "what_changed", "status"} and law["verified"]["status"]
    gauss_bonnet, parity, pairs = laws[1], laws[0], laws[2]
    assert "+ sum_f (4 - k_f)" in gauss_bonnet["formula"]          # the face term the old formula lacked
    assert "if and only if" not in parity["statement"]
    assert "if only valence-3 and valence-5" in pairs["formula"]
    assert "not a multiple of 4" in laws[4]["formula"]                # Peng 2011 Thm 7.1 (the old text had "v != 4")
    assert "trimming shortens the two neighbouring sides" in laws[5]["formula"]   # Takayama 2014 Sec. 2.1
    assert "practitioner rule" in laws[4]["formula"]
    doc = DOC_PATH.read_text(encoding="utf-8")
    assert r"v\not\equiv 0\pmod 4" in doc                                  # the theorem's own condition, as in the paper
    crease_row = next(line for line in doc.splitlines() if line.startswith("| `SUPP_SEMISHARP_CREASES`"))
    assert r"$s\in[0,10]$" in crease_row and r"[0,5]" not in crease_row    # OpenSubdiv: 0-10, above 5 rarely needed
    # the formula as now written holds on all 38 cards, the old one (without the face term) on 35
    for rid, rule in _exact_rules().items():
        rep = cp.check_rule(rule)
        f = rep.facts
        assert f["sum_int"] + f["sum_bnd"] + f["sum_face"] == 4 * f["chi"], rid
        if rep.facts["arity"].get(4, 0) != rep.facts["n_faces"]:      # mixed-arity cards: the face term is not zero
            assert f["sum_face"] != 0, rid


def test_redrawn_and_trimmed_ascii_sketches() -> None:
    rules = _rules()
    sketch = rules["RED_3_TO_1_ASYM"]["ascii_sketch"]
    assert len({len(line) for line in sketch}) == 1                        # a closed rectangle
    assert sketch[0] == "+---+---+---+" and sketch[-1] == "+---------v5+"   # 3 cells on top; the v5 pole is the bottom-right corner
    assert [line.index("\\") for line in sketch[1:-1]] == list(range(4, 12))  # diagonal from x = 1/3 to that corner
    assert sketch[1].index("v3") == 7                                     # the v3 pole at x = 2/3 on the top side
    assert rules["RED_4_TO_1_MIXED_PENT"]["ascii_sketch"][1] == "|   \\       /   |"
