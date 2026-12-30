"""FYM-FS4: partial coverage (template term on part of a region) and the watertight join helpers
(scripts/structure/terms/characters.py). numpy + scipy only; the tiny template is the committed primitive_capsule."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import terms as T
import terms.template as TT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "terms"))
import characters as C  # noqa: E402


def _open_cube():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    return V, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4]]   # face x = 1 missing


def test_edge_stats_and_watertight_rule():
    V, Q = _open_cube()
    e = C.edge_stats(Q)
    assert e == {"edges": 12, "boundary_edges": 4, "boundary_loops": 1, "non_manifold_edges": 0}
    closed = {"boundary_edges": 0, "boundary_loops": 0}
    assert C.watertight_ok(closed, closed) and not C.watertight_ok(closed, e)
    assert C.watertight_ok(e, e) and not C.watertight_ok(e, {"boundary_edges": 8, "boundary_loops": 2})


def test_seal_closes_new_holes_with_consistent_winding():
    V, Q = _open_cube()
    faces, info = C.seal_new_holes(V, Q, loops_in=0)
    assert info["filled"] == 1 and C.edge_stats(faces)["boundary_edges"] == 0
    d = Counter((int(f[i]), int(f[(i + 1) % len(f)])) for f in faces for i in range(len(f)))
    assert max(d.values()) == 1                                     # every directed edge once: one orientation
    faces2, info2 = C.seal_new_holes(V, Q, loops_in=1)              # the input's own opening is kept
    assert info2["filled"] == 0 and faces2 == Q


def test_min_area_fill_of_a_planar_polygon_covers_its_area():
    n = 12
    V = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), 0.0] for i in range(n)])
    tris = C.fill_loop_min_area(V, list(range(n)))
    a = sum(0.5 * np.linalg.norm(np.cross(V[b] - V[a_], V[c] - V[a_])) for a_, b, c in tris)
    assert len(tris) == n - 2 and abs(a - 0.5 * n * np.sin(2 * np.pi / n)) < 1e-9


@pytest.mark.needs_template_cache
def test_split_partial_accepts_the_template_on_its_part_and_searches_the_rest():
    tpl = TT.load_template("primitive_capsule")
    Vc = tpl.lods[2]["V"] * 2.0
    Fc = TT.quads_to_tris(tpl.lods[2]["Q"])
    fam = TT.TemplateTerm()
    reg_c = T.Region(Vc, Fc, None, 0.0, {})
    ft_c = fam.fit(T.Candidate("template", {"template": "primitive_capsule"}), reg_c)   # the capsule alone: accepted
    assert np.isfinite(ft_c.loss)
    box = T.families()["box"].emit({"c": [0, -3.0, 0], "R": np.eye(3).tolist(), "half": [1.5, 0.6, 1.5],
                                    "bevel": 0.0}, T.Level("f", None, 0.2))
    Vb, Fb = T.subdivide_long(box.V, box.F, 0.15)
    V = np.vstack([Vc, Vb])
    F = np.vstack([Fc, Fb + len(Vc)])
    reg = T.Region(V, F, None, reg_c.h, {})
    ft = fam.scored(ft_c.params, reg)                               # the same template on capsule + plinth
    assert ft.loss > T.ACCEPT_LOSS                                  # the whole region is NOT explained by it
    an = {"F": F, "regions": [{"component": 0, "searched": True, "faces": np.arange(len(F)), "region": reg,
                               "program": T.Program([ft], ft.loss, np.zeros(len(F), bool), False),
                               "explained_faces": np.zeros(len(F), bool)}]}
    notes = C.split_partial(an, [(reg, ft)])
    assert notes[0]["split"] == "yes" and notes[0]["sub_region_loss_h"] <= T.ACCEPT_LOSS
    r_e, r_r = an["regions"]
    assert r_e["program"].accepted and r_e["program"].terms[0].family == "template"
    assert set(r_e["faces"].tolist()) <= set(range(len(Fc)))       # the template explains the capsule only
    assert r_r["program"].accepted and r_r["program"].terms[0].family == "box"   # the plinth is a box term
    assert r_e["full_region"] is reg and r_e["explained_faces"].sum() == len(r_e["faces"])
