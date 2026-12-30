"""FYM-FS5: the owner-scene scorer on the tiny committed fixture (no Blender, no network, no skips)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scene_score as S  # noqa: E402
from build_parts import box_mesh, rounded_prism, uv_sphere  # noqa: E402
from scene_common import PART_ID, mesh_stats, read_obj, triangulate  # noqa: E402

FX = HERE / "fixture" / "owner_v1_3k.obj"
FX_LABELS = HERE / "fixture" / "owner_v1_3k_labels.npy"
GT_V1 = HERE / "gt" / "v1.json"


def test_fixture_topology_facts():
    V, F = read_obj(FX)
    st = mesh_stats(V, F)
    assert st["tris"] == 3000 and st["watertight"] and st["components"] == 2
    assert st["boundary_edges"] == 0 and st["nonmanifold_edges"] == 0
    assert S.t_junctions(V, F) == 0
    # open it: drop the faces above z = 1.0 -> boundary appears, watertight is lost
    T = triangulate(F)
    keep = V[T].mean(1)[:, 2] < 1.0
    st2 = mesh_stats(V, T[keep].tolist())
    assert not st2["watertight"] and st2["boundary_edges"] > 0


def test_t_junction_and_double_wall_detected():
    # two quads side by side, the right one split at the shared edge's midpoint on one side only: one T-junction
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0], [1, 0.5, 0]], float)
    F = [[0, 1, 2, 3], [1, 4, 6], [4, 5, 6], [6, 5, 2]]
    assert S.t_junctions(V, F) == 1
    # a closed box plus a copy of its bottom face shifted by 0.1 % and turned inside out: a double wall
    Vb, Fb = box_mesh(np.array([0.5, 0.5, 0.5]))
    Vw = np.vstack([Vb, Vb[:4] + [0, 0, 0.001]])
    Fw = Fb + [[8 + i for i in reversed(Fb[0])]]
    assert S.double_walls(Vw, Fw)["faces"] >= 2
    assert S.double_walls(Vb, Fb)["faces"] == 0


def test_nearest_part_labels_and_region_iou():
    Vb, Fb = box_mesh(np.array([0.5, 0.5, 0.5]))
    Vs, Fs = uv_sphere(0.4, 24, 12)
    Vs = Vs + [2.0, 0, 0]
    parts = {"cube": (Vb, triangulate(Fb)), "sphere": (Vs, triangulate(Fs))}
    Q = np.vstack([S.sample_surface(Vb, triangulate(Fb), 200, 1), S.sample_surface(Vs, triangulate(Fs), 100, 2)])
    lab, d = S.nearest_part_labels(Q, parts, n_per_part=5000)
    assert (lab[:200] == PART_ID["cube"]).all() and (lab[200:] == PART_ID["sphere"]).all()
    assert float(d.max()) < 0.05
    # region IoU on the fixture labels: perfect prediction -> 1, one part merged into another -> < 1
    true = np.load(FX_LABELS).astype(np.int64)
    assert len(true) == 3000 and set(true.tolist()) == set(range(6))
    best = S.best_iou_per_part(true.copy(), true)
    assert all(v["iou"] == 1.0 for v in best.values())
    pred = true.copy()
    pred[pred == PART_ID["soup"]] = PART_ID["cube"]
    best2 = S.best_iou_per_part(pred, true)
    assert best2["soup"]["iou"] < 1.0 and best2["cube"]["iou"] < 1.0 and best2["sphere"]["iou"] == 1.0
    pred[:] = -1
    assert all(v["iou"] == 0.0 for v in S.best_iou_per_part(pred, true).values())


def test_param_errors_against_gt():
    gt = json.loads(GT_V1.read_text())["parts"]
    b = gt["bevel_cube"]
    exact = {"half_extents": b["half_extents"][::-1], "centre": b["centre"], "bevel_r": b["bevel"]["radius"]}
    e = S.param_errors("box_with_bevel", exact, b)
    assert e == {"half_extents_max_rel": 0.0, "centre_rel": 0.0, "bevel_r_rel": 0.0}
    off = dict(exact, bevel_r=b["bevel"]["radius"] * 1.02)
    assert abs(S.param_errors("box_with_bevel", off, b)["bevel_r_rel"] - 0.02) < 1e-9
    s = gt["sphere"]
    assert S.param_errors("sphere", {"radius": s["radius"] * 0.97, "centre": s["centre"]}, s)["radius_rel"] == 0.03
    c = gt["canister"]
    ax = c["elliptic_section_semi_axes"]
    e = S.param_errors("cylinder", {"radius": 0.5 * (ax[0] + ax[1]), "height": c["height_after_squash"],
                                    "centre": c["centre"]}, c)
    assert e["radius_rel"] == 0.0 and e["height_rel"] == 0.0 and e["section_ellipticity_true"] > 1.5


def test_rounded_prism_is_closed():
    V, F = rounded_prism(np.array([0.4, 0.4, 0.4]), 0.1, 6)
    st = mesh_stats(V, F)
    assert st["watertight"] and st["components"] == 1
