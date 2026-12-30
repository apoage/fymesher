"""FYM-U3 tests: review-2 fixes (F1 exact overlap vs adjacency, F2 deterministic packer, F6 reuse digits)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL", reason="spike dependency `pillow` missing: see scripts/spikes/README.md")
pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from uv_overlap import measure_uv_overlap, strict_flipped_faces

R = 1024


def _m(F, uv, res=R, chart=None, group=None):
    F = np.asarray(F, dtype=np.int64)
    uv = np.asarray(uv, dtype=np.float64)
    return measure_uv_overlap(F, uv, res, chart_lab=None if chart is None else np.asarray(chart),
                              face_group=None if group is None else np.asarray(group))


# ---- F1: synthetic fold-over across a shared edge (identical UVs at the two shared vertices)
FOLD_F = [[0, 1, 2], [0, 1, 3]]
FOLD_UV = [[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [0, 1]]]


def test_f1_fold_over_across_shared_edge_counts_as_overlap() -> None:
    m = _m(FOLD_F, FOLD_UV, chart=[0, 0])
    assert m["unintended_texels"] == 262656  # 0.25 R^2 (+ the R diagonal centres), exact raster of the review


def test_f1_fold_over_moved_corner_variant() -> None:
    uv = [[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [0, 1]]]
    uv[1][0] = [0.001, 0.0]  # one shared corner moved: no longer UV-identical at vertex 0, still identical at vertex 1
    m = _m(FOLD_F, uv, chart=[0, 0])
    assert m["unintended_texels"] > 262000


def test_f1_fold_over_in_declared_stack_is_not_hidden() -> None:
    # same fold group, different charts: intended bucket, but the texels must at least be counted somewhere
    m = _m(FOLD_F, FOLD_UV, chart=[0, 1], group=[0, 0])
    assert m["unintended_texels"] + m["intended_texels"] == 262656


def test_f1_single_shared_vertex_nested_face_counts() -> None:
    # face 1 lies fully inside face 0 and shares ONE vertex at an identical UV (flight_helmet 161/82 pattern)
    F = [[0, 1, 2], [0, 3, 4]]
    uv = [[[0, 0], [1, 0], [0, 1]], [[0, 0], [0.4, 0], [0, 0.4]]]
    m = _m(F, uv, chart=[0, 0])
    assert abs(m["unintended_texels"] - 0.08 * R * R) < 0.002 * R * R  # area of the nested face


def test_f1_shallow_sliver_overlap_below_uv_tol_counts() -> None:
    # Two small UV-adjacent triangles sharing vertex 0 whose interiors overlap by depth 5e-5 (< uv_tol=1e-4)
    # right across a real 1024^2 pixel centre (512.5/1024, 512.5/1024): must NOT be exempted by uv_tol!
    cx, cy = 512.5 / R, 512.5 / R
    v0 = [cx - 1e-3, cy - 2e-5]
    F = [[0, 1, 2], [0, 3, 4]]
    uv = [
        [v0, [cx + 1e-3, cy - 2e-5], [cx, cy + 2e-3]],
        [v0, [cx + 1e-3, cy - 2e-3], [cx, cy + 3e-5]],
    ]
    m = _m(F, uv, chart=[0, 0])
    assert m["unintended_texels"] >= 1, f"shallow sliver overlap (< uv_tol) was hidden: {m}"


def test_f1_chart_defect_faces_catches_subpixel_adjacent_sliver_overlap() -> None:
    # Two CCW UV-adjacent slivers in a unit-extent chart whose interiors overlap in a 0.25-texel strip
    # strictly between normalised 1024^2 pixel centres: raster@1024 misses the overlap at chart-normalised
    # phase, yet packing at another phase hits a real 1024^2 texel (gopro_clamp fold bug).
    from unwrap_charts import chart_defect_faces

    v0 = [0.50002, 0.2]
    F = np.array([[0, 1, 2], [0, 3, 4], [5, 6, 7], [8, 9, 10]], dtype=np.int64)
    uv = np.array([
        [v0, [0.50026, 0.2], [0.50014, 0.205]],
        [v0, [0.50014, 0.195], [0.50026, 0.202]],  # CCW (no flip), overlaps tri 0 in x in [0.50002, 0.50026]
        [[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]],
        [[0.95, 0.95], [1.0, 0.95], [1.0, 1.0]],
    ], dtype=np.float64)
    bad = chart_defect_faces(F, uv, res=R)
    assert bad[0] and bad[1], f"chart_defect_faces missed sub-pixel adjacent sliver overlap: {bad}"
    assert not bad[2] and not bad[3]


def test_f1_adjacent_flip_over_shared_edge_is_flagged() -> None:
    # consistently oriented 3D neighbours (v0 v1 v2) / (v1 v0 v3) folded onto the same side of the shared edge
    F = [[0, 1, 2], [1, 0, 3]]
    uv = [[[0, 0], [1, 0], [1, 1]], [[1, 0], [0, 0], [0, 1]]]
    m = _m(F, uv, chart=[0, 0])
    assert m["unintended_texels"] == 262656
    f = strict_flipped_faces(np.asarray(uv, dtype=np.float64), np.zeros(2, dtype=np.int64))
    assert f.tolist() == [False, True]  # the reversed-orientation face is a flip


# ---- the 6 known-answer maps of the review (part b), must stay exact
def test_ka1_no_overlap_half_atlas_squares() -> None:
    F = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    uv = [[[0, 0], [.5, 0], [.5, 1]], [[0, 0], [.5, 1], [0, 1]], [[.5, 0], [1, 0], [1, 1]], [[.5, 0], [1, 1], [.5, 1]]]
    m = _m(F, uv, chart=[0, 0, 1, 1])
    assert (m["occupied_texels"], m["unintended_texels"], m["reuse_measured"]) == (R * R, 0, 1.0)


def test_ka2_strip_overlap_and_intended_variant() -> None:
    F = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    A = [[0, 0], [.55, 0], [.55, 1]], [[0, 0], [.55, 1], [0, 1]]
    B = [[.45, 0], [1, 0], [1, 1]], [[.45, 0], [1, 1], [.45, 1]]
    uv = [*A, *B]
    m = _m(F, uv, chart=[0, 0, 1, 1])
    assert (m["unintended_texels"], m["unintended_cross_chart_texels"], m["occupied_texels"]) == (104448, 104448, R * R)
    m2 = _m(F, uv, chart=[0, 0, 1, 1], group=[0, 0, 0, 0])
    assert (m2["unintended_texels"], m2["intended_texels"]) == (0, 104448)


def test_ka3_bowtie_shared_vertex_different_uv() -> None:
    F = [[0, 1, 2], [0, 3, 4]]
    uv = [[[0, 0], [1, 0], [1, 1]], [[1, 0], [0, 0], [0, 1]]]
    m = _m(F, uv, chart=[0, 0])
    assert (m["unintended_texels"], m["occupied_texels"], m["hits"]) == (262656, 786944, 1049600)


def test_ka4_mirror_fold_and_groups() -> None:
    F = [[0, 1, 2], [3, 4, 5]]
    uv = [[[0, 0], [1, 0], [0, 1]], [[1, 0], [0, 0], [0, 1]]]
    n = R * (R + 1) // 2
    m = _m(F, uv, chart=[0, 1])
    assert (m["unintended_texels"], m["reuse_measured"]) == (n, 2.0)
    m = _m(F, uv, chart=[0, 1], group=[0, 0])
    assert (m["unintended_texels"], m["intended_texels"]) == (0, n)
    m = _m(F, uv, chart=[0, 1], group=[0, 1])
    assert m["unintended_texels"] == n


def test_ka5_flips() -> None:
    uv = np.array([[[.5, .5], [1, .5], [1, 1]], [[.5, .5], [.5, 1], [1, 1]], [[.5, .5], [0, 1], [0, .5]]], dtype=float)
    # triangle 1 clockwise, others counter-clockwise
    f = strict_flipped_faces(uv, np.zeros(3, dtype=np.int64))
    assert f.tolist() == [False, True, False]
    assert strict_flipped_faces(uv[:, ::-1], np.zeros(3, dtype=np.int64)).tolist() == [False, True, False]


def test_ka6_shared_edge_touch_is_exempt() -> None:
    F = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]
    P = [[0, 0], [.5, 0], [1, 0], [0, 1], [.5, 1], [1, 1]]
    uv = [[P[i] for i in f] for f in F]
    for res in (1024, 512):
        m = _m(F, uv, res=res, chart=[0, 0, 1, 1])
        assert (m["unintended_texels"], m["reuse_measured"], m["occupied_texels"]) == (0, 1.0, res * res)


# ---- F2: the packer choice must not depend on a race between two multithreaded xatlas runs
def test_f2_auto_never_depends_on_xatlas_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import uv_pack_metrics as upm
    from unwrap_charts import ChartUV
    calls = {"n": 0}

    def fake_xatlas(*a, **k):
        calls["n"] += 1
        return False

    monkeypatch.setattr(upm, "_pack_groups_with_xatlas", fake_xatlas)
    rng = np.random.default_rng(0)
    charts = []
    F = []
    n0 = 0
    for k in range(6):
        t = rng.uniform(0.05, 0.2) * np.array([[0, 0], [1, 0], [0, 1.0 + k * 0.1]])
        F.append([n0, n0 + 1, n0 + 2])
        n0 += 3
        charts.append(ChartUV(chart_id=k, face_ids=np.array([k]), uv_corners=t[None], kind="organic",
                              area_3d=1.0, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0, fold_group_id=k))
    r = upm.pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=np.array(F), packer="auto")
    assert calls["n"] == 0, "packer='auto' must not run (or depend on) multithreaded xatlas"
    assert r["packer"] in ("bitmask", "shelf")
    assert r["packer_requested"] == "auto"


def test_f2_six_repeats_identical_packer_pack_gap() -> None:
    import copy
    from uv_pack_metrics import pack_folded_charts
    from test_uv_u2 import _charts_from_default_run
    mesh, topo, charts = _charts_from_default_run("boombox")
    seen = []
    for _ in range(6):
        pk = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=mesh.F, packer="auto")
        ev = evaluate_uv_layout_min(mesh, topo, pk["uv_corners"])
        seen.append((pk["packer"], ev["pack_eff_pct"], ev["min_island_gap_px"], pk["uv_corners"].tobytes()))
    assert len(set(seen)) == 1, [s[:3] for s in seen]


def evaluate_uv_layout_min(mesh, topo, uv):
    from uv_pack_metrics import evaluate_uv_layout
    return evaluate_uv_layout(mesh.V, mesh.F, uv, topo, np.ones(len(mesh.F)), None, None)


# ---- F6: reuse is reported raw (no rounding that hides 1.0001)
def test_f6_reuse_factor_is_not_rounded() -> None:
    from uv_pack_metrics import evaluate_uv_layout
    F = np.array([[0, 1, 2], [3, 4, 5]])
    # two triangles sharing one texel row's worth of overlap: reuse slightly above 1
    uv = np.array([[[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]], [[0.4 - 1.5 / 1024, 0.1], [0.7, 0.1], [0.4 - 1.5 / 1024, 0.4]]])
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=float)
    ev = evaluate_uv_layout(V, F, uv, __import__("uv_common").build_edge_topology(F), np.ones(2), None, None)
    r = ev["reuse_factor"]
    assert r > 1.0 and r != round(r, 3), r
