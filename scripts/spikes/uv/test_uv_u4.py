"""FYM-U4 tests: area-correcting relaxation, pack-driven splitting, packer knobs (all off by default).

Tests that need real bench models skip when ~/.cache/fymesher-bench is absent.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL", reason="spike dependency `pillow` missing: see scripts/spikes/README.md")
pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_uv_u2 import _bench_model, _charts_from_default_run
from uv_area_relax import _signed_area, relax_area
from uv_overlap import measure_uv_overlap
from uv_pack_metrics import detect_uv_seams_and_charts, evaluate_uv_layout, pack_folded_charts
from unwrap_charts import triangle_uv_distortion


def _dome(n: int = 14):
    """A spherical cap (disk) with an area-distorting but flip-free conformal-ish flattening (stereographic)."""
    r = np.linspace(0.0, 1.0, n + 1)
    th = np.linspace(0.0, 2 * math.pi, 4 * n, endpoint=False)
    pts = [(0.0, 0.0)] + [(ri, t) for ri in r[1:] for t in th]
    P = np.array([[ri * math.cos(t), ri * math.sin(t)] for ri, t in pts])
    # lift to a cap of the unit sphere (polar angle <= 100 deg) by inverse stereographic of the disk
    pol = np.radians(100.0) * np.hypot(P[:, 0], P[:, 1])
    ph = np.arctan2(P[:, 1], P[:, 0])
    V = np.stack([np.sin(pol) * np.cos(ph), np.sin(pol) * np.sin(ph), np.cos(pol)], 1)
    stereo = np.tan(pol / 2.0)  # conformal image: density falls strongly with the polar angle
    UV = np.stack([stereo * np.cos(ph), stereo * np.sin(ph)], 1)
    from scipy.spatial import Delaunay
    F = Delaunay(P).simplices.astype(np.int64)
    a = _signed_area(UV, F)
    F[a < 0] = F[a < 0][:, ::-1]
    return V, F, UV[F]


def test_u4_relax_equalises_density_without_flips_and_is_deterministic() -> None:
    V, F, uv = _dome()
    d0 = triangle_uv_distortion(V, F, uv)
    outs = [relax_area(V, F, uv, iters=40, angle_cap=2.0) for _ in range(3)]
    assert outs[0].tobytes() == outs[1].tobytes() == outs[2].tobytes()
    d1 = triangle_uv_distortion(V, F, outs[0])
    assert d1["flip_frac"] == 0.0
    assert d1["area_dist_p95"] < d0["area_dist_p95"] - 0.2, (d0["area_dist_p95"], d1["area_dist_p95"])


def test_u4_relax_respects_angle_cap_and_returns_input_when_it_cannot_improve() -> None:
    V, F, uv = _dome()
    d0 = triangle_uv_distortion(V, F, uv)
    out = relax_area(V, F, uv, iters=40, angle_cap=d0["angle_dist_mean"] + 1e-6)
    d1 = triangle_uv_distortion(V, F, out)
    assert d1["angle_dist_mean"] <= d0["angle_dist_mean"] + 1e-6
    assert d1["flip_frac"] == 0.0
    assert relax_area(V, F, uv, iters=0) is uv  # off = untouched object


def test_u4_relax_refuses_input_with_a_flip() -> None:
    V, F, uv = _dome()
    bad = uv.copy()
    f0 = F[0]
    # move the first vertex of face 0 across the opposite edge, in EVERY corner that uses it (a true flip, welded)
    q = uv[0]
    new = q[1] + q[2] - q[0]
    bad[F == f0[0]] = new
    assert (0.5 * ((bad[:, 1, 0] - bad[:, 0, 0]) * (bad[:, 2, 1] - bad[:, 0, 1]) - (bad[:, 1, 1] - bad[:, 0, 1]) * (bad[:, 2, 0] - bad[:, 0, 0])) <= 0).any()
    assert relax_area(V, F, bad, iters=10) is bad


@pytest.mark.parametrize("rot", [2, 4])
def test_u4_packer_knobs_keep_padding_and_no_overlap(rot: int) -> None:
    mesh, topo, charts = _charts_from_default_run("milk_truck")
    pk = pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=mesh.F, packer="bitmask", pack_grid_res=256, pack_rotations=rot)
    uv = pk["uv_corners"]
    _s, lab, _n = detect_uv_seams_and_charts(mesh.F, uv, topo)
    ev = evaluate_uv_layout(mesh.V, mesh.F, uv, topo, np.ones(len(mesh.F)), None, None)
    assert ev["min_island_gap_px"] >= 4.0
    assert measure_uv_overlap(mesh.F, uv, 1024, chart_lab=lab)["unintended_texels"] == 0
    assert pk["pack_check"]["ok"] is True and pk["packer"] == "bitmask"
    assert ev["n_flipped_faces_strict"] == 0


def test_u4_default_packer_arguments_are_the_old_behaviour() -> None:
    mesh, topo, charts = _charts_from_default_run("milk_truck")
    a = pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=mesh.F, packer="bitmask")["uv_corners"].tobytes()
    mesh, topo, charts = _charts_from_default_run("milk_truck")
    b = pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=mesh.F, packer="bitmask", pack_grid_res=192, pack_rotations=2)["uv_corners"].tobytes()
    assert a == b


def test_u4_pack_split_improves_pack_keeps_layout_valid_and_is_deterministic() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("water_bottle")
    base = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)
    runs = [run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, pack_kwargs={"pack_split_rounds": 2}) for _ in range(3)]
    assert runs[0]["pack_info"]["uv_corners"].tobytes() == runs[1]["pack_info"]["uv_corners"].tobytes() == runs[2]["pack_info"]["uv_corners"].tobytes()
    ev, ev0 = runs[0]["eval"], base["eval"]
    assert runs[0]["unwrap_info"]["n_pack_split_rounds"] >= 1
    assert ev["pack_eff_pct"] > ev0["pack_eff_pct"] + 10.0
    assert ev["overlap_texels"] == 0 and ev["n_flipped_faces_strict"] == 0 and ev["min_island_gap_px"] >= 4.0
    assert base["unwrap_info"]["n_pack_split_rounds"] == 0  # default: no splitting


def test_u4_pack_split_off_is_byte_identical_to_the_explicit_zero() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("syn_l_extrusion")
    a = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)["pack_info"]["uv_corners"].tobytes()
    b = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, pack_kwargs={"pack_split_rounds": 0},
                             unwrap_kwargs={"area_relax_iters": 0})["pack_info"]["uv_corners"].tobytes()
    assert a == b


def test_u4_relax_in_pipeline_has_no_flips_or_overlap() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("boombox")
    ev = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings,
                              unwrap_kwargs={"area_relax_iters": 30, "area_relax_angle_cap": 1.5})["eval"]
    assert ev["n_flipped_faces_strict"] == 0 and ev["overlap_texels"] == 0 and ev["min_island_gap_px"] >= 4.0


def test_u4_near_square_group_keeps_the_old_orientation_choice() -> None:
    """Regression (found by a byte comparison against the old packer): a near-square silhouette (|w-h| <= 2 cells)
    still takes the orientation with the shorter height; with 2 rotations that is the 90-degree one when h > w."""
    from uv_pack_metrics import _try_pack_at_scale
    uv = np.array([[[0.0, 0.0], [10.0, 0.0], [10.0, 11.9]], [[0.0, 0.0], [10.0, 11.9], [0.0, 11.9]]])
    pl = _try_pack_at_scale([uv], 1.0, 192, 1, 2)
    assert pl is not None and pl[0][2] == 1
    pl4 = _try_pack_at_scale([uv], 1.0, 192, 1, 4)
    assert pl4 is not None and pl4[0][2] == 1


def test_u4_relax_never_accepts_a_flip_even_with_an_aggressive_step() -> None:
    V, F, uv = _dome()
    out = relax_area(V, F, uv, iters=60, angle_cap=50.0, eta=2.5)
    d = triangle_uv_distortion(V, F, out)
    assert d["flip_frac"] == 0.0 and not d["flip_mask"].any()
    P = np.zeros((int(F.max()) + 1, 2))
    P[F.ravel()] = out.reshape(-1, 2)
    assert (_signed_area(P, F) > 0).all()


# ---- FYM-U4v defect regressions (red-first before patches) ----

def test_u4v_relax_handles_tiny_positive_sliver_without_crash() -> None:
    """Valid positive chart with a sliver face having a0 < 1e-9 * a0.max() must not crash with TypeError."""
    V, F, UV = [], [], []
    for i in range(7):
        b = 3 * i
        V += [[i * 2.0, 0.0, 0.0], [i * 2.0 + 1.0, 0.0, 0.0], [i * 2.0, 1.0, 0.0]]
        UV += [[[i * 2.0, 0.0], [i * 2.0 + 1.0, 0.0], [i * 2.0, 1.0]]]
        F.append([b, b + 1, b + 2])
    b = 21
    V += [[20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [20.0, 1.0, 0.0]]
    UV += [[[20.0, 0.0], [20.0 + 1e-5, 0.0], [20.0, 1e-6]]]
    F.append([b, b + 1, b + 2])
    V_arr, F_arr, UV_arr = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(UV, float)
    out = relax_area(V_arr, F_arr, UV_arr, iters=10, angle_cap=10.0)
    assert out.shape == UV_arr.shape
    assert np.all(np.isfinite(out))


def test_u4v_pack_split_rejects_invalid_pack_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """A split round whose pack_check['ok'] is False must never be accepted even if UV triangle area grew."""
    import run_uv_spike as rus
    from mesh_io import make_untextured_rich_mesh
    from uv_common import build_edge_topology

    # 8-tri L-shaped planar mesh so pick_charts_to_split finds a candidate when split_rounds=1
    coords = np.array([
        [0, 0], [1, 0], [2, 0], [0, 0.5], [1, 0.5], [2, 0.5], [0, 1.5], [1, 1.5], [0, 2.5], [1, 2.5],
    ], dtype=float)
    V = np.column_stack([coords, np.zeros(len(coords))])
    F = np.array([
        [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
        [3, 4, 7], [3, 7, 6], [6, 7, 9], [6, 9, 8],
    ], dtype=np.int64)
    mesh = make_untextured_rich_mesh("syn_L", V, F)
    topo = build_edge_topology(F)
    vis = np.ones(len(F), dtype=float)

    real_pack = rus.pack_folded_charts
    calls = {"n": 0}

    def fake_pack(*args, **kwargs):
        calls["n"] += 1
        pk = real_pack(*args, **kwargs)
        if calls["n"] >= 2:
            # Pretend round 2 had huge UV area (higher pack_pct) but FAILED pack_check!
            pk = dict(pk)
            pk["uv_corners"] = pk["uv_corners"] * 1.5
            pk["pack_check"] = {"ok": False, "unintended_texels": 50, "out_of_range_faces": 1, "min_gap_px": 1.0}
        return pk

    monkeypatch.setattr(rus, "pack_folded_charts", fake_pack)
    res = rus.run_ours_uv_pipeline(
        mesh, topo, vis, pack_kwargs={"pack_split_rounds": 1, "pack_split_min_gain_pct": 0.1},
    )
    assert calls["n"] == 2
    assert res["unwrap_info"]["n_pack_split_rounds"] == 0
    assert res["pack_info"]["pack_check"]["ok"] is True


def test_u4v_split_struct_info_ignores_already_marked_seams() -> None:
    """split_struct_info must not increment n_new when every cut edge is already marked in seam_mask."""
    from uv_common import build_edge_topology
    from uv_pack_split import split_struct_info
    from unwrap_charts import ChartUV

    coords = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2], [1, 2], [2, 2]], dtype=float)
    V = np.column_stack([coords, np.zeros(len(coords))])
    F = np.array([
        [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4],
        [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7],
    ], dtype=np.int64)
    topo = build_edge_topology(F)
    nE = len(topo["edges"])
    si = {
        "seam_mask": np.ones(nE, dtype=bool),
        "seam_tag": np.full(nE, "hard", dtype=object),
        "edge_cut_weight": np.ones(nE, dtype=float),
    }
    chart = ChartUV(
        chart_id=0, face_ids=np.arange(len(F), dtype=np.int64), uv_corners=coords[F],
        kind="plane", area_3d=4.0, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0,
    )
    _si2, n_new = split_struct_info(V, F, topo, si, [chart], [0])
    assert n_new == 0


# ---- FYM-U4v mutant killers (fast synthetic tests for every new parameter and invariant) ----

def _l_shape_mesh_and_uv():
    """Welded 4-triangle L-shape chart (1 UV island, significant bbox waste, requires 180-deg to interlock)."""
    pts = np.array([
        [0.0, 0.0], [1.0, 0.0], [1.0, 0.25], [0.25, 0.25], [0.0, 0.25], [0.25, 0.65], [0.0, 0.65],
    ], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [4, 3, 5], [4, 5, 6]], dtype=np.int64)
    return pts, F, pts[F]


def test_u4v_pick_charts_to_split_respects_frac_and_min_waste() -> None:
    """Kills M2 (pack_split_frac ignored), M12a (split never), and M12b (split always pick)."""
    from unwrap_charts import ChartUV
    from uv_pack_split import chart_waste, pick_charts_to_split

    # 5 high-waste L-shapes (different scales so waste is strictly ordered) + 5 zero-waste tiled squares
    charts: list[ChartUV] = []
    _, _, L_uv = _l_shape_mesh_and_uv()
    for i in range(5):
        sc = 0.5 + 0.1 * i
        uv = np.vstack([L_uv * sc, L_uv * sc])[:8]  # >= 8 faces
        # Build non-overlapping 8-tri L-shape so bbox - area > 0.05
        t_uv = np.array([
            [[0.0, 0.0], [0.5, 0.0], [0.5, 0.15]], [[0.0, 0.0], [0.5, 0.15], [0.0, 0.15]],
            [[0.5, 0.0], [1.0, 0.0], [1.0, 0.15]], [[0.5, 0.0], [1.0, 0.15], [0.5, 0.15]],
            [[0.0, 0.15], [0.15, 0.15], [0.15, 0.5]], [[0.0, 0.15], [0.15, 0.5], [0.0, 0.5]],
            [[0.0, 0.5], [0.15, 0.5], [0.15, 0.9]], [[0.0, 0.5], [0.15, 0.9], [0.0, 0.9]],
        ], dtype=np.float64) * sc
        charts.append(ChartUV(
            chart_id=len(charts), face_ids=np.arange(8, dtype=np.int64), uv_corners=t_uv,
            kind="plane", area_3d=1.0, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0,
        ))
    sq_tris = []
    for ix in range(2):
        for iy in range(2):
            x0, y0 = ix * 0.25, iy * 0.25
            sq_tris.append([[x0, y0], [x0 + 0.25, y0], [x0 + 0.25, y0 + 0.25]])
            sq_tris.append([[x0, y0], [x0 + 0.25, y0 + 0.25], [x0, y0 + 0.25]])
    sq_uv = np.asarray(sq_tris, dtype=np.float64)
    for _ in range(5):
        charts.append(ChartUV(
            chart_id=len(charts), face_ids=np.arange(8, dtype=np.int64), uv_corners=sq_uv.copy(),
            kind="plane", area_3d=0.25, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0,
        ))
    w = chart_waste(charts)
    assert all(w[i] > 0.1 for i in range(5))
    assert all(abs(w[i]) < 1e-12 for i in range(5, 10))
    # frac=0.2 of 10 -> 2 charts (the two highest-waste L-shapes: indices 4, 3)
    assert pick_charts_to_split(charts, frac=0.2) == [4, 3]
    # frac=0.5 of 10 -> all 5 L-shapes, zero squares
    assert pick_charts_to_split(charts, frac=0.5) == [4, 3, 2, 1, 0]
    # frac=1.0 of 10 -> still only the 5 L-shapes because squares have waste < min_waste
    assert pick_charts_to_split(charts, frac=1.0) == [4, 3, 2, 1, 0]
    # pure zero-waste squares -> empty list
    assert pick_charts_to_split(charts[5:], frac=1.0) == []


def test_u4v_pack_split_min_gain_pct_gates_acceptance() -> None:
    """Kills M1 (pack_split_rounds ignored), M3 (pack_split_min_gain_pct ignored), and M12c (split always accept)."""
    from mesh_io import make_untextured_rich_mesh
    from run_uv_spike import run_ours_uv_pipeline
    from uv_common import build_edge_topology

    # Thin U-shape (18 tris): high bbox waste, splitting gains > +3 pp pack efficiency
    pts = [
        (0.0, 0.0), (0.5, 0.0), (2.0, 0.0), (4.0, 0.0), (5.5, 0.0), (6.0, 0.0),
        (0.0, 0.5), (0.5, 0.5), (2.0, 0.5), (4.0, 0.5), (5.5, 0.5), (6.0, 0.5),
        (0.0, 2.5), (0.5, 2.5), (0.0, 5.0), (0.5, 5.0),
        (5.5, 2.5), (6.0, 2.5), (5.5, 5.0), (6.0, 5.0),
    ]
    V = np.array([[x, y, 0.0] for x, y in pts], dtype=float)
    quads = [
        (0, 1, 7, 6), (1, 2, 8, 7), (2, 3, 9, 8), (3, 4, 10, 9), (4, 5, 11, 10),
        (6, 7, 13, 12), (12, 13, 15, 14), (10, 11, 17, 16), (16, 17, 19, 18),
    ]
    F = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], dtype=np.int64)
    mesh = make_untextured_rich_mesh("syn_U", V, F)
    topo = build_edge_topology(F)
    vis = np.ones(len(F), dtype=float)

    base = run_ours_uv_pipeline(mesh, topo, vis)
    accepted = run_ours_uv_pipeline(mesh, topo, vis, pack_kwargs={"pack_split_rounds": 1, "pack_split_min_gain_pct": 0.5})
    rejected = run_ours_uv_pipeline(mesh, topo, vis, pack_kwargs={"pack_split_rounds": 1, "pack_split_min_gain_pct": 80.0})
    assert accepted["unwrap_info"]["n_pack_split_rounds"] == 1
    assert accepted["eval"]["pack_eff_pct"] > base["eval"]["pack_eff_pct"] + 2.0
    assert rejected["unwrap_info"]["n_pack_split_rounds"] == 0
    assert rejected["pack_info"]["uv_corners"].tobytes() == base["pack_info"]["uv_corners"].tobytes()


def test_u4v_pack_grid_res_and_pad_cells_override_have_effect() -> None:
    """Kills M4 (pack_grid_res ignored) and M6 (pad_cells_override ignored)."""
    import copy
    from unwrap_charts import ChartUV

    # 6 welded square charts (2 tris each)
    charts = []
    F_list = []
    for i in range(6):
        sq = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], dtype=float)
        charts.append(ChartUV(
            chart_id=i, face_ids=np.array([2 * i, 2 * i + 1], dtype=np.int64), uv_corners=sq,
            kind="plane", area_3d=1.0, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0, fold_group_id=i,
        ))
        b = 4 * i
        F_list += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    F = np.asarray(F_list, dtype=np.int64)

    pk192 = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=192)
    pk256 = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=256)
    assert pk192["pack_check"]["ok"] and pk256["pack_check"]["ok"]
    assert pk192["uv_corners"].tobytes() != pk256["uv_corners"].tobytes()
    # pad_cells_override=1 vs 6 on grid 256: larger pad leaves strictly wider island gap and smaller scale
    pk_p1 = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=256, pad_cells_override=1)
    pk_p6 = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=256, pad_cells_override=6)
    assert pk_p6["pack_check"]["ok"] is True
    assert pk_p1["uv_corners"].tobytes() != pk_p6["uv_corners"].tobytes()
    assert pk_p6["uniform_scale"] < pk_p1["uniform_scale"]


def test_u4v_pack_rotations_4_interlocks_and_is_deterministic() -> None:
    """Kills M5 (pack_rotations ignored) and M14b (pack_rotations=4 nondeterministic)."""
    import copy
    from unwrap_charts import ChartUV

    pts, F_one, uv_one = _l_shape_mesh_and_uv()
    nV_one = len(pts)
    nF_one = len(F_one)
    charts = [
        ChartUV(
            chart_id=i, face_ids=np.arange(i * nF_one, (i + 1) * nF_one, dtype=np.int64),
            uv_corners=uv_one.copy(), kind="plane", area_3d=0.35,
            angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0, fold_group_id=i,
        )
        for i in range(2)
    ]
    F = np.vstack([F_one, F_one + nV_one])
    pk2 = pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=192, pack_rotations=2)
    pk4_runs = [
        pack_folded_charts(copy.deepcopy(charts), atlas_res=1024, padding_px=4, F=F, packer="bitmask", pack_grid_res=192, pack_rotations=4)
        for _ in range(6)
    ]
    pk4 = pk4_runs[0]
    assert pk2["pack_check"]["ok"] is True and pk4["pack_check"]["ok"] is True
    assert pk4["pack_check"]["min_gap_px"] >= 4.0 and pk4["pack_check"]["unintended_texels"] == 0
    # Two identical L-shapes interlock tightly ONLY with a 180-degree rotation (rot_idx=2)
    assert pk4["uniform_scale"] > pk2["uniform_scale"] * 1.15, (pk2["uniform_scale"], pk4["uniform_scale"])
    # Determinism across 6 repeats with 4 rotations
    assert len({r["uv_corners"].tobytes() for r in pk4_runs}) == 1


def test_u4v_unwrap_all_charts_wires_relax_and_max_area_p95() -> None:
    """Kills M7b (area_relax_iters ignored in unwrap), M8b (angle_cap ignored in unwrap), and M9 (max_area_p95 ignored)."""
    from unwrap_charts import unwrap_all_charts
    from uv_common import build_edge_topology, edge_lengths

    V, F, _ = _dome(n=6)
    topo = build_edge_topology(F)
    nE = len(topo["edges"])
    si = {
        "seam_mask": np.zeros(nE, dtype=bool),
        "seam_tag": np.full(nE, "", dtype=object),
        "edge_cut_weight": edge_lengths(V, topo["edges"]),
        "protected_v": np.zeros(len(V), dtype=bool),
        "pre_chart_labels": np.zeros(len(F), dtype=np.int64),
        "pre_chart_prim_info": {0: {"kind": "organic"}},
    }
    u0 = unwrap_all_charts(V, F, topo, si, max_area_p95=50.0, area_relax_iters=0)
    ang0 = u0["charts"][0].angle_dist_mean
    tight_cap = ang0 + 1e-4
    u_rel = unwrap_all_charts(V, F, topo, si, max_area_p95=50.0, area_relax_iters=40, area_relax_angle_cap=2.5)
    u_cap = unwrap_all_charts(V, F, topo, si, max_area_p95=50.0, area_relax_iters=40, area_relax_angle_cap=tight_cap)
    u_split = unwrap_all_charts(V, F, topo, si, max_area_p95=1.15, area_relax_iters=0)

    a0 = u0["charts"][0].area_dist_p95
    a_rel = u_rel["charts"][0].area_dist_p95
    a_cap = u_cap["charts"][0].area_dist_p95
    assert a_rel < a0 - 0.15, (a0, a_rel)
    assert u_cap["charts"][0].angle_dist_mean <= tight_cap + 1e-6
    assert a_rel < a_cap - 0.05, (a_rel, a_cap)
    assert u0["n_stretch_splits"] == 0 and u_split["n_stretch_splits"] >= 1
    assert len(u_split["charts"]) > len(u0["charts"])


def test_u4v_relax_rejects_overshoot_flip_step() -> None:
    """Kills M11b (relax_area allowed to accept a flipped face when abs(area) reduces energy)."""
    th = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
    V = np.vstack([[0.0, 0.0, 0.0], np.column_stack([np.cos(th), np.sin(th), np.zeros(8)])])
    F = np.array([[0, 1 + i, 1 + (i + 1) % 8] for i in range(8)], dtype=np.int64)
    UV_v = V[:, :2].copy()
    UV_v[0] = [0.92, 0.0]  # valid positive areas, steep density gradient -> large eta overshoots across boundary
    assert (_signed_area(UV_v, F) > 0).all()

    for eta in (2.5, 3.0, 6.0):
        out = relax_area(V, F, UV_v[F], iters=30, angle_cap=50.0, eta=eta)
        P = np.zeros((len(V), 2))
        P[F.ravel()] = out.reshape(-1, 2)
        assert (_signed_area(P, F) > 0).all(), f"flip accepted at eta={eta}"
        d = triangle_uv_distortion(V, F, out)
        assert d["flip_frac"] == 0.0 and not d["flip_mask"].any()


def test_u4v_cli_parser_defaults_and_flags_wired() -> None:
    """Pins every default before/after (all opt-in, old defaults unchanged) and verifies CLI flag parsing."""
    from run_uv_spike import build_arg_parser

    ap = build_arg_parser()
    defs = ap.parse_args([])
    assert defs.fold is False
    assert defs.fold_offset_u is False
    assert defs.packer == "auto"
    assert defs.pack_split_rounds == 0
    assert defs.pack_split_frac == 0.15
    assert defs.pack_grid_res == 192
    assert defs.pack_rotations == 2
    assert defs.area_relax_iters == 0
    assert defs.area_relax_angle_cap == 1.35
    assert defs.max_area_p95 == 2.6

    custom = ap.parse_args([
        "--pack-split-rounds", "3", "--pack-split-frac", "0.25",
        "--pack-grid-res", "384", "--pack-rotations", "4",
        "--area-relax-iters", "60", "--area-relax-angle-cap", "1.5",
        "--max-area-p95", "1.8",
    ])
    assert (custom.pack_split_rounds, custom.pack_split_frac, custom.pack_grid_res, custom.pack_rotations) == (3, 0.25, 384, 4)
    assert (custom.area_relax_iters, custom.area_relax_angle_cap, custom.max_area_p95) == (60, 1.5, 1.8)


def test_u4v_relax_never_introduces_boundary_self_overlap() -> None:
    """C-jaw disk with narrow slit: relax_area must keep every face flip-free AND introduce 0 self-overlap."""
    pts_uv = np.array([
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0],
        [0.0, 3.0], [1.0, 3.0], [0.0, 4.0], [1.0, 4.0],
        [3.0, 0.0], [3.0, 1.0], [2.0, 1.0], [2.0, 1.95], [3.0, 1.95],
        [3.0, 4.0], [3.0, 3.0], [2.0, 3.0], [2.0, 2.05], [3.0, 2.05],
    ], dtype=float)
    F = np.array([
        [0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 7], [4, 7, 6],
        [1, 8, 9], [1, 9, 10], [1, 10, 3],
        [10, 9, 12], [10, 12, 11],
        [5, 15, 13], [15, 14, 13], [5, 13, 7],
        [15, 16, 17], [15, 17, 14],
    ], dtype=np.int64)
    V = np.column_stack([pts_uv, np.zeros(len(pts_uv))])
    V[[11, 12, 16, 17], 2] = 4.0  # large 3D jaw area drives expansion across the 0.1 slit
    assert (_signed_area(pts_uv, F) > 0).all()

    out = relax_area(V, F, pts_uv[F], iters=30, angle_cap=5.0)
    P = np.zeros((len(V), 2))
    P[F.ravel()] = out.reshape(-1, 2)
    assert (_signed_area(P, F) > 0).all()
    mn = out.reshape(-1, 2).min(0)
    sp = float((out.reshape(-1, 2).max(0) - mn).max())
    uv_norm = 0.1 + 0.8 * (out - mn) / sp
    ov1k = measure_uv_overlap(F, uv_norm, 1024, chart_lab=np.zeros(len(F), np.int64))
    ov4k = measure_uv_overlap(F, uv_norm, 4096, chart_lab=np.zeros(len(F), np.int64))
    assert ov1k["unintended_texels"] == 0, ov1k
    assert ov4k["unintended_texels"] == 0, ov4k
