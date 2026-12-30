"""FYM-RD2 tests: the exact point-triangle distance, the displaced-geometry distance on a known height field, the cheap
signals on known shapes, and the predictor's leave-one-out on synthetic data. numpy + scipy + pillow only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("scipy")
import geodist  # noqa: E402
import predictors  # noqa: E402


def grid_plane(n: int, z=None):
    """n x n vertex grid on [0,1]^2 (CCW triangles: normal +z); UV = (x, y); z = z(x, y) if given."""
    xs = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n) if z is None else z(X.ravel(), Y.ravel())], 1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return {"P": P, "F": F, "UV": P[:, :2].copy()}


def test_point_triangle_distance_matches_brute_force_regions():
    rng = np.random.default_rng(1)
    a, b, c = np.array([0.0, 0, 0]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0])
    # interior, each vertex region, each edge region (known answers)
    pts = np.array([[0.2, 0.2, 0.5], [-1, -1, 0], [2, -1, 0], [-1, 2, 0], [0.5, -1, 0], [-1, 0.5, 0], [1, 1, 0]])
    want = [0.5, np.sqrt(2), np.sqrt(2), np.sqrt(2), 1.0, 1.0, np.sqrt(0.5)]
    got = geodist.point_triangle_distance(pts, a, b, c)
    assert np.allclose(got, want, atol=1e-12)
    # against dense sampling of random triangles: exact <= sampled, and close
    P = rng.random((30, 3))
    F = np.array([f for f in rng.integers(0, 30, (60, 3)) if len(set(f)) == 3])
    X = rng.random((500, 3)) * 1.5 - 0.25
    md = geodist.MeshDistance(P, F)
    d, exact = md.query(X)
    db, _ = md._brute(X)
    assert (d >= db - 1e-12).all()  # an upper bound of the true distance ...
    assert np.median(np.abs(d - db)) < 1e-12 and np.abs(d - db).max() < 0.05 * max(db.max(), 1e-9)  # ... and tight
    assert np.allclose(d[exact], db[exact])  # where proven exact it is exact


def test_displaced_distance_on_a_known_height_field():
    amp, strength = 0.4, 0.1  # height value 0.5 + amp sin: displacement (value - 0.5) * strength
    H = W = 256
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    val = 0.5 + amp * np.sin(2 * np.pi * U) * np.sin(2 * np.pi * V)
    img = np.clip(np.round(val * 255), 0, 255).astype(np.uint8)
    base = grid_plane(9)  # 128 triangles
    target = grid_plane(161, z=lambda x, y: amp * strength * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y))
    diag = float(np.linalg.norm(np.ptp(target["P"], 0)))
    dm = geodist.displace(base, img, strength, levels=4)
    assert dm["tris"] == 128 * 4 ** 4
    disp = geodist.two_sided((target["P"], target["F"]), (dm["P"], dm["F"]), diag, n=20000)
    flat = geodist.two_sided((target["P"], target["F"]), (base["P"], base["F"]), diag, n=20000)
    # undisplaced: mean |z| of the field = amp * strength * (2/pi)^2; displaced: only the 8-bit + tessellation error
    want_flat = amp * strength * (2 / np.pi) ** 2 / diag
    assert abs(flat["src_to_cand"]["mean"] - want_flat) < 0.05 * want_flat
    assert disp["mean"] < 0.06 * flat["mean"]
    assert disp["exact_share"] > 0.9  # small, even triangles: the centroid test proves almost every point exact
    # a wrong UV orientation (rows read as 1 - v) would NOT match: the test pins the row = v x H convention
    dm_flip = geodist.displace(base, img[::-1], strength, levels=4)
    flipd = geodist.two_sided((target["P"], target["F"]), (dm_flip["P"], dm_flip["F"]), diag, n=20000)
    assert flipd["mean"] > 5 * disp["mean"]


def test_midpoint_levels_for_cap_and_closest():
    assert geodist.midpoint_levels_for(6 * 1000 * 4 ** 2, 1000) == 3  # 96k Blender tris -> 64k (L3) closest
    assert geodist.midpoint_levels_for(10 ** 9, 1000, cap=400_000) == 4  # 256k <= cap < 1.02M
    assert geodist.midpoint_levels_for(500, 1000) == 0


def test_predictor_loo_finds_the_signal_and_rejects_noise():
    rng = np.random.default_rng(7)
    n = 16
    names = ["s1", "s2", "s3", "s4"]
    X = rng.random((n, 4))
    models = [f"m{i}" for i in range(n)]
    sig = {m: dict(zip(names, X[i])) for i, m in enumerate(models)}
    budgets = [64, 169, 446, 1176, 3104, 8192]
    y_sig = {m: [float(np.clip(0.1 + 0.8 * X[i, 0] + 0.01 * rng.standard_normal(), 0, 1))] * 6
             for i, m in enumerate(models)}
    res = predictors.evaluate(sig, y_sig, budgets, names)
    assert res["verdict"] == "predictable"
    assert res["budgets"][0]["best_single"][0]["signal"] == "s1"
    assert res["budgets"][0]["best_single"][0]["spearman"] > 0.95
    y_noise = {m: [float(v)] * 6 for m, v in zip(models, rng.random(n))}
    res2 = predictors.evaluate(sig, y_noise, budgets, names)
    assert res2["verdict"] == "not predictable from these"
    # LOO of the mean predictor on known numbers: y = 0,0,0,4 -> errors 4/3,4/3,4/3,4 -> mean 2
    assert predictors.loo_mae(None, np.array([0.0, 0, 0, 4])) == pytest.approx(2.0)


def test_predictor_skips_constant_and_small_budgets():
    names = ["s1", "s2"]
    sig = {f"m{i}": {"s1": i, "s2": i * i} for i in range(6)}
    tgt = {f"m{i}": [1.0, None if i < 3 else 0.5 * i] for i in range(6)}
    res = predictors.evaluate(sig, tgt, [64, 169], names)
    assert "constant" in res["budgets"][0]["skipped"]
    assert res["budgets"][1]["skipped"] == "n=3"
    assert res["verdict"] == "not predictable from these"


def test_grid_detail_share_orders_fine_and_coarse_detail():
    import signals

    rng = np.random.default_rng(3)
    X = np.concatenate([rng.random((20000, 2)), np.zeros((20000, 1))], 1)  # a plane: ~8 samples per fine cell
    smooth = np.stack([np.sin(2 * X[:, 0]), np.cos(2 * X[:, 0]), np.zeros(len(X))], 1)
    noisy = smooth + 0.3 * rng.standard_normal(smooth.shape)
    w = np.ones(len(X))
    sc = {"fine": 0.02, "coarse": 0.25}
    a = signals.grid_detail_share(X, smooth, w, sc, 1.0)
    b = signals.grid_detail_share(X, noisy, w, sc, 1.0)
    assert a["fine"] < 0.05 and b["fine"] > 0.3 and b["fine"] > 10 * a["fine"]  # noise lives at fine scales
    assert a["fine"] <= a["coarse"] <= 1.0 + 1e-9


def test_uv_stretch_zero_for_isometric_and_positive_for_distorted():
    import signals

    m = grid_plane(6)
    assert signals.uv_stretch(m["P"], m["F"], m["UV"]) == pytest.approx(0.0, abs=1e-9)
    uv = m["UV"].copy()
    uv[:, 0] = uv[:, 0] ** 2
    assert signals.uv_stretch(m["P"], m["F"], uv) > 0.1
    assert signals.uv_stretch(m["P"], m["F"], None) == 0.0


@pytest.mark.rddeps
def test_mesh_rate_drops_unreferenced_vertices():
    import rate

    m = grid_plane(4)
    extra = dict(m, P=np.concatenate([m["P"], [[5.0, 5.0, 5.0]]]), UV=np.concatenate([m["UV"], [[0.5, 0.5]]]))
    a = rate.mesh_rate({"P": m["P"], "F": m["F"], "UV": m["UV"], "N": None}, draco=False)
    b = rate.mesh_rate({"P": extra["P"], "F": m["F"], "UV": extra["UV"], "N": None}, draco=False)
    assert b["vertices"] == a["vertices"] == 16
    assert b["gpu_bytes"] == a["gpu_bytes"]
